// Remodulation, view transform and refinement: L = albedo * S (or the radiance itself where nothing was demodulated), the tone
// curve of the color mode (identity + sRGB encoding for the data-faithful modes, AgX with the exposure for the cinematic one), the
// coverage of the pixel as alpha (premultiplied, over a transparent background), and the running mean over the frames of a static
// view (anti-aliasing from the jittered samples). The result is display-encoded, premultiplied RGBA.

@group(0) @binding(1) var<storage, read> accum: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gb: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> atr: array<vec4<f32>>;      // filtered S (rgb)
@group(0) @binding(4) var<storage, read> hs: array<vec4<f32>>;       // temporally accumulated S (rgb), history
@group(0) @binding(5) var<storage, read_write> refine: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> fin: array<vec4<f32>>;

fn srgb_oetf(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

// AgX (Sobotka's AgX, in the minimal polynomial fit of "Minimal AgX" by Benjamin Wrensch, MIT License, Copyright (c) 2024
// Missing Deadlines (Benjamin Wrensch), see THIRD_PARTY_NOTICES.md; Rec. 2020 variant), as `pt::agx`: the matrices, the EV bounds
// and the sixth-order polynomial are that fit.
const SRGB_TO_2020 = mat3x3<f32>(vec3<f32>(0.6274039, 0.06909729, 0.01639144), vec3<f32>(0.32928304, 0.9195404, 0.08801331), vec3<f32>(0.04331307, 0.011362316, 0.89559525));
const R2020_TO_SRGB = mat3x3<f32>(vec3<f32>(1.660491, -0.12455047, -0.018150763), vec3<f32>(-0.5876411, 1.1328999, -0.1005789), vec3<f32>(-0.07284986, -0.008349423, 1.1187297));
const INSET = mat3x3<f32>(vec3<f32>(0.85662715, 0.13731897, 0.11189821), vec3<f32>(0.09512124, 0.76124197, 0.07679942), vec3<f32>(0.048251606, 0.10143904, 0.8113024));
const OUTSET = mat3x3<f32>(vec3<f32>(1.1271006, -0.14132977, -0.14132977), vec3<f32>(-0.11060664, 1.1578237, -0.11060664), vec3<f32>(-0.01649394, -0.01649394, 1.2519364));

fn agx(lin: vec3<f32>, expo: f32) -> vec3<f32> {
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var c = INSET * (SRGB_TO_2020 * (lin * expo));
    c = clamp((log2(max(c, vec3<f32>(1.0e-10))) - min_ev) / (max_ev - min_ev), vec3<f32>(0.0), vec3<f32>(1.0));
    let c2 = c * c;
    let c4 = c2 * c2;
    c = 15.5 * c4 * c2 - 40.14 * c4 * c + 31.96 * c4 - 6.868 * c2 * c + 0.4298 * c2 + 0.1191 * c - vec3<f32>(0.00232);
    c = pow(max(OUTSET * c, vec3<f32>(0.0)), vec3<f32>(2.2));
    return srgb_oetf(R2020_TO_SRGB * c);
}

// Whether a neighbor of the pixel is another surface (id or depth): such pixels average several surfaces inside the frame.
fn is_edge(x: u32, y: u32, id: f32, z: f32) -> bool {
    let w = pa.dims.x;
    let h = pa.dims.y;
    for (var k = 0u; k < 4u; k++) {
        var xi = i32(x);
        var yi = i32(y);
        if (k == 0u) { xi -= 1; }
        if (k == 1u) { xi += 1; }
        if (k == 2u) { yi -= 1; }
        if (k == 3u) { yi += 1; }
        if (xi < 0 || yi < 0 || xi >= i32(w) || yi >= i32(h)) {
            continue;
        }
        let j = u32(yi) * w + u32(xi);
        let q1 = gb[4u * j + 1u];
        if (q1.w != id) {
            return true;
        }
        if (abs(depth_of(pa.cur, gb[4u * j].xyz) - z) > 0.02 * z) {
            return true;
        }
    }
    return false;
}

fn hash_noise(x: u32, y: u32, seed: u32) -> f32 {
    var v = x * 374761393u + y * 668265263u + seed * 1442695041u;
    v = (v ^ (v >> 13u)) * 1274126177u;
    v = v ^ (v >> 16u);
    return f32(v & 0xffffu) / 32768.0 - 1.0;
}

@compute @workgroup_size(8, 8, 1)
fn dn_final(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = pa.dims.x;
    let h = pa.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let i = gid.y * w + gid.x;
    let spp = f32(max(pa.dims.z, 1u));
    let a = accum[i];
    var out = vec4<f32>(0.0);
    if (a.w > 0.0) {
        let cov = clamp(a.w / spp, 0.0, 1.0);
        var lin = a.rgb / a.w;
        let g1 = gb[4u * i + 1u];
        if (g1.w >= 0.0 && !flag(FL_RAW)) {
            let g2 = gb[4u * i + 2u];
            let g3 = gb[4u * i + 3u];
            var s = hs[i].xyz;
            if (flag(FL_DENOISE)) {
                s = atr[i].xyz;
            }
            if (g3.w > 1.0e-3 * a.w) {
                let l_bg = remod(s, g2.rgb, g2.w);
                lin = (g3.rgb + g3.w * l_bg) / a.w;
            }
            if (pa.dims.z > 1u && flag(FL_EDGE_BYPASS) && is_edge(gid.x, gid.y, g1.w, depth_of(pa.cur, gb[4u * i].xyz))) {
                // the pixel averages several surfaces: the mean of the samples, unless it agrees with the shading of this surface
                // (then the filtered shading is the same color without the noise)
                let raw = a.rgb / a.w;
                let t = smoothstep(0.25, 1.0, abs(lum(raw) - lum(lin)) / (lum(lin) + 0.03));
                lin = mix(lin, raw, t);
            }
        }
        var d: vec3<f32>;
        if (flag(FL_PHYSICAL)) {
            // ISO 12232:2019 linear exposure gain is packed in pa.cfg.z; vignetting strength in bitcast<f32>(pa.prm.y).
            let vig_k = bitcast<f32>(pa.prm.y);
            let dx_c = (f32(gid.x) + 0.5 - pa.cur.c.x) / max(pa.cur.c.z, 1.0);
            let dy_c = (f32(gid.y) + 0.5 - pa.cur.c.y) / max(pa.cur.c.z, 1.0);
            let cos2 = 1.0 / (1.0 + dx_c * dx_c + dy_c * dy_c);
            let vig = select(1.0, mix(1.0, cos2 * cos2, clamp(vig_k, 0.0, 1.0)), pa.cur.c.w < 0.5);
            var d_lin = max(lin, vec3<f32>(0.0)) * pa.cfg.z * vig;
            if (flag(FL_SENSOR_NOISE)) {
                let sd = u32(max(pa.cfg.w, 0.0)) + 1u;
                let nr = hash_noise(gid.x, gid.y, sd * 3u);
                let ng = hash_noise(gid.x, gid.y, sd * 3u + 1u);
                let nb = hash_noise(gid.x, gid.y, sd * 3u + 2u);
                let nvec = vec3<f32>(nr, ng, nb);
                // Shot noise (Poisson approximation) + sensor read floor.
                let sigma = sqrt(d_lin * 1.0e-3) + vec3<f32>(0.002);
                d_lin = max(d_lin + nvec * sigma, vec3<f32>(0.0));
            }
            d = srgb_oetf(clamp(d_lin, vec3<f32>(0.0), vec3<f32>(1.0)));
        } else if (flag(FL_CINEMATIC)) {
            d = agx(lin, pa.cfg.z);
        } else {
            d = srgb_oetf(lin);
        }
        out = vec4<f32>(d * cov, cov);
    }
    var r = out;
    if (flag(FL_REFINE)) {
        let n = pa.cfg.w;
        if (n >= 0.5) {
            r = mix(refine[i], out, 1.0 / (n + 1.0));
        }
        refine[i] = r;
    }
    fin[i] = r;
}

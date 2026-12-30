// Temporal accumulation by reverse reprojection (Nehab et al. 2007).
// Per pixel: demodulate the frame's mean radiance, find the pixel in the last frame (position -> last camera; the same pixel
// for a static view), accept the bilinear taps whose id, depth (1 % plus a pixel) and normal (dot >= 0.9) agree (the
// disocclusion tests), and blend the history with an exponential moving average whose weight is 1 / (history length) while
// the history is young and at least the smallest weight afterwards. Rare bright samples (fireflies) are pulled to a multiple of
// the mean of their neighborhood first.

@group(0) @binding(1) var<storage, read> accum: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gcur: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> gprev: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> hs_prev: array<vec4<f32>>;     // S (rgb), frames of history
@group(0) @binding(5) var<storage, read_write> hs_out: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> atr_out: array<vec4<f32>>; // S (rgb), Nehab history length (w)

// A sample above FIREFLY_K times the mean shading of its 5 x 5 neighborhood (plus FIREFLY_BIAS) is clamped to that bound.
const FIREFLY_K: f32 = 4.0;
const FIREFLY_BIAS: f32 = 0.1;

// 12 x 12 shared tile covering the 8 x 8 workgroup plus a 2-pixel halo for the 5 x 5 firefly window.
var<workgroup> tile_nrm_id: array<vec4<f32>, 144>;
var<workgroup> tile_zl: array<vec2<f32>, 144>; // x: view depth, y: demodulated luminance

fn sample_s(j: u32) -> vec3<f32> {
    let a = accum[j];
    let g2 = gcur[4u * j + 2u];
    let g3 = gcur[4u * j + 3u];
    let l_bg = select(vec3<f32>(0.0), max(a.rgb - g3.rgb, vec3<f32>(0.0)) / g3.w, g3.w > 1.0e-3 * max(a.w, 1.0));
    return demod(l_bg, g2.rgb, g2.w);
}

@compute @workgroup_size(8, 8, 1)
fn dn_temporal(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let w = pa.dims.x;
    let h = pa.dims.y;
    let ox = i32(wgid.x * 8u) - 2;
    let oy = i32(wgid.y * 8u) - 2;
    // Cooperatively preload the 12 x 12 neighborhood before any non-uniform early return.
    for (var k = li; k < 144u; k += 64u) {
        let tx = i32(k % 12u);
        let ty = i32(k / 12u);
        let xi = ox + tx;
        let yi = oy + ty;
        if (xi >= 0 && yi >= 0 && xi < i32(w) && yi < i32(h)) {
            let j = u32(yi) * w + u32(xi);
            let q1 = gcur[4u * j + 1u];
            tile_nrm_id[k] = q1;
            if (q1.w >= 0.0) {
                let q0 = gcur[4u * j];
                tile_zl[k] = vec2<f32>(depth_of(pa.cur, q0.xyz), lum(sample_s(j)));
            } else {
                tile_zl[k] = vec2<f32>(0.0);
            }
        } else {
            tile_nrm_id[k] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
            tile_zl[k] = vec2<f32>(0.0);
        }
    }
    workgroupBarrier();

    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let i = gid.y * w + gid.x;
    let ci = (lid.y + 2u) * 12u + (lid.x + 2u);
    let g1 = tile_nrm_id[ci];
    if (g1.w < 0.0) {
        hs_out[i] = vec4<f32>(0.0);
        atr_out[i] = vec4<f32>(0.0);
        return;
    }
    let g0 = gcur[4u * i];
    let pos = g0.xyz;
    let nrm = g1.xyz;
    let id = g1.w;
    // mean and variance of luminance over the 5 x 5 neighborhood on the same surface (firefly + anti-ghosting clamp)
    var nb1 = 0.0;
    var nb2 = 0.0;
    var nbn = 0.0;
    let z0 = tile_zl[ci].x;
    let tol = 0.02 * z0 + footprint(pa.cur, z0) * 4.0;
    for (var dy = -2; dy <= 2; dy++) {
        let row = u32(i32(lid.y) + 2 + dy) * 12u;
        for (var dx = -2; dx <= 2; dx++) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let tk = row + u32(i32(lid.x) + 2 + dx);
            let q1 = tile_nrm_id[tk];
            if (q1.w != id || dot(q1.xyz, nrm) < 0.8) {
                continue;
            }
            let q_zl = tile_zl[tk];
            if (abs(q_zl.x - z0) > tol) {
                continue;
            }
            nb1 += q_zl.y;
            nb2 += q_zl.y * q_zl.y;
            nbn += 1.0;
        }
    }
    var s_cur = sample_s(i);
    if (nbn >= 8.0) {
        let top = FIREFLY_K * (nb1 / nbn) + FIREFLY_BIAS;
        let lc = lum(s_cur);
        if (lc > top) {
            s_cur = s_cur * (top / lc);
        }
    }

    var hist_s = vec3<f32>(0.0);
    var hist_n = 0.0;
    var wsum = 0.0;
    if (!flag(FL_RESET)) {
        var q = project(pa.prev, pos);
        let z = q.z;
        if (flag(FL_STATIC)) {
            q = vec3<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5, z);
        }
        let fx = q.x - 0.5;
        let fy = q.y - 0.5;
        let x0 = i32(floor(fx));
        let y0 = i32(floor(fy));
        let tx = fx - floor(fx);
        let ty = fy - floor(fy);
        let fp = footprint(pa.prev, z);
        for (var k = 0u; k < 4u; k++) {
            let dx = i32(k & 1u);
            let dy = i32(k >> 1u);
            let xi = x0 + dx;
            let yi = y0 + dy;
            if (xi < 0 || yi < 0 || xi >= i32(w) || yi >= i32(h) || z <= 0.0) {
                continue;
            }
            let wgt = select(1.0 - tx, tx, dx == 1) * select(1.0 - ty, ty, dy == 1);
            if (wgt <= 0.0) {
                continue;
            }
            let j = u32(yi) * w + u32(xi);
            let p1 = gprev[4u * j + 1u];
            if (p1.w != id) {
                continue;
            }
            let p0 = gprev[4u * j];
            if (abs(depth_of(pa.prev, p0.xyz) - z) > 0.01 * z + fp) {
                continue;
            }
            if (dot(p1.xyz, nrm) < 0.9) {
                continue;
            }
            let hs = hs_prev[j];
            hist_s += wgt * hs.xyz;
            hist_n += wgt * hs.w;
            wsum += wgt;
        }
    }
    var s = s_cur;
    var count = 1.0;
    if (wsum > 1.0e-3) {
        hist_s = hist_s / wsum;
        hist_n = hist_n / wsum;
        // Neighborhood variance clamping while camera is moving suppresses residual disocclusion ghosting.
        if (!flag(FL_STATIC) && nbn >= 4.0) {
            let cur_l = lum(s_cur);
            let mu = (nb1 + cur_l) / (nbn + 1.0);
            let var_l = max((nb2 + cur_l * cur_l) / (nbn + 1.0) - mu * mu, 0.0);
            let sig = sqrt(var_l);
            let lo = max(mu - 2.5 * sig - 0.02, 0.0);
            let hi = mu + 2.5 * sig + 0.05;
            let hl = lum(hist_s);
            if (hl > hi && hl > 1.0e-5) {
                hist_s = hist_s * (hi / hl);
            } else if (hl < lo) {
                let scale_up = select(1.0, lo / hl, hl > 1.0e-5);
                hist_s = select(vec3<f32>(lo), hist_s * scale_up, hl > 1.0e-5);
            }
        }
        count = min(hist_n + 1.0, pa.cfg.y);
        let alpha = max(1.0 / count, pa.cfg.x);
        s = mix(hist_s, s_cur, alpha);
    }
    hs_out[i] = vec4<f32>(s, count);
    atr_out[i] = vec4<f32>(s, count);
}

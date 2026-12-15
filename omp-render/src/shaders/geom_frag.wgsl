// Fragment stage shared by every geometry path (CPU, CX, MS, expand, isosurface): per-pixel linear shading from the
// interpolated world normal, and per-pixel colormap lookup from the interpolated, normalized scalar. A vertex color
// (alpha > 0.5) replaces the field color and receives linear 3-point studio PBR + hemisphere/softbox IBL + Wrensch
// Minimal AgX highlight roll-off; colormapped scalar fields receive neutral achromatic linear shading to preserve
// legend fidelity; a zero normal marks an unshaded surface. Needs `field_color` and `light_dir` (geom_draw.wgsl).

struct FsIn {
    @location(0) nrm: vec3<f32>,
    @location(1) t: f32,
    @location(2) col: vec4<f32>,
}

const GF_INV_PI: f32 = 0.318309886;

// AgX view transform (Sobotka's AgX, minimal polynomial fit of "Minimal AgX" by Benjamin Wrensch,
// MIT License, Copyright (c) 2024 Missing Deadlines (Benjamin Wrensch), see THIRD_PARTY_NOTICES.md; Rec. 2020 variant).
const GF_SRGB_TO_2020 = mat3x3<f32>(
    vec3<f32>(0.6274039, 0.06909729, 0.01639144),
    vec3<f32>(0.32928304, 0.9195404, 0.08801331),
    vec3<f32>(0.04331307, 0.011362316, 0.89559525),
);
const GF_2020_TO_SRGB = mat3x3<f32>(
    vec3<f32>(1.660491, -0.12455047, -0.018150763),
    vec3<f32>(-0.5876411, 1.1328999, -0.1005789),
    vec3<f32>(-0.07284986, -0.008349423, 1.1187297),
);
const GF_INSET = mat3x3<f32>(
    vec3<f32>(0.85662715, 0.13731897, 0.11189821),
    vec3<f32>(0.09512124, 0.76124197, 0.07679942),
    vec3<f32>(0.048251606, 0.10143904, 0.8113024),
);
const GF_OUTSET = mat3x3<f32>(
    vec3<f32>(1.1271006, -0.14132977, -0.14132977),
    vec3<f32>(-0.11060664, 1.1578237, -0.11060664),
    vec3<f32>(-0.01649394, -0.01649394, 1.2519364),
);

fn gf_srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x / 12.92;
    let hi = pow((x + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, x <= vec3<f32>(0.04045));
}

fn gf_srgb_oetf(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

fn gf_agx_tonemap(lin: vec3<f32>, expo: f32) -> vec3<f32> {
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var c = GF_INSET * (GF_SRGB_TO_2020 * max(lin * expo, vec3<f32>(0.0)));
    c = clamp((log2(max(c, vec3<f32>(1.0e-10))) - min_ev) / (max_ev - min_ev), vec3<f32>(0.0), vec3<f32>(1.0));
    let c2 = c * c;
    let c4 = c2 * c2;
    c = 15.5 * c4 * c2 - 40.14 * c4 * c + 31.96 * c4 - 6.868 * c2 * c + 0.4298 * c2 + 0.1191 * c - vec3<f32>(0.00232);
    c = pow(max(GF_OUTSET * c, vec3<f32>(0.0)), vec3<f32>(2.2));
    return gf_srgb_oetf(GF_2020_TO_SRGB * c);
}

fn gf_eval_ggx(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    ndotv: f32,
    diff_albedo: vec3<f32>,
    f0: vec3<f32>,
    a2: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    if (ndotl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let hv = v + l;
    let h_len2 = dot(hv, hv);
    if (h_len2 < 1.0e-12) {
        return diff_albedo * GF_INV_PI * radiance * ndotl;
    }
    let h = hv * inverseSqrt(h_len2);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    let d_denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d = a2 * GF_INV_PI / max(d_denom * d_denom, 1.0e-12);

    let gv = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2);
    let gl = ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    let vis = 0.5 / max(gv + gl, 1.0e-5);

    let om = 1.0 - vdoth;
    let om2 = om * om;
    let f = f0 + (vec3<f32>(1.0) - f0) * (om2 * om2 * om);

    return ((vec3<f32>(1.0) - f) * diff_albedo * GF_INV_PI + d * vis * f) * radiance * ndotl;
}

@fragment
fn fs_main(in: FsIn) -> @location(0) vec4<f32> {
    let is_mat = in.col.a > 0.5;
    let base = select(field_color(in.t), in.col.rgb, is_mat);
    let n2 = dot(in.nrm, in.nrm);
    if (n2 < 1.0e-12) {
        return vec4<f32>(clamp(base, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    let l_raw = light_dir();
    let l_key = l_raw * inverseSqrt(max(dot(l_raw, l_raw), 1.0e-12));
    let up_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), abs(l_key.z) > 0.99);
    let right_s = normalize(cross(up_ref, l_key));
    let up_s = cross(l_key, right_s);

    // Reconstruct approximate studio view direction from the camera-relative key light rig.
    let v = normalize(0.84 * l_key + 0.32 * right_s - 0.44 * up_s);
    let l_fill = normalize(0.55 * l_key + 0.78 * right_s - 0.25 * up_s);
    let l_rim = normalize(-0.52 * l_key + 0.45 * right_s + 0.72 * up_s);

    var n = in.nrm * inverseSqrt(n2);
    if (dot(n, v) < 0.0) {
        n = -n;
    }

    let albedo = gf_srgb_to_linear(base);
    if (!is_mat) {
        // Colormapped scalar field: neutral achromatic linear shading + sRGB OETF (no AgX desaturation).
        let ndotl_k = max(dot(n, l_key), 0.0);
        let ndotl_f = max(dot(n, l_fill), 0.0);
        let hemi = 0.34 + 0.14 * (0.5 * dot(n, up_s) + 0.5);
        let diff = hemi + 0.58 * ndotl_k + 0.14 * ndotl_f;
        let hv = v + l_key;
        let h = hv * inverseSqrt(max(dot(hv, hv), 1.0e-12));
        let spec = 0.045 * pow(max(dot(n, h), 0.0), 32.0) * ndotl_k;
        return vec4<f32>(gf_srgb_oetf(albedo * diff + vec3<f32>(spec)), 1.0);
    }

    // Standard material surface: satin dielectric linear studio PBR + hemisphere/softbox IBL + AgX roll-off.
    let r = 0.48;
    let a = r * r;
    let a2 = a * a;
    let ndotv = max(dot(n, v), 1.0e-4);
    let f0 = vec3<f32>(0.04);

    var lin = gf_eval_ggx(n, v, l_key, ndotv, albedo, f0, a2, vec3<f32>(2.15, 2.06, 1.94));
    lin += gf_eval_ggx(n, v, l_fill, ndotv, albedo, f0, a2, vec3<f32>(0.58, 0.65, 0.78));
    lin += gf_eval_ggx(n, v, l_rim, ndotv, albedo, f0, a2, vec3<f32>(0.75, 0.80, 0.90));

    let hemi_t = 0.5 * dot(n, up_s) + 0.5;
    let om_v = 1.0 - ndotv;
    let om_v2 = om_v * om_v;
    let f_env = f0 + (max(vec3<f32>(1.0 - r), f0) - f0) * (om_v2 * om_v2 * om_v);
    lin += (vec3<f32>(1.0) - f_env) * albedo * mix(vec3<f32>(0.18, 0.17, 0.16), vec3<f32>(0.42, 0.46, 0.54), hemi_t);

    let refl = reflect(-v, n);
    let env_t = smoothstep(-0.35 - 0.55 * r, 0.45 + 0.45 * r, dot(refl, up_s));
    var env_col = mix(vec3<f32>(0.14, 0.14, 0.15), vec3<f32>(0.62, 0.68, 0.78), env_t);
    let box1 = normalize(0.46 * l_key - 0.28 * right_s + 0.84 * up_s);
    let box2 = normalize(0.20 * l_key + 0.72 * right_s + 0.36 * up_s);
    let lobe1 = pow(max(dot(refl, box1), 0.0), mix(22.0, 2.2, r));
    let lobe2 = pow(max(dot(refl, box2), 0.0), mix(14.0, 2.0, r));
    env_col += vec3<f32>(0.90, 0.89, 0.86) * lobe1 * mix(1.0, 0.30, r);
    env_col += vec3<f32>(0.42, 0.48, 0.58) * lobe2 * mix(1.0, 0.32, r);
    lin += env_col * f_env * mix(1.0, 0.45, r * r);

    return vec4<f32>(gf_agx_tonemap(lin, 1.15), 1.0);
}

// Shared sRGB transfer functions, Wrensch Minimal AgX tone mapping (Rec. 2020 variant),
// and height-correlated Smith-GGX microfacet evaluation for studio PBR shaders.
//
// Composed via Rust `concat!` / `include_str!` into `geom_raster.wgsl`, `geom_frag.wgsl`,
// and `denoise_final.wgsl` so the matrices, polynomial coefficients, and BRDF stay in one place.

const OMP_INV_PI: f32 = 0.318309886;

// AgX view transform (Sobotka's AgX, minimal polynomial fit of "Minimal AgX" by Benjamin Wrensch,
// MIT License, Copyright (c) 2024 Missing Deadlines (Benjamin Wrensch), see THIRD_PARTY_NOTICES.md; Rec. 2020 variant).
const AGX_SRGB_TO_2020 = mat3x3<f32>(
    vec3<f32>(0.6274039, 0.06909729, 0.01639144),
    vec3<f32>(0.32928304, 0.9195404, 0.08801331),
    vec3<f32>(0.04331307, 0.011362316, 0.89559525),
);
const AGX_2020_TO_SRGB = mat3x3<f32>(
    vec3<f32>(1.660491, -0.12455047, -0.018150763),
    vec3<f32>(-0.5876411, 1.1328999, -0.1005789),
    vec3<f32>(-0.07284986, -0.008349423, 1.1187297),
);
const AGX_INSET = mat3x3<f32>(
    vec3<f32>(0.85662715, 0.13731897, 0.11189821),
    vec3<f32>(0.09512124, 0.76124197, 0.07679942),
    vec3<f32>(0.048251606, 0.10143904, 0.8113024),
);
const AGX_OUTSET = mat3x3<f32>(
    vec3<f32>(1.1271006, -0.14132977, -0.14132977),
    vec3<f32>(-0.11060664, 1.1578237, -0.11060664),
    vec3<f32>(-0.01649394, -0.01649394, 1.2519364),
);

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x / 12.92;
    let hi = pow((x + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, x <= vec3<f32>(0.04045));
}

fn srgb_oetf(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

fn agx_tonemap(lin: vec3<f32>, expo: f32) -> vec3<f32> {
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var c = AGX_INSET * (AGX_SRGB_TO_2020 * max(lin * expo, vec3<f32>(0.0)));
    c = clamp((log2(max(c, vec3<f32>(1.0e-10))) - min_ev) / (max_ev - min_ev), vec3<f32>(0.0), vec3<f32>(1.0));
    let c2 = c * c;
    let c4 = c2 * c2;
    c = 15.5 * c4 * c2 - 40.14 * c4 * c + 31.96 * c4 - 6.868 * c2 * c + 0.4298 * c2 + 0.1191 * c - vec3<f32>(0.00232);
    c = pow(max(AGX_OUTSET * c, vec3<f32>(0.0)), vec3<f32>(2.2));
    return srgb_oetf(AGX_2020_TO_SRGB * c);
}

fn eval_ggx_light(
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
        return diff_albedo * OMP_INV_PI * radiance * ndotl;
    }
    let h = hv * inverseSqrt(h_len2);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    let d_denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d = a2 * OMP_INV_PI / max(d_denom * d_denom, 1.0e-12);

    let gv = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2);
    let gl = ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    let vis = 0.5 / max(gv + gl, 1.0e-5);

    let om = 1.0 - vdoth;
    let om2 = om * om;
    let f = f0 + (vec3<f32>(1.0) - f0) * (om2 * om2 * om);

    return ((vec3<f32>(1.0) - f) * diff_albedo * OMP_INV_PI + d * vis * f) * radiance * ndotl;
}

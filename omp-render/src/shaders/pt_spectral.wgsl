// 4-wavelength stratified hero-wavelength spectral transport helpers (380-780 nm, 41 bins @ 10 nm).
// Clean-room open peer-reviewed formulations:
// - ASTM E490 / Gueymard (2004) AM0 extraterrestrial solar spectrum envelope
// - CIE Standard Illuminant D65 relative SPD
// - Analytic Planck blackbody spectral radiance B_lambda(T)
// - Wyman, Sloan & Shirley (2013, JCGT 2(2)) CIE 1931 2-deg color matching functions
// - Non-negative partition-of-unity RGB-to-spectrum reflectance basis ([1,1,1] -> 1.0)
// Compact register footprint designed for Apple Metal compute kernels.

const LAMBDA_MIN: f32 = 380.0;
const LAMBDA_MAX: f32 = 780.0;
const LAMBDA_SPAN: f32 = 400.0;
const LAMBDA_STEP: f32 = 10.0;

// ASTM E490 AM0 solar spectral irradiance envelope [W/(m^2*nm)], 380..=780 nm at 10 nm step.
const AM0_41: array<f32, 41> = array<f32, 41>(
    1.120, 1.098, 1.429, 1.751, 1.747, 1.639, 1.810, 2.006, 2.066, 2.033,
    1.981, 1.876, 1.959, 1.942, 1.833, 1.842, 1.850, 1.860, 1.840, 1.812,
    1.783, 1.755, 1.712, 1.666, 1.622, 1.579, 1.539, 1.498, 1.454, 1.410,
    1.369, 1.329, 1.291, 1.254, 1.219, 1.186, 1.154, 1.123, 1.093, 1.064,
    1.036,
);

// Ratio (AM0 / Y_AM0) / (D65 / Y_D65) at 380..=780 nm (10 nm step), preserving the physical
// spectral difference between extraterrestrial AM0 sunlight and terrestrial D65 daylight.
const AM0_OVER_D65_41: array<f32, 41> = array<f32, 41>(
    1.2307, 1.1049, 0.9482, 1.0514, 1.0277, 1.0386, 0.9480, 0.9420,
    0.9636, 0.9721, 0.9391, 0.9474, 0.9838, 0.9898, 0.9610, 0.9397,
    0.9736, 0.9826, 1.0109, 1.0338, 1.0226, 1.0871, 1.0451, 1.0216,
    1.0162, 1.0415, 1.0102, 1.0288, 0.9961, 0.9413, 0.9606, 1.0476,
    0.9906, 0.9273, 1.0873, 0.9322, 0.8443, 0.9701, 1.2942, 0.8751,
    0.8978,
);

// Normalized equal-energy integral of the Wyman-Sloan-Shirley (2013) CIE 1931 CMFs converted
// to linear Rec.709 over [380, 780] nm, so a flat unit spectrum [1, 1, 1, 1] maps to exact [1, 1, 1].
const EE_REC709_INT: vec3<f32> = vec3<f32>(128.1670, 101.6322, 97.0369);

// Sample stratified 4 hero wavelengths across [380, 780] nm from u in [0, 1).
fn spec_hero_wavelengths(u: f32) -> vec4<f32> {
    let f = vec4<f32>(
        fract(u),
        fract(u + 0.25),
        fract(u + 0.50),
        fract(u + 0.75),
    );
    return LAMBDA_MIN + f * LAMBDA_SPAN;
}

// Linearly interpolate the AM0 spectrum at one wavelength [nm].
fn spec_am0_1(lam: f32) -> f32 {
    let t = clamp((lam - LAMBDA_MIN) / LAMBDA_STEP, 0.0, 40.0);
    let i0 = min(u32(floor(t)), 39u);
    let f = t - f32(i0);
    return mix(AM0_41[i0], AM0_41[i0 + 1u], f);
}

// Linearly interpolate the AM0 / D65 relative solar shape at one wavelength [nm].
fn spec_am0_rel_1(lam: f32) -> f32 {
    let t = clamp((lam - LAMBDA_MIN) / LAMBDA_STEP, 0.0, 40.0);
    let i0 = min(u32(floor(t)), 39u);
    let f = t - f32(i0);
    return mix(AM0_OVER_D65_41[i0], AM0_OVER_D65_41[i0 + 1u], f);
}

// Relative AM0 solar spectral shape across 4 wavelengths.
fn spec_am0_rel(lam: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        spec_am0_rel_1(lam.x),
        spec_am0_rel_1(lam.y),
        spec_am0_rel_1(lam.z),
        spec_am0_rel_1(lam.w),
    );
}

// Non-negative partition-of-unity RGB-to-spectrum reflectance weights at one wavelength [nm].
// White [1, 1, 1] maps identically to 1.0 at every wavelength.
fn spec_rgb_to_1(rgb: vec3<f32>, lam: f32) -> f32 {
    let db = (lam - 445.0) / 36.0;
    let dg = (lam - 540.0) / 42.0;
    let dr = (lam - 625.0) / 50.0;
    let wb = exp(-0.5 * db * db);
    let wg = exp(-0.5 * dg * dg);
    let wr = exp(-0.5 * dr * dr);
    let s = max(wr + wg + wb, 1.0e-6);
    return max((rgb.r * wr + rgb.g * wg + rgb.b * wb) / s, 0.0);
}

// Upsample linear Rec.709 RGB reflectance to 4 hero wavelengths.
fn spec_rgb_to_4(rgb: vec3<f32>, lam: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        spec_rgb_to_1(rgb, lam.x),
        spec_rgb_to_1(rgb, lam.y),
        spec_rgb_to_1(rgb, lam.z),
        spec_rgb_to_1(rgb, lam.w),
    );
}

// 4-wavelength solar radiance vector: AM0/D65 spectral shape modulated by RGB sun tint.
fn spec_sun_4(rgb: vec3<f32>, lam: vec4<f32>) -> vec4<f32> {
    return spec_am0_rel(lam) * spec_rgb_to_4(rgb, lam);
}

// Analytic Planck blackbody spectral radiance B_lambda(T) [W/(m^2*sr*nm)].
fn spec_planck_nm(lam_nm: f32, temp_k: f32) -> f32 {
    if (lam_nm <= 0.0 || temp_k <= 0.0) {
        return 0.0;
    }
    let lam_um = lam_nm * 1.0e-3;
    let x = 14387.77 / (lam_um * temp_k);
    if (x > 80.0) {
        return 0.0;
    }
    let l5 = lam_um * lam_um * lam_um * lam_um * lam_um;
    return (1.19104e8 / max(l5 * (exp(x) - 1.0), 1.0e-30));
}

// CIE 1931 2-deg color matching functions (Wyman, Sloan & Shirley 2013, JCGT 2(2)).
fn spec_cie_xyz_1(lam: f32) -> vec3<f32> {
    let t1 = (lam - 442.0) * select(0.0374, 0.0624, lam < 442.0);
    let t2 = (lam - 599.8) * select(0.0323, 0.0264, lam < 599.8);
    let t3 = (lam - 501.1) * select(0.0382, 0.0490, lam < 501.1);
    let x = 0.362 * exp(-0.5 * t1 * t1) + 1.056 * exp(-0.5 * t2 * t2) - 0.065 * exp(-0.5 * t3 * t3);

    let u1 = (lam - 568.8) * select(0.0247, 0.0213, lam < 568.8);
    let u2 = (lam - 530.9) * select(0.0322, 0.0613, lam < 530.9);
    let y = 0.821 * exp(-0.5 * u1 * u1) + 0.286 * exp(-0.5 * u2 * u2);

    let v1 = (lam - 437.0) * select(0.0278, 0.0845, lam < 437.0);
    let v2 = (lam - 459.0) * select(0.0725, 0.0385, lam < 459.0);
    let z = 1.217 * exp(-0.5 * v1 * v1) + 0.681 * exp(-0.5 * v2 * v2);

    return max(vec3<f32>(x, y, z), vec3<f32>(0.0));
}

// Monte Carlo integration of 4 hero spectral radiance samples over [380, 780] nm into
// linear Rec.709 RGB, white-balanced to equal-energy sensor integrals (`EE_REC709_INT`) so a
// flat unit spectrum (1, 1, 1, 1) integrates identically to [1.0, 1.0, 1.0] (no pink cast).
fn spec_to_rec709(rad: vec4<f32>, lam: vec4<f32>) -> vec3<f32> {
    let w_mc = LAMBDA_SPAN * 0.25;
    let xyz = w_mc * (
        spec_cie_xyz_1(lam.x) * rad.x +
        spec_cie_xyz_1(lam.y) * rad.y +
        spec_cie_xyz_1(lam.z) * rad.z +
        spec_cie_xyz_1(lam.w) * rad.w
    );
    let rgb = vec3<f32>(
        3.2404542 * xyz.x - 1.5371385 * xyz.y - 0.4985314 * xyz.z,
        -0.9692660 * xyz.x + 1.8760108 * xyz.y + 0.0415560 * xyz.z,
        0.0556434 * xyz.x - 0.2040259 * xyz.y + 1.0572252 * xyz.z,
    );
    return rgb / EE_REC709_INT;
}

// Per-sample precomputed spectral basis (initialized once per pixel sample via `spec_init_sample`).
var<private> g_spec_lam: vec4<f32>;
var<private> g_rgb_r4: vec4<f32>;
var<private> g_rgb_g4: vec4<f32>;
var<private> g_rgb_b4: vec4<f32>;
var<private> g_am0_rel4: vec4<f32>;
var<private> g_spec_to_r: vec4<f32>;
var<private> g_spec_to_g: vec4<f32>;
var<private> g_spec_to_b: vec4<f32>;

// Precompute partition-of-unity RGB basis, AM0/D65 solar weights, and 4x3 CIE->Rec.709 matrix
// for the current sample's 4 hero wavelengths so per-bounce spectral conversions need zero exp().
fn spec_init_sample(lam: vec4<f32>) {
    g_spec_lam = lam;
    let db = (lam - vec4<f32>(445.0)) / 36.0;
    let dg = (lam - vec4<f32>(540.0)) / 42.0;
    let dr = (lam - vec4<f32>(625.0)) / 50.0;
    let wb = exp(-0.5 * db * db);
    let wg = exp(-0.5 * dg * dg);
    let wr = exp(-0.5 * dr * dr);
    let s = max(wr + wg + wb, vec4<f32>(1.0e-6));
    g_rgb_r4 = wr / s;
    g_rgb_g4 = wg / s;
    g_rgb_b4 = wb / s;
    g_am0_rel4 = spec_am0_rel(lam);

    let w_mc = LAMBDA_SPAN * 0.25;
    let c0 = spec_cie_xyz_1(lam.x);
    let c1 = spec_cie_xyz_1(lam.y);
    let c2 = spec_cie_xyz_1(lam.z);
    let c3 = spec_cie_xyz_1(lam.w);
    let inv_ee = vec3<f32>(w_mc) / EE_REC709_INT;
    let r_w = vec3<f32>(3.2404542, -1.5371385, -0.4985314) * inv_ee.x;
    let g_w = vec3<f32>(-0.9692660, 1.8760108, 0.0415560) * inv_ee.y;
    let b_w = vec3<f32>(0.0556434, -0.2040259, 1.0572252) * inv_ee.z;
    g_spec_to_r = vec4<f32>(dot(r_w, c0), dot(r_w, c1), dot(r_w, c2), dot(r_w, c3));
    g_spec_to_g = vec4<f32>(dot(g_w, c0), dot(g_w, c1), dot(g_w, c2), dot(g_w, c3));
    g_spec_to_b = vec4<f32>(dot(b_w, c0), dot(b_w, c1), dot(b_w, c2), dot(b_w, c3));
}

// Fast linear Rec.709 RGB-to-4-wavelength reflectance upsampling using `spec_init_sample` basis.
fn spec_rgb_fast(rgb: vec3<f32>) -> vec4<f32> {
    return max(rgb.r * g_rgb_r4 + rgb.g * g_rgb_g4 + rgb.b * g_rgb_b4, vec4<f32>(0.0));
}

// Fast 4-wavelength solar radiance using `spec_init_sample` AM0/D65 weights and RGB basis.
fn spec_sun_fast(rgb: vec3<f32>) -> vec4<f32> {
    return g_am0_rel4 * spec_rgb_fast(rgb);
}

// Fast 4-wavelength spectral radiance integration to non-negative linear Rec.709 RGB.
fn spec_to_rec709_fast(s4: vec4<f32>) -> vec3<f32> {
    return max(
        vec3<f32>(dot(s4, g_spec_to_r), dot(s4, g_spec_to_g), dot(s4, g_spec_to_b)),
        vec3<f32>(0.0),
    );
}

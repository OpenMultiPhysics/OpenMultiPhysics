//! 4-wavelength hero spectral transport tables (380–780 nm, 41 bins at 10 nm spacing).
//!
//! Clean-room open peer-reviewed data and analytic formulations:
//! - ASTM E490-00a (2019) / Gueymard (2004) extraterrestrial AM0 solar spectral irradiance `[W/(m²·nm)]`.
//! - CIE Standard Illuminant D65 relative spectral power distribution (normalized at 560 nm).
//! - Analytic Planck blackbody spectral radiance $B_\lambda(T)$ `[W/(m²·sr·nm)]`.
//! - CIE 1931 2° observer color matching functions via Wyman, Sloan & Shirley (2013, *JCGT* 2(2)).
//! - Non-negative partition-of-unity RGB-to-spectrum reflectance upsampling preserving `[1, 1, 1] -> 1.0`.
//! - Linear Rec.709 / sRGB responsivity conversion matching `XYZ -> Rec.709` (IEC 61966-2-1).

use std::f64::consts::PI;

/// Shortest sampled wavelength [nm].
pub const LAMBDA_MIN_NM: f32 = 380.0;
/// Longest sampled wavelength [nm].
pub const LAMBDA_MAX_NM: f32 = 780.0;
/// Spectral bin spacing [nm].
pub const LAMBDA_STEP_NM: f32 = 10.0;
/// Number of spectral bins across `[380, 780] nm`.
pub const SPECTRAL_BINS: usize = 41;

/// Solar constant [W/m²] (ASTM E490 / TSI reference).
pub const AM0_SOLAR_CONSTANT_W_M2: f64 = 1361.0;

/// Extraterrestrial AM0 solar spectral irradiance `[W/(m²·nm)]` at 380..=780 nm (10 nm step).
/// Values follow the open ASTM E490 / Gueymard (2004) envelope (peak near 470 nm).
pub const AM0_SPEC_41: [f32; SPECTRAL_BINS] = [
    1.120, 1.098, 1.429, 1.751, 1.747, 1.639, 1.810, 2.006, 2.066, 2.033,
    1.981, 1.876, 1.959, 1.942, 1.833, 1.842, 1.850, 1.860, 1.840, 1.812,
    1.783, 1.755, 1.712, 1.666, 1.622, 1.579, 1.539, 1.498, 1.454, 1.410,
    1.369, 1.329, 1.291, 1.254, 1.219, 1.186, 1.154, 1.123, 1.093, 1.064,
    1.036,
];

/// CIE Standard Illuminant D65 relative SPD at 380..=780 nm (10 nm step, normalized to 1.0 at 560 nm).
pub const D65_SPEC_41: [f32; SPECTRAL_BINS] = [
    0.500, 0.546, 0.828, 0.915, 0.934, 0.867, 1.049, 1.170, 1.178, 1.149,
    1.159, 1.088, 1.094, 1.078, 1.048, 1.077, 1.044, 1.040, 1.000, 0.963,
    0.958, 0.887, 0.900, 0.896, 0.877, 0.833, 0.837, 0.800, 0.802, 0.823,
    0.783, 0.697, 0.716, 0.743, 0.616, 0.699, 0.751, 0.636, 0.464, 0.668,
    0.634,
];

/// Maximum luminous efficacy of photopic radiation $K_m$ [lm/W] (SI definition).
pub const K_M_LM_PER_W: f64 = 683.002;

/// First radiation constant $c_1 = 2 h c^2$ [W·m²/sr].
const C1_PLANCK: f64 = 1.191_042_972e-16;
/// Second radiation constant $c_2 = h c / k_B$ [m·K].
const C2_PLANCK: f64 = 1.438_776_877e-2;

/// Analytic Planck blackbody spectral radiance $B_\lambda(T)$ `[W/(m²·sr·nm)]` at wavelength `lambda_nm` [nm]
/// and temperature `temp_k` [K].
pub fn planck_radiance_nm(lambda_nm: f64, temp_k: f64) -> f64 {
    if !(lambda_nm > 0.0 && temp_k > 0.0 && lambda_nm.is_finite() && temp_k.is_finite()) {
        return 0.0;
    }
    let lam_m = lambda_nm * 1.0e-9;
    let x = C2_PLANCK / (lam_m * temp_k);
    if x > 700.0 {
        return 0.0;
    }
    let b_per_m = C1_PLANCK / (lam_m.powi(5) * x.exp_m1());
    b_per_m * 1.0e-9
}

/// Linearly interpolates a 41-bin table over `[380, 780] nm`.
#[inline]
pub fn sample_table_41(table: &[f32; SPECTRAL_BINS], lambda_nm: f32) -> f32 {
    let t = ((lambda_nm - LAMBDA_MIN_NM) / LAMBDA_STEP_NM).clamp(0.0, (SPECTRAL_BINS - 1) as f32);
    let i0 = (t.floor() as usize).min(SPECTRAL_BINS - 2);
    let f = t - i0 as f32;
    table[i0] * (1.0 - f) + table[i0 + 1] * f
}

/// CIE 1931 2° color matching functions $(\bar{x}, \bar{y}, \bar{z})$ via the analytic
/// piecewise-Gaussian fit of Wyman, Sloan & Shirley (2013, *JCGT* 2(2), 1–11).
pub fn cie_1931_xyz(lambda_nm: f32) -> [f32; 3] {
    let t1 = (lambda_nm - 442.0) * if lambda_nm < 442.0 { 0.0624 } else { 0.0374 };
    let t2 = (lambda_nm - 599.8) * if lambda_nm < 599.8 { 0.0264 } else { 0.0323 };
    let t3 = (lambda_nm - 501.1) * if lambda_nm < 501.1 { 0.0490 } else { 0.0382 };
    let x = 0.362 * (-0.5 * t1 * t1).exp() + 1.056 * (-0.5 * t2 * t2).exp() - 0.065 * (-0.5 * t3 * t3).exp();

    let u1 = (lambda_nm - 568.8) * if lambda_nm < 568.8 { 0.0213 } else { 0.0247 };
    let u2 = (lambda_nm - 530.9) * if lambda_nm < 530.9 { 0.0613 } else { 0.0322 };
    let y = 0.821 * (-0.5 * u1 * u1).exp() + 0.286 * (-0.5 * u2 * u2).exp();

    let v1 = (lambda_nm - 437.0) * if lambda_nm < 437.0 { 0.0845 } else { 0.0278 };
    let v2 = (lambda_nm - 459.0) * if lambda_nm < 459.0 { 0.0385 } else { 0.0725 };
    let z = 1.217 * (-0.5 * v1 * v1).exp() + 0.681 * (-0.5 * v2 * v2).exp();

    [x.max(0.0), y.max(0.0), z.max(0.0)]
}

/// Converts CIE XYZ to linear Rec.709 / sRGB.
#[inline]
pub fn xyz_to_rec709(xyz: [f32; 3]) -> [f32; 3] {
    [
        3.240_454_2 * xyz[0] - 1.537_138_5 * xyz[1] - 0.498_531_4 * xyz[2],
        -0.969_266_0 * xyz[0] + 1.876_010_8 * xyz[1] + 0.041_556_0 * xyz[2],
        0.055_643_4 * xyz[0] - 0.204_025_9 * xyz[1] + 1.057_225_2 * xyz[2],
    ]
}

/// Non-negative partition-of-unity RGB-to-spectrum reflectance basis `(r, g, b)` at `lambda_nm`.
/// Satisfies `r >= 0, g >= 0, b >= 0` and `r + g + b == 1.0` at every wavelength, so pure white
/// `[1, 1, 1]` maps identically to `1.0` everywhere.
pub fn rgb_basis_weights(lambda_nm: f32) -> [f32; 3] {
    let b = ((-0.5 * ((lambda_nm - 445.0) / 36.0).powi(2)).exp()).max(0.0);
    let g = ((-0.5 * ((lambda_nm - 540.0) / 42.0).powi(2)).exp()).max(0.0);
    let r = ((-0.5 * ((lambda_nm - 625.0) / 50.0).powi(2)).exp()).max(0.0);
    let s = (r + g + b).max(1.0e-6);
    [r / s, g / s, b / s]
}

/// Upsamples linear Rec.709 RGB reflectance `[0, 1]^3` into a smooth non-negative spectral reflectance.
#[inline]
pub fn rgb_to_spectrum(rgb: [f32; 3], lambda_nm: f32) -> f32 {
    let w = rgb_basis_weights(lambda_nm);
    (rgb[0] * w[0] + rgb[1] * w[1] + rgb[2] * w[2]).max(0.0)
}

/// Generates 4 stratified hero wavelengths across `[380, 780] nm` from `u in [0, 1)`.
#[inline]
pub fn sample_hero_wavelengths(u: f32) -> [f32; 4] {
    let span = LAMBDA_MAX_NM - LAMBDA_MIN_NM;
    let frac = |x: f32| x - x.floor();
    [
        LAMBDA_MIN_NM + frac(u) * span,
        LAMBDA_MIN_NM + frac(u + 0.25) * span,
        LAMBDA_MIN_NM + frac(u + 0.50) * span,
        LAMBDA_MIN_NM + frac(u + 0.75) * span,
    ]
}

/// Integrates the AM0 table over `[380, 780] nm` using the trapezoidal rule [W/m²].
pub fn am0_visible_irradiance_w_m2() -> f64 {
    let mut sum = 0.0_f64;
    for i in 0..SPECTRAL_BINS - 1 {
        sum += 0.5 * (AM0_SPEC_41[i] as f64 + AM0_SPEC_41[i + 1] as f64) * LAMBDA_STEP_NM as f64;
    }
    sum
}

/// Computes CIE photopic Y normalization constant for the D65 table.
pub fn d65_lum_norm() -> f64 {
    let mut sum = 0.0_f64;
    for i in 0..SPECTRAL_BINS - 1 {
        let l0 = LAMBDA_MIN_NM + i as f32 * LAMBDA_STEP_NM;
        let l1 = l0 + LAMBDA_STEP_NM;
        let y0 = cie_1931_xyz(l0)[1] as f64 * D65_SPEC_41[i] as f64;
        let y1 = cie_1931_xyz(l1)[1] as f64 * D65_SPEC_41[i + 1] as f64;
        sum += 0.5 * (y0 + y1) * LAMBDA_STEP_NM as f64;
    }
    sum
}

/// Reference solid angle of a `0.533°` solar disc [sr].
pub fn solar_disc_solid_angle_sr(angular_diam_deg: f64) -> f64 {
    let delta = (0.5 * angular_diam_deg).to_radians();
    2.0 * PI * (1.0 - delta.cos())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb_basis_is_partition_of_unity() {
        for i in 0..=400 {
            let lam = LAMBDA_MIN_NM + i as f32;
            let w = rgb_basis_weights(lam);
            assert!(w.iter().all(|&x| x >= 0.0));
            let s: f32 = w.iter().sum();
            assert!((s - 1.0).abs() < 1e-5, "sum={s} at {lam} nm");
            assert!((rgb_to_spectrum([1.0, 1.0, 1.0], lam) - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn planck_and_am0_positive() {
        let b = planck_radiance_nm(550.0, 5778.0);
        assert!(b > 1.0e4 && b < 1.0e5, "B_550(5778K)={b}");
        let irr = am0_visible_irradiance_w_m2();
        assert!(irr > 500.0 && irr < 800.0, "AM0 visible={irr} W/m2");
    }
}

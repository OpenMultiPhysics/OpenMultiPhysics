//! Smagorinsky–Lilly subgrid-scale turbulence model for LBM via effective relaxation time.
//!
//! Computes the closed-form local effective relaxation time `\tau_{\text{eff}}` from the
//! Frobenius norm of the non-equilibrium momentum flux tensor `\Pi^{\text{neq}}` (including the
//! Guo forcing second-moment correction when body forces are active).
//!
//! References:
//! - S. Hou, J. Sterling, S. Chen, G. D. Doolen, "A lattice Boltzmann subgrid model for high
//!   Reynolds number flows," Fields Institute Communications 6, 151–166, 1996 (§3).
//! - J. Smagorinsky, "General circulation experiments with the primitive equations. I. The basic
//!   experiment," Monthly Weather Review 91(3), 99–164, 1963.
//! - T. Krüger, H. Kusumaatmaja, A. Kuzmin, O. Shardt, G. Silva, E. M. Viggen,
//!   "The Lattice Boltzmann Method: Principles and Practice," Springer, 2017 (§10.4.2).
//! - P. J. Carreau, "Rheological equations from molecular network theories," Trans. Soc. Rheol.
//!   16(1), 99–127, 1972; K. Yasuda, R. C. Armstrong, R. E. Cohen, Rheol. Acta 20, 163–178, 1981.

use cubecl::prelude::*;

/// Standard Smagorinsky–Lilly constant (`C_s = 0.1`, filter width `\Delta = 1` in lattice units).
pub const SMAGORINSKY_CS: f32 = 0.1;

/// Standard turbulent Prandtl number (`Pr_t = 0.85`) for Smagorinsky–Lilly subgrid thermal
/// diffusivity `\alpha_{\text{sgs}} = \nu_{\text{sgs}} / Pr_t`.
pub const SMAGORINSKY_PR_T: f32 = 0.85;

/// Converts hydrodynamic relaxation excess `(\tau_{\text{eff}} - \tau_0)`
/// (`\nu_{\text{sgs}} = (\tau_{\text{eff}} - \tau_0) / 3`) into D2Q5/D3Q7 thermal relaxation excess
/// (`4\,\alpha_{\text{sgs}} = 4\,\nu_{\text{sgs}} / Pr_t`).
pub const SMAGORINSKY_TAU_T_SCALE: f32 = 4.0 / (3.0 * SMAGORINSKY_PR_T);

/// Closed-form quadratic prefactor `18 * sqrt(2) * C_s^2` (`c_s^2 = 1/3`).
pub const SMAGORINSKY_PREFACTOR: f32 = 18.0 * std::f32::consts::SQRT_2 * SMAGORINSKY_CS * SMAGORINSKY_CS;

/// Computes the Smagorinsky–Lilly effective relaxation time `\tau_{\text{eff}}` on device
/// (Hou et al. 1996):
///
/// `\tau_{\text{eff}} = 0.5 * (\tau_0 + sqrt(\tau_0^2 + 18 * sqrt(2) * C_s^2 * ||\Pi^{\text{neq}}||_F / \rho))`.
#[cube]
pub fn tau_smagorinsky(tau0: f32, rho: f32, pi_norm_f: f32) -> f32 {
    let prefactor = comptime!(SMAGORINSKY_PREFACTOR);
    let disc = tau0 * tau0 + (prefactor * pi_norm_f) / rho;
    0.5_f32 * (tau0 + disc.sqrt())
}

/// Computes the effective BGK-SRT collision frequency `\omega_{\text{eff}} = 1 / \tau_{\text{eff}}`.
#[cube]
pub fn omega_smagorinsky(tau0: f32, rho: f32, pi_norm_f: f32) -> f32 {
    1.0_f32 / tau_smagorinsky(tau0, rho, pi_norm_f)
}

/// Host `f64` reference Smagorinsky–Lilly effective relaxation time (`C_s = 0.1`).
#[inline]
pub fn tau_smagorinsky_host(tau0: f64, rho: f64, pi_norm_f: f64) -> f64 {
    const PREFACTOR: f64 = 18.0 * std::f64::consts::SQRT_2 * 0.1 * 0.1;
    0.5 * (tau0 + (tau0 * tau0 + (PREFACTOR * pi_norm_f) / rho).sqrt())
}

/// Computes local Carreau–Yasuda molecular relaxation time `\tau_{\text{mol}}(\dot{\gamma})`
/// on device from the non-equilibrium momentum flux tensor norm `||\Pi^{\text{neq}}||_F`:
///
/// `\nu(\dot{\gamma}) = \nu_\infty + (\nu_0 - \nu_\infty)\,[1 + (\lambda \dot{\gamma})^a]^{(n-1)/a}`,
/// `\dot{\gamma} = \sqrt{2 S_{ij} S_{ij}} = \frac{3}{\sqrt{2}\,\rho\,\tau}\,\|\Pi^{\text{neq}}\|_F`,
/// `\tau = \operatorname{clamp}(3 \nu + 0.5, 0.51, 5.0)`.
///
/// Uses 10 steps of monotone 1D bisection so both shear-thinning (`n < 1`, bounded between
/// `tau_0` and `tau_inf`) and shear-thickening (`n > 1`, rising from `tau_0` toward `tau_inf`
/// when `nu_inf > nu0` or up to the `tau <= 5.0` stability ceiling) converge unconditionally.
#[cube]
pub fn tau_carreau_yasuda(nu0: f32, nu_inf: f32, lambda: f32, cy_n: f32, cy_a: f32, rho: f32, pi_norm_f: f32) -> f32 {
    let t_a = (3.0_f32 * nu0 + 0.5_f32).clamp(0.51_f32, 5.0_f32);
    let t_b = (3.0_f32 * nu_inf + 0.5_f32).clamp(0.51_f32, 5.0_f32);
    let mut lo = if cy_n > 1.0_f32 {
        t_a
    } else if t_a < t_b {
        t_a
    } else {
        t_b
    };
    let mut hi = if cy_n > 1.0_f32 {
        if nu_inf > nu0 { t_b } else { 5.0_f32 }
    } else if t_a > t_b {
        t_a
    } else {
        t_b
    };
    let a_safe = if cy_a > 1.0e-6_f32 { cy_a } else { 1.0e-6_f32 };
    let exp_p = (cy_n - 1.0_f32) / a_safe;
    let c_strain = comptime!(3.0_f32 / std::f32::consts::SQRT_2) * pi_norm_f / rho;

    #[unroll]
    for _it in 0usize..10usize {
        let mid = 0.5_f32 * (lo + hi);
        let ld = lambda * (c_strain / mid);
        let term_a = if ld > 1.0e-12_f32 { (a_safe * ld.ln()).clamp(-40.0_f32, 40.0_f32).exp() } else { 0.0_f32 };
        let base = 1.0_f32 + term_a;
        let fac = (exp_p * base.ln()).clamp(-40.0_f32, 40.0_f32).exp();
        let nu_cy = if cy_n > 1.0_f32 && nu_inf > nu0 {
            let nu_raw = nu0 * fac;
            if nu_raw < nu_inf { nu_raw } else { nu_inf }
        } else {
            nu_inf + (nu0 - nu_inf) * fac
        };
        let t_target = (3.0_f32 * nu_cy + 0.5_f32).clamp(0.51_f32, 5.0_f32);
        if mid < t_target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (0.5_f32 * (lo + hi)).clamp(0.51_f32, 5.0_f32)
}

/// Host `f64` reference Carreau–Yasuda molecular relaxation time solver matching the GPU kernel.
#[inline]
pub fn tau_carreau_yasuda_host(
    nu0: f64,
    nu_inf: f64,
    lambda: f64,
    cy_n: f64,
    cy_a: f64,
    rho: f64,
    pi_norm_f: f64,
) -> f64 {
    let t_a = (3.0 * nu0 + 0.5).clamp(0.51, 5.0);
    let t_b = (3.0 * nu_inf + 0.5).clamp(0.51, 5.0);
    if pi_norm_f <= 0.0 || lambda <= 0.0 {
        return t_a;
    }
    let (mut lo, mut hi) = if cy_n > 1.0 {
        (t_a, if nu_inf > nu0 { t_b } else { 5.0 })
    } else if t_a < t_b {
        (t_a, t_b)
    } else {
        (t_b, t_a)
    };
    let a_safe = cy_a.max(1.0e-12);
    let exp_p = (cy_n - 1.0) / a_safe;
    let c_strain = (3.0 / std::f64::consts::SQRT_2) * pi_norm_f / rho;
    for _ in 0..54 {
        let mid = 0.5 * (lo + hi);
        let ld = lambda * (c_strain / mid);
        let term_a = if ld > 1.0e-18 { ld.powf(a_safe) } else { 0.0 };
        let fac = (1.0 + term_a).powf(exp_p);
        let nu_cy = if cy_n > 1.0 && nu_inf > nu0 {
            (nu0 * fac).min(nu_inf)
        } else {
            nu_inf + (nu0 - nu_inf) * fac
        };
        let t_target = (3.0 * nu_cy + 0.5).clamp(0.51, 5.0);
        if mid < t_target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (0.5 * (lo + hi)).clamp(0.51, 5.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_stress_recovers_laminar_tau() {
        let tau0 = 0.56;
        let tau_eff = tau_smagorinsky_host(tau0, 1.0, 0.0);
        assert!((tau_eff - tau0).abs() < 1e-15);
    }

    #[test]
    fn satisfies_eddy_viscosity_quadratic() {
        let tau0 = 0.62;
        let rho = 1.05;
        let pi_norm = 0.03;
        let cs = 0.1_f64;
        let tau_eff = tau_smagorinsky_host(tau0, rho, pi_norm);

        let nu0 = (tau0 - 0.5) / 3.0;
        let nu_eff = (tau_eff - 0.5) / 3.0;
        // |S| = (3 / (sqrt(2) * rho * tau_eff)) * ||Pi||_F
        let s_mag = (3.0 / (std::f64::consts::SQRT_2 * rho * tau_eff)) * pi_norm;
        let expected_nu = nu0 + cs * cs * s_mag;
        assert!((nu_eff - expected_nu).abs() < 1e-15);
    }

    #[test]
    fn carreau_yasuda_asymptotes_and_clamping() {
        let nu0 = 0.2;
        let nu_inf = 0.01;
        let lambda = 50.0;
        let n = 0.4;
        let a = 2.0;
        // Zero shear recovers zero-shear viscosity nu0.
        let t_zero = tau_carreau_yasuda_host(nu0, nu_inf, lambda, n, a, 1.0, 0.0);
        assert!((t_zero - (3.0 * nu0 + 0.5)).abs() < 1e-9);
        // High shear approaches nu_inf while remaining monotonically thinner than nu0.
        let t_high = tau_carreau_yasuda_host(nu0, nu_inf, lambda, n, a, 1.0, 1.0);
        assert!(t_high < t_zero && t_high >= (3.0 * nu_inf + 0.5));
        // Stability clamp [0.51, 5.0] strictly enforced.
        let t_low_clamp = tau_carreau_yasuda_host(0.0001, 0.0001, 1.0, 0.5, 2.0, 1.0, 0.01);
        assert!((t_low_clamp - 0.51).abs() < 1e-12);
        let t_high_clamp = tau_carreau_yasuda_host(2.0, 0.01, 1.0, 0.5, 2.0, 1.0, 0.0);
        assert!((t_high_clamp - 5.0).abs() < 1e-12);
    }

    #[test]
    fn carreau_yasuda_shear_thickening_exceeds_zero_shear_tau() {
        // Bounded shear-thickening (nu_inf > nu0): rises monotonically from tau0 toward tau_inf.
        let t0 = tau_carreau_yasuda_host(0.02, 0.40, 20.0, 1.5, 2.0, 1.0, 0.0);
        let t_mid = tau_carreau_yasuda_host(0.02, 0.40, 20.0, 1.5, 2.0, 1.0, 0.05);
        let t_hi = tau_carreau_yasuda_host(0.02, 0.40, 20.0, 1.5, 2.0, 1.0, 2.0);
        assert!((t0 - (3.0 * 0.02 + 0.5)).abs() < 1e-9);
        assert!(t_mid > t0 + 1e-3 && t_mid < t_hi);
        assert!(t_hi <= 3.0 * 0.40 + 0.5 + 1e-9);

        // Unbounded power-law shear-thickening (nu_inf <= nu0): rises above tau0 up to 5.0 ceiling.
        let t_unb = tau_carreau_yasuda_host(0.02, 0.005, 20.0, 1.5, 2.0, 1.0, 0.1);
        assert!(t_unb > t0 + 1e-3 && t_unb <= 5.0);
    }
}

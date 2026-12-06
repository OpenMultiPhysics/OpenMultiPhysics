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
pub const SMAGORINSKY_PREFACTOR: f32 =
    18.0 * std::f32::consts::SQRT_2 * SMAGORINSKY_CS * SMAGORINSKY_CS;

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
}

//! Thermoviscous losses of plane waves in narrow ducts and slits: the low-reduced-frequency model of
//! Zwikker & Kosten (1949) in the form of Stinson (1991), derived from the linearized Navier–Stokes (LNS)
//! equations of a fluid with viscosity `μ` and heat conduction between isothermal walls.
//!
//! # Governing equations
//!
//! Time dependence `e^{jωt}`, wave `e^{−jkx}`. For a duct that is long against its cross-section, the
//! cross-section average of the axial momentum and energy equations gives the *effective* density and bulk
//! modulus of the fluid in the duct
//!
//! ```text
//! ρ_eff(ω) = ρ0 / (1 − F_v),          K_eff(ω) = γ p0 / (1 + (γ − 1) F_t),
//! k(ω)     = ω sqrt(ρ_eff / K_eff),   Z_c(ω)   = sqrt(ρ_eff K_eff)      [specific, Pa s/m]
//! ```
//!
//! with the boundary-layer functions
//!
//! * circular tube of radius `a`: `F(λ) = 2 J1(λ) / (λ J0(λ))`, `λ_v = a sqrt(−jωρ0/μ)`,
//! * slit (parallel plates, gap `h`): `F(λ) = tanh(λ)/λ`, `λ_v = (h/2) sqrt(jωρ0/μ)`,
//!
//! and `λ_t = λ_v sqrt(Pr)` for the thermal function `F_t`. Limits (checked by the tests):
//!
//! * narrow duct (`λ → 0`): `jω ρ_eff → 8μ/a²` (circle) or `12μ/h²` (slit), the Poiseuille resistance;
//!   `K_eff → p0` (isothermal compression);
//! * wide duct (`|λ| → ∞`): `k → ω/c + α(1 − j)` with the Kirchhoff attenuation
//!   `α = (1/(r_h c)) sqrt(νω/2) (1 + (γ − 1)/sqrt(Pr))`, `r_h = 2A/P` (the model of the gas network
//!   acoustics in `crate::gas::acoustic`).
//!
//! Rectangular ducts use the circular formulas with the hydraulic radius `r_h = 2A/P` (an approximation
//! that is good for aspect ratios up to a few; use the slit model for plates close together).
//!
//! Valid for plane waves and wavelengths long against the cross-section; no mean flow.
//!
//! # References
//!
//! C. Zwikker, C. W. Kosten, *Sound Absorbing Materials*, Elsevier 1949.
//! M. R. Stinson, "The propagation of plane sound waves in narrow and wide circular tubes, and
//! generalization to uniform tubes of arbitrary cross-sectional shape", J. Acoust. Soc. Am. 89, 550 (1991).

use super::special::bessel_f;
use super::tmm::{Gas, Section, Wave};
use num_complex::Complex64 as C;

/// `tanh(z)/z` of a complex `z` without overflow for large `Re z`.
fn f_slit(z: C) -> C {
    if z.norm() < 1e-8 {
        return C::new(1.0, 0.0) - z * z / 3.0;
    }
    let t = if z.re.abs() > 20.0 { C::new(z.re.signum(), 0.0) } else { z.tanh() };
    t / z
}

/// Boundary-layer functions `(F_v, F_t)` of a duct section at angular frequency `w`.
pub fn layer_functions(g: &Gas, sec: &Section, w: f64) -> (C, C) {
    let nu = g.nu();
    match sec {
        Section::Slit { h, .. } => {
            let lv = C::new(0.0, w / nu).sqrt() * (0.5 * h);
            (f_slit(lv), f_slit(lv * g.pr.sqrt()))
        }
        _ => {
            let a = sec.hydraulic_radius();
            let lv = C::new(0.0, -w / nu).sqrt() * a;
            (bessel_f(lv), bessel_f(lv * g.pr.sqrt()))
        }
    }
}

/// Effective density `ρ_eff` [kg/m³] and bulk modulus `K_eff` [Pa] of the fluid in the duct.
pub fn effective_properties(g: &Gas, sec: &Section, w: f64) -> (C, C) {
    let (fv, ft) = layer_functions(g, sec, w);
    let rho = C::new(g.rho, 0.0) / (C::new(1.0, 0.0) - fv);
    let k = C::new(g.gamma * g.p0, 0.0) / (C::new(1.0, 0.0) + ft * (g.gamma - 1.0));
    (rho, k)
}

/// Wavenumber and characteristic specific impedance of a plane wave in the duct with thermoviscous losses (LNS,
/// low reduced frequency).
pub fn wave(g: &Gas, sec: &Section, w: f64) -> Wave {
    let (rho, k) = effective_properties(g, sec, w);
    Wave { k: w * (rho / k).sqrt(), zc: (rho * k).sqrt() }
}

/// Kirchhoff attenuation constant `α` [1/m] of a wide duct of hydraulic radius `rh`.
pub fn kirchhoff_alpha(g: &Gas, rh: f64, w: f64) -> f64 {
    1.0 / (rh * g.c) * (g.nu() * w / 2.0).sqrt() * (1.0 + (g.gamma - 1.0) / g.pr.sqrt())
}

/// Wavenumber and characteristic impedance of the Kirchhoff wide-duct limit: `k = ω/c + α(1 − j)`,
/// `Z_c = ρ ω / k` (specific).
pub fn wave_kirchhoff(g: &Gas, sec: &Section, w: f64) -> Wave {
    let alpha = kirchhoff_alpha(g, sec.hydraulic_radius(), w);
    let k = C::new(w / g.c + alpha, -alpha);
    Wave { k, zc: C::new(g.rho * w, 0.0) / k }
}

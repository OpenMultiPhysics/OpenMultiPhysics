//! Narrow-duct (low reduced frequency) limits of the LNS effective fluid. For a shear wavenumber s << 1
//!   * viscous: ρ_eff → ρ/(1 − F_v) with jω ρ_eff → 8 μ/a² (circular tube, Poiseuille flow) or 12 μ/h² (slit of gap h),
//!     i.e. the momentum equation reduces to a flow resistance;
//!   * thermal: the gas stays at the wall temperature, so the bulk modulus tends to the isothermal one, K_eff → p0
//!     (instead of γ p0).
//! Air at 20 °C, tube a = 0.1 mm and slit h = 0.2 mm, ω = 2π·5 rad/s (s = 0.14 for both): the deviations are 4e-7 / 8e-7
//! (resistance) and 1e-6 / 6e-6 (bulk modulus). The dimensionless layer function F must also tend to 1 at s → 0.

use num_complex::Complex64 as C;
use omp::acoustics1d::lns;
use omp::acoustics1d::tmm::*;
use std::f64::consts::PI;

#[test]
fn narrow_duct_limits_are_poiseuille_resistance_and_isothermal_bulk_modulus() {
    let gas = Gas::air(293.15, 101325.0);
    let w = 2.0 * PI * 5.0;
    let (a, h) = (0.0001, 0.0002);
    let circle = Section::Circle { d: 2.0 * a };
    let (rho_c, k_c) = lns::effective_properties(&gas, &circle, w);
    let r_c = C::new(0.0, w) * rho_c;
    let r_ref = 8.0 * gas.mu / (a * a);
    assert!((r_c.re / r_ref - 1.0).abs() < 1e-4, "circle: Re jωρ_eff = {} vs 8μ/a² = {r_ref}", r_c.re);
    assert!((k_c.re / gas.p0 - 1.0).abs() < 1e-4, "circle: K_eff = {} vs p0 = {}", k_c.re, gas.p0);
    let slit = Section::Slit { w: 0.02, h };
    let (rho_s, k_s) = lns::effective_properties(&gas, &slit, w);
    let r_s = C::new(0.0, w) * rho_s;
    let r_ref = 12.0 * gas.mu / (h * h);
    assert!((r_s.re / r_ref - 1.0).abs() < 1e-4, "slit: Re jωρ_eff = {} vs 12μ/h² = {r_ref}", r_s.re);
    assert!((k_s.re / gas.p0 - 1.0).abs() < 1e-4, "slit: K_eff = {} vs p0 = {}", k_s.re, gas.p0);
    // the added inertia of the resistive flow is small at s << 1: Im(jωρ_eff)/Re = 0.003 / 0.008
    assert!(r_c.im.abs() < 0.02 * r_c.re && r_s.im.abs() < 0.02 * r_s.re);
    // F → 1 at very small shear wavenumber
    let (fv, ft) = lns::layer_functions(&gas, &circle, 2.0 * PI * 0.01);
    assert!((fv - C::new(1.0, 0.0)).norm() < 1e-3 && (ft - C::new(1.0, 0.0)).norm() < 1e-3, "F at tiny s: {fv}, {ft}");
    // the plane wave of a narrow tube is strongly damped: |Im k| is of the order of |Re k|
    let wv = lns::wave(&gas, &circle, w);
    assert!(wv.k.im < 0.0 && wv.k.im.abs() > 0.5 * wv.k.re.abs(), "narrow tube k = {}", wv.k);
}

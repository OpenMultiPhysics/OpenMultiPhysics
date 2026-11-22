//! clamped plate first mode.

mod common;
use common::*;

#[test]
fn clamped_plate_first_mode() {
    let r = run(&demo("Clamped plate"), 0);
    // Kirchhoff cantilever plate (a/b = 1.5): f1 ≈ 3.516/(2π a²)·√(D/ρh) ≈ 9.2 Hz
    let (e, nu, rho, h, a): (f64, f64, f64, f64, f64) = (7e10, 0.33, 2700.0, 0.004, 0.6);
    let d = e * h.powi(3) / (12.0 * (1.0 - nu * nu));
    let f1 = 3.516 / (2.0 * std::f64::consts::PI * a * a) * (d / (rho * h)).sqrt();
    assert!((r.modes[0].freq - f1).abs() / f1 < 0.06, "{} vs {f1}", r.modes[0].freq);
}

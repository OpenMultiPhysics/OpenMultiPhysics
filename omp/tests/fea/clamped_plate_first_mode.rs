//! Clamped cantilever plate (CFFF) first vibration mode against Leissa (1969, Table 4.30 / 1973).

use crate::common::*;

#[test]
fn clamped_plate_first_mode() {
    let r = run(&demo("Clamped plate"), 0);
    // Leissa CFFF cantilever plate (a/b = 1.5): λ² = 3.477, f1 = λ²/(2π a²)·√(D/(ρh)) ≈ 9.574 Hz
    let (e, nu, rho, h, a): (f64, f64, f64, f64, f64) = (7e10, 0.33, 2700.0, 0.004, 0.6);
    let d = e * h.powi(3) / (12.0 * (1.0 - nu * nu));
    let f1 = 3.477 / (2.0 * std::f64::consts::PI * a * a) * (d / (rho * h)).sqrt();
    assert!((r.modes[0].freq - f1).abs() / f1 <= 0.025, "{} vs {f1}", r.modes[0].freq);
}

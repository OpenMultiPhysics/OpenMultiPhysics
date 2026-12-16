//! Radiation impedances of the open ends of the duct acoustics (e^{jωt}, normalized by ρc/S, a = duct radius):
//! * flanged end: the exact piston impedance R1(2ka) + jX1(2ka), R1 = 1 − 2J1(2ka)/(2ka), X1 = 2H1(2ka)/(2ka);
//!   for ka ≪ 1: ½(ka)² + j·8ka/(3π) (the end correction 0.8488 a of the piston; the often used fit is 0.8216 a);
//! * unflanged end (Levine–Schwinger, Norris & Sheng fit): for ka ≪ 1: ¼(ka)² + j 0.6133 ka (end correction 0.6133 a);
//! * passivity: Re Z ≥ 0 and the reflection coefficient |R| = |(Z − 1)/(Z + 1)| ≤ 1 for every ka; |R| decreases
//!   with ka (radiation carries power away); the unflanged end radiates less than the flanged one at low ka
//!   (¼ against ½ of (ka)²) and has the smaller end correction;
//! * anechoic, closed (very large Z) and pressure release (very small Z) terminations.
//! Tolerances: 1 % on the low-ka limits at ka = 0.03 (relative corrections of O((ka)²) ≈ 0.1 %).

use num_complex::Complex64 as C;
use omp::acoustics1d::tmm::*;
use std::f64::consts::PI;

fn zeta(kind: EndKind, ka: f64) -> C {
    let g = Gas::air(293.15, 101325.0);
    let a = 0.025;
    let s = PI * a * a;
    let w = ka * g.c / a;
    end_impedance(&kind, &g, s, w) / (g.rho * g.c / s)
}

#[test]
fn low_ka_limits_of_flanged_and_unflanged_ends() {
    let ka = 0.03;
    let zf = zeta(EndKind::Flanged, ka);
    assert!((zf.re - 0.5 * ka * ka).abs() / (0.5 * ka * ka) < 0.01, "flanged Re = {}", zf.re);
    assert!((zf.im - 8.0 * ka / (3.0 * PI)).abs() / (8.0 * ka / (3.0 * PI)) < 0.01, "flanged Im = {}", zf.im);
    let zu = zeta(EndKind::Unflanged, ka);
    assert!((zu.re - 0.25 * ka * ka).abs() / (0.25 * ka * ka) < 0.02, "unflanged Re = {}", zu.re);
    assert!((zu.im - 0.6133 * ka).abs() / (0.6133 * ka) < 0.01, "unflanged Im = {}", zu.im);
}

#[test]
fn ends_are_passive_and_reflect_less_with_frequency() {
    for kind in [EndKind::Flanged, EndKind::Unflanged] {
        let mut prev = 1.0 + 1e-9;
        for i in 1..=36 {
            let ka = 0.05 * i as f64;
            let z = zeta(kind, ka);
            assert!(z.re >= 0.0, "{kind:?} ka = {ka}: Re Z = {}", z.re);
            let r = ((z - C::new(1.0, 0.0)) / (z + C::new(1.0, 0.0))).norm();
            assert!(
                r <= prev + 1e-9,
                "{kind:?} ka = {ka}: |R| = {r} is not below the value at the previous ka ({prev})"
            );
            prev = r;
        }
    }
    // the unflanged end radiates less and has the smaller end correction
    let ka = 0.3;
    assert!(zeta(EndKind::Unflanged, ka).re < zeta(EndKind::Flanged, ka).re);
    assert!(zeta(EndKind::Unflanged, ka).im < zeta(EndKind::Flanged, ka).im);
}

#[test]
fn flanged_end_is_the_exact_piston_impedance() {
    // Kinsler et al. Table: R1(2) = 0.42328, X1(2) = 0.64676 at ka = 1
    let z = zeta(EndKind::Flanged, 1.0);
    assert!((z.re - 0.42328).abs() < 2e-5, "R1(2) = {}", z.re);
    assert!((z.im - 0.64676).abs() < 2e-5, "X1(2) = {}", z.im);
}

#[test]
fn trivial_terminations() {
    assert!((zeta(EndKind::Anechoic, 0.7) - C::new(1.0, 0.0)).norm() < 1e-12);
    assert!(zeta(EndKind::Closed, 0.7).norm() > 1e9);
    assert!(zeta(EndKind::PressureRelease, 0.7).norm() < 1e-6);
    assert!((zeta(EndKind::Impedance(C::new(2.0, -3.0)), 0.7) - C::new(2.0, -3.0)).norm() < 1e-12);
}

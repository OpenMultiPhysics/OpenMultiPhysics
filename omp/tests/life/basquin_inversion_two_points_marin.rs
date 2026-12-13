//! Basquin inversion, S-N construction and Marin derating.
//! * sigma_a(N) and N(sigma_a) are inverse: amplitude_at(cycles_to_failure(s)) = s.
//! * Two-point construction through (S1, N1), (S2, N2) reproduces both points.
//! * Shigley (S_u = 600 MPa, f = 0.9, S_e = 300 MPa at 1e6): b = -log10(f S_u / S_e)/3 = -0.0850908, a = (f S_u)^2/S_e = 972 MPa,
//!   540 MPa at 1e3 cycles and 300 MPa at 1e6.
//! * Marin factors (Shigley): k_a(machined, 600 MPa) = 4.51 * 600^-0.265 = 0.82788, k_b(30 mm) = 1.24 * 30^-0.107 = 0.86173,
//!   k_e(90 %) = 0.897, k_e(99 %) = 0.814; derating by k = 0.5 doubles the effective amplitude.

use crate::common::*;
use omp::life::sn::*;

#[test]
fn basquin_is_inverted_by_amplitude_at() {
    let c = SnCurve::basquin(900e6, -0.09);
    for s in [100e6, 250e6, 400e6, 700e6] {
        let n = c.cycles_to_failure(s);
        assert!(rel(c.amplitude_at(n), s) < 1e-12, "{s}");
    }
    // range form N S^k = K
    let (k, kc) = (c.k_exp(), c.k_const());
    let s = 560e6;
    assert!(rel(c.cycles_to_failure(0.5 * s) * s.powf(k), kc) < 1e-9);
}

#[test]
fn two_point_and_shigley_construction() {
    let c = SnCurve::from_two_points(450e6, 1e3, 200e6, 1e6).unwrap();
    assert!(rel(c.amplitude_at(1e3), 450e6) < 1e-12 && rel(c.amplitude_at(1e6), 200e6) < 1e-12);
    assert!(SnCurve::from_two_points(450e6, 1e3, 450e6, 1e6).is_err());
    let s = SnCurve::shigley(600e6, 300e6, 0.9, 1e6).unwrap();
    assert!((s.b + 0.08509083503443535).abs() < 1e-12);
    assert!(rel(s.amplitude_at(1e3), 540e6) < 1e-12 && rel(s.amplitude_at(1e6), 300e6) < 1e-12);
    assert!(rel(s.sf, 1031053399.7999529) < 1e-9);
    assert!((s.su - 600e6).abs() < 1.0);
}

#[test]
fn marin_factors() {
    assert!((marin_surface(600e6, Surface::Machined) - 0.8278782262842558).abs() < 1e-9);
    assert!((marin_size(30.0) - 0.8617270203330452).abs() < 1e-9);
    assert_eq!(marin_size(2.0), 1.0);
    assert_eq!(marin_load("axial"), 0.85);
    assert_eq!(marin_load("torsion"), 0.59);
    assert!((marin_reliability(90.0) - 0.897).abs() < 2e-3, "{}", marin_reliability(90.0));
    assert!((marin_reliability(99.0) - 0.814).abs() < 2e-3, "{}", marin_reliability(99.0));
    assert!((marin_reliability(50.0) - 1.0).abs() < 1e-3);
    let mut c = SnCurve::basquin(900e6, -0.09);
    let n0 = c.cycles_to_failure(400e6);
    c.k_marin = 0.5;
    // life at 200 MPa of the derated curve is the specimen life at 400 MPa
    assert!(rel(c.life(200e6, 0.0), n0) < 1e-12);
}

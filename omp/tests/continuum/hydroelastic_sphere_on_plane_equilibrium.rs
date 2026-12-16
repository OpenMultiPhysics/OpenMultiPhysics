//! Hydroelastic contact of a sphere resting on a plane: normal force from the pressure-field integral.
//!
//! Source: the contact model `p = E_h (-phi) / d_ref` (hydroelastic pressure field) integrated over
//! the patch. For a sphere of radius `R` pressed by `delta` into the plane, the penetration at radius
//! `r` is `sqrt(R^2 - r^2) - (R - delta)` inside `r^2 <= 2 R delta - delta^2`, so
//!   `F = pi E_h delta^2 (R - delta / 3) / d_ref`,   peak pressure `E_h delta / d_ref`,
//!   patch area `pi (2 R delta - delta^2)`.
//! Example `hydroelastic_sphere_on_plane`: `R = d_ref = 0.10 m`, `E_h = 1 MPa`, `m = 2 kg`. At rest
//! `F = m g = 19.62 N` gives `delta = 2.51 mm`, peak pressure 25.1 kPa, patch area 1.56e-3 m^2.
//! Doubling `E_h` divides `delta` by about `sqrt(2)` (`F` is quadratic in `delta`).
//!
//! Tolerances: force 1 % (settled, Hunt-Crossley damped); penetration 1.5 %, peak pressure 1.5 %,
//! patch area 3 % (adaptive triangle quadrature of a curved patch, and the area may be counted on the
//! sphere surface instead of its projection, a `delta / 2R = 1.3 %` difference).

use crate::common::*;

/// Penetration `delta` for which `pi E delta^2 (R - delta/3) / d_ref = force` (Newton iteration).
fn penetration_for_force(force: f64, eh: f64, r: f64, d_ref: f64) -> f64 {
    let mut d = (force * d_ref / (std::f64::consts::PI * eh * r)).sqrt();
    for _ in 0..50 {
        let f = std::f64::consts::PI * eh * d * d * (r - d / 3.0) / d_ref - force;
        let df = std::f64::consts::PI * eh * (2.0 * d * r - d * d) / d_ref;
        d -= f / df;
    }
    d
}

#[test]
fn hydroelastic_sphere_rests_with_force_equal_to_weight() {
    const R: f64 = 0.10;
    const D_REF: f64 = 0.10;
    const WEIGHT: f64 = 2.0 * 9.81;

    let mut deltas = Vec::new();
    for eh in [1.0e6_f64, 2.0e6] {
        let mut p = demo_id("hydroelastic_sphere_on_plane");
        set_attr(&mut p, "hydroelastic_contact", "hydro_modulus", n(eh));
        // At E_h = 2 MPa the sphere starts compressed 0.73 mm past equilibrium and decays with
        // Hunt-Crossley rate c / (2m) = 2.45 s^-1 (~2.5% envelope remaining at t = 1.5 s); run to
        // t = 2.5 s (~0.2% envelope) so equilibrium checks are phase-independent.
        p.study.t_end = 2.5;
        let r = run(&p, 0);
        let label = format!("E_h = {eh:.0e} Pa");
        let delta_ref = penetration_for_force(WEIGHT, eh, R, D_REF);

        let fz = last(&r, "Contact", "fz");
        assert!(rel(fz, WEIGHT) < 0.01, "{label}: normal force {fz:.4} N vs m g = {WEIGHT:.4} N");
        assert!(
            last(&r, "Contact", "fx").abs() < 1e-3 * WEIGHT && last(&r, "Contact", "fy").abs() < 1e-3 * WEIGHT,
            "{label}: lateral force"
        );

        let delta = last(&r, "Contact", "max_penetration");
        assert!(rel(delta, delta_ref) < 0.015, "{label}: penetration {delta:.6} m vs {delta_ref:.6} m");
        let pk = last(&r, "Contact", "peak_pressure");
        assert!(
            rel(pk, eh * delta_ref / D_REF) < 0.015,
            "{label}: peak pressure {pk:.0} Pa vs E_h delta / d_ref = {:.0} Pa",
            eh * delta_ref / D_REF
        );
        let area = last(&r, "Contact", "patch_area");
        let area_ref = std::f64::consts::PI * (2.0 * R * delta_ref - delta_ref * delta_ref);
        assert!(
            rel(area, area_ref) < 0.03,
            "{label}: patch area {area:.6e} m^2 vs pi (2 R delta - delta^2) = {area_ref:.6e} m^2"
        );
        deltas.push(delta);
    }
    assert_rel_close(deltas[0] / deltas[1], 2.0_f64.sqrt(), 0.02, "delta scales with 1/sqrt(E_h)");
}

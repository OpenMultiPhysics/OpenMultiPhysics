//! VBD cable pinned at both ends: static sag against the elastic catenary.
//!
//! Source: Irvine, *Cable Structures* (1981), elastic catenary. For unstretched length `L`, weight
//! per unstretched length `w = rho A g` and axial stiffness `EA`, with the end supports at the same
//! height and `V = w L / 2` the vertical support reaction, the tension at unstretched coordinate `s`
//! is `T = sqrt(H^2 + (V - w s)^2)`, the strain `T / EA`, and
//! `dx/ds = (H / T)(1 + T / EA)`, `dz/ds = -((V - w s) / T)(1 + T / EA)`.
//! The horizontal tension `H` follows from `x(L) = span` (here `span = L = 1 m`). This test integrates
//! these equations numerically (4000 midpoint steps, bisection on `H`) and compares the maximum sag
//! and the centre-of-mass drop with example `vbd_hanging_cable_catenary` (`rho = 1200 kg/m^3`,
//! `R = 10 mm`, `E = 1.5 MPa` and `6 MPa`): sag 0.07205 m and 0.04524 m, centre-of-mass drop
//! 0.04784 m and 0.03011 m.
//!
//! Tolerance 2 %: 40 segments of lumped masses and springs against the continuous cable; the
//! bending stiffness (1e-5 N m^2) only rounds the cable over about 4 mm at the supports.

use crate::common::*;

/// Elastic catenary: returns `(max sag, centre-of-mass drop)` [m] of a cable with equal-height ends.
fn elastic_catenary(rho: f64, radius: f64, young: f64, g: f64, length: f64, span: f64) -> (f64, f64) {
    let area = std::f64::consts::PI * radius * radius;
    let (w, ea) = (rho * area * g, young * area);
    let steps = 4000;
    let ds = length / steps as f64;
    let profile = |h: f64| -> (f64, Vec<f64>) {
        let (mut x, mut z) = (0.0, 0.0);
        let mut zs = vec![0.0];
        for i in 0..steps {
            let v = w * length / 2.0 - w * (i as f64 + 0.5) * ds;
            let t = h.hypot(v);
            x += h / t * (1.0 + t / ea) * ds;
            z -= v / t * (1.0 + t / ea) * ds;
            zs.push(z);
        }
        (x, zs)
    };
    let (mut lo, mut hi) = (1e-3, 1e5);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if profile(mid).0 > span { hi = mid } else { lo = mid }
    }
    let zs = profile(0.5 * (lo + hi)).1;
    let sag = -zs.iter().cloned().fold(f64::INFINITY, f64::min);
    let com = -(0..steps).map(|i| 0.5 * (zs[i] + zs[i + 1])).sum::<f64>() / steps as f64;
    (sag, com)
}

#[test]
fn vbd_hanging_cable_matches_elastic_catenary() {
    for young in [1.5e6_f64, 6.0e6] {
        let mut p = demo_id("vbd_hanging_cable_catenary");
        set_attr(&mut p, "vbd_body", "young", n(young));
        let r = run(&p, 0);
        let (sag_ref, drop_ref) = elastic_catenary(1200.0, 0.01, young, 9.81, 1.0, 1.0);

        assert!(last(&r, "Cable", "kinetic_energy") < 1e-6, "E = {young}: cable not at rest");
        let drop = 0.5 - last(&r, "Cable", "com_z");
        let sag = last(&r, "Cable", "max_disp");
        assert!(
            rel(drop, drop_ref) < 0.02,
            "E = {young:.1e} Pa: centre-of-mass drop {drop:.5} m vs elastic catenary {drop_ref:.5} m"
        );
        assert!(
            rel(sag, sag_ref) < 0.02,
            "E = {young:.1e} Pa: maximum sag {sag:.5} m vs elastic catenary {sag_ref:.5} m"
        );
    }
}

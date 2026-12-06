//! Implicit Newton integrators (HHT, Newmark) on a constrained model: a sphere on a hinge, released horizontally,
//! reaches the bottom with the exact joint force and keeps the constraint closed. The multiplier tolerance of these
//! integrators used to be an absolute 100 N, so the Newton iteration could stop with the constraint forces unconverged.
//!
//! Sphere of radius r = 0.05 m, ρ = 1000 kg/m³ (m = 0.5236 kg) with its centre L = 1 m from a hinge with horizontal
//! axis, released at rest from the horizontal. About the hinge I = m·L² + (2/5)·m·r² = 0.52412 kg m². Energy
//! gives ω² = m·g·L/I at the bottom, where the angular acceleration is zero, so the hinge force is
//! N = m·g + m·L·ω² = m·g·(1 + 2·m·L²/I) = 15.399 N, the maximum of the force over the swing.
//! Tolerances: HHT and Newmark (dt = 1 ms, second order, error (ω·dt)²/12 ~ 1e-6) must give the peak force within
//! 0.5 %; the constraint violation of the hinge stays below 1e-9 m (the run gave 1e-15 m).

use crate::common::*;

#[test]
fn hht_pendulum_constraint_reaction() {
    let (r, rho, l, g) = (0.05f64, 1000.0f64, 1.0f64, 9.81f64);
    let m = 4.0 / 3.0 * std::f64::consts::PI * r.powi(3) * rho;
    let ih = m * l * l + 0.4 * m * r * r;
    let n_exact = m * g * (1.0 + 2.0 * m * l * l / ih);
    for integrator in [Integrator::Hht, Integrator::Newmark] {
        let mut bld = B::new("hinged sphere", "");
        let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
        let ball = bld.add("body", "Ball", 100.0, 0.0, &[("density", n(rho)), ("pos", v3(l, 0.0, 0.0))]);
        bld.set_geom(ball, sphere_asset("Ball", [0.0; 3], r));
        let j = bld.add("revolute", "Hinge", 50.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
        bld.con(j, "A", ball, "frame");
        bld.con(j, "B", gnd, "frame");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.gravity = [0.0, 0.0, -g];
        p.study.integrator = integrator;
        p.study.t_end = 1.2;
        p.study.dt = 1e-3;
        p.study.out_dt = 2e-3;
        let res = run(&p, 0);
        let f = channel(&res, "Hinge", "reaction |F|");
        let peak = f.iter().cloned().fold(0.0, f64::max);
        assert!(rel(peak, n_exact) < 5e-3, "{integrator:?}: peak hinge force {peak} N vs {n_exact}");
        let cv = channel(&res, "Hinge", "constraint violation").iter().cloned().fold(0.0, f64::max);
        assert!(cv < 1e-9, "{integrator:?}: constraint violation {cv} m");
    }
}

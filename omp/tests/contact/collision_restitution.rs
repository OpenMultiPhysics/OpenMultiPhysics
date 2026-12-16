//! Newton restitution with non-smooth (NSC) contact. Central collision of two spheres: momentum is
//! conserved and v1' = ((m1 − e·m2)·v1 + (1 + e)·m2·v2) / (m1 + m2),
//! v2' = ((m2 − e·m1)·v2 + (1 + e)·m1·v1) / (m1 + m2). A ball dropped from h on a floor rebounds to e²·h.

use crate::common::*;
use omp::model::{ContactMethod, LinearSolver};

#[test]
fn collision_restitution() {
    for (e, r2) in [(1.0, 0.1), (1.0, 0.2), (0.5, 0.1), (0.5, 0.2)] {
        let (r1, rho, v1, v2) = (0.1, 1000.0, 1.0, -0.5);
        let mut bld = B::new("collision", "");
        let mk = |bld: &mut B, name: &str, r: f64, x: f64, v: f64| {
            let id = bld.add(
                "body",
                name,
                0.0,
                0.0,
                &[
                    ("density", n(rho)),
                    ("pos", v3(x, 0.0, 0.0)),
                    ("vel", v3(v, 0.0, 0.0)),
                    ("collide", b(true)),
                    ("restitution", n(e)),
                    ("friction", n(0.0)),
                ],
            );
            bld.set_geom(id, sphere_asset(name, [0.0; 3], r));
            id
        };
        mk(&mut bld, "A", r1, -0.3, v1);
        mk(&mut bld, "B", r2, r2 + 0.05, v2);
        let mut p = bld.p;
        p.study.gravity = [0.0; 3];
        p.study.contact_method = ContactMethod::Nsc;
        p.study.solver = Some(LinearSolver::Psor);
        p.study.t_end = 0.6;
        p.study.dt = 1e-3;
        let r = run(&p, 0);
        let pi = std::f64::consts::PI;
        let (m1, m2) = (4.0 / 3.0 * pi * r1.powi(3) * rho, 4.0 / 3.0 * pi * r2.powi(3) * rho);
        let (a, bv) = (last(&r, "A", "velocity x"), last(&r, "B", "velocity x"));
        let ea = ((m1 - e * m2) * v1 + (1.0 + e) * m2 * v2) / (m1 + m2);
        let eb = ((m2 - e * m1) * v2 + (1.0 + e) * m1 * v1) / (m1 + m2);
        let mom = m1 * v1 + m2 * v2;
        assert!(rel(m1 * a + m2 * bv, mom) < 1e-3, "e = {e}: momentum {} vs {mom}", m1 * a + m2 * bv);
        assert!(
            (a - ea).abs() < 0.02 * (v1 - v2) && (bv - eb).abs() < 0.02 * (v1 - v2),
            "e = {e}, r2 = {r2}: v1' = {a} (exact {ea}), v2' = {bv} (exact {eb})"
        );
    }

    // ball dropped from 1 m (bottom) on a floor of restitution 1: rebound to e²·h
    let (e, h) = (0.5, 1.0);
    let mut bld = B::new("drop", "");
    bld.add("floor", "Floor", 0.0, 0.0, &[("restitution", n(1.0)), ("friction", n(0.0))]);
    let ball = bld.add(
        "body",
        "Ball",
        100.0,
        0.0,
        &[
            ("density", n(1000.0)),
            ("pos", v3(0.0, 0.0, 0.1 + h)),
            ("collide", b(true)),
            ("restitution", n(e)),
            ("friction", n(0.0)),
        ],
    );
    bld.set_geom(ball, sphere_asset("Ball", [0.0; 3], 0.1));
    let mut p = bld.p;
    p.study.contact_method = ContactMethod::Nsc;
    p.study.solver = Some(LinearSolver::Psor);
    p.study.t_end = 1.2;
    p.study.dt = 1e-3;
    p.study.out_dt = 1e-3;
    let r = run(&p, 0);
    let z = channel(&r, "Ball", "position z");
    let i0 = (1..z.len() - 1).find(|&i| z[i] < z[i - 1] && z[i] <= z[i + 1]).expect("impact");
    let apex = z[i0..].iter().cloned().fold(f64::NEG_INFINITY, f64::max) - 0.1;
    assert!(rel(apex, e * e * h) < 0.02, "rebound height {apex} m vs e²·h = {}", e * e * h);
}

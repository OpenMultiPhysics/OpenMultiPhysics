//! Coulomb friction threshold with non-smooth (NSC) contact: a box on a slope of angle θ sticks when
//! tan θ < μ and slides with a = g·(sin θ − μ·cos θ) when tan θ > μ (slope made by tilting gravity).

use crate::common::*;
use omp::model::{ContactMethod, LinearSolver};

#[test]
fn incline_stick_slip() {
    let (mu, g) = (0.5, 9.81);
    for ratio in [0.9, 1.2] {
        let th = (ratio * mu as f64).atan();
        let mut bld = B::new("incline", "");
        let fl = bld.add("floor", "Floor", 0.0, 0.0, &[("friction", n(mu)), ("restitution", n(0.0))]);
        bld.set_geom(fl, box_asset("Floor", [0.0, 0.0, -0.1], [40.0, 40.0, 0.2], [0.0; 3]));
        let bx = bld.add(
            "body",
            "Box",
            100.0,
            0.0,
            &[
                ("density", n(1000.0)),
                ("pos", v3(0.0, 0.0, 0.1)),
                ("collide", b(true)),
                ("friction", n(mu)),
                ("restitution", n(0.0)),
            ],
        );
        bld.set_geom(bx, box_asset("Box", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
        let mut p = bld.p;
        p.study.gravity = [g * th.sin(), 0.0, -g * th.cos()];
        p.study.contact_method = ContactMethod::Nsc;
        p.study.solver = Some(LinearSolver::BarzilaiBorwein);
        p.study.collision_envelope = 0.005;
        p.study.collision_margin = 0.002;
        p.study.t_end = 1.0;
        p.study.dt = 1e-3;
        let r = run(&p, 0);
        let x = channel(&r, "Box", "position x");
        let vx = channel(&r, "Box", "velocity x");
        if ratio < 1.0 {
            let drift = x.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            assert!(drift < 1e-4, "tan θ = {:.3} < μ: the box slides by {drift} m", th.tan());
        } else {
            let at = |t: f64| r.time.iter().position(|x| *x >= t - 1e-9).unwrap();
            let (i0, i1) = (at(0.2), r.time.len() - 1);
            let a = (vx[i1] - vx[i0]) / (r.time[i1] - r.time[i0]);
            let exact = g * (th.sin() - mu * th.cos());
            assert!(rel(a, exact) < 2e-2, "tan θ = {:.3} > μ: a = {a} vs {exact}", th.tan());
        }
    }
}

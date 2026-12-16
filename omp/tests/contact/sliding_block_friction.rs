//! A box sliding down a slope with Coulomb friction (SMC contact) accelerates at
//! a = g·(sin θ − μ·cos θ). The slope is modelled by tilting gravity over a horizontal floor.

use crate::common::*;

#[test]
fn sliding_block_friction() {
    let (th, mu) = (30f64.to_radians(), 0.2f64);
    let g = 9.81;
    let mut bld = B::new("slope", "");
    let fl = bld.add("floor", "Floor", 0.0, 0.0, &[("friction", n(mu)), ("restitution", n(0.0)), ("young", n(1e8))]);
    bld.set_geom(fl, box_asset("Floor", [0.0, 0.0, -0.1], [40.0, 40.0, 0.2], [0.0; 3]));
    let blk = bld.add(
        "body",
        "Block",
        200.0,
        0.0,
        &[
            ("density", n(1000.0)),
            ("pos", v3(0.0, 0.0, 0.05)),
            ("collide", b(true)),
            ("friction", n(mu)),
            ("restitution", n(0.0)),
            ("young", n(1e8)),
        ],
    );
    bld.set_geom(blk, box_asset("Block", [0.0; 3], [0.2, 0.2, 0.1], [0.0; 3]));
    let mut p = bld.p;
    p.study.gravity = [g * th.sin(), 0.0, -g * th.cos()];
    p.study.t_end = 1.0;
    p.study.dt = 1e-4;
    p.study.out_dt = 0.01;
    let r = run(&p, 0);
    let vx = channel(&r, "Block", "velocity x");
    // acceleration from the velocity slope between 0.2 s and 1 s (after the contact settles)
    let at = |t: f64| r.time.iter().position(|x| *x >= t - 1e-9).unwrap();
    let (i0, i1) = (at(0.2), r.time.len() - 1);
    let a = (vx[i1] - vx[i0]) / (r.time[i1] - r.time[i0]);
    let exact = g * (th.sin() - mu * th.cos());
    assert!(rel(a, exact) < 0.005, "{a} vs {exact}");
}

//! A box sliding down a slope with Coulomb friction (SMC contact) accelerates at
//! a = g·(sin θ − μ·cos θ). The slope is modelled by tilting gravity over a horizontal floor.

mod common;
use common::*;

#[test]
fn sliding_block_friction() {
    let (th, mu) = (30f64.to_radians(), 0.2f64);
    let g = 9.81;
    let mut bld = B::new("slope", "");
    bld.add("floor", "Floor", 0.0, 0.0, &[("size", n(20.0)), ("friction", n(mu)), ("restitution", n(0.0)), ("young", n(1e8))]);
    bld.add("body", "Block", 200.0, 0.0, &[("size", v3(0.2, 0.2, 0.1)), ("density", n(1000.0)), ("pos", v3(0.0, 0.0, 0.05)), ("collide", b(true)), ("friction", n(mu)), ("restitution", n(0.0)), ("young", n(1e8))]);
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
    assert!(rel(a, exact) < 0.03, "{a} vs {exact}");
}

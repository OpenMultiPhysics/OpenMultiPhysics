//! A solid sphere rolling without slip down a slope accelerates at a = (5/7)·g·sin θ.

use crate::common::*;

#[test]
fn rolling_sphere() {
    let th = 10f64.to_radians();
    let g = 9.81;
    let mut bld = B::new("rolling", "");
    let fl = bld.add("floor", "Floor", 0.0, 0.0, &[("friction", n(0.8)), ("restitution", n(0.0)), ("young", n(1e8))]);
    bld.set_geom(fl, box_asset("Floor", [0.0, 0.0, -0.1], [40.0, 40.0, 0.2], [0.0; 3]));
    let ball = bld.add(
        "body",
        "Ball",
        200.0,
        0.0,
        &[
            ("density", n(1000.0)),
            ("pos", v3(0.0, 0.0, 0.1)),
            ("collide", b(true)),
            ("friction", n(0.8)),
            ("restitution", n(0.0)),
            ("young", n(1e8)),
        ],
    );
    bld.set_geom(ball, sphere_asset("Ball", [0.0; 3], 0.1));
    let mut p = bld.p;
    p.study.gravity = [g * th.sin(), 0.0, -g * th.cos()];
    p.study.t_end = 1.0;
    p.study.dt = 1e-4;
    p.study.out_dt = 0.01;
    let r = run(&p, 0);
    let vx = channel(&r, "Ball", "velocity x");
    let at = |t: f64| r.time.iter().position(|x| *x >= t - 1e-9).unwrap();
    let (i0, i1) = (at(0.2), r.time.len() - 1);
    let a = (vx[i1] - vx[i0]) / (r.time[i1] - r.time[i0]);
    let exact = 5.0 / 7.0 * g * th.sin();
    assert!(rel(a, exact) < 0.005, "{a} vs {exact}");
}

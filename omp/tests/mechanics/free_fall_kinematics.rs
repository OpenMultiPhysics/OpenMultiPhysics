//! A rigid body released from rest falls as z(t) = z0 − g·t²/2 (and keeps its initial
//! horizontal velocity: projectile motion).

use crate::common::*;

#[test]
fn free_fall_kinematics() {
    let mut bld = B::new("free fall", "");
    let ball = bld.add("body", "Ball", 100.0, 100.0, &[("pos", v3(0.0, 0.0, 10.0)), ("vel", v3(2.0, 0.0, 0.0))]);
    bld.set_geom(ball, sphere_asset("Ball", [0.0; 3], 0.1));
    let mut p = bld.p;
    p.study.t_end = 1.0;
    p.study.dt = 1e-4;
    p.study.out_dt = 0.01;
    let r = run(&p, 0);
    let z = last(&r, "Ball", "position z");
    let x = last(&r, "Ball", "position x");
    let t = *r.time.last().unwrap();
    let ze = 10.0 - 0.5 * 9.81 * t * t;
    assert!((z - ze).abs() < 2e-3, "z {z} vs {ze}");
    assert!((x - 2.0 * t).abs() < 1e-6, "x {x} vs {}", 2.0 * t);
}

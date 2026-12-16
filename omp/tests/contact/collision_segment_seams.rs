//! Long collision shapes are kept whole (Chrono is built with double-precision Bullet, which resolves shapes much
//! longer than the contact region; collided as a compound of abutting segments, a rolling ball felt the seams: height
//! changes of 7e-5 m and speed losses of 1 - 3 %). A sphere (r = 0.05 m) rolling along the top of a fixed 10 m
//! cylinder (r = 0.1 m, lying along x) and along the top of a fixed 10 m box (10 x 0.4 x 0.2 m) keeps a constant
//! height (1e-6 m) and speed.
//!
//! The sphere is held in y by a roller support (the rolling along the top line is laterally unstable otherwise), starts at
//! x = −4 m with v = 1 m/s rolling (ω = v/r) and has restitution 0 (it settles within 1 s: evaluated for t > 2 s). SMC
//! contact, dt = 1 ms. Reference: no friction work in pure rolling, so the speed stays 1 m/s (tolerance 1e-4 m/s), the
//! height is the one of a smooth surface.

use crate::common::*;

fn roll(shape: &str) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (r, v) = (0.05, 1.0);
    let mut bld = B::new("seams", "");
    let rail = bld.add(
        "body",
        "Rail",
        300.0,
        0.0,
        &[("pos", v3(0.0, 0.0, -0.1)), ("fixed", b(true)), ("collide", b(true)), ("restitution", n(0.0))],
    );
    if shape == "Cylinder" {
        bld.set_geom(rail, cyl_asset("Rail", [-5.0, 0.0, 0.0], [5.0, 0.0, 0.0], 0.1));
    } else {
        bld.set_geom(rail, box_asset("Rail", [0.0; 3], [10.0, 0.4, 0.2], [0.0; 3]));
    }
    let ball = bld.add(
        "body",
        "Ball",
        100.0,
        0.0,
        &[
            ("density", n(1000.0)),
            ("pos", v3(-4.0, 0.0, r)),
            ("vel", v3(v, 0.0, 0.0)),
            ("angvel", v3(0.0, v / r, 0.0)),
            ("collide", b(true)),
            ("restitution", n(0.0)),
            ("friction", n(0.5)),
        ],
    );
    bld.set_geom(ball, sphere_asset("Ball", [0.0; 3], r));
    // roller: holds y only
    let prm: Vec<(&str, Value)> = ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(*c == "cy"))).collect();
    let sp = bld.add("fixed_support", "Roller", 100.0, 150.0, &prm);
    bld.con(sp, "to", ball, "frame");
    let mut p = bld.p;
    p.study.t_end = 8.5;
    p.study.dt = 1e-3;
    p.study.out_dt = 1e-2;
    let res = run(&p, 0);
    (res.time.clone(), channel(&res, "Ball", "position z"), channel(&res, "Ball", "velocity x"))
}

#[test]
fn collision_segment_seams() {
    let mut fails = vec![];
    for shape in ["Cylinder", "Box"] {
        let (t, z, vx) = roll(shape);
        let from = t.iter().position(|x| *x > 2.0).expect("time");
        let (zmin, zmax) = z[from..].iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, v| (a.0.min(*v), a.1.max(*v)));
        let (vmin, vmax) =
            vx[from..].iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, v| (a.0.min(*v), a.1.max(*v)));
        if zmax - zmin > 1e-6 {
            fails.push(format!("{shape}: the height of the ball varies by {:.2e} m (bumps at the seams)", zmax - zmin));
        }
        if (vmax - 1.0).abs() > 1e-4 || (vmin - 1.0).abs() > 1e-4 {
            fails.push(format!("{shape}: the speed of the ball leaves 1 m/s: [{vmin:.6}, {vmax:.6}]"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

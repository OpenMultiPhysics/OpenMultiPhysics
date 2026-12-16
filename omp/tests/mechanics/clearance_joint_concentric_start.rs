//! A revolute joint with clearance (ChLinkLockClearance) that starts concentric (pin in the middle of the hole, zero
//! eccentricity) stays finite: the direction of the contact normal and the centripetal term v²/r are undefined at
//! r = 0 and used to give 0/0 = NaN.
//!
//! Pin (0.245 kg: steel cylinder of 20 mm diameter and 0.1 m length) in a fixed hole with 1 mm radial clearance,
//! axis Z, no friction. The joint has a one-sided limit, so it needs an iterative VI solver (PSOR): the direct solvers
//! treat the limit as an equality and blow up on this joint (see the report of this test).
//! * Flight: with a 10 mm clearance the pin thrown at v = 0.5 m/s travels freely, x = v·t, until it reaches the
//!   clearance at t = c/v = 20 ms and then stays at x = c (no bounce: the run gave x = 10.000 mm at the end).
//! * Drop: with gravity along −Y the pin falls freely, y = −g·t²/2, until it touches the wall after
//!   √(2c/g) = 14.3 ms for c = 1 mm, then rests on it: y = −c, and the joint carries the weight, F = m·g = 2.404 N.
//! Tolerances: the free flight and fall follow the implicit Euler step (dt = 0.1 ms): an error of g·dt·t/2 = 5 µm at
//! t = 10 ms, so 10 µm (1 % of the clearance); the stop position within 1 % of the clearance, the weight within 1 %.

use crate::common::*;
use omp::model::LinearSolver;

fn pin_model(clearance: f64, v0: f64, gravity: f64, t_end: f64) -> Project {
    let mut bld = B::new("clearance", "");
    let gnd = bld.add("ground", "Hole", 0.0, 0.0, &[]);
    let pin = bld.add(
        "body",
        "Pin",
        100.0,
        0.0,
        &[("density", n(7800.0)), ("pos", v3(0.0, 0.0, 0.0)), ("vel", v3(v0, 0.0, 0.0))],
    );
    bld.set_geom(pin, cyl_asset("Pin", [0.0, 0.0, -0.05], [0.0, 0.0, 0.05], 0.01));
    let j = bld.add(
        "clearance_joint",
        "Clearance",
        50.0,
        0.0,
        &[
            ("loc_mode", ch("Absolute")),
            ("axis_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("clearance", n(clearance)),
            ("diameter", n(0.02)),
            ("friction", n(0.0)),
            ("restitution", n(0.5)),
        ],
    );
    bld.con(j, "A", pin, "frame");
    bld.con(j, "B", gnd, "frame");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, gravity, 0.0];
    p.study.solver = Some(LinearSolver::Psor);
    p.study.t_end = t_end;
    p.study.dt = 1e-4;
    p.study.out_dt = 5e-4;
    p
}

#[test]
fn clearance_joint_concentric_start() {
    // flight across the hole
    let (c, v0) = (0.01, 0.5);
    let r = run(&pin_model(c, v0, 0.0, 0.06), 0);
    let x = channel(&r, "Pin", "position x");
    assert!(x.iter().all(|v| v.is_finite()), "position x is not finite");
    for (t, xv) in r.time.iter().zip(&x) {
        if *t < 0.9 * c / v0 {
            assert!((xv - v0 * t).abs() < 1e-5, "t = {t}: x = {xv} vs v·t = {}", v0 * t);
        }
    }
    let xmax = x.iter().cloned().fold(f64::MIN, f64::max);
    assert!(xmax < c * 1.01, "the pin leaves the hole: x max {xmax} m, clearance {c}");
    assert!(rel(*x.last().unwrap(), c) < 0.01, "the pin stops at x = {} m, clearance {c}", x.last().unwrap());

    // drop onto the wall
    let (c, g) = (0.001, 9.81);
    let r = run(&pin_model(c, 0.0, -g, 0.06), 0);
    let y = channel(&r, "Pin", "position y");
    let fy = channel(&r, "Clearance", "reaction Fy");
    assert!(y.iter().chain(&fy).all(|v| v.is_finite()), "not finite");
    let t_hit = (2.0 * c / g).sqrt();
    for (t, yv) in r.time.iter().zip(&y) {
        if *t < 0.9 * t_hit {
            assert!((yv + 0.5 * g * t * t).abs() < 1e-5, "t = {t}: y = {yv} vs −g·t²/2 = {}", -0.5 * g * t * t);
        }
    }
    assert!(rel(-*y.last().unwrap(), c) < 0.01, "the pin rests at y = {} m, clearance {c}", y.last().unwrap());
    let weight = 7800.0 * std::f64::consts::PI * 0.01 * 0.01 * 0.1 * g;
    assert!(rel(fy.last().unwrap().abs(), weight) < 0.01, "joint force {} N vs weight {weight}", fy.last().unwrap());
}

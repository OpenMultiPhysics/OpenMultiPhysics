//! Friction brakes stop a spinning inertia at constant deceleration T/J: a 1D shaft brake
//! (ChShaftsClutch to ground, VI solver) and the 3D joint brake of the ChLinkLock example
//! (wheel J = m·r²/2, ω0 = 20 rad/s, braking torque ramped 0 → 30 N·m over 0.5…0.55 s).

use crate::common::*;
use omp::model::LinearSolver;

#[test]
fn brake_stopping_time() {
    let (j, w0, tb) = (2.0, 10.0, 5.0);
    let mut bld = B::new("brake", "");
    let s = bld.add("shaft", "Disc", 0.0, 0.0, &[("inertia", n(j)), ("speed0", n(w0))]);
    let br = bld.add("brake", "Brake", 100.0, 0.0, &[("tmax", n(tb)), ("modulation", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(br, "shaft", s, "shaft");
    let mut p = bld.p;
    p.study.solver = Some(LinearSolver::BarzilaiBorwein);
    p.study.t_end = 5.0;
    let r = run(&p, 0);
    let w = channel(&r, "Disc", "speed");
    let at = |t: f64| r.time.iter().position(|x| *x >= t - 1e-9).unwrap();
    assert!(rel(w[at(2.0)], w0 - tb / j * 2.0) < 1e-2, "speed at 2 s: {}", w[at(2.0)]);
    assert!(
        w[at(4.5)].abs() < 1e-3 && w.last().unwrap().abs() < 1e-3,
        "stopped at J·ω0/T = 4 s: {}",
        w.last().unwrap()
    );

    // joint brake (ChLinkLockBrake) of the lock-links example
    let p = demo_id("lock_links");
    let r = run(&p, 0);
    let pi = std::f64::consts::PI;
    let (rad, len, rho) = (0.2, 0.05, 7800.0);
    let jw = 0.5 * pi * rad * rad * len * rho * rad * rad;
    let wz = channel(&r, "Wheel", "angular velocity z");
    let at = |t: f64| r.time.iter().position(|x| *x >= t - 1e-9).unwrap();
    // impulse of the brake up to t ≥ 0.55 s: 30·0.05/2 + 30·(t − 0.55)
    let exact = 20.0 - (30.0 * 0.025 + 30.0 * (1.0 - 0.55)) / jw;
    assert!(rel(wz[at(1.0)], exact) < 2e-2, "wheel speed at 1 s: {} vs {exact}", wz[at(1.0)]);
    let stop = 0.55 + (20.0 * jw - 0.75) / 30.0;
    // ChLinkLockBrake holds the stopped wheel with a small creep (≈ 0.03 rad/s, 0.15 % of ω0)
    assert!(wz[at(stop + 0.1)].abs() < 0.05, "wheel stopped at {stop} s: {}", wz[at(stop + 0.1)]);
}

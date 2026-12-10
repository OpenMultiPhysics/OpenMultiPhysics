//! After Chrono's demo_VEH_M113 (and its btest_VEH_m113Acc): the M113 tracked vehicle accelerates from rest on rigid
//! ground behind a path follower with an unreachable target speed (full throttle, 1000 m/s). Power train as in
//! demo_VEH_M113: simple-map engine, automatic simple-map transmission, braked differential steering and simple brakes.
//! SMC contact, linearized implicit Euler at dt = 0.5 ms and the Barzilai-Borwein solver (the numerics of the demo: the
//! Newton integrators leave the shaft-speed coupling of Chrono::Vehicle's power train unresolved, SMC tracks need
//! dt <= 0.5 ms, and a direct solver treats the lock clutches of the differential steering as rigid).
//!
//! Reference values from the OMP run (7.4 m, 1.79 m/s at 2 s, 4.07 m/s at 4 s) and from the same model in plain Chrono
//! (7.6 m, 1.94 m/s, 3.89 m/s): the vehicle drives straight ahead, picking up speed monotonically, with no lateral drift.

use crate::common::*;

#[test]
fn m113_acceleration() {
    if std::env::var("OMP_SKIP_SLOW").is_ok() {
        return;
    }
    let mut bld = B::new("M113 acceleration", "");
    let v = bld.add(
        "vehicle_tracked",
        "M113",
        300.0,
        100.0,
        &[("model", ch("M113")), ("engine", ch("Simple map")), ("transmission", ch("Automatic (simple map)")), ("driveline", ch("Braked differential steering")), ("brake", ch("Simple")), ("init_pos", v3(0.0, 0.0, 1.1))],
    );
    let t = bld.add("vehicle_terrain", "Ground", 100.0, 250.0, &[("type", ch("Rigid box patch")), ("length", n(200.0)), ("width", n(40.0))]);
    let d = bld.add("vehicle_driver", "Driver", 500.0, 250.0, &[("type", ch("Path follower")), ("path", ch("Straight line")), ("path_length", n(200.0)), ("speed", f(FnSpec::Const { v: 1000.0 }))]);
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");
    let mut p = bld.p;
    p.study.t_end = 4.0;
    p.study.dt = 5e-4;
    p.study.out_dt = 0.05;
    p.study.integrator = Integrator::EulerImplicitLinearized;
    p.study.solver = Some(omp::model::LinearSolver::BarzilaiBorwein);
    let r = run(&p, 0);
    let x = channel(&r, "M113", "position x");
    let y = channel(&r, "M113", "position y");
    let yaw = channel(&r, "M113", "yaw");
    let speed = channel(&r, "M113", "speed");
    let at = |t: f64| r.time.iter().position(|v| *v >= t - 1e-9).unwrap();
    let (v2, v4) = (speed[at(2.0)], speed[at(4.0)]);
    assert!(rel(v2, 1.65) < 0.10, "speed at 2 s {v2} m/s vs ref 1.65 m/s");
    assert!(rel(v4, 3.85) < 0.10, "speed at 4 s {v4} m/s vs ref 3.85 m/s");
    // monotone after the start-up (sampled every 0.5 s: the track makes the speed ripple by a few cm/s in between)
    for k in 2..8 {
        let (a, b) = (0.5 * k as f64, 0.5 * (k + 1) as f64);
        assert!(speed[at(b)] > speed[at(a)], "speed not increasing between {a} s and {b} s: {} -> {}", speed[at(a)], speed[at(b)]);
    }
    let dx = x.last().unwrap() - x[0];
    assert!(rel(dx, 7.00) < 0.12, "distance {dx} m vs ref 7.00 m");
    // kinematic consistency: displacement equals integral of forward speed
    let dx_int: f64 = r.time.windows(2).zip(speed.windows(2)).map(|(tw, vw)| 0.5 * (vw[0] + vw[1]) * (tw[1] - tw[0])).sum();
    assert!(rel(dx, dx_int) < 0.03, "distance {dx} m vs integral of speed {dx_int} m");
    let drift = y.iter().fold(0.0f64, |m, v| m.max((v - y[0]).abs()));
    assert!(drift < 0.10, "lateral drift {drift} m");
    let turn = yaw.iter().fold(0.0f64, |m, v| m.max((v - yaw[0]).abs()));
    assert!(turn < 0.02, "heading change {turn} rad");
}

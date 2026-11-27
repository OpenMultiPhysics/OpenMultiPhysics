//! The Marder tracked vehicle (about 33 t, simple driveline: Chrono has no braked differential steering for it) with
//! the simple-map engine and automatic simple-map transmission accelerates from rest on rigid ground behind a path
//! follower with an unreachable target speed (full throttle). Numerics as for the M113 (linearized Euler, dt 0.5 ms,
//! Barzilai-Borwein). Reference run: 1.2 m/s and 1.9 m after 3 s (first gear 0.17, about 3.7 kN·m at the sprockets:
//! an acceleration of 0.4 m/s², the model is slow, not stuck), straight ahead (lateral offset 0.03 m, heading
//! change 0.009 rad). With the Shafts engine and transmission the torque converter stalls the engine and the vehicle
//! stays below 0.5 m/s: the model check says so.

mod common;
use common::*;

#[test]
fn marder_acceleration() {
    if std::env::var("OMP_SKIP_SLOW").is_ok() {
        return;
    }
    let mut bld = B::new("Marder acceleration", "");
    let v = bld.add("vehicle_tracked", "Marder", 300.0, 100.0, &[("model", ch("Marder")), ("engine", ch("Simple map")), ("transmission", ch("Automatic (simple map)")), ("brake", ch("Simple")), ("init_pos", v3(0.0, 0.0, 0.9))]);
    let t = bld.add("vehicle_terrain", "Ground", 100.0, 250.0, &[("type", ch("Rigid box patch")), ("length", n(200.0)), ("width", n(40.0))]);
    let d = bld.add("vehicle_driver", "Driver", 500.0, 250.0, &[("type", ch("Path follower")), ("path", ch("Straight line")), ("path_length", n(200.0)), ("speed", f(FnSpec::Const { v: 1000.0 }))]);
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");
    let mut p = bld.p;
    p.study.t_end = 3.0;
    p.study.dt = 5e-4;
    p.study.out_dt = 0.05;
    p.study.integrator = Integrator::EulerImplicitLinearized;
    p.study.solver = Some(omp::model::LinearSolver::BarzilaiBorwein);
    let r = run(&p, 0);
    let x = channel(&r, "Marder", "position x");
    let y = channel(&r, "Marder", "position y");
    let yaw = channel(&r, "Marder", "yaw");
    let speed = channel(&r, "Marder", "speed");
    let at = |t: f64| r.time.iter().position(|v| *v >= t - 1e-9).unwrap();
    let dx = x.last().unwrap() - x[0];
    assert!((1.0..=3.5).contains(&dx), "distance {dx} m");
    let v3s = speed[at(3.0)];
    assert!((0.5..=2.0).contains(&v3s), "speed at 3 s {v3s} m/s");
    assert!(speed[at(3.0)] > speed[at(1.0)], "speed {} -> {}", speed[at(1.0)], speed[at(3.0)]);
    let drift = y.iter().fold(0.0f64, |m, v| m.max((v - y[0]).abs()));
    assert!(drift < 0.2, "lateral drift {drift} m");
    let turn = yaw.iter().fold(0.0f64, |m, v| m.max((v - yaw[0]).abs()));
    assert!(turn < 0.03, "heading change {turn} rad");
}

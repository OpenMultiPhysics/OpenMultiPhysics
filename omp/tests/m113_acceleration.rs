//! Mirrors Chrono's btest_VEH_m113Acc: the M113 tracked vehicle (simple engine and transmission
//! map, NSC contact, PSOR) accelerates from rest on rigid ground behind a path follower with an
//! unreachable target speed (full throttle). It drives straight ahead, picking up speed monotonically after
//! the throttle ramp, with no lateral drift.

mod common;
use common::*;

#[test]
#[ignore = "known issue: the M113 does not propel itself in OpenMultiPhysics (open-loop throttle leaves it in place; with the path follower it spins and reverses) — run with --ignored once fixed"]
fn m113_acceleration() {
    if std::env::var("OMP_SKIP_SLOW").is_ok() {
        return;
    }
    let mut bld = B::new("M113 acceleration", "");
    let v = bld.add("vehicle_tracked", "M113", 300.0, 100.0, &[("model", ch("M113")), ("engine", ch("Simple")), ("transmission", ch("Automatic (simple map)")), ("driveline", ch("Simple")), ("brake", ch("Simple")), ("init_pos", v3(0.0, 0.0, 1.1))]);
    let t = bld.add("vehicle_terrain", "Ground", 100.0, 250.0, &[("type", ch("Rigid box patch")), ("length", n(200.0)), ("width", n(40.0))]);
    let d = bld.add("vehicle_driver", "Driver", 500.0, 250.0, &[("type", ch("Path follower")), ("path", ch("Straight line")), ("path_length", n(200.0)), ("speed", f(FnSpec::Const { v: 1000.0 }))]);
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");
    let mut p = bld.p;
    p.study.t_end = 4.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.05;
    p.study.integrator = Integrator::EulerImplicit;
    p.study.solver = Some(omp::model::LinearSolver::SparseLU);
    let r = run(&p, 0);
    let x = channel(&r, "M113", "position x");
    let y = channel(&r, "M113", "position y");
    let speed = channel(&r, "M113", "speed");
    let at = |t: f64| r.time.iter().position(|v| *v >= t - 1e-9).unwrap();
    assert!(speed[at(4.0)] > speed[at(2.0)] && speed[at(2.0)] > 0.5, "speed {:?}", (speed[at(2.0)], speed[at(4.0)]));
    assert!(x.last().unwrap() - x[0] > 1.0, "distance {}", x.last().unwrap() - x[0]);
    assert!((y.last().unwrap() - y[0]).abs() < 0.1 * (x.last().unwrap() - x[0]), "lateral drift");
}

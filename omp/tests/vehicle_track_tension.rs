//! Track shoe tension of a tracked vehicle (ChTrackAssembly::GetTrackShoeTension): the M113 at rest on flat
//! ground has a pre-tensioned track on both sides with similar tension, and wheeled vehicles have no
//! tension channel.

mod common;
use common::*;

#[test]
fn vehicle_track_tension() {
    if std::env::var("OMP_SKIP_SLOW").is_ok() {
        return;
    }
    let mut bld = B::new("M113 at rest", "");
    let v = bld.add("vehicle_tracked", "M113", 300.0, 100.0, &[("model", ch("M113")), ("init_pos", v3(0.0, 0.0, 0.8))]);
    let t = bld.add("vehicle_terrain", "Ground", 100.0, 250.0, &[("type", ch("Rigid box patch")), ("length", n(200.0)), ("width", n(200.0))]);
    let d = bld.add("vehicle_driver", "Driver", 500.0, 250.0, &[("throttle", f(FnSpec::Const { v: 0.0 }))]);
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");
    let mut p = bld.p;
    p.study.t_end = 0.5;
    // numerics of Chrono's demo_VEH_M113 (SMC tracks need dt <= 0.5 ms with the linearized implicit Euler rule)
    p.study.dt = 5e-4;
    p.study.out_dt = 0.05;
    p.study.integrator = Integrator::EulerImplicitLinearized;
    p.study.solver = Some(omp::model::LinearSolver::BarzilaiBorwein);
    let r = run(&p, 0);
    let (l, rr) = (last(&r, "M113", "max. track shoe tension L"), last(&r, "M113", "max. track shoe tension R"));
    assert!(l > 1e3 && rr > 1e3, "track tension L {l} N, R {rr} N");
    assert!(l / rr < 3.0 && rr / l < 3.0, "tension L {l} N vs R {rr} N");
}

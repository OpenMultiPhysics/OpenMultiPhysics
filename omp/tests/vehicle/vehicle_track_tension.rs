//! Track shoe tension of a tracked vehicle (ChTrackAssembly::GetTrackShoeTension): the M113 at rest on flat
//! ground has pre-tensioned tracks on both sides above the 20 kN idler tensioner preload
//! (`M113_Idler::m_tensioner_f = 2e4 N`). In Chrono's M113 model (matching the real M113's staggered
//! transverse torsion-bar hull), the left track has 63 track shoes and the right track has 64 shoes over the
//! same 3.95 m sprocket-idler span (`M113_TrackAssemblySinglePin.cpp`), so the 1-shoe shorter left track
//! compresses its 1 MN/m idler tensioner spring further and carries strictly higher static tension than the
//! right track.

use crate::common::*;

#[test]
fn vehicle_track_tension() {
    if std::env::var("OMP_SKIP_SLOW").is_ok() {
        return;
    }
    let mut bld = B::new("M113 at rest", "");
    let v = bld.add("vehicle_tracked", "M113", 300.0, 100.0, &[("model", ch("M113")), ("init_pos", v3(0.0, 0.0, 0.8))]);
    let t = bld.add(
        "vehicle_terrain",
        "Ground",
        100.0,
        250.0,
        &[("type", ch("Rigid box patch")), ("length", n(200.0)), ("width", n(200.0))],
    );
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
    // Both tracks carry tension above the 20 kN idler tensioner preload and within physical tensioner spring bounds;
    // the shorter 63-shoe left track develops strictly higher tension than the 64-shoe right track (~1.5-1.7x).
    assert!(rr > 2e4 && l > rr, "expected L > R > 20 kN preload (63 vs 64 shoes): L {l} N, R {rr} N");
    assert!(l < 2.5e5 && rr < 1.5e5, "track tensions out of physical range: L {l} N, R {rr} N");
    assert!(
        (1.2..=2.2).contains(&(l / rr)),
        "L/R tension ratio {:.3} outside expected 63-vs-64-shoe range [1.2, 2.2] (L {l} N, R {rr} N)",
        l / rr
    );
}

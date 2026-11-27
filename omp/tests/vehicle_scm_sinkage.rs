//! Soil sinkage under the wheels of a vehicle on SCM deformable terrain (SCMTerrain::GetNodeInfo): every
//! wheel sinks into the soil under the vehicle's weight (positive, less than the tire radius), a stiffer soil
//! (larger Bekker Kφ) lets the wheels sink less, and no sinkage channel exists on rigid terrain.

mod common;
use common::*;

fn drive(terrain: &[(&str, Value)]) -> Project {
    let mut bld = B::new("HMMWV on soil", "");
    let v = bld.add("vehicle_wheeled", "HMMWV", 360.0, 200.0, &[("model", ch("HMMWV (full)")), ("tire", ch("Rigid")), ("init_pos", v3(-5.0, 0.0, 0.8))]);
    let t = bld.add("vehicle_terrain", "Soil", 200.0, 380.0, terrain);
    let d = bld.add("vehicle_driver", "Driver", 520.0, 380.0, &[("throttle", f(FnSpec::Const { v: 0.0 }))]);
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");
    let s = &mut bld.p.study;
    s.t_end = 1.5;
    s.dt = 2e-3;
    s.out_dt = 0.05;
    s.solver_qr = true;
    bld.p
}

#[test]
fn vehicle_scm_sinkage() {
    if std::env::var("OMP_SKIP_SLOW").is_ok() {
        return;
    }
    let soil = |kphi: f64| [("type", ch("SCM deformable soil")), ("length", n(20.0)), ("width", n(6.0)), ("resolution", n(0.08)), ("kphi", n(kphi))];
    let mut mean = vec![];
    for kphi in [0.2e6, 2e6] {
        let r = run(&drive(&soil(kphi)), 0);
        let mut sum = 0.0;
        for w in ["wheel 1L", "wheel 1R", "wheel 2L", "wheel 2R"] {
            let s = *channel(&r, "Soil", &format!("{w} soil sinkage")).last().unwrap();
            assert!(s > 1e-4 && s < 0.47, "kphi {kphi}: {w} sinkage {s} m");
            sum += s;
        }
        mean.push(sum / 4.0);
    }
    assert!(mean[1] < mean[0], "a stiffer soil sinks less: {mean:?}");

    // rigid terrain: no sinkage channels
    let r = run(&drive(&[("type", ch("Rigid box patch")), ("length", n(40.0)), ("width", n(10.0))]), 0);
    assert!(!r.channels.iter().any(|c| c.name.contains("soil sinkage")));
}

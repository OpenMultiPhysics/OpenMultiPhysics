//! Mirrors Chrono's btest_MCORE_settling: layers of spheres (r = 2 cm, ρ = 2000 kg/m³, SMC
//! contact) settle in a fixed bin on Chrono::Multicore (ChSystemMulticoreSMC). The bed comes to
//! rest without spheres escaping or sinking through the floor, and its height agrees with the
//! same model on the standard ChSystemSMC.

use crate::common::*;
use omp::model::MulticoreMode;

fn bed(mode: MulticoreMode) -> Project {
    let mut bld = B::new("settling", "");
    let bed = bld.add(
        "granular",
        "Bed",
        100.0,
        100.0,
        &[
            ("radius", n(0.02)),
            ("layers", i(6)),
            ("density", n(2000.0)),
            ("friction", n(0.4)),
            ("restitution", n(0.1)),
            ("young", n(2e6)),
        ],
    );
    bld.set_geom(bed, box_asset("GranularBox", [0.0, 0.0, 0.2], [0.2, 0.2, 0.4], [0.0; 3]));
    let mut p = bld.p;
    p.study.t_end = 1.0;
    p.study.dt = 2e-4;
    p.study.out_dt = 0.01;
    p.study.multicore = mode;
    p
}

#[test]
fn multicore_settling() {
    if !omp::chrono::multicore_available() {
        if matches!(std::env::var("OMP_REQUIRE_MULTICORE").as_deref(), Ok("1") | Ok("true") | Ok("TRUE")) {
            panic!("OMP_REQUIRE_MULTICORE is set, but OpenMultiPhysics was built without Chrono::Multicore");
        }
        eprintln!("skipped: Chrono::Multicore unavailable");
        return;
    }
    let p = bed(MulticoreMode::On);
    let n = omp::assemble::multicore_compatible(&p).expect("compatible");
    assert_eq!(n, 4 * 4 * 6);
    assert!(omp::assemble::use_multicore(&p));
    let t0 = Instant::now();
    let r = run(&p, 0);
    let t_mc = t0.elapsed().as_secs_f64();
    assert!(r.log.iter().any(|l| l.contains("Chrono::Multicore")), "{:?}", r.log);
    let h_mc = last(&r, "Bed", "bed mean height");
    let vmax = last(&r, "Bed", "max. speed");
    let zmin_top = last(&r, "Bed", "bed max. height");
    // spheres rest on the floor (z ≥ r) and inside the initial column height
    assert!(h_mc > 0.02 && zmin_top < 0.4, "bed height {h_mc}, top {zmin_top}");
    let vmean = last(&r, "Bed", "mean speed");
    assert!(vmean < 0.01 && vmax < 0.1, "still moving: mean {vmean} m/s, max {vmax} m/s");
    // the same bed on the standard (Bullet + direct solver) system
    let t1 = Instant::now();
    let rs = run(&bed(MulticoreMode::Off), 0);
    let t_std = t1.elapsed().as_secs_f64();
    let h_std = last(&rs, "Bed", "bed mean height");
    assert!((h_mc - h_std).abs() < 0.05 * h_std, "multicore bed height {h_mc} vs standard {h_std}");
    eprintln!("bed height: multicore {h_mc:.4} m ({t_mc:.2} s), standard {h_std:.4} m ({t_std:.2} s)");
}

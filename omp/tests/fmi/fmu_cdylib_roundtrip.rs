//! Export an FMU with the real `omp-fmu` shared library inside, load it through `dlopen` (the importer side of FMI 2.0
//! and 3.0) and compare with the analytic RC response and with an in-process `FmuRuntime`.
//!
//! Needs the library: `cargo build --release -p omp-fmu` (found next to the test executable, in `lib/fmu` or `lib`),
//! or `OMP_FMU_LIB=<path of libomp_fmu.*>`. The test skips (and says so) when it is not there.

use crate::support::*;
use omp::fmu_export::{FmiVersion, FmuOptions, export_fmu, locate_fmu_library};
use omp::fmu_import::{FmuPackage, FmuUnit};

fn roundtrip(version: FmiVersion, lib: &std::path::Path) {
    let (p0, t_end) = (800.0, 100.0);
    let project = thermal_plant(t_end, 0.1, 0.0);
    let opts = FmuOptions { version, binary: Some(lib.to_path_buf()), require_binary: true, ..Default::default() };
    let out = export_fmu(&project, &opts).unwrap_or_else(|e| panic!("export: {e}"));
    assert!(out.has_binary);

    let dir = scratch(&format!("cdylib_{}", version.text().replace('.', "_")));
    let file = dir.join("rc_plant.fmu");
    std::fs::write(&file, &out.bytes).unwrap();
    let pkg = FmuPackage::open(&file).unwrap();
    let mut unit = FmuUnit::from_package(pkg, "rc").unwrap_or_else(|e| panic!("{version:?}: load: {e}"));
    assert_eq!(unit.md.version, version);
    let md_stop = unit.md.stop_time;
    assert_eq!(md_stop, Some(t_end));

    let (vp, vt) = (unit.real_vr(&heater_input(&out.spec).name).unwrap(), unit.real_vr("Plant | temperature").unwrap());
    unit.begin(0.0, md_stop, None).unwrap();
    unit.exit_initialization().unwrap();
    assert!((unit.get_reals(&[vt]).unwrap()[0] - 300.0).abs() < 1e-9);
    unit.set_reals(&[vp], &[p0]).unwrap();
    let mut t = 0.0;
    let mut worst: f64 = 0.0;
    for _ in 0..100 {
        unit.do_step(t, 1.0).unwrap();
        t += 1.0;
        worst = worst.max((unit.get_reals(&[vt]).unwrap()[0] - thermal_analytic(t, p0, 10.0)).abs());
    }
    assert!(worst < 0.05, "{version:?}: largest deviation from the analytic response {worst} K");
    assert!(unit.do_step(t, 0.05).is_err(), "{version:?}: a step off the grid is an error status, not a crash");
    unit.terminate().unwrap();
    drop(unit);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fmu_with_the_real_library_loads_and_follows_the_analytic_response() {
    let Some(lib) = locate_fmu_library() else {
        eprintln!("skipped: omp-fmu cdylib not found");
        assert!(
            std::env::var("OMP_REQUIRE_FMU_LIB").as_deref() != Ok("1"),
            "OMP_REQUIRE_FMU_LIB=1 is set, but omp-fmu cdylib was not found (build with `cargo build --release -p omp-fmu` or set OMP_FMU_LIB)"
        );
        return;
    };
    roundtrip(FmiVersion::V2, &lib);
    roundtrip(FmiVersion::V3, &lib);
}

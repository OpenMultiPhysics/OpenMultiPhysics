//! Validates registration and structural/physics validity (0 errors, 0 unexpected warnings)
//! of the 9 new continuum & multiphysics vertical example models.

const NEW_DEMO_IDS: &[&str] = &[
    "rf_wr90_waveguide_pml_sparams",
    "simp_topopt_mbb_bracket",
    "fvm_naca_rpi_rve_benchmark",
    "lidar_telescope_stop_athermalization",
    "pneumatic_soft_gripper_bending",
    "nitinol_stent_pulsatile_fsi",
    "crash_tube_johnson_cook_taylor",
    "scroll_compressor_pv_leakage_map",
    "aeroelastic_wing_flutter_vg",
];

#[test]
fn new_vertical_demos_build_and_validate_cleanly() {
    let all = omp::demos::demos();
    for &id in NEW_DEMO_IDS {
        let demo = all
            .iter()
            .find(|d| d.id == id)
            .unwrap_or_else(|| panic!("demo '{id}' is not registered in omp::demos::demos()"));
        let p = (demo.build)();
        assert!(p.description.trim().len() >= 30, "{id}: description too short");

        let issues = omp::subassembly::validate(&p);
        let errs: Vec<String> = issues
            .iter()
            .filter(|i| i.error)
            .map(|i| i.text(&p))
            .collect();
        assert!(errs.is_empty(), "{id}: validation errors: {errs:?}");

        let warns: Vec<String> = issues
            .iter()
            .filter(|i| !i.error)
            .map(|i| i.text(&p))
            .filter(|t| {
                !t.contains("no compute device found")
                    && !t.contains("omp-lbm CFD helper")
                    && !t.contains("multithreaded direct solver")
            })
            .collect();
        assert!(warns.is_empty(), "{id}: unexpected validation warnings: {warns:?}");
    }
}

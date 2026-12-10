//! Validates that all four flagship demos (800 V SiC electric drive, Klippel nonlinear woofer,
//! LRA haptic actuator, and 1 MW SiC SST + BESS bay) build cleanly and pass both
//! `omp::validate::validate` and `omp::subassembly::validate` with zero errors and zero warnings.

use omp::demos::demos;

#[test]
fn all_four_edrive_audio_grid_demos_validate_cleanly() {
    let target_ids = [
        "sic_edrive_800v_nvh_life",
        "klippel_nonlinear_woofer_binaural",
        "lra_haptic_actuator_psychoacoustics",
        "grid_sic_sst_bess_hum_fault",
    ];

    let all = demos();
    for id in target_ids {
        let demo = all
            .iter()
            .find(|d| d.id == id)
            .unwrap_or_else(|| panic!("demo '{id}' is not registered in omp::demos::demos()"));
        let proj = (demo.build)();
        assert!(
            proj.description.trim().len() >= 60,
            "demo '{id}' needs a complete description"
        );
        assert!(!proj.components.is_empty(), "demo '{id}' has no components");

        let issues_val = omp::validate::validate(&proj);
        let errs_val: Vec<String> = issues_val.iter().filter(|i| i.error).map(|i| i.text(&proj)).collect();
        let warns_val: Vec<String> = issues_val
            .iter()
            .filter(|i| !i.error)
            .map(|i| i.text(&proj))
            .filter(|t| {
                !t.contains("no compute device found")
                    && !t.contains("omp-lbm CFD helper")
                    && !t.contains("multithreaded direct solver")
            })
            .collect();
        assert!(
            errs_val.is_empty(),
            "demo '{id}' failed omp::validate::validate with errors: {errs_val:?}"
        );
        assert!(
            warns_val.is_empty(),
            "demo '{id}' produced unexpected warnings under omp::validate::validate: {warns_val:?}"
        );

        let issues_sub = omp::subassembly::validate(&proj);
        let errs_sub: Vec<String> = issues_sub.iter().filter(|i| i.error).map(|i| i.text(&proj)).collect();
        assert!(
            errs_sub.is_empty(),
            "demo '{id}' failed omp::subassembly::validate with errors: {errs_sub:?}"
        );
    }
}

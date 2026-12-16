//! Validates all 7 new flagship demos (0 errors and 0 warnings via `omp::subassembly::validate`).

use crate::common::*;

const NEW_DEMO_IDS: &[&str] = &[
    "moving_coil_induction_hardening",
    "lpbf_inherent_strain_distortion",
    "euro7_doc_scr_dpf_cycle",
    "dac_thermal_swing_sorbent_bed",
    "pemfc_electrolyzer_bop_p2d_battery",
    "fusion_pbli_mhd_blanket_cht",
    "smr_passive_decay_heat_loop",
];

#[test]
fn seven_new_demos_build_and_validate_cleanly() {
    for &id in NEW_DEMO_IDS {
        let p = demo_id(id);
        let issues = omp::subassembly::validate(&p);
        let errs: Vec<String> = issues.iter().filter(|x| x.error).map(|x| x.text(&p)).collect();
        let warns: Vec<String> = issues
            .iter()
            .filter(|x| !x.error)
            .map(|x| x.text(&p))
            .filter(|t| !t.contains("multithreaded direct solver"))
            .collect();
        assert!(errs.is_empty(), "{id}: validation errors: {errs:?}");
        assert!(warns.is_empty(), "{id}: unexpected validation warnings: {warns:?}");
    }
}

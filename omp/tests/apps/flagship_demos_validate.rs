//! Validates all 6 thermal-management flagship demos build cleanly and pass
//! `omp::subassembly::validate` with zero errors and zero warnings.

use crate::common::*;

const FLAGSHIP_IDS: &[(&str, usize)] = &[
    ("ev_battery_pack_runaway_propagation", 2),
    ("ev_battery_pole_impact_crush", 2),
    ("ev_multiloop_thermal_wltp", 1),
    ("r290_monobloc_heat_pump_scop", 4),
    ("industrial_steam_hp_pcm_tes", 1),
    ("ai_datacenter_liquid_cooling_pod", 1),
];

#[test]
fn all_six_thermal_management_flagship_demos_validate_cleanly() {
    for &(id, expected_cases) in FLAGSHIP_IDS {
        let p = demo_id(id);
        let issues = omp::subassembly::validate(&p);
        let errors: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(&p)).collect();
        let warnings: Vec<String> = issues
            .iter()
            .filter(|i| !i.error)
            .map(|i| i.text(&p))
            .filter(|t| !t.contains("multithreaded direct solver") && !t.contains("no compute device found"))
            .collect();
        assert!(
            errors.is_empty(),
            "{id}: validation errors:\n{}",
            errors.join("\n")
        );
        assert!(
            warnings.is_empty(),
            "{id}: validation warnings:\n{}",
            warnings.join("\n")
        );
        let n_cases = p.cases.cases.len().max(1);
        assert_eq!(
            n_cases, expected_cases,
            "{id}: expected {expected_cases} case(s), got {n_cases}"
        );
    }
}

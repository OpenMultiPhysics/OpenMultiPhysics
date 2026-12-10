//! Validation & layout quality checks across all 8 new multiphysics demos spanning
//! aeroacoustics/cryo, biomedical, excavation, actuator/wind WEC, and floating marine BEM.

use omp::demos;
use omp::layout_flow::quality;
use omp::model::Project;
use omp::subassembly;

fn check_demo(name: &str, p: &Project) {
    assert!(!p.name.is_empty() && !p.name.ends_with('.'), "{name}: invalid demo title '{}'", p.name);
    assert!(!p.components.is_empty(), "{name}: empty component list");

    let issues = subassembly::validate(p);
    let skip_sensor_warn = omp::chrono::sensor_available() == 0;
    let errors: Vec<String> = issues
        .iter()
        .filter(|i| i.error)
        .map(|i| i.text(p))
        .filter(|m| !(skip_sensor_warn && m.contains("Chrono::Sensor")))
        .collect();
    assert!(errors.is_empty(), "{name} validation errors: {errors:?}");

    let warnings: Vec<String> = issues
        .iter()
        .filter(|i| !i.error)
        .map(|i| i.text(p))
        .filter(|t| !t.contains("no compute device found") && !t.contains("multithreaded direct solver"))
        .collect();
    assert!(warnings.is_empty(), "{name} validation warnings: {warnings:?}");

    let q = quality(p);
    assert_eq!(q.overlap, 0, "{name}: model map has overlapping components (q={q:?})");
}

#[test]
fn all_eight_vertical_demos_build_and_validate_cleanly() {
    let all = demos::demos();
    for id in [
        "cryo_slosh_tvc_nozzle_3d",
        "quad_evtol_aero_acoustics_epnl",
        "pharma_bioreactor_mixing_cht",
        "microfluidic_dep_cell_sorter_bioheat",
        "electric_wheel_loader_dig_cycle",
        "humanoid_leg_actuator_codesign",
        "wind_gearbox_grid_fault_wec",
        "fowt_15mw_bem_tdpf_moorings",
    ] {
        let d = all.iter().find(|d| d.id == id).unwrap_or_else(|| panic!("demo {id} not registered"));
        let p = (d.build)();
        check_demo(id, &p);
    }
}

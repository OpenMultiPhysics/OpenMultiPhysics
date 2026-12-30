//! The names of the tools are a stable contract: scripts, prompts, saved agent traces and the permission lists of the
//! clients refer to them. This test pins the sorted list of the registered tool names.
//!
//! When a tool is added, renamed or removed on purpose, update `PINNED` in this file in the same change (and keep an
//! alias in `canonical_tool_name` when a name that clients may already use goes away). A failure here that nobody
//! asked for means a tool was lost or renamed by accident.

use omp::mcp::tools::tool_defs;
use std::collections::BTreeSet;

/// The registered tools, sorted by name.
const PINNED: [&str; 168] = [
    "add_case",
    "add_component",
    "add_geometry_feature",
    "add_subassembly_instance",
    "analyze_psychoacoustics",
    "apply_design",
    "apply_inverse",
    "arrange_layout",
    "assimilate_data",
    "attest_model",
    "bind_component_geometry",
    "cad_add_feature",
    "cad_asset_physics_report",
    "cad_assign_material",
    "cad_brep_batch",
    "cad_brep_command",
    "cad_brep_help",
    "cad_brep_measure",
    "cad_brep_skill",
    "cad_brep_topology",
    "cad_connect_ports",
    "cad_convert_to_model",
    "cad_create_sketch",
    "cad_define_joint",
    "cad_delete_feature",
    "cad_detect_contacts_and_mates",
    "cad_edit_feature",
    "cad_export",
    "cad_expose_parameter",
    "cad_get_assembly",
    "cad_import_assembly",
    "cad_insert_parametric_asset",
    "cad_list_assemblies",
    "cad_list_kit_assets",
    "cad_measure_interference",
    "cad_migrate_assembly_joints",
    "cad_prep",
    "cad_route_cable",
    "cad_set_instance_transform",
    "cad_set_physics_role",
    "cad_sketch_constraint",
    "calibrate_model",
    "check_implicit_dfm",
    "close_session",
    "connect",
    "create_geometry",
    "create_subassembly",
    "define_geometry_interface",
    "define_implicit_geometry",
    "define_inverse",
    "define_monte_carlo",
    "define_optimization",
    "define_random_field",
    "delete_geometry",
    "delete_subassembly",
    "describe_component",
    "diff_cases",
    "diff_models",
    "disconnect",
    "drive_cycle",
    "duplicate_geometry",
    "efficiency_map",
    "ensure_stdcell",
    "enter_subassembly",
    "evaluate_pcb",
    "exit_subassembly",
    "explain_kpi",
    "explode_subassembly",
    "export_fmu",
    "export_implicit_cad",
    "export_pcb_changes",
    "export_results",
    "export_rom",
    "expose_param",
    "expose_port",
    "fatigue_analysis",
    "field_calculator",
    "get_component",
    "get_design_space_summary",
    "get_geometry",
    "get_mag_field_summary",
    "get_mag_regions",
    "get_results",
    "import_daq",
    "import_geometry",
    "import_pcb",
    "import_robot",
    "inspect_geometry_topology",
    "job_cancel",
    "job_result",
    "job_status",
    "list_components",
    "list_examples",
    "list_geometries",
    "list_sessions",
    "list_subassemblies",
    "load_example",
    "load_subassembly",
    "manage_materials",
    "manage_scripts",
    "manage_tables",
    "map_field",
    "mesh_geometry",
    "model_summary",
    "move_component",
    "new_model",
    "open_model",
    "open_session",
    "optimize_pcb",
    "pcb_kpis",
    "pcb_to_thermal_model",
    "pkg_install",
    "pkg_search",
    "plc_inspect_io",
    "plc_set_program",
    "plc_validate_interlocks",
    "post_structural",
    "predict_pino",
    "predict_rom",
    "probe_line",
    "promote_and_verify",
    "promote_topopt_result",
    "remove_case",
    "remove_case_param",
    "remove_component",
    "rename_component",
    "rename_geometry",
    "render_animation",
    "render_report",
    "render_view",
    "review_pcb",
    "rom_compile",
    "run_doe",
    "run_inverse",
    "run_monte_carlo",
    "run_mop",
    "run_on_workers",
    "run_optimization",
    "run_reliability",
    "run_scorecard",
    "run_study",
    "run_topopt_workflow",
    "save_model",
    "save_rom",
    "save_subassembly",
    "screen_surrogate",
    "set_case_param",
    "set_connection_points",
    "set_mag_regions",
    "set_model_info",
    "set_param",
    "set_params",
    "set_study",
    "synthesize_from_spec",
    "trace_export",
    "trace_get",
    "trace_log",
    "trace_plan",
    "trace_search",
    "train_field_rom",
    "train_pino",
    "train_rom",
    "train_surrogate",
    "unexpose",
    "update_case",
    "validate_model",
    "validate_spec",
    "vortex_cores",
];

#[test]
fn registered_tool_names_equal_the_pinned_list() {
    let registered: Vec<&str> = {
        let mut v: Vec<&str> = tool_defs().iter().map(|d| d.name).collect();
        v.sort_unstable();
        v
    };
    let pinned: Vec<&str> = PINNED.to_vec();
    assert!(pinned.windows(2).all(|w| w[0] < w[1]), "PINNED must be sorted and free of duplicates");
    if registered != pinned {
        let reg: BTreeSet<&str> = registered.iter().copied().collect();
        let pin: BTreeSet<&str> = pinned.iter().copied().collect();
        let added: Vec<&&str> = reg.difference(&pin).collect();
        let removed: Vec<&&str> = pin.difference(&reg).collect();
        panic!(
            "The tool names are a stable contract. The registry and the list pinned in this test differ.\n  \
             added (registered, not pinned): {added:?}\n  removed (pinned, not registered): {removed:?}\n\
             If a tool was added, renamed or removed on purpose, update PINNED in omp/tests/core/mcp_tool_names_are_stable.rs \
             deliberately (and keep the old name working as an alias of the new one). Otherwise restore the tool."
        );
    }
}

#[test]
fn every_tool_has_a_description_and_an_object_schema() {
    for d in tool_defs() {
        assert!(!d.description.trim().is_empty(), "{} has no description", d.name);
        assert_eq!(d.schema["type"], "object", "{}: the input schema must be an object schema", d.name);
        assert!(
            d.name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'),
            "{}: tool names use lower-case letters, digits and underscores",
            d.name
        );
    }
}

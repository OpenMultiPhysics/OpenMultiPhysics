//! Model validation, serialization, migration, subassemblies and MCP tooling integration tests.

#[path = "../common/mod.rs"]
mod common;

mod a1_post_gltf_recorder_and_psycho;
mod agent_trace;
mod audit_checkpoint_periodic;
mod audit_param_vector_direction;
mod base64_roundtrip;
mod c1_sensor_and_fmi_capabilities;
mod component_material_and_table_links;
mod connection_interface_choice;
mod describe_component_new_kinds_channels;
mod docs_cross_references_and_equation_labels;
mod geom_mcp_tools;
mod hdf5_vtk_diff_scorecard;
mod json_roundtrip;
mod legacy_models_migrate;
mod library_kinds_are_documented;
mod material_library_api;
mod materials_tables_and_format4;
mod mcp_tools;
mod migrate_renamed_inputs;
mod model_check_circuit_keeps_harmonic_load_warning;
mod model_check_connection_issues_name_both_ends;
mod model_check_hints_say_how_to_fix;
mod model_check_unknown_attribute_suggestion;
mod numerical_artifact_warnings;
mod p0_soundness_and_perf_regressions;
mod package_materials_in_global_library;
mod physics_short_labels;
mod save_and_open_with_results;
mod scientific_notation_input;
mod sens_radar_validation;
mod spec_synthesis;
mod subassembly_flat_matches_hand_flat;
mod subassembly_flatten_layout_positions;
mod subassembly_migrate_old_file;
mod subassembly_nested_instances;
mod subassembly_save_load_roundtrip;
mod time_step_limits;
mod usercode_custom_htc_reproduces_dittus_boelter;
mod usercode_native_plugin_matches_wasm;
mod usercode_property_law_in_material;
mod usercode_sandbox_rejects_imports_and_oversize_memory;
mod validation_new_kinds_report_errors;
mod validation_refuses_bad_connections;

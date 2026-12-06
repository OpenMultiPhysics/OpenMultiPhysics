//! Model validation, serialization, migration, subassemblies and MCP tooling integration tests.

#[path = "../common/mod.rs"]
mod common;

mod base64_roundtrip;
mod connection_interface_choice;
mod geom_mcp_tools;
mod json_roundtrip;
mod legacy_models_migrate;
mod mcp_tools;
mod migrate_renamed_inputs;
mod model_check_circuit_keeps_harmonic_load_warning;
mod model_check_connection_issues_name_both_ends;
mod model_check_hints_say_how_to_fix;
mod model_check_unknown_attribute_suggestion;
mod numerical_artifact_warnings;
mod save_and_open_with_results;
mod scientific_notation_input;
mod subassembly_flat_matches_hand_flat;
mod subassembly_flatten_layout_positions;
mod subassembly_migrate_old_file;
mod subassembly_nested_instances;
mod subassembly_save_load_roundtrip;
mod time_step_limits;
mod validation_refuses_bad_connections;

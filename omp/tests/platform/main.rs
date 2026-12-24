//! Platform tests: the `omp-worker` daemon and its pool client, signed evidence packs (`omp-cli attest`) and the
//! package registry (`omp-cli pkg`).

#[path = "../common/mod.rs"]
mod common;

mod attest_check_and_tamper;
mod capabilities_report_schema_is_stable;
mod cli_binary;
mod cli_binary_errors;
mod cli_binary_help_and_list_flags;
mod cli_binary_run_show_errors;
mod cli_run_save_failure;
mod cli_support;
mod cluster_slurm_script;
mod conformance_report_schema_is_stable;
mod pkg_publish_install_resolve;
mod server_command_line;
mod server_rest_loopback;
mod worker_command_line;
mod worker_queue_cancel;
mod worker_round_trip;

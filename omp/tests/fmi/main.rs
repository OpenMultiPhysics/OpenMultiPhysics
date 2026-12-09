//! FMI 2.0 / 3.0 Co-Simulation FMU export and import (`omp::fmu_export`, `omp::fmu_import`, the `ctl_fmu` block).
//!
//! Everything but `fmu_cdylib_roundtrip` runs in-process, without the `omp-fmu` shared library. That test needs the
//! library (`cargo build --release -p omp-fmu`, or `OMP_FMU_LIB=<path of libomp_fmu.*>`) and skips without it.

#[path = "../common/mod.rs"]
mod common;
mod support;

mod ctl_fmu_actuator_lag_demo_matches_analytic;
mod ctl_fmu_builtin_lag_matches_analytic;
mod ctl_fmu_string_parameter_switches_variant;
mod fmi2_api_mock_marshalling;
mod fmi2_model_description_schema;
mod fmi3_model_description_fields;
mod fmu_cdylib_roundtrip;
mod fmu_export_runtime_matches_analytic;
mod fmu_export_selects_interface;
mod fmu_zip_roundtrip_and_layout;

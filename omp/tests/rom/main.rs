//! Model-order reduction (POD, DMD, operator inference, field ROMs, exports) and data assimilation
//! (Kalman, EnKF / ETKF, UKF) validation tests.

#[path = "../common/mod.rs"]
mod common;

mod assim_enkf_ukf_match_kalman;
mod assim_stream_config;
mod assim_ukf_pendulum;
mod options_rom;
mod rom_dmd_linear_eigenvalues;
mod rom_export_c99_onnx_block;
mod rom_field_parametric;
mod rom_opinf_operator_recovery;
mod rom_pino_operator;
mod rom_pod_heat_truncation;
mod rom_shaft_interface_energy;
mod rom_stability_and_embedded_block;
mod rom_thermal_interface_wall;
mod ctl_rom_closed_loop_plant_tracking;

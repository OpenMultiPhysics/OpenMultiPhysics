//! Magnetics (0D reluctance, 2D planar/axisymmetric FEM, 3D scalar/edge FEM, coupled electro-mechanical-thermal) integration tests.

#[path = "../common/mod.rs"]
mod common;

mod mag_biot_savart_solenoid;
mod mag_coaxial_inductance;
mod mag_coupled_rl_solenoid_thermal;
mod mag_edge_cg_ams_matches_direct;
mod mag_field_summary_mcp;
mod mag_maxwell_stress_virtual_work;
mod mag_nonlinear_bh_saturation;
mod mag_pm_halbach_dipole;
mod mag_skin_depth_eddy;
mod mag_wire_vector_potential_probe;

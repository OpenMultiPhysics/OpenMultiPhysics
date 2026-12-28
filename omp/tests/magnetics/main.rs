//! Magnetics (0D reluctance, 2D planar/axisymmetric FEM, 3D scalar/edge FEM, coupled electro-mechanical-thermal) integration tests.

#[path = "../common/mod.rs"]
mod common;
#[path = "../common/component_support.rs"]
mod support;
mod options_mag_domain;

mod coaxial_loops_mutual_and_force;
mod edge3d_voltage_forced_coils;
mod mag_armature_spring_force_balance;
mod mag_axi_eddy_loss_heat_balance;
mod mag_biot_savart_solenoid;
mod mag_coaxial_inductance;
mod mag_coaxial_inductance_convergence;
mod mag_core_loss_heat_eddy;
mod mag_core_loss_steinmetz_hysteresis_transient;
mod mag_coupled_rl_solenoid_thermal;
mod mag_edge_3d_eddy_loss_heat_balance;
mod mag_edge_cg_ams_matches_direct;
mod mag_fe_deformation_stiffness;
mod mag_fe_winding_circuit_rl_transient;
mod mag_field_probe_signal_regulation;
mod mag_field_summary_mcp;
mod mag_flux_probe_signal_regulation;
mod mag_free_housing_angular_momentum;
mod mag_free_housing_open_stator_warning;
mod mag_free_stator_shaft_angular_momentum;
mod mag_magnet_temperature_field_scaling;
mod mag_magnetostriction_dowell_sscb;
mod mag_maxwell_stress_virtual_work;
mod mag_model_checks;
mod mag_nodal_loads_sum_to_wrench;
mod mag_nonlinear_bh_saturation;
mod mag_pm_halbach_dipole;
mod mag_pm_surface_poles_air_gap_ring_circuit;
mod mag_pm_temperature_operating_point;
mod mag_reluctance_plunger_body_force;
mod mag_reluctance_rotary_shaft_torque;
mod mag_review_fixes;
mod mag_skin_depth_eddy;
mod mag_solenoid_housing_momentum;
mod mag_solenoid_pull_in_rl_rise_and_closing_time;
mod mag_templates_ornl_prius;
mod mag_winding_circuit_rl_transient;
mod mag_winding_heat_copper_loss;
mod mag_winding_heat_fe_copper_loss;
mod mag_wire_vector_potential_probe;
mod magnetics_options_and_sliding_band;
mod mhd_hartmann_shercliff_hunt;
mod rf_waveguide_pml_fabry_perot;
mod sliding_band_kernel_checks;
mod team_13_nonlinear_plates;
mod team_20_force;
mod team_24_30_rotating;
mod team_7_eddy_hole;

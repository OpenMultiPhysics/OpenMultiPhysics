//! Valvetrain kinematics, cams and valve timing integration tests.

#[path = "../common/mod.rs"]
mod common;

mod options_valvetrain;
mod valvetrain_cam_energy_dt_convergence;
mod valvetrain_cam_power_balance;
mod valvetrain_cam_profile_families;
mod valvetrain_cam_work_is_spring_energy;
mod valvetrain_camless_actuator_crankshaft_timing;
mod valvetrain_camless_actuator_force;
mod valvetrain_cylinder_pressure_load;
mod valvetrain_desmodromic_closing;
mod valvetrain_engine_valve_timing;
mod valvetrain_gas_force_on_valve_spring;
mod valvetrain_hydraulic_lost_motion;
mod valvetrain_ohv_float_speed;
mod valvetrain_pushrod_stiffness_buckling;
mod valvetrain_rocker_ratio_quasistatic;
mod valvetrain_valve_flow_area_vs_lift;
mod valvetrain_viz_camless_valve;
mod valvetrain_viz_frame_values;
mod valvetrain_viz_placement_bounds;
mod valvetrain_viz_visual_assembly;

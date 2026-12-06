//! Valvetrain kinematics, cams and valve timing integration tests.

#[path = "../common/mod.rs"]
mod common;

mod valvetrain_cam_power_balance;
mod valvetrain_cam_profile_families;
mod valvetrain_cam_torque_flywheel_energy;
mod valvetrain_cam_work_is_spring_energy;
mod valvetrain_camless_actuator_force;
mod valvetrain_desmodromic_closing;
mod valvetrain_engine_valve_timing;
mod valvetrain_gas_force_on_valve_spring;
mod valvetrain_hydraulic_lost_motion;
mod valvetrain_ohv_float_speed;
mod valvetrain_pushrod_stiffness_buckling;
mod valvetrain_rocker_ratio_quasistatic;

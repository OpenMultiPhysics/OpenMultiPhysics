//! Rigid-body mechanics, joints, shafts, gears, bushings, springs and hydraulics integration tests.

#[path = "../common/mod.rs"]
mod common;

mod belt_pulley_ratio;
mod brake_stopping_time;
mod bushing_damping_decay;
mod bushing_mate_twist_torque;
mod bushing_static_deflection;
mod cardan_joint_speed;
mod clearance_joint_concentric_start;
mod compound_pendulum_period;
mod damped_oscillator;
mod ellipsoid_mass_inertia;
mod fourbar_grashof_limits;
mod free_fall_kinematics;
mod freewheel_one_way;
mod frequency_response_sdof;
mod gear_pair_kinematics;
mod gear_pulley_rotated_body_b;
mod geared_two_inertia_modes;
mod heavy_top_precession;
mod hht_pendulum_constraint_reaction;
mod housing_reaction_angular_momentum;
mod hydraulic_cylinder_hold;
mod joint_auto_location;
mod joint_constraint_violation;
mod joint_limits;
mod linear_motor_axis;
mod mesh_body_local_force;
mod pendulum_chain;
mod planetary_reduction;
mod prescribed_motion_world_axes;
mod rack_pinion_kinematics;
mod screw_joint_lead;
mod slider_crank_kinematics;
mod spring_energy_conservation;
mod spring_mass_cases_have_expected_periods;
mod spring_static_modal;
mod torque_free_precession;
mod torsion_spring_phase_vi;
mod torsional_damper_decay;
mod torsional_modes_match_eigenvalues;
mod vi_solver_joint_chain;

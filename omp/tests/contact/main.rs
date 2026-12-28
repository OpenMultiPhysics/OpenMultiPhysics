//! Rigid-body contact, collision, friction and Chrono::Multicore integration tests.

#[path = "../common/mod.rs"]
mod common;

mod bouncing_balls_rebound_peaks;
mod collision_envelope_applied;
mod collision_margin_automatic;
mod collision_restitution;
mod collision_segment_seams;
mod contact_statistics;
mod cube_tipping_force;
mod ellipsoid_floor_contact;
mod ellipsoid_multicore_contact;
mod ellipsoid_pair_contact;
mod friction_sliding_to_rolling_smc;
mod hertz_static_indentation;
mod incline_stick_slip;
mod mixer_nsc;
mod multicore_settling;
mod nsc_stack_floor_force_iteration_cap;
mod options_terrain;
mod rolling_sphere;
mod sliding_block_friction;
mod sliding_to_rolling;
mod smc_plain_coulomb_incline;
mod smc_restitution_flores;
mod smc_restitution_hooke_hertz;
mod smc_rolling_sphere_implicit_energy;
mod smc_trimesh_rest_contact_force;
mod rolling_friction_sphere_decel;
mod welded_mobile_collision;

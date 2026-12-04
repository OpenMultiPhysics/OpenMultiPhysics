//! CFD (FluidX3D) and fluid-structure interaction integration tests.

#[path = "../common/mod.rs"]
mod common;

mod cfd_actuator_disk_momentum;
mod cfd_added_mass_warning;
mod cfd_buoyancy_still_water;
mod cfd_conduction_shape_factor;
mod cfd_cylinder_strouhal;
mod cfd_enclosed_fluid_momentum_conservation;
mod cfd_enclosed_fluid_neutral_cylinder;
mod cfd_free_decay_added_mass;
mod cfd_motor_drives_rotor;
mod cfd_moving_bodies_shared_marker_cells;
mod cfd_moving_body_adiabatic_heat_pool;
mod cfd_moving_body_mass_conservation;
mod cfd_moving_body_wall_intact;
mod cfd_moving_vs_fixed_cylinder;
mod cfd_natural_convection;
mod cfd_reaction_competing_fuels;
mod cfd_reaction_plug_flow;
mod cfd_rotor_noise_gutin;
mod cfd_rotor_wbm_tones;
mod cfd_rotor_yaw_reaction;
mod cfd_species_danckwerts_inflow;
mod cfd_species_inlet_balance;
mod cfd_sphere_stokes_drag;
mod cfd_strong_coupling_light_cylinder;
mod cfd_strong_coupling_matches_staggered;
mod cfd_viv_lock_in;

//! Particle and continuum solver accuracy tests: SPH fluids, MPM, VBD deformables and
//! hydroelastic contact, each against a closed form, a conservation law or published experiment.

#[path = "../common/mod.rs"]
mod common;

mod continuum_named_links_and_thermal;
mod continuum_options_coverage;
mod hydroelastic_sphere_on_plane_equilibrium;
mod mpm_colliding_disks;
mod mpm_elastic_column_oedometer;
mod mpm_granular_column_runout;
mod mpm_rigid_body_reaction_momentum;
mod mpm_sliding_block_coulomb_dissipation;
mod sph_archimedes_buoyancy_force;
mod sph_dam_break_front_martin_moyce;
mod sph_free_floating_barge_stability;
mod sph_hydrostatic_pressure;
mod sph_inlet_mass_flow;
mod sph_sump_heat_balance;
mod vbd_hanging_cable_catenary;
mod vbd_rigid_body_reaction_balance;
mod vbd_soft_column_self_weight;
mod peri_solid_wave_speed_and_impact_momentum;

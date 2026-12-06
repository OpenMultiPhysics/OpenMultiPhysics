//! Acoustics (WBM) and vibro-acoustic radiation integration tests.

#[path = "../common/mod.rs"]
mod common;

mod flexible_radiation_matches_rigid;
mod geom_wbm_cats_eye;
mod loudspeaker_radiated_spl;
mod map_built_wbm_models_match_the_originals;
mod oscillating_sphere_radiation;
mod oscillating_sphere_radiation_scaling;
mod pulsating_sphere_power;
mod pulsating_sphere_power_equals_intensity_flux;
mod pulsating_sphere_spl_spreading;
mod wbm_examples_are_built_from_components;
mod wbm_monopole_source_strength;
mod wbm_output_interval_aliasing_warning;
mod wbm_reciprocity_rigid_sphere;
mod wbm_rotated_body_core_box;

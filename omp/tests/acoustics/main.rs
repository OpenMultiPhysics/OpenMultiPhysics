//! Acoustics (WBM) and vibro-acoustic radiation integration tests.

#[path = "../common/mod.rs"]
mod common;

mod flexible_radiation_matches_rigid;
mod loudspeaker_radiated_spl;
mod map_built_wbm_models_match_the_originals;
mod oscillating_sphere_radiation;
mod pulsating_sphere_power;
mod wbm_examples_are_built_from_components;
mod wbm_output_interval_aliasing_warning;
mod wbm_rotated_body_core_box;

//! Rendering of results (`omp/src/render/`): the software raster of the 3D viewer and its still-image export, the BVH of
//! the path tracer against brute force, and the acceptance checks of the compute path tracer.
//!
//! The export and material features (image sequences, OpenEXR and 16-bit PNG, camera paths, GIF, OIDN, glTF and USD
//! output, material appearances and environments) are tested by the files named after them; the `gpu_*` tests of the
//! materials and the EXR layers read one cached report of `render-check` (see `util::gpu_check_cached`).
//!
//! Most tests need no graphics adapter. The `gpu_*` tests call the checks of `omp-cli render-check` and skip, with a
//! printed note, when no adapter is available (set `OMP_RENDER_REQUIRE_GPU=1` to make that an error). Images and check
//! reports go to `target/tmp/render/`.
//!
//! Open items (ignored tests with their reference, to be filled in when the code exists): tier T1 against T2, and mesh shaders
//! against compute geometry.

#[path = "../common/mod.rs"]
mod common;

mod bvh_refit_contains_moved_primitives;
mod bvh_structure_invariants;
mod bvh_vs_brute_force_triangles;
mod camera_path_orbit_closes_and_keyframes_interpolate;
mod colormap_delta_e2000_published_pairs;
mod env_parse_specs;
mod export_cancel_returns_partial;
mod export_raster_sequence_formats_and_progress;
mod exr_aov_round_trip;
mod ggx_directional_albedo_table;
mod gif_writer_valid_stream;
mod gltf_khr_materials_extensions;
mod gpu_bvh_vs_brute_force;
mod gpu_colormap_delta_e;
mod gpu_crack_watertight;
mod gpu_default_environment_is_the_key_light;
mod gpu_determinism;
mod gpu_emission_radiance;
mod gpu_export_aovs_at_known_pixels;
mod gpu_glass_furnace;
mod gpu_hdri_plane_irradiance;
mod gpu_index_matched_sphere_invisible;
mod gpu_lambert_plane_under_sun;
mod gpu_material_preview_renders;
mod gpu_shadow_catcher_unoccluded_equals_background;
mod gpu_texture_triplanar_lookup;
mod gpu_volume_delta_tracking_matches_analytic;
mod gpu_white_furnace;
mod hdri_importance_sampling_cpu;
mod materials_appearance_serde_back_compat;
mod mesh_shader_vs_compute_geometry;
mod octasphere_watertight_no_leaks;
mod oidn_denoise_when_available;
mod png16_round_trip;
mod projection_orbit_camera_analytic;
mod raster_examples_deterministic_nonblank;
mod raster_mag_helmholtz_3d_legend;
mod raster_pick_buffer_consistency;
mod raster_sphere_silhouette_analytic;
mod raster_still_matches_viewer_pipeline;
mod ray_primitives_closed_form;
mod srgb_transfer_function_reference;
mod tier_agreement_t1_vs_t2;
mod usd_export_structural_check;
mod util;

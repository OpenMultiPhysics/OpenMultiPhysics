//! Structural-Thermal-Optical Performance (STOP) analysis module.
//!
//! Provides sequential 3D geometric ray-tracing through spherical, conic/aspheric,
//! and thermo-elastically deformed surfaces, OSA/ANSI & Noll Zernike wavefront
//! decomposition, and 2D FFT PSF / MTF evaluation with thermal focus optimization.

pub mod fe_bridge;
pub mod mtf;
pub mod post_run;
pub mod raytrace;
pub mod zernike;

pub use fe_bridge::{
    FeSurfaceFrame, StopFeOptions, StopFeReport, StopStageEvaluation, evaluate_stop_from_fe_result,
    evaluate_stop_from_fe_result_with_options, extract_part_nodes_and_displacements, extract_surface_sag_grid_from_fe,
};
pub use mtf::{
    AthermalizationResult, MtfCurve, MtfOptions, MtfResult, athermalize_defocus, compute_mtf, diffraction_limited_mtf,
};
pub use post_run::{
    append_stop_report_to_case, default_cassegrain_telescope_prescription, default_lidar_objective_prescription,
    detect_stop_optics_target, parse_optical_material, parse_optical_system_json, run_stop_post_analysis,
    sample_mtf_at_cpmm,
};
pub use raytrace::{
    FeSagGrid, OpticalMaterial, OpticalSurface, OpticalSystem, PupilSample, PupilTraceResult, Ray, RayTraceRecord,
    SurfaceInteraction, SurfaceShape,
};
pub use zernike::{ZernikeConvention, ZernikeFit, ZernikeMode, eval_zernike, fit_zernike, marechal_strehl};

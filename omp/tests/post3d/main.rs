//! E7a G5 / G2: non-conformal 3D field mapping (supermesh, consistent, RBF), field calculator,
//! Q / lambda-2 vortex identification, probes, clip planes and case differences.

mod case_diff_identical_and_mapped;
mod field_calculator_expressions;
mod mapper_linear_exactness;
mod mapper_surface_flux_conservation;
mod mapper_volume_conservation;
mod probes_and_clip_planes;
mod rbf_interpolation_convergence;
mod thermal_to_structural_workflow;
mod tools_vtu_roundtrip_and_json;
mod util;
mod vortex_criteria_analytic;

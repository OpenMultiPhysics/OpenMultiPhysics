//! General-purpose Implicit & Multi-Physics Topology Optimization Platform (`omp::topopt`).
//!
//! Unifies four complementary topology parametrizations under one cascaded feasibility-first
//! evaluation and optimization pipeline:
//!
//! * **Mode A — Implicit Parametric & Moving Morphable Components / Voids (MMC/MMV):**
//!   low-to-medium dimensional ($d = 5\text{–}60$) smooth implicit SDF primitives (`crate::geom::implicit`)
//!   with $C^2$ fillet-by-construction booleans (`smin`/`smax`), ideal for AI/surrogate multi-objective
//!   search and crisp manufacturable features (electric-motor flux barriers, cast gearbox ribs, cooling
//!   channels, discrete inserts/magnets).
//! * **Mode B — Implicit Spectral / B-Spline / RBF Level-Set Fields:**
//!   free-form scalar fields $\phi(\mathbf{x}) = \sum_j c_j \psi_j(\mathbf{x})$ ($d = 20\text{–}200$)
//!   allowing arbitrary hole nucleation, merging, and splitting.
//! * **Mode C — Continuum Multi-Material Density Fields (SIMP / RAMP + Helmholtz + Heaviside):**
//!   element-wise density fields ($d = 10^3\text{–}10^5$) driven by exact discrete adjoints and
//!   generalized multi-constraint MMA / GCMMA ([`mma`]) with optional Langelaar AM overhang and
//!   draw-direction manufacturing filters.
//! * **Mode D — Spatially Graded Implicit Lattices & TPMS Infill:**
//!   Gyroid, Schwarz-P, Diamond, and Lidinoid cellular fields with spatially graded wall thickness.
//!
//! # Architecture
//!
//! * [`mma`] — generalized multi-constraint MMA / GCMMA, unstructured 2D/3D cone & Helmholtz PDE
//!   filters, smoothed Heaviside & 3-field robust projections, Langelaar AM overhang filter,
//!   draw-direction filter, and multi-physics material interpolation laws.
//! * [`eval_solid`] — unstructured 2D (`Tri3`/`Tri6`) & 3D (`Tet4`/`Tet10`) elasticity and thermal
//!   conduction on `fe::Mesh` with discrete adjoints (compliance, `qp`-relaxed KS/$P$-norm von Mises
//!   stress, compliant mechanisms, RAMP modal frequencies, static $k=0$ cyclic symmetry + centrifugal
//!   overspeed stress with no-tension radial magnet load transfer, thermo-elasticity, Cholesky/AMG-PCG).

pub mod cad_geom;
pub mod comps;
pub mod driver;
pub mod eval_assembly;
pub mod eval_fluid_cht;
pub mod eval_motor;
pub mod eval_solid;
pub mod eval_wave;
pub mod map_extract;
pub mod mma;
pub mod orchestrator;

pub use cad_geom::{
    CadDomainMask2D, CadDomainSdf3D, build_surface_mesh_preview, build_surface_mesh_preview_multi,
    cad_assembly_to_domain_2d, cad_assembly_to_multiregion_sdf_3d,
    contours_2d_to_solidcraft_host, export_contours_2d_to_step, export_surface_mesh_3d_to_step,
    export_surface_mesh_3d_to_step_string, export_volume_field_3d_vtu,
    export_volume_field_3d_vtu_string, gearbox_params_to_solidcraft_host,
    promote_snapshot_to_assembly, snapshot_to_surface_mesh_3d,
};
pub use driver::{DensityMmaConfig, DensityMmaEval, DensityMmaOutcome, LuCache};

pub use eval_assembly::{
    AssemblyHighFidelityReport, CustomSolid3DBcSpec, CustomSolid3DLoadZone,
    CustomSolid3DParamMode, CustomSolid3DTopOpt, CustomSolid3DZone, GearboxHousingTopOpt,
    GradedTpmsPanelTopOpt, RebuildBenchmarkReport, ShapeGrads3D, TpmsPanelLoadMode,
    compute_shape_grads_3d, run_lights_out_rebuild_benchmark,
};
pub use eval_fluid_cht::{
    ChannelParametrization, FlowBoundaryBc, FluidChtEval, FluidChtEval3D, FluidChtFilter3D,
    FluidChtObjective, FluidChtProblem, FluidChtProblem3D, FluidChtResult, FluidChtResult3D,
    FluidChtSolverBackend3D, FluidChtSolverCache, FluidChtSolverCache3D, FluidChtSolverOptions,
    FluidChtTopOptConfig, ImplicitChannelChtPhysics, ThermalBoundaryBc, ThermalConductivityLaw,
    eval_fluid_cht, eval_fluid_cht_3d, eval_fluid_cht_all_sensitivities,
    eval_fluid_cht_all_sensitivities_3d, solve_fluid_cht_topopt, solve_fluid_cht_topopt_3d,
};
pub use eval_motor::{
    BoreBcKind, CachedStatorMotorHarness, HairpinSpec, MagAdjointConfig, MagAdjointObjective,
    MagAdjointResult, MotorHarnessOptions, MotorHighFidelityReport, MotorParamMode,
    MotorTopOptSpec, ReluctivityInterpolation, RotorDfmSpec, WltcRopEval, WltcRopPoint,
    compute_wltc_rop_clusters, eval_nonlinear_mag_adjoint, eval_wltc_rop_from_drive,
    eval_wltc_rop_from_map, maxwell_stress_band_normals, verify_candidate_high_fidelity_from_spec,
};
pub use eval_solid::{
    BucklingAggregation, BucklingEvalResult, ComplianceAndStressResult, ComplianceResult,
    ConductivityInterpolation, CyclicStaticReduction, DEFAULT_CHOLESKY_MAX_FREE_DOFS,
    LinearSolveSummary, LoadCase, MagnetLoadModel, MagnetMaterialSpec, MassInterpolation,
    MechanismEvalResult, ModalEvalResult, PortSpring, RobinFace, RotorMaterialSpec,
    RotorStressConfig, RotorStressResult, ShaftBoreBc, SolidFemWorkspace, SolidLinearSolver,
    SolidSolverCache, SolidSolverOptions, StiffnessInterpolation, StressAggregation,
    StressEvalResult, ThermalEvalResult, ThermoElasticEvalResult, ThermoElasticObjective,
    WorkspaceNeeds, eval_buckling_unstructured, eval_compliance_and_ks_stress_unstructured,
    eval_compliance_density, eval_compliance_unstructured, eval_compliant_mechanism_unstructured,
    eval_ks_stress_unstructured, eval_modal_unstructured, eval_thermal_conduction_unstructured,
    eval_thermo_elastic_unstructured, pair_sector_nodes, pair_sector_nodes_at_angle,
    solve_rotor_centrifugal_stress,
};
pub use eval_wave::{
    AcousticBoundaryConfig, AcousticFreqSample, AcousticFreqSpec, AcousticMaterialLaw,
    AcousticMufflerImplicitPhysics, AcousticObjective, AcousticObjectiveEval, AcousticTopOptProblem,
    AcousticTopOptResult, ImplicitWaveParametrization, MultiFreqAggregation, RfFixedRegion,
    RfFreqSample, RfFreqSpec, RfFreqTarget, RfObjectiveEval, RfPort2Placement, RfSingleFreqEval,
    RfTopOptProblem, RfTopOptResult, RfWaveguideImplicitPhysics, SparseComplexCache,
    WaveFilterKind, WaveOptimizerConfig, eval_acoustic_objective, eval_complex_wirtinger_adjoint,
    eval_rf_objective, eval_rf_single_frequency, solve_acoustic_topopt, solve_rf_topopt,
    wirtinger_elem_sensitivity,
};
pub use mma::{
    BetaSchedule, BuildDirection, ConeFilter, DEFAULT_HELMHOLTZ_CHOLESKY_MAX_NODES, DensityFilter,
    DrawDirectionFilter, DrawMode, HeavisideProjection, HelmholtzSymbolicCache, LangelaarAmFilter,
    LangelaarState, LocalVolumeCapFilter, MaterialLaw, MmaConfig, MmaSolver, RobustTriplet,
    UnstructuredHelmholtzFilter, VirtualPoissonVoidConstraint, VirtualVoidEval,
    VoxelProjectionFilter, mesh_centroids_and_volumes,
};
pub use crate::pde::topopt::{
    CadDomainMask3D, DensityFilterHook, TopOptConfig, TopOptFilter, TopOptProblem, TopOptResult,
    TopOptSolver, TopOptUpdater, elem_von_mises, eval_compliance_and_sensitivity_with_config,
    solve_topopt, solve_topopt_with_config,
};
pub use orchestrator::{
    ToleranceUqReport, TopOptCandidate, TopOptSearchMethod, TopOptStudyConfig, TopOptStudyResult,
    run_topopt_study,
};

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

/// Topology parametrization mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TopOptMode {
    /// Mode A: Implicit parametric & Moving Morphable Components / Voids (MMC/MMV).
    #[default]
    ImplicitMmv,
    /// Mode B: Free-form B-spline / RBF / spectral implicit level-set field.
    ImplicitLevelSet,
    /// Mode C: Continuum element-wise SIMP / RAMP density field with MMA/GCMMA.
    ContinuumSimp,
    /// Mode D: Spatially graded implicit TPMS cellular lattice.
    GradedTpms,
}

/// Descriptor for one stage in a cost-ordered feasibility cascade.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalStageSpec {
    pub name: String,
    /// Nominal relative cost weight (used for profiling & telemetry).
    pub nominal_ms: f64,
    /// If true, violating any constraint emitted by this stage short-circuits later stages.
    pub gate: bool,
}

/// Named scalar constraint evaluation (`value <= 0.0` means feasible; `> 0.0` is violation).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConstraintMargin {
    pub name: String,
    /// Signed violation `g(x)` (`<= 0` feasible, `> 0` violated).
    pub violation: f64,
    /// Measured physical value (for UI / telemetry).
    pub measured: f64,
    /// Limit value (for UI / telemetry).
    pub limit: f64,
    pub unit: String,
}

impl ConstraintMargin {
    pub fn le(name: impl Into<String>, measured: f64, limit: f64, unit: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            violation: measured - limit,
            measured,
            limit,
            unit: unit.into(),
        }
    }

    pub fn ge(name: impl Into<String>, measured: f64, limit: f64, unit: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            violation: limit - measured,
            measured,
            limit,
            unit: unit.into(),
        }
    }

    pub fn is_feasible(&self) -> bool {
        self.violation <= 0.0
    }
}

/// Compact 2D polyline contour stored in a [`TopologySnapshot`] for fast UI morph rendering.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContourPoly {
    pub region: String,
    pub closed: bool,
    pub pts: Vec<[f64; 2]>,
}

/// Compact 2D engineering context annotation overlaid on a [`TopologySnapshot`] in the viewer
/// (fixed supports, applied loads, pin/bolt holes, keep-in/keep-out ports, symmetry axes).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TopOptAnnotation2D {
    FixedEdge {
        a: [f64; 2],
        b: [f64; 2],
        label: String,
    },
    ForceArrow {
        origin: [f64; 2],
        dir: [f64; 2],
        label: String,
    },
    PinHole {
        center: [f64; 2],
        radius: f64,
        keep_in_radius: Option<f64>,
        label: String,
    },
    SymmetryAxis {
        a: [f64; 2],
        b: [f64; 2],
        label: String,
    },
    PortZone {
        min: [f64; 2],
        max: [f64; 2],
        label: String,
        color: [u8; 4],
    },
}

/// Compact 3D engineering context annotation overlaid on a [`TopologySnapshot`] in the 3D viewer
/// (applied loads, fixed supports, keep-in/keep-out zones, bearing/shaft cylinder axes).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TopOptAnnotation3D {
    ForceArrow {
        origin: [f32; 3],
        dir: [f32; 3],
        label: String,
    },
    FixedSupport {
        center: [f32; 3],
        half_extents: [f32; 3],
        label: String,
    },
    KeepZone {
        center: [f32; 3],
        half_extents: [f32; 3],
        is_void: bool,
        label: String,
    },
    CylinderAxis {
        origin: [f32; 3],
        axis: [f32; 3],
        radius: f32,
        length: f32,
        label: String,
    },
}

/// Structured 3D volumetric scalar field stored in a [`TopologySnapshot`] for live 3D
/// iso-thresholding and ParaView `.vtu` export.
///
/// Field values are flattened in row-major `(i * ny + j) * nz + k` order (`len == nx * ny * nz`)
/// with node coordinates `origin + [i * spacing[0], j * spacing[1], k * spacing[2]]` [m].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VolumeField3D {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    /// Grid origin `[x0, y0, z0]` [m].
    pub origin: [f32; 3],
    /// Grid node spacing `[dx, dy, dz]` [m].
    pub spacing: [f32; 3],
    /// Primary solid density / indicator field (solid where `density >= iso`).
    pub density: Vec<f32>,
    /// Additional named volumetric scalar fields `(values, unit)` aligned with `density`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_fields: BTreeMap<String, (Vec<f32>, String)>,
}

/// Compact 3D triangle surface mesh stored in a [`TopologySnapshot`] for interactive 3D orbit
/// viewing, physics scalar overlays, and CAD/AM export (STL, 3MF, OBJ, GLB, STEP).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SurfaceMeshPreview {
    /// Vertex positions in SI meters `[x, y, z]`.
    pub verts: Vec<[f32; 3]>,
    /// Outward-oriented triangle indices `[i0, i1, i2]`.
    pub tris: Vec<[u32; 3]>,
    /// Display RGBA color `[r, g, b, a]`.
    pub color: [u8; 4],
    pub label: String,
    /// Optional per-vertex outward unit normals (same length as `verts`) for smooth shading.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vertex_normals: Vec<[f32; 3]>,
    /// Optional per-vertex scalar field (e.g. von Mises stress [MPa], T [K], |u| [mm]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vertex_scalars: Vec<f32>,
    /// Human-readable label for `vertex_scalars`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub scalar_label: String,
    /// Physical unit string for `vertex_scalars`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub scalar_unit: String,
    /// Optional named per-vertex scalar fields `(values, unit)` keyed by field display name
    /// (e.g. `"Von Mises Stress"`, `"Displacement"`, `"Density"`, `"Temperature"`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub vertex_fields: BTreeMap<String, (Vec<f32>, String)>,
}

/// Compact lightweight visual & diagnostic snapshot of an evaluated topology candidate.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TopologySnapshot {
    /// Spatial bounding box `([xmin, ymin], [xmax, ymax])` [m] for 2D preview rendering.
    pub bbox_2d: ([f64; 2], [f64; 2]),
    /// Optional 2D coarse scalar/density preview grid (`nx * ny`, row-major).
    pub grid_nx: usize,
    pub grid_ny: usize,
    /// Primary scalar field (e.g. physical density `x_phys`, material label, or SDF).
    pub primary_field: Vec<f64>,
    pub primary_label: String,
    /// Optional secondary physics overlay grid (e.g. von Mises stress [MPa], |B| [T], T [K], |u|).
    pub overlay_fields: BTreeMap<String, Vec<f64>>,
    /// Extracted smooth 2D region contours (e.g. rotor iron, magnets, air pockets).
    pub contours: Vec<ContourPoly>,
    /// Optional 3D summary metrics (`volume_m3`, `surface_area_m2`, `watertight`).
    pub summary_metrics: BTreeMap<String, f64>,
    /// Optional 3D watertight surface mesh preview for 2D-extruded and 3D topology studies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_3d: Option<SurfaceMeshPreview>,
    /// Optional engineering annotations (loads, fixtures, bolt bosses, ports, symmetry lines).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub annotations_2d: Vec<TopOptAnnotation2D>,
    /// Optional out-of-plane extrusion thickness [m] for 2D-to-3D CAD / STEP / STL / 3MF export.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extrusion_thickness_m: Option<f64>,
    /// Optional linked parametric CAD assembly ID in `Project::assemblies`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cad_assembly_id: Option<String>,
    /// Optional structured 3D volumetric field (density + physics fields) for live iso-thresholding
    /// and ParaView `.vtu` export.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_field_3d: Option<VolumeField3D>,
    /// Optional 3D engineering context annotations overlaid in the 3D inspector viewport.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub annotations_3d: Vec<TopOptAnnotation3D>,
}

/// Removes tiny disconnected solid speckles (`< min_cells`) from a column-major 2D density grid
/// (`ix * ny + iy`) using 4-connected BFS on `rho >= iso`. Keeps the main connected load-bearing
/// components intact while eliminating noisy single-cell islands before contour extraction.
pub fn prune_small_islands_2d(
    nx: usize,
    ny: usize,
    rho_col_major: &[f64],
    iso: f64,
    min_cells: usize,
) -> Vec<f64> {
    let mut out = rho_col_major[..nx.saturating_mul(ny).min(rho_col_major.len())].to_vec();
    if nx < 2 || ny < 2 || out.len() < nx * ny || min_cells <= 1 {
        return out;
    }
    let n = nx * ny;
    let mut visited = vec![false; n];
    let mut comp = Vec::new();
    let mut queue = std::collections::VecDeque::new();
    let mut components: Vec<Vec<usize>> = Vec::new();

    for ix in 0..nx {
        for iy in 0..ny {
            let idx = ix * ny + iy;
            if visited[idx] || out[idx] < iso {
                continue;
            }
            visited[idx] = true;
            comp.clear();
            queue.push_back((ix, iy));
            while let Some((cx, cy)) = queue.pop_front() {
                comp.push(cx * ny + cy);
                let nbrs = [
                    (cx.wrapping_sub(1), cy, cx > 0),
                    (cx + 1, cy, cx + 1 < nx),
                    (cx, cy.wrapping_sub(1), cy > 0),
                    (cx, cy + 1, cy + 1 < ny),
                ];
                for (nx_i, ny_i, ok) in nbrs {
                    if !ok {
                        continue;
                    }
                    let nidx = nx_i * ny + ny_i;
                    if !visited[nidx] && out[nidx] >= iso {
                        visited[nidx] = true;
                        queue.push_back((nx_i, ny_i));
                    }
                }
            }
            components.push(comp.clone());
        }
    }
    // Never prune away the single largest component even on very small grids.
    let largest = components.iter().map(Vec::len).max().unwrap_or(0);
    for c in components {
        if c.len() < min_cells && c.len() < largest {
            for idx in c {
                out[idx] = (iso * 0.25).min(0.05);
            }
        }
    }
    out
}

/// Extracts smooth, boundary-pinned 2D iso-contours (`rho >= iso` solid) from a cell-centered 2D
/// scalar grid stored in column-major (`ix * ny + iy`) order using Marching Squares on
/// [`crate::geom::implicit::Implicit2D::DensityGrid2D`].
///
/// Applies small-island speckle pruning, boundary-pinned Taubin smoothing (preserving crisp flat
/// support/load faces), and light redundant-collinear cleanup.
pub fn extract_density_contours_2d(
    bbox: ([f64; 2], [f64; 2]),
    nx: usize,
    ny: usize,
    rho_col_major: &[f64],
    iso: f64,
    region: &str,
) -> Vec<ContourPoly> {
    if nx < 2 || ny < 2 || rho_col_major.len() < nx * ny {
        return Vec::new();
    }
    let dx = (bbox.1[0] - bbox.0[0]) / nx as f64;
    let dy = (bbox.1[1] - bbox.0[1]) / ny as f64;
    if !(dx.is_finite() && dy.is_finite() && dx > 1e-15 && dy > 1e-15) {
        return Vec::new();
    }
    let min_island = ((nx * ny) / 250).clamp(2, 6);
    let cleaned = prune_small_islands_2d(nx, ny, rho_col_major, iso, min_island);
    // Pad by a 1-cell exterior void halo so outer solid boundaries close cleanly along the domain
    // perimeter instead of leaving open polylines at the bounding box edges.
    let pnx = nx + 2;
    let pny = ny + 2;
    let mut padded = vec![0.0_f64; pnx * pny];
    for ix in 0..nx {
        for iy in 0..ny {
            padded[(ix + 1) * pny + (iy + 1)] = cleaned[ix * ny + iy];
        }
    }
    let pad_bbox = [
        [bbox.0[0] - dx, bbox.0[1] - dy],
        [bbox.1[0] + dx, bbox.1[1] + dy],
    ];
    let iso_sdf = crate::geom::implicit::Implicit2D::DensityGrid2D {
        origin: [pad_bbox[0][0] + 0.5 * dx, pad_bbox[0][1] + 0.5 * dy],
        dx,
        dy,
        nx: pnx,
        ny: pny,
        rho: padded,
        iso,
    };
    let ms_nx = (pnx * 2).clamp(12, 160);
    let ms_ny = (pny * 2).clamp(12, 160);
    let raw = crate::geom::export_implicit::extract_contours_2d(
        &iso_sdf,
        pad_bbox,
        ms_nx,
        ms_ny,
        0.0,
        0,
    );
    let pin_tol = 0.65 * dx.max(dy);
    let min_area = 0.35 * dx * dy;
    raw.into_iter()
        .filter_map(|mut c| {
            // Clamp padded boundary vertices back onto the exact domain box before smoothing.
            for pt in &mut c.points {
                pt[0] = pt[0].clamp(bbox.0[0], bbox.1[0]);
                pt[1] = pt[1].clamp(bbox.0[1], bbox.1[1]);
            }
            if c.points.len() >= 4 {
                crate::geom::export_implicit::smooth_contour_taubin_pinned(
                    &mut c,
                    4,
                    0.35,
                    -0.36,
                    [bbox.0, bbox.1],
                    pin_tol,
                );
                for pt in &mut c.points {
                    pt[0] = pt[0].clamp(bbox.0[0], bbox.1[0]);
                    pt[1] = pt[1].clamp(bbox.0[1], bbox.1[1]);
                }
            }
            if c.closed && c.signed_area().abs() < min_area {
                return None;
            }
            Some(ContourPoly {
                region: region.to_string(),
                closed: c.closed,
                pts: c.points,
            })
        })
        .collect()
}

/// Result emitted by one stage of a [`TopOptPhysics`] evaluator.
#[derive(Clone, Debug, Default)]
pub struct StageOutcome {
    /// Partial or complete objective values accumulated by this stage (keyed by objective name).
    pub objectives: BTreeMap<String, f64>,
    /// Optional exact objective gradients `d(obj)/d(theta)` keyed by objective name.
    pub objective_grads: BTreeMap<String, Vec<f64>>,
    /// Constraints checked at this stage (`violation <= 0` feasible).
    pub constraints: Vec<ConstraintMargin>,
    /// Optional exact constraint gradients `d(violation)/d(theta)` aligned with `constraints`.
    pub constraint_grads: Vec<Option<Vec<f64>>>,
    /// Extra scalar diagnostics (e.g. `max_von_mises_mpa`, `min_demag_margin_pct`, `wltc_eff_pct`).
    pub metrics: BTreeMap<String, f64>,
    /// Optional visual topology snapshot updated at this stage.
    pub snapshot: Option<TopologySnapshot>,
    /// Wall-clock duration of this stage [ms].
    pub elapsed_ms: f64,
}

impl StageOutcome {
    pub fn max_violation(&self) -> f64 {
        self.constraints
            .iter()
            .map(|c| c.violation)
            .fold(f64::NEG_INFINITY, f64::max)
    }

    pub fn is_feasible(&self) -> bool {
        self.constraints.iter().all(ConstraintMargin::is_feasible)
    }
}

/// Pluggable multi-physics evaluator interface consumed by the cascaded topology optimizer.
pub trait TopOptPhysics: Send + Sync {
    /// Human-readable name of this physics problem.
    fn name(&self) -> &str;

    /// Ordered cascade stages (cheapest gate first, most expensive coupled solve last).
    fn stages(&self) -> Vec<EvalStageSpec>;

    /// Objective names & directions (`true` = minimize, `false` = maximize).
    fn objective_specs(&self) -> Vec<(String, bool, String)>;

    /// Design variable names and physical `[lo, hi]` bounds.
    fn var_bounds(&self) -> Vec<(String, f64, f64)>;

    /// Optional baseline/initial design vector (e.g. reference motor or housing).
    fn baseline(&self) -> Option<Vec<f64>> {
        None
    }

    /// Evaluates stage `stage_idx` for design vector `theta`, optionally reusing per-candidate state
    /// stored in `cache_slot` across stages (e.g. passing a conforming mesh from Stage 0 -> 1 -> 2).
    fn eval_stage(
        &self,
        stage_idx: usize,
        theta: &[f64],
        need_grads: bool,
        state: &mut Box<dyn std::any::Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String>;
}

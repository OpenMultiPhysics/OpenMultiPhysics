//! MCP tools for code-first Implicit Geometry, DFM/DfAM checking, Multi-Physics Topology
//! Optimization, parametric CAD bridging, and smooth CAD/AM export:
//! - `define_implicit_geometry`: construct or inspect 2D/3D single- or multi-region implicit SDFs or project CAD assemblies
//! - `check_implicit_dfm`: sub-millisecond continuous DFM / DfAM checks on implicit geometries or project CAD assemblies
//! - `run_topopt_workflow`: bounded headless multi-physics topology optimization workflows with optional one-shot CAD/AM export
//! - `export_implicit_cad`: watertight STL, OPC-ZIP 3MF, OBJ, GLB, SolidCraft B-Rep STEP, DXF/SVG, and VTU export

use super::tools::{Access, Effect, ToolDef, arg, b_arg, bo, f_arg, int, nu, obj, s_arg, st, u_arg};
use crate::fe::geom::{V2, V3};
use crate::fe::{ElemShape, Mesh};
use crate::geom::dfm::{
    DfmReport, DfmSpec, evaluate_dfm_2d, evaluate_dfm_3d, evaluate_dfm_multi_2d,
    evaluate_dfm_multi_3d,
};
use crate::geom::export_implicit::{
    Contour2D, IsoExtractMethod, SurfaceMesh3D, ThreeMfUnit, export_3mf_model_xml,
    export_3mf_zip_bytes, export_dxf_2d, export_dxf_multi_2d, export_glb_3d, export_obj_3d,
    export_stl_ascii_3d, export_stl_binary_3d, export_svg_2d, export_vtu_scalar_field_2d,
    export_vtu_scalar_field_3d, extract_contours_2d, extract_surface_3d,
    extract_surface_3d_with_method, extrude_contours_2d_to_mesh, fair_surface_taubin,
};
use crate::geom::implicit::{
    BSplineDomain2D, DomainRole, GearboxHousingParams, Implicit2D, Implicit3D, ImplicitRegion3D,
    IpmRotorParams, MultiRegionImplicit2D, MultiRegionImplicit3D, TpmsKind,
    ipm_rotor_sector_implicit, ribbed_gearbox_housing_3d,
};
use crate::pde::solid::mat::PlaneKind;
use crate::topopt::{
    AcousticTopOptProblem, BetaSchedule, BuildDirection, CadDomainSdf3D, CachedStatorMotorHarness,
    ConeFilter, CustomSolid3DBcSpec, CustomSolid3DLoadZone, CustomSolid3DParamMode,
    CustomSolid3DTopOpt, CustomSolid3DZone, DensityFilterHook, FluidChtFilter3D, FluidChtProblem,
    FluidChtProblem3D, FluidChtSolverBackend3D, FluidChtSolverCache3D, GearboxHousingTopOpt,
    GradedTpmsPanelTopOpt, HeavisideProjection, LangelaarAmFilter, LoadCase, LocalVolumeCapFilter,
    MmaConfig, MmaSolver, MotorHarnessOptions, MotorParamMode, MotorTopOptSpec, PortSpring,
    RfTopOptProblem, SolidFemWorkspace, SolidSolverCache, SolidSolverOptions,
    StiffnessInterpolation, StressAggregation, TopOptConfig, TopOptFilter, TopOptMode,
    TopOptPhysics, TopOptProblem, TopOptSearchMethod, TopOptSolver, TopOptStudyConfig,
    TopOptStudyResult, TopOptUpdater, TopologySnapshot, VolumeField3D,
    build_surface_mesh_preview_multi, cad_assembly_to_multiregion_sdf_3d, eval_acoustic_objective,
    eval_compliance_density, eval_compliant_mechanism_unstructured, eval_fluid_cht,
    eval_fluid_cht_3d, eval_ks_stress_unstructured, eval_rf_objective, export_contours_2d_to_step,
    export_surface_mesh_3d_to_step, export_volume_field_3d_vtu, extract_density_contours_2d,
    gearbox_params_to_solidcraft_host, run_lights_out_rebuild_benchmark, run_topopt_study,
    snapshot_to_surface_mesh_3d, solve_acoustic_topopt, solve_fluid_cht_topopt,
    solve_fluid_cht_topopt_3d, solve_rf_topopt, solve_topopt_with_config,
};
use serde_json::{Value as Json, json};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const MAX_EMBED_GEOM_BYTES: usize = 8_000;

/// Tool definitions appended to [`super::tools::tool_defs`].
pub(super) fn defs() -> Vec<ToolDef> {
    use Effect::*;
    let t = |name, effect, description, schema| ToolDef {
        name,
        effect,
        description,
        schema,
    };
    vec![
        t(
            "define_implicit_geometry",
            ReadOnly,
            "Construct or inspect a 2D/3D differentiable implicit SDF (Implicit2D, Implicit3D, MultiRegionImplicit2D, or MultiRegionImplicit3D) from raw JSON, a named preset ('ipm_rotor_mmv' | 'ipm_rotor_bspline' | 'ribbed_gearbox_3d' | 'tpms_gyroid_panel' with optional parameter overrides), or an active project CAD AssemblyAsset/GeometryAsset ('assembly_id'). Evaluates bounding box [m], solid area [m^2] or volume [m^3], per-region breakdown, and returns canonical serialized implicit JSON.",
            obj(
                json!({
                    "geometry": json!({"type": "object", "description": "raw Implicit2D / Implicit3D / MultiRegionImplicit2D / MultiRegionImplicit3D JSON spec (SI meters [m], radians [rad], phi < 0 inside solid)"}),
                    "preset": st("named preset alternative to geometry: ipm_rotor_mmv | ipm_rotor_bspline | ribbed_gearbox_3d | tpms_gyroid_panel"),
                    "assembly_id": st("optional AssemblyAsset or GeometryAsset name/id in the active project (empty string selects first assembly/geometry); converts CAD bodies to a 3D multi-region SDF"),
                    "params": json!({"type": "object", "description": "optional parameter overrides for the chosen preset (SI meters [m], radians [rad])"}),
                    "dim": st("optional dimension hint when passing custom geometry JSON: 2d | 3d"),
                    "bbox": json!({"type": "array", "description": "optional explicit evaluation bounding box [[xmin, ymin], [xmax, ymax]] (2D) or [[xmin, ymin, zmin], [xmax, ymax, zmax]] (3D) [m]"}),
                    "resolution": int("grid cells per axis for area/volume quadrature and CAD SDF sampling (default 64 in 2D, 24 in 3D)"),
                    "blend_k": nu("smooth C2 boolean blend radius k [m] when combining multi-region stacks (default 0.0)"),
                    "include_geometry": bo("embed canonical serialized implicit JSON in the response (default true; omitted automatically if payload exceeds MCP budget)")
                }),
                &[],
            ),
        ),
        t(
            "check_implicit_dfm",
            ReadOnly,
            "Run sub-millisecond Design-for-Manufacturing (DFM) and Design-for-Additive-Manufacturing (DfAM) checks directly on a 2D/3D implicit geometry, preset, or active project CAD assembly ('assembly_id'). Evaluates continuous signed violations (<= 0 feasible margin, > 0 violation) for minimum/maximum wall thickness, minimum fillet curvature radius, pairwise region clearance, 3D AM overhang angle, casting/milling draft angle, disconnected floating islands, and enclosed trapped voids.",
            obj(
                json!({
                    "geometry": json!({"type": "object", "description": "raw Implicit2D / Implicit3D / MultiRegionImplicit2D / MultiRegionImplicit3D JSON spec (SI meters [m])"}),
                    "preset": st("named preset alternative to geometry: ipm_rotor_mmv | ipm_rotor_bspline | ribbed_gearbox_3d | tpms_gyroid_panel"),
                    "assembly_id": st("optional AssemblyAsset or GeometryAsset name/id in the active project (empty string selects first assembly/geometry); converts parametric CAD bodies to a 3D multi-region SDF for continuous DFM/DfAM checks"),
                    "params": json!({"type": "object", "description": "optional parameter overrides for the chosen preset"}),
                    "dim": st("optional dimension hint: 2d | 3d"),
                    "bbox": json!({"type": "array", "description": "optional explicit evaluation bounding box [m]"}),
                    "blend_k": nu("smooth C2 boolean blend radius k [m] for multi-region stacks (default 0.0)"),
                    "min_wall_mm": nu("minimum wall / rib / bridge thickness threshold [mm]"),
                    "max_wall_mm": nu("maximum member thickness (casting hot-spot) threshold [mm]"),
                    "min_fillet_radius_mm": nu("minimum boundary corner / fillet curvature radius threshold [mm]"),
                    "min_clearance_mm": nu("minimum pairwise clearance between distinct solid regions [mm]"),
                    "max_overhang_deg": nu("maximum allowed AM overhang angle from vertical in [0, 90] [deg] (3D)"),
                    "build_dir": json!({"type": "array", "items": {"type": "number"}, "description": "3D additive build direction vector [bx, by, bz] (default [0, 0, 1])"}),
                    "baseplate_z_mm": nu("optional build-plate height cutoff [mm] excluded from AM overhang checks (3D)"),
                    "min_draft_deg": nu("minimum casting / milling draft angle in [0, 90] [deg] (3D)"),
                    "draw_dir": json!({"type": "array", "items": {"type": "number"}, "description": "3D mold draw / tool approach vector [dx, dy, dz] (default [0, 0, 1])"}),
                    "draft_two_part_mold": bo("check two-part split-mold draft |n · draw_dir| >= sin(min_draft_deg) (default false)"),
                    "check_islands": bo("detect disconnected floating solid islands via connected-component BFS (default true)"),
                    "check_trapped_voids": bo("detect enclosed trapped internal voids (powder / casting core traps) via exterior BFS (default true)"),
                    "resolution": int("background sampling grid resolution per axis (default 96 in 2D, 32 in 3D)")
                }),
                &[],
            ),
        ),
        t(
            "run_topopt_workflow",
            Runs,
            "Run a bounded headless multi-physics topology optimization workflow: electric motor WLTC/Prius IPM rotor (cascaded DFM -> overspeed stress -> sliding-band torque/demag -> WLTC efficiency), 3D ribbed cast gearbox housing, 3D graded TPMS sandwich panel, 3D continuum Hex8 structural bracket with optional 3D Langelaar 45-deg AM overhang & local thickness cap ('structural_3d_stress_am' | 'bracket_3d_simp'), 3D volumetric Darcy-Brinkman fluid/CHT ('fluid_cht_3d'), 3D custom CAD domain ('custom_cad_3d'), 2D Darcy-Brinkman fluid pipe bend or CHT cold plate, RF waveguide bandpass filter or mode converter, acoustic duct muffler, 2D stress-constrained AM structural bracket, compliant gripper mechanism, or 3D lights-out rebuild reliability benchmark. Optionally exports the winning candidate geometry or 3D volumetric field directly to AP242 STEP, STL, OPC-ZIP 3MF, GLB, OBJ, DXF, SVG, or VTU when 'export_path' is provided. Returns compact JSON with baseline vs best objectives, Pareto front summary, binding constraints, stage cascade counts, rebuild reliability, optional export metadata, and V&V disclaimer.",
            obj(
                json!({
                    "workflow": json!({
                        "type": "string",
                        "enum": [
                            "ipm_motor_wltc",
                            "ipm_motor_prius",
                            "gearbox_housing_3d",
                            "tpms_panel_3d",
                            "structural_3d_stress_am",
                            "bracket_3d_simp",
                            "fluid_cht_3d",
                            "custom_cad_3d",
                            "fluid_pipe_bend",
                            "fluid_cold_plate_cht",
                            "rf_bandpass_filter",
                            "rf_mode_converter",
                            "acoustic_muffler",
                            "structural_stress_am",
                            "compliant_gripper",
                            "lights_out_rebuild_bench"
                        ],
                        "description": "topology optimization workflow identifier"
                    }),
                    "max_evals": int("outer evaluation budget for cascaded orchestrator workflows or sample count for lights_out_rebuild_bench"),
                    "max_iter": int("maximum MMA / GCMMA / OC iterations for continuum workflows (fluid_*, rf_*, acoustic_*, structural_*, bracket_3d_simp, compliant_gripper)"),
                    "vol_frac": nu("upper volume fraction limit in (0.05, 0.95) for continuum workflows"),
                    "sigma_allow_mpa": nu("allowable peak von Mises stress [MPa] (motor, gearbox_housing_3d, tpms_panel_3d, custom_cad_3d, structural_stress_am)"),
                    "min_bridge_mm": nu("minimum bridge / wall / strut thickness [mm] (motor, gearbox_housing_3d, tpms_panel_3d)"),
                    "pm_temp_c": nu("worst-case permanent magnet operating temperature [degC] (ipm_motor_wltc, ipm_motor_prius)"),
                    "search_method": st("orchestrator search strategy: auto | cascade_bo_ehvi | surrogate_nsga2 | cascade_cma_es | hybrid_bo_then_adjoint (default auto)"),
                    "run_uq": bo("run Tier-3 manufacturing tolerance UQ around the winning design for orchestrator workflows (default false)"),
                    "verify_tet10": bo("run quadratic Tet10 high-fidelity static stress + modal verification on the winning 3D implicit candidate (gearbox_housing_3d, tpms_panel_3d, custom_cad_3d; default false)"),
                    "seed": int("deterministic PRNG / QMC seed (default 42)"),
                    "mode": st("optional workflow sub-mode: mmv | bspline (motor); gyroid | schwarz_p | diamond | lidinoid (tpms_panel_3d); cold_plate | pipe_bend | manifold_splitter (fluid_cht_3d); bspline | tpms | capsules (custom_cad_3d); cantilever | l_bracket | clevis | mbb (bracket_3d_simp / structural_3d_stress_am)"),
                    "assembly_id": st("optional active project CAD AssemblyAsset or GeometryAsset name/id for 'custom_cad_3d' (uses built-in 3D keep-in/keep-out bracket when omitted)"),
                    "nx": int("optional 3D continuum grid resolution along x (structural_3d_stress_am, bracket_3d_simp, fluid_cht_3d)"),
                    "ny": int("optional 3D continuum grid resolution along y (structural_3d_stress_am, bracket_3d_simp, fluid_cht_3d)"),
                    "nz": int("optional 3D continuum grid resolution along z (structural_3d_stress_am, bracket_3d_simp, fluid_cht_3d)"),
                    "am_overhang": bo("enable 3D Langelaar 45-deg AM overhang filter for structural_3d_stress_am / bracket_3d_simp"),
                    "max_member_vol_frac": nu("optional Wu-Guest local maximum member volume fraction cap in (0, 0.99] for 3D continuum workflows"),
                    "iso_method": st("3D iso-surface extraction method: marching_tetrahedra | dual_contouring (default marching_tetrahedra)"),
                    "export_path": st("optional destination file path on disk to export the winning candidate geometry or 3D volume field directly (parent directories are created if needed)"),
                    "export_format": json!({
                        "type": "string",
                        "enum": ["step", "stl_binary", "3mf", "glb", "obj", "dxf", "svg", "vtu"],
                        "description": "optional output geometry or volumetric field format for 'export_path' (inferred from file extension when omitted)"
                    })
                }),
                &["workflow"],
            ),
        ),
        t(
            "export_implicit_cad",
            Files,
            "Extract smooth iso-contours (2D Marching Squares), watertight manifold surfaces (3D Kuhn 6-tet Marching Tetrahedra with optional Taubin surface fairing, or 2D-to-3D extruded prisms), SolidCraft B-Rep STEP solids, or VTU scalar grids from a 2D/3D implicit geometry, preset, or project CAD assembly ('assembly_id') and write DXF, SVG, binary/ASCII STL, valid OPC-ZIP 3MF, raw 3MF XML, OBJ, GLB, AP214/AP242 STEP, or VTU to disk. Returns contour/triangle count, area/volume, watertightness check, and output path.",
            obj(
                json!({
                    "geometry": json!({"type": "object", "description": "raw Implicit2D / Implicit3D / MultiRegionImplicit2D / MultiRegionImplicit3D JSON spec (SI meters [m])"}),
                    "preset": st("named preset alternative to geometry: ipm_rotor_mmv | ipm_rotor_bspline | ribbed_gearbox_3d | tpms_gyroid_panel"),
                    "assembly_id": st("optional AssemblyAsset or GeometryAsset name/id in the active project (empty string selects first assembly/geometry)"),
                    "params": json!({"type": "object", "description": "optional parameter overrides for the chosen preset"}),
                    "dim": st("optional dimension hint: 2d | 3d"),
                    "bbox": json!({"type": "array", "description": "optional explicit extraction bounding box [m]"}),
                    "blend_k": nu("smooth C2 boolean blend radius k [m] for multi-region stacks (default 0.0)"),
                    "format": json!({
                        "type": "string",
                        "enum": ["dxf", "svg", "stl_binary", "stl_ascii", "3mf", "3mf_xml", "obj", "glb", "step", "vtu"],
                        "description": "output CAD / AM / field format (2D profiles automatically extrude along +Z by extrude_thickness_mm when exporting to stl_binary, stl_ascii, 3mf, 3mf_xml, obj, glb, or step; '3mf' writes a valid OPC-ZIP .3mf archive)"
                    }),
                    "output_path": st("destination file path on disk (parent directories are created if needed)"),
                    "resolution": int("grid cells per axis for extraction (default 96 in 2D [8..=384], default 48 in 3D [6..=160])"),
                    "project_iters": int("Newton iso-surface projection iterations (0..=6, default 2)"),
                    "extrude_thickness_mm": nu("extrusion thickness along +Z [mm] when exporting a 2D implicit profile to 3D mesh or B-Rep STEP (default 10.0 mm)"),
                    "taubin_iters": int("crease-preserving Taubin surface fairing iterations for extracted 3D surfaces (0..=8, default 2)"),
                    "unit": st("coordinate unit for DXF or 3MF output: mm | m (default mm for 3mf/3mf_xml, m for dxf)"),
                    "layer_name": st("layer, solid, object, or VTU scalar field name (default 'implicit_part')")
                }),
                &["format", "output_path"],
            ),
        ),
    ]
}

/// Dispatches implicit geometry & topology optimization tools from [`super::tools::call_tool`].
pub(super) fn call(
    acc: &dyn Access,
    name: &str,
    a: &Json,
    cancel: &Arc<AtomicBool>,
) -> Option<Result<String, String>> {
    call_with_access(Some(acc), name, a, cancel.as_ref())
}

/// Standalone dispatch usable from both `call_tool` and direct integration tests (no active project).
pub fn call_standalone(
    name: &str,
    a: &Json,
    cancel: &AtomicBool,
) -> Option<Result<String, String>> {
    call_with_access(None, name, a, cancel)
}

fn call_with_access(
    acc: Option<&dyn Access>,
    name: &str,
    a: &Json,
    cancel: &AtomicBool,
) -> Option<Result<String, String>> {
    Some(match name {
        "define_implicit_geometry" => tool_define_implicit_geometry(acc, a),
        "check_implicit_dfm" => tool_check_implicit_dfm(acc, a),
        "run_topopt_workflow" => tool_run_topopt_workflow(acc, a, cancel),
        "export_implicit_cad" => tool_export_implicit_cad(acc, a),
        _ => return None,
    })
}

// =================================================================================================
// Implicit Geometry Resolution, Presets & Bounding Box Inference
// =================================================================================================

enum ResolvedImplicit {
    Single2D {
        sdf: Implicit2D,
        bbox: [V2; 2],
        preset: Option<String>,
    },
    Multi2D {
        multi: MultiRegionImplicit2D,
        bbox: [V2; 2],
        preset: Option<String>,
    },
    Single3D {
        sdf: Implicit3D,
        bbox: [V3; 2],
        preset: Option<String>,
    },
    Multi3D {
        multi: MultiRegionImplicit3D,
        bbox: [V3; 2],
        preset: Option<String>,
        gearbox_params: Option<GearboxHousingParams>,
        assembly_id: Option<String>,
    },
}

fn merge_json_object(base: &mut Json, overrides: &Json) {
    if let (Some(bm), Some(om)) = (base.as_object_mut(), overrides.as_object()) {
        for (k, v) in om {
            if let Some(existing) = bm.get_mut(k)
                && existing.is_object()
                && v.is_object()
            {
                merge_json_object(existing, v);
            } else {
                bm.insert(k.clone(), v.clone());
            }
        }
    }
}

fn parse_tpms_kind(s: &str) -> Result<TpmsKind, String> {
    match s.trim().to_ascii_lowercase().replace(['-', ' '], "_").as_str() {
        "gyroid" => Ok(TpmsKind::Gyroid),
        "schwarz_p" | "schwarzp" | "primitive" => Ok(TpmsKind::SchwarzP),
        "diamond" | "schwarz_d" | "schwarzd" => Ok(TpmsKind::Diamond),
        "lidinoid" => Ok(TpmsKind::Lidinoid),
        other => Err(format!(
            "unknown TPMS kind '{other}' (expected gyroid | schwarz_p | diamond | lidinoid)"
        )),
    }
}

fn parse_vec2(v: &Json, label: &str) -> Result<V2, String> {
    let arr = v
        .as_array()
        .ok_or_else(|| format!("'{label}' must be a 2-element number array"))?;
    if arr.len() != 2 {
        return Err(format!("'{label}' must have length 2, got {}", arr.len()));
    }
    let x = arr[0]
        .as_f64()
        .ok_or_else(|| format!("'{label}[0]' must be a number"))?;
    let y = arr[1]
        .as_f64()
        .ok_or_else(|| format!("'{label}[1]' must be a number"))?;
    if !x.is_finite() || !y.is_finite() {
        return Err(format!("'{label}' must contain finite numbers"));
    }
    Ok([x, y])
}

fn parse_vec3(v: &Json, label: &str) -> Result<V3, String> {
    let arr = v
        .as_array()
        .ok_or_else(|| format!("'{label}' must be a 3-element number array"))?;
    if arr.len() != 3 {
        return Err(format!("'{label}' must have length 3, got {}", arr.len()));
    }
    let x = arr[0]
        .as_f64()
        .ok_or_else(|| format!("'{label}[0]' must be a number"))?;
    let y = arr[1]
        .as_f64()
        .ok_or_else(|| format!("'{label}[1]' must be a number"))?;
    let z = arr[2]
        .as_f64()
        .ok_or_else(|| format!("'{label}[2]' must be a number"))?;
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Err(format!("'{label}' must contain finite numbers"));
    }
    Ok([x, y, z])
}

fn parse_bbox_2d(v: &Json) -> Result<[V2; 2], String> {
    let arr = v
        .as_array()
        .ok_or("'bbox' for 2D must be [[xmin, ymin], [xmax, ymax]]")?;
    if arr.len() != 2 {
        return Err(format!("'bbox' must have 2 corners, got {}", arr.len()));
    }
    let lo = parse_vec2(&arr[0], "bbox[0]")?;
    let hi = parse_vec2(&arr[1], "bbox[1]")?;
    if hi[0] <= lo[0] || hi[1] <= lo[1] {
        return Err("2D 'bbox' max corner must be strictly greater than min corner".into());
    }
    Ok([lo, hi])
}

fn parse_bbox_3d(v: &Json) -> Result<[V3; 2], String> {
    let arr = v
        .as_array()
        .ok_or("'bbox' for 3D must be [[xmin, ymin, zmin], [xmax, ymax, zmax]]")?;
    if arr.len() != 2 {
        return Err(format!("'bbox' must have 2 corners, got {}", arr.len()));
    }
    let lo = parse_vec3(&arr[0], "bbox[0]")?;
    let hi = parse_vec3(&arr[1], "bbox[1]")?;
    if hi[0] <= lo[0] || hi[1] <= lo[1] || hi[2] <= lo[2] {
        return Err("3D 'bbox' max corner must be strictly greater than min corner".into());
    }
    Ok([lo, hi])
}

fn pad_bbox_2d(bb: [V2; 2], frac: f64, min_pad: f64) -> [V2; 2] {
    let sx = (bb[1][0] - bb[0][0]).abs();
    let sy = (bb[1][1] - bb[0][1]).abs();
    let px = (sx * frac).max(min_pad);
    let py = (sy * frac).max(min_pad);
    [[bb[0][0] - px, bb[0][1] - py], [bb[1][0] + px, bb[1][1] + py]]
}

fn pad_bbox_3d(bb: [V3; 2], frac: f64, min_pad: f64) -> [V3; 2] {
    let sx = (bb[1][0] - bb[0][0]).abs();
    let sy = (bb[1][1] - bb[0][1]).abs();
    let sz = (bb[1][2] - bb[0][2]).abs();
    let px = (sx * frac).max(min_pad);
    let py = (sy * frac).max(min_pad);
    let pz = (sz * frac).max(min_pad);
    [
        [bb[0][0] - px, bb[0][1] - py, bb[0][2] - pz],
        [bb[1][0] + px, bb[1][1] + py, bb[1][2] + pz],
    ]
}

fn union_bb2(a: Option<[V2; 2]>, b: Option<[V2; 2]>) -> Option<[V2; 2]> {
    match (a, b) {
        (Some(x), Some(y)) => Some([
            [x[0][0].min(y[0][0]), x[0][1].min(y[0][1])],
            [x[1][0].max(y[1][0]), x[1][1].max(y[1][1])],
        ]),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn intersect_bb2(a: Option<[V2; 2]>, b: Option<[V2; 2]>) -> Option<[V2; 2]> {
    match (a, b) {
        (Some(x), Some(y)) => {
            let lo = [x[0][0].max(y[0][0]), x[0][1].max(y[0][1])];
            let hi = [x[1][0].min(y[1][0]), x[1][1].min(y[1][1])];
            if hi[0] > lo[0] && hi[1] > lo[1] {
                Some([lo, hi])
            } else {
                union_bb2(Some(x), Some(y))
            }
        }
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn infer_bbox_2d_opt(sdf: &Implicit2D) -> Option<[V2; 2]> {
    match sdf {
        Implicit2D::Circle { center, radius } => {
            let r = radius.abs();
            Some([[center[0] - r, center[1] - r], [center[0] + r, center[1] + r]])
        }
        Implicit2D::Annulus {
            center,
            inner_radius,
            outer_radius,
        } => {
            let r = inner_radius.abs().max(outer_radius.abs());
            Some([[center[0] - r, center[1] - r], [center[0] + r, center[1] + r]])
        }
        Implicit2D::OrientedRect {
            center,
            half_extents,
            angle_rad,
        }
        | Implicit2D::RoundedRect {
            center,
            half_extents,
            angle_rad,
            ..
        } => {
            let (s, c) = angle_rad.sin_cos();
            let ex = half_extents[0].abs() * c.abs() + half_extents[1].abs() * s.abs();
            let ey = half_extents[0].abs() * s.abs() + half_extents[1].abs() * c.abs();
            Some([
                [center[0] - ex, center[1] - ey],
                [center[0] + ex, center[1] + ey],
            ])
        }
        Implicit2D::Capsule { a, b, radius } => {
            let r = radius.abs();
            Some([
                [a[0].min(b[0]) - r, a[1].min(b[1]) - r],
                [a[0].max(b[0]) + r, a[1].max(b[1]) + r],
            ])
        }
        Implicit2D::ArcSlot {
            center,
            radius,
            half_width,
            ..
        } => {
            let r = radius.abs() + half_width.abs();
            Some([[center[0] - r, center[1] - r], [center[0] + r, center[1] + r]])
        }
        Implicit2D::Polygon { vertices } => {
            if vertices.is_empty() {
                return None;
            }
            let mut lo = [f64::INFINITY; 2];
            let mut hi = [f64::NEG_INFINITY; 2];
            for p in vertices {
                lo[0] = lo[0].min(p[0]);
                lo[1] = lo[1].min(p[1]);
                hi[0] = hi[0].max(p[0]);
                hi[1] = hi[1].max(p[1]);
            }
            Some([lo, hi])
        }
        Implicit2D::HalfPlane { .. } => None,
        Implicit2D::BSplineField2D { domain, .. } => match *domain {
            BSplineDomain2D::Cartesian {
                x_min,
                x_max,
                y_min,
                y_max,
            } => Some([[x_min, y_min], [x_max, y_max]]),
            BSplineDomain2D::Polar { r_max, .. } => {
                let r = r_max.abs();
                Some([[-r, -r], [r, r]])
            }
        },
        Implicit2D::RbfField2D {
            centers, radius, ..
        } => {
            if centers.is_empty() {
                return None;
            }
            let r = radius.abs();
            let mut lo = [f64::INFINITY; 2];
            let mut hi = [f64::NEG_INFINITY; 2];
            for c in centers {
                lo[0] = lo[0].min(c[0] - r);
                lo[1] = lo[1].min(c[1] - r);
                hi[0] = hi[0].max(c[0] + r);
                hi[1] = hi[1].max(c[1] + r);
            }
            Some([lo, hi])
        }
        Implicit2D::DensityGrid2D {
            origin,
            dx,
            dy,
            nx,
            ny,
            ..
        } => Some([
            *origin,
            [
                origin[0] + nx.saturating_sub(1) as f64 * dx,
                origin[1] + ny.saturating_sub(1) as f64 * dy,
            ],
        ]),
        Implicit2D::Union { a, b } | Implicit2D::SmoothUnion { a, b, .. } => {
            union_bb2(infer_bbox_2d_opt(a), infer_bbox_2d_opt(b))
        }
        Implicit2D::Intersect { a, b } | Implicit2D::SmoothIntersect { a, b, .. } => {
            intersect_bb2(infer_bbox_2d_opt(a), infer_bbox_2d_opt(b))
        }
        Implicit2D::Subtract { a, .. } | Implicit2D::SmoothSubtract { a, .. } => {
            infer_bbox_2d_opt(a)
        }
        Implicit2D::SmoothUnionAll { items, .. } => {
            items
                .iter()
                .fold(None, |acc, it| union_bb2(acc, infer_bbox_2d_opt(it)))
        }
        Implicit2D::Offset { inner, d } => infer_bbox_2d_opt(inner).map(|bb| {
            let p = d.max(0.0);
            [[bb[0][0] - p, bb[0][1] - p], [bb[1][0] + p, bb[1][1] + p]]
        }),
        Implicit2D::Shell { inner, thickness } => infer_bbox_2d_opt(inner).map(|bb| {
            let p = 0.5 * thickness.abs();
            [[bb[0][0] - p, bb[0][1] - p], [bb[1][0] + p, bb[1][1] + p]]
        }),
        Implicit2D::Translate { inner, offset } => infer_bbox_2d_opt(inner).map(|bb| {
            [
                [bb[0][0] + offset[0], bb[0][1] + offset[1]],
                [bb[1][0] + offset[0], bb[1][1] + offset[1]],
            ]
        }),
        Implicit2D::Rotate { inner, angle_rad } => infer_bbox_2d_opt(inner).map(|bb| {
            let (s, c) = angle_rad.sin_cos();
            let corners = [
                [bb[0][0], bb[0][1]],
                [bb[1][0], bb[0][1]],
                [bb[1][0], bb[1][1]],
                [bb[0][0], bb[1][1]],
            ];
            let mut lo = [f64::INFINITY; 2];
            let mut hi = [f64::NEG_INFINITY; 2];
            for p in corners {
                let rx = c * p[0] - s * p[1];
                let ry = s * p[0] + c * p[1];
                lo[0] = lo[0].min(rx);
                lo[1] = lo[1].min(ry);
                hi[0] = hi[0].max(rx);
                hi[1] = hi[1].max(ry);
            }
            [lo, hi]
        }),
        Implicit2D::Scale { inner, factor } => {
            let f = factor.abs().max(1e-12);
            infer_bbox_2d_opt(inner).map(|bb| {
                [
                    [bb[0][0] * f, bb[0][1] * f],
                    [bb[1][0] * f, bb[1][1] * f],
                ]
            })
        }
        Implicit2D::Mirror {
            inner,
            normal,
            offset,
        } => infer_bbox_2d_opt(inner).map(|bb| {
            let len = normal[0].hypot(normal[1]).max(1e-30);
            let nx = normal[0] / len;
            let ny = normal[1] / len;
            let mut lo = bb[0];
            let mut hi = bb[1];
            for px in [bb[0][0], bb[1][0]] {
                for py in [bb[0][1], bb[1][1]] {
                    let d = px * nx + py * ny - offset;
                    let rx = px - 2.0 * d * nx;
                    let ry = py - 2.0 * d * ny;
                    lo[0] = lo[0].min(rx);
                    lo[1] = lo[1].min(ry);
                    hi[0] = hi[0].max(rx);
                    hi[1] = hi[1].max(ry);
                }
            }
            [lo, hi]
        }),
        Implicit2D::PolarArray { inner, .. } | Implicit2D::DihedralFold { inner, .. } => {
            infer_bbox_2d_opt(inner).map(|bb| {
                let r = bb[0][0]
                    .abs()
                    .max(bb[1][0].abs())
                    .hypot(bb[0][1].abs().max(bb[1][1].abs()));
                [[-r, -r], [r, r]]
            })
        }
    }
}

fn infer_bbox_2d(sdf: &Implicit2D) -> [V2; 2] {
    let raw = infer_bbox_2d_opt(sdf).unwrap_or([[-0.05, -0.05], [0.05, 0.05]]);
    pad_bbox_2d(raw, 0.08, 0.002)
}

fn union_bb3(a: Option<[V3; 2]>, b: Option<[V3; 2]>) -> Option<[V3; 2]> {
    match (a, b) {
        (Some(x), Some(y)) => Some([
            [
                x[0][0].min(y[0][0]),
                x[0][1].min(y[0][1]),
                x[0][2].min(y[0][2]),
            ],
            [
                x[1][0].max(y[1][0]),
                x[1][1].max(y[1][1]),
                x[1][2].max(y[1][2]),
            ],
        ]),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn intersect_bb3(a: Option<[V3; 2]>, b: Option<[V3; 2]>) -> Option<[V3; 2]> {
    match (a, b) {
        (Some(x), Some(y)) => {
            let lo = [
                x[0][0].max(y[0][0]),
                x[0][1].max(y[0][1]),
                x[0][2].max(y[0][2]),
            ];
            let hi = [
                x[1][0].min(y[1][0]),
                x[1][1].min(y[1][1]),
                x[1][2].min(y[1][2]),
            ];
            if hi[0] > lo[0] && hi[1] > lo[1] && hi[2] > lo[2] {
                Some([lo, hi])
            } else {
                union_bb3(Some(x), Some(y))
            }
        }
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn infer_bbox_3d_opt(sdf: &Implicit3D) -> Option<[V3; 2]> {
    match sdf {
        Implicit3D::Box {
            center,
            half_extents,
        }
        | Implicit3D::RoundedBox {
            center,
            half_extents,
            ..
        } => Some([
            [
                center[0] - half_extents[0].abs(),
                center[1] - half_extents[1].abs(),
                center[2] - half_extents[2].abs(),
            ],
            [
                center[0] + half_extents[0].abs(),
                center[1] + half_extents[1].abs(),
                center[2] + half_extents[2].abs(),
            ],
        ]),
        Implicit3D::Sphere { center, radius } => {
            let r = radius.abs();
            Some([
                [center[0] - r, center[1] - r, center[2] - r],
                [center[0] + r, center[1] + r, center[2] + r],
            ])
        }
        Implicit3D::Cylinder { a, b, radius } | Implicit3D::Capsule3D { a, b, radius } => {
            let r = radius.abs();
            Some([
                [
                    a[0].min(b[0]) - r,
                    a[1].min(b[1]) - r,
                    a[2].min(b[2]) - r,
                ],
                [
                    a[0].max(b[0]) + r,
                    a[1].max(b[1]) + r,
                    a[2].max(b[2]) + r,
                ],
            ])
        }
        Implicit3D::Cone { a, b, ra, rb } => {
            let r = ra.abs().max(rb.abs());
            Some([
                [
                    a[0].min(b[0]) - r,
                    a[1].min(b[1]) - r,
                    a[2].min(b[2]) - r,
                ],
                [
                    a[0].max(b[0]) + r,
                    a[1].max(b[1]) + r,
                    a[2].max(b[2]) + r,
                ],
            ])
        }
        Implicit3D::Torus {
            center,
            major_radius,
            minor_radius,
            ..
        } => {
            let r = major_radius.abs() + minor_radius.abs();
            Some([
                [center[0] - r, center[1] - r, center[2] - r],
                [center[0] + r, center[1] + r, center[2] + r],
            ])
        }
        Implicit3D::ExtrudeZ { profile, z0, z1 } => {
            let bb2 = infer_bbox_2d_opt(profile)?;
            Some([
                [bb2[0][0], bb2[0][1], z0.min(*z1)],
                [bb2[1][0], bb2[1][1], z0.max(*z1)],
            ])
        }
        Implicit3D::RevolveY { profile, offset_r } => {
            let bb2 = infer_bbox_2d_opt(profile)?;
            let r = (bb2[1][0] + offset_r).abs().max((bb2[0][0] + offset_r).abs());
            Some([[-r, bb2[0][1], -r], [r, bb2[1][1], r]])
        }
        Implicit3D::RevolveZ { profile, offset_r } => {
            let bb2 = infer_bbox_2d_opt(profile)?;
            let r = (bb2[1][0] + offset_r).abs().max((bb2[0][0] + offset_r).abs());
            Some([[-r, -r, bb2[0][1]], [r, r, bb2[1][1]]])
        }
        Implicit3D::Tpms { .. } => None,
        Implicit3D::DensityGrid3D {
            origin,
            dx,
            dy,
            dz,
            nx,
            ny,
            nz,
            ..
        } => Some([
            *origin,
            [
                origin[0] + nx.saturating_sub(1) as f64 * dx,
                origin[1] + ny.saturating_sub(1) as f64 * dy,
                origin[2] + nz.saturating_sub(1) as f64 * dz,
            ],
        ]),
        Implicit3D::BSplineField3D { min, max, .. } => Some([*min, *max]),
        Implicit3D::RbfField3D {
            centers, radius, ..
        } => {
            if centers.is_empty() {
                return None;
            }
            let r = radius.abs();
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for c in centers {
                for k in 0..3 {
                    lo[k] = lo[k].min(c[k] - r);
                    hi[k] = hi[k].max(c[k] + r);
                }
            }
            Some([lo, hi])
        }
        Implicit3D::TriSurfaceSdf { verts, .. } => {
            if verts.is_empty() {
                return None;
            }
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for v in verts {
                for k in 0..3 {
                    lo[k] = lo[k].min(v[k]);
                    hi[k] = hi[k].max(v[k]);
                }
            }
            Some([lo, hi])
        }
        Implicit3D::Union { a, b } | Implicit3D::SmoothUnion { a, b, .. } => {
            union_bb3(infer_bbox_3d_opt(a), infer_bbox_3d_opt(b))
        }
        Implicit3D::Intersect { a, b } | Implicit3D::SmoothIntersect { a, b, .. } => {
            intersect_bb3(infer_bbox_3d_opt(a), infer_bbox_3d_opt(b))
        }
        Implicit3D::Subtract { a, .. } | Implicit3D::SmoothSubtract { a, .. } => {
            infer_bbox_3d_opt(a)
        }
        Implicit3D::SmoothUnionAll { items, .. } => {
            items
                .iter()
                .fold(None, |acc, it| union_bb3(acc, infer_bbox_3d_opt(it)))
        }
        Implicit3D::Offset { inner, d } => infer_bbox_3d_opt(inner).map(|bb| {
            let p = d.max(0.0);
            [
                [bb[0][0] - p, bb[0][1] - p, bb[0][2] - p],
                [bb[1][0] + p, bb[1][1] + p, bb[1][2] + p],
            ]
        }),
        Implicit3D::Shell { inner, thickness } => infer_bbox_3d_opt(inner).map(|bb| {
            let p = 0.5 * thickness.abs();
            [
                [bb[0][0] - p, bb[0][1] - p, bb[0][2] - p],
                [bb[1][0] + p, bb[1][1] + p, bb[1][2] + p],
            ]
        }),
        Implicit3D::Translate { inner, offset } => infer_bbox_3d_opt(inner).map(|bb| {
            [
                [
                    bb[0][0] + offset[0],
                    bb[0][1] + offset[1],
                    bb[0][2] + offset[2],
                ],
                [
                    bb[1][0] + offset[0],
                    bb[1][1] + offset[1],
                    bb[1][2] + offset[2],
                ],
            ]
        }),
        Implicit3D::Rotate { inner, .. } => infer_bbox_3d_opt(inner).map(|bb| {
            let rx = bb[0][0].abs().max(bb[1][0].abs());
            let ry = bb[0][1].abs().max(bb[1][1].abs());
            let rz = bb[0][2].abs().max(bb[1][2].abs());
            let r = (rx * rx + ry * ry + rz * rz).sqrt();
            [[-r, -r, -r], [r, r, r]]
        }),
        Implicit3D::Scale { inner, factor } => {
            let f = factor.abs().max(1e-12);
            infer_bbox_3d_opt(inner).map(|bb| {
                [
                    [bb[0][0] * f, bb[0][1] * f, bb[0][2] * f],
                    [bb[1][0] * f, bb[1][1] * f, bb[1][2] * f],
                ]
            })
        }
        Implicit3D::Mirror {
            inner,
            normal,
            offset,
        } => infer_bbox_3d_opt(inner).map(|bb| {
            let len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
                .sqrt()
                .max(1e-30);
            let n = [normal[0] / len, normal[1] / len, normal[2] / len];
            let mut lo = bb[0];
            let mut hi = bb[1];
            for px in [bb[0][0], bb[1][0]] {
                for py in [bb[0][1], bb[1][1]] {
                    for pz in [bb[0][2], bb[1][2]] {
                        let d = px * n[0] + py * n[1] + pz * n[2] - offset;
                        let r = [
                            px - 2.0 * d * n[0],
                            py - 2.0 * d * n[1],
                            pz - 2.0 * d * n[2],
                        ];
                        for k in 0..3 {
                            lo[k] = lo[k].min(r[k]);
                            hi[k] = hi[k].max(r[k]);
                        }
                    }
                }
            }
            [lo, hi]
        }),
        Implicit3D::PolarArray { inner, .. } | Implicit3D::DihedralFold { inner, .. } => {
            infer_bbox_3d_opt(inner).map(|bb| {
                let r = bb[0][0]
                    .abs()
                    .max(bb[1][0].abs())
                    .hypot(bb[0][1].abs().max(bb[1][1].abs()));
                [[-r, -r, bb[0][2]], [r, r, bb[1][2]]]
            })
        }
    }
}

fn infer_bbox_3d(sdf: &Implicit3D) -> [V3; 2] {
    let raw = infer_bbox_3d_opt(sdf).unwrap_or([[-0.05, -0.05, -0.05], [0.05, 0.05, 0.05]]);
    pad_bbox_3d(raw, 0.08, 0.002)
}

fn build_preset(preset: &str, params: Option<&Json>) -> Result<ResolvedImplicit, String> {
    let key = preset.trim().to_ascii_lowercase();
    match key.as_str() {
        "ipm_rotor_mmv" | "ipm_rotor_bspline" => {
            let base = if key == "ipm_rotor_mmv" {
                IpmRotorParams::default_8pole_mmv()
            } else {
                IpmRotorParams::default_8pole_bspline()
            };
            let mut v = serde_json::to_value(&base).map_err(|e| e.to_string())?;
            if let Some(ov) = params {
                merge_json_object(&mut v, ov);
            }
            let parsed: IpmRotorParams = serde_json::from_value(v)
                .map_err(|e| format!("invalid parameter override for preset '{key}': {e}"))?;
            let multi = ipm_rotor_sector_implicit(&parsed);
            let raw_bb = multi.bbox().unwrap_or([[-0.09, -0.09], [0.09, 0.09]]);
            let bbox = pad_bbox_2d(raw_bb, 0.05, 0.002);
            Ok(ResolvedImplicit::Multi2D {
                multi,
                bbox,
                preset: Some(key),
            })
        }
        "ribbed_gearbox_3d" => {
            let mut v =
                serde_json::to_value(GearboxHousingParams::default()).map_err(|e| e.to_string())?;
            if let Some(ov) = params {
                merge_json_object(&mut v, ov);
            }
            let parsed: GearboxHousingParams = serde_json::from_value(v)
                .map_err(|e| format!("invalid parameter override for 'ribbed_gearbox_3d': {e}"))?;
            let multi = ribbed_gearbox_housing_3d(&parsed);
            let raw_bb = multi
                .bbox()
                .unwrap_or([[-0.18, -0.15, -0.12], [0.18, 0.15, 0.12]]);
            let bbox = pad_bbox_3d(raw_bb, 0.06, 0.008);
            Ok(ResolvedImplicit::Multi3D {
                multi,
                bbox,
                preset: Some(key),
                gearbox_params: Some(parsed),
                assembly_id: None,
            })
        }
        "tpms_gyroid_panel" => {
            let mut panel = GradedTpmsPanelTopOpt::default();
            let mut theta = panel.baseline().unwrap_or(vec![0.0032, 0.0, 0.0, 0.0, 0.0, 0.0028]);
            if let Some(ov) = params {
                if let Some(tk) = s_arg(ov, "tpms_kind").or_else(|| s_arg(ov, "kind")) {
                    panel.tpms_kind = parse_tpms_kind(tk)?;
                }
                if let Some(ps) = arg(ov, "panel_size") {
                    panel.panel_size = parse_vec3(ps, "params.panel_size")?;
                }
                if let Some(cs) = arg(ov, "cell_size") {
                    panel.cell_size = parse_vec3(cs, "params.cell_size")?;
                }
                if let Some(t0) = f_arg(ov, "base_thickness")? {
                    theta[0] = t0;
                }
                if let Some(gx) = f_arg(ov, "grade_x")? {
                    theta[1] = gx;
                }
                if let Some(gz) = f_arg(ov, "grade_z")? {
                    theta[2] = gz;
                }
                if let Some(gx2) = f_arg(ov, "grade_x2")? {
                    theta[3] = gx2;
                }
                if let Some(gr) = f_arg(ov, "grade_r")? {
                    theta[4] = gr;
                }
                if let Some(sk) = f_arg(ov, "skin_thickness")? {
                    theta[5] = sk;
                }
                if let Some(bk) = f_arg(ov, "skin_blend_k")? {
                    panel.skin_blend_k = bk.max(0.0);
                }
            }
            let (sdf, bbox) = panel.build_implicit(&theta)?;
            Ok(ResolvedImplicit::Single3D {
                sdf,
                bbox,
                preset: Some(key),
            })
        }
        other => Err(format!(
            "unknown implicit geometry preset '{other}'; valid presets: ipm_rotor_mmv, ipm_rotor_bspline, ribbed_gearbox_3d, tpms_gyroid_panel"
        )),
    }
}

fn resolve_implicit(acc: Option<&dyn Access>, a: &Json) -> Result<ResolvedImplicit, String> {
    let dim_hint = s_arg(a, "dim").map(|d| d.trim().to_ascii_lowercase());
    if let Some(ref d) = dim_hint
        && d != "2d"
        && d != "3d"
    {
        return Err(format!("'dim' must be '2d' or '3d' (got '{d}')"));
    }

    let mut resolved = if let Some(asm_id) = s_arg(a, "assembly_id") {
        let acc = acc.ok_or_else(|| {
            "'assembly_id' requires an active project session (invoke through MCP/pyomp Session with an open model containing an AssemblyAsset or GeometryAsset)".to_string()
        })?;
        let sdf_res = u_arg(a, "resolution")?.unwrap_or(32).clamp(12, 64);
        let slot: Arc<Mutex<Option<CadDomainSdf3D>>> = Arc::new(Mutex::new(None));
        let slot_cl = Arc::clone(&slot);
        let query = asm_id.to_string();
        let grid_res = [sdf_res, sdf_res, sdf_res];
        acc.edit(
            "cad_assembly_to_multiregion_sdf_3d",
            Box::new(move |c| {
                let dom = cad_assembly_to_multiregion_sdf_3d(c.project, &query, grid_res)?;
                *slot_cl.lock().unwrap_or_else(|e| e.into_inner()) = Some(dom);
                Ok(Json::Null)
            }),
        )?;
        let dom = slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .ok_or_else(|| "failed to extract CAD assembly SDF from project".to_string())?;
        let label = if asm_id.trim().is_empty() {
            dom.part_names
                .first()
                .cloned()
                .unwrap_or_else(|| "active_assembly".to_string())
        } else {
            asm_id.trim().to_string()
        };
        ResolvedImplicit::Multi3D {
            multi: dom.sdf,
            bbox: dom.bbox,
            preset: None,
            gearbox_params: None,
            assembly_id: Some(label),
        }
    } else if let Some(preset) = s_arg(a, "preset") {
        build_preset(preset, arg(a, "params"))?
    } else if let Some(geom_val) = arg(a, "geometry") {
        let is_multi = geom_val.get("regions").is_some();
        match (dim_hint.as_deref(), is_multi) {
            (Some("2d"), true) => {
                let multi: MultiRegionImplicit2D = serde_json::from_value(geom_val.clone())
                    .map_err(|e| format!("invalid MultiRegionImplicit2D JSON: {e}"))?;
                let raw = multi.bbox().unwrap_or([[-0.05, -0.05], [0.05, 0.05]]);
                ResolvedImplicit::Multi2D {
                    multi,
                    bbox: pad_bbox_2d(raw, 0.05, 0.002),
                    preset: None,
                }
            }
            (Some("3d"), true) => {
                let multi: MultiRegionImplicit3D = serde_json::from_value(geom_val.clone())
                    .map_err(|e| format!("invalid MultiRegionImplicit3D JSON: {e}"))?;
                let raw = multi
                    .bbox()
                    .unwrap_or([[-0.05, -0.05, -0.05], [0.05, 0.05, 0.05]]);
                ResolvedImplicit::Multi3D {
                    multi,
                    bbox: pad_bbox_3d(raw, 0.06, 0.004),
                    preset: None,
                    gearbox_params: None,
                    assembly_id: None,
                }
            }
            (Some("2d"), false) => {
                let sdf: Implicit2D = serde_json::from_value(geom_val.clone())
                    .map_err(|e| format!("invalid Implicit2D JSON: {e}"))?;
                let bbox = infer_bbox_2d(&sdf);
                ResolvedImplicit::Single2D {
                    sdf,
                    bbox,
                    preset: None,
                }
            }
            (Some("3d"), false) => {
                let sdf: Implicit3D = serde_json::from_value(geom_val.clone())
                    .map_err(|e| format!("invalid Implicit3D JSON: {e}"))?;
                let bbox = infer_bbox_3d(&sdf);
                ResolvedImplicit::Single3D {
                    sdf,
                    bbox,
                    preset: None,
                }
            }
            (None, true) => {
                if let Ok(multi) = serde_json::from_value::<MultiRegionImplicit2D>(geom_val.clone())
                {
                    let raw = multi.bbox().unwrap_or([[-0.05, -0.05], [0.05, 0.05]]);
                    ResolvedImplicit::Multi2D {
                        multi,
                        bbox: pad_bbox_2d(raw, 0.05, 0.002),
                        preset: None,
                    }
                } else if let Ok(multi) =
                    serde_json::from_value::<MultiRegionImplicit3D>(geom_val.clone())
                {
                    let raw = multi
                        .bbox()
                        .unwrap_or([[-0.05, -0.05, -0.05], [0.05, 0.05, 0.05]]);
                    ResolvedImplicit::Multi3D {
                        multi,
                        bbox: pad_bbox_3d(raw, 0.06, 0.004),
                        preset: None,
                        gearbox_params: None,
                        assembly_id: None,
                    }
                } else {
                    let e2 = serde_json::from_value::<MultiRegionImplicit2D>(geom_val.clone())
                        .err()
                        .map(|e| e.to_string())
                        .unwrap_or_default();
                    let e3 = serde_json::from_value::<MultiRegionImplicit3D>(geom_val.clone())
                        .err()
                        .map(|e| e.to_string())
                        .unwrap_or_default();
                    return Err(format!(
                        "could not parse multi-region geometry as 2D ({e2}) or 3D ({e3}); pass 'dim': '2d' or '3d' for detailed diagnostics"
                    ));
                }
            }
            (None, false) => {
                if let Ok(sdf) = serde_json::from_value::<Implicit2D>(geom_val.clone()) {
                    let bbox = infer_bbox_2d(&sdf);
                    ResolvedImplicit::Single2D {
                        sdf,
                        bbox,
                        preset: None,
                    }
                } else if let Ok(sdf) = serde_json::from_value::<Implicit3D>(geom_val.clone()) {
                    let bbox = infer_bbox_3d(&sdf);
                    ResolvedImplicit::Single3D {
                        sdf,
                        bbox,
                        preset: None,
                    }
                } else {
                    let e2 = serde_json::from_value::<Implicit2D>(geom_val.clone())
                        .err()
                        .map(|e| e.to_string())
                        .unwrap_or_default();
                    let e3 = serde_json::from_value::<Implicit3D>(geom_val.clone())
                        .err()
                        .map(|e| e.to_string())
                        .unwrap_or_default();
                    return Err(format!(
                        "could not parse geometry as Implicit2D ({e2}) or Implicit3D ({e3}); check 'kind' tag and SI coordinate lengths"
                    ));
                }
            }
            (Some(other), _) => {
                return Err(format!("unsupported dim '{other}' (expected \"2d\" or \"3d\")"));
            }
        }
    } else {
        return Err(
            "provide 'geometry' (Implicit2D/3D or MultiRegionImplicit2D/3D JSON), 'preset' ('ipm_rotor_mmv' | 'ipm_rotor_bspline' | 'ribbed_gearbox_3d' | 'tpms_gyroid_panel'), or 'assembly_id' (active project CAD assembly or geometry asset)"
                .into(),
        );
    };

    // Apply explicit bbox override if provided
    if let Some(bb_val) = arg(a, "bbox") {
        match &mut resolved {
            ResolvedImplicit::Single2D { bbox, .. } | ResolvedImplicit::Multi2D { bbox, .. } => {
                *bbox = parse_bbox_2d(bb_val)?;
            }
            ResolvedImplicit::Single3D { bbox, .. } | ResolvedImplicit::Multi3D { bbox, .. } => {
                *bbox = parse_bbox_3d(bb_val)?;
            }
        }
    }

    Ok(resolved)
}

fn integrate_sdf_2d(sdf: &Implicit2D, bbox: [V2; 2], n: usize) -> (f64, f64, f64, f64) {
    let nx = n.max(8);
    let ny = n.max(8);
    let dx = (bbox[1][0] - bbox[0][0]) / nx as f64;
    let dy = (bbox[1][1] - bbox[0][1]) / ny as f64;
    let cell = (dx * dy).abs();
    let mut inside = 0usize;
    let mut phi_min = f64::INFINITY;
    let mut phi_max = f64::NEG_INFINITY;
    for i in 0..nx {
        let x = bbox[0][0] + (i as f64 + 0.5) * dx;
        for j in 0..ny {
            let y = bbox[0][1] + (j as f64 + 0.5) * dy;
            let v = sdf.eval([x, y]);
            if v.is_finite() {
                phi_min = phi_min.min(v);
                phi_max = phi_max.max(v);
                if v <= 0.0 {
                    inside += 1;
                }
            }
        }
    }
    let area = inside as f64 * cell;
    let fill = inside as f64 / (nx * ny) as f64;
    (area, fill, phi_min, phi_max)
}

fn integrate_sdf_3d(sdf: &Implicit3D, bbox: [V3; 2], n: usize) -> (f64, f64, f64, f64) {
    let nx = n.max(6);
    let ny = n.max(6);
    let nz = n.max(6);
    let dx = (bbox[1][0] - bbox[0][0]) / nx as f64;
    let dy = (bbox[1][1] - bbox[0][1]) / ny as f64;
    let dz = (bbox[1][2] - bbox[0][2]) / nz as f64;
    let cell = (dx * dy * dz).abs();
    let mut inside = 0usize;
    let mut phi_min = f64::INFINITY;
    let mut phi_max = f64::NEG_INFINITY;
    for i in 0..nx {
        let x = bbox[0][0] + (i as f64 + 0.5) * dx;
        for j in 0..ny {
            let y = bbox[0][1] + (j as f64 + 0.5) * dy;
            for k in 0..nz {
                let z = bbox[0][2] + (k as f64 + 0.5) * dz;
                let v = sdf.eval([x, y, z]);
                if v.is_finite() {
                    phi_min = phi_min.min(v);
                    phi_max = phi_max.max(v);
                    if v <= 0.0 {
                        inside += 1;
                    }
                }
            }
        }
    }
    let vol = inside as f64 * cell;
    let fill = inside as f64 / (nx * ny * nz) as f64;
    (vol, fill, phi_min, phi_max)
}

fn embed_canonical(val: &Json, include: bool) -> (Option<Json>, Option<String>) {
    if !include {
        return (None, None);
    }
    match serde_json::to_string(val) {
        Ok(s) if s.len() <= MAX_EMBED_GEOM_BYTES => (Some(val.clone()), None),
        Ok(s) => (
            None,
            Some(format!(
                "canonical geometry JSON ({} bytes) omitted to stay within MCP output limit ({MAX_EMBED_GEOM_BYTES} bytes)",
                s.len()
            )),
        ),
        Err(e) => (None, Some(format!("serialization skipped: {e}"))),
    }
}

fn role_label(role: &DomainRole) -> String {
    match role {
        DomainRole::DesignZone => "DesignZone".into(),
        DomainRole::PassiveSolid => "PassiveSolid".into(),
        DomainRole::PassiveVoid => "PassiveVoid".into(),
        DomainRole::FrozenSubdomain => "FrozenSubdomain".into(),
        DomainRole::ActiveMaterial(m) => format!("ActiveMaterial({m})"),
    }
}

// =================================================================================================
// Tool 1: define_implicit_geometry
// =================================================================================================

fn tool_define_implicit_geometry(acc: Option<&dyn Access>, a: &Json) -> Result<String, String> {
    let t0 = Instant::now();
    let resolved = resolve_implicit(acc, a)?;
    let blend_k = f_arg(a, "blend_k")?.unwrap_or(0.0).max(0.0);
    let include_geom = b_arg(a, "include_geometry")?.unwrap_or(true);

    let out = match resolved {
        ResolvedImplicit::Single2D { sdf, bbox, preset } => {
            let res = u_arg(a, "resolution")?.unwrap_or(64).clamp(8, 256);
            let (area_m2, fill, phi_min, phi_max) = integrate_sdf_2d(&sdf, bbox, res);
            let canon = serde_json::to_value(&sdf).map_err(|e| e.to_string())?;
            let (geom_field, omit_note) = embed_canonical(&canon, include_geom);
            let mut obj = json!({
                "dim": "2d",
                "representation": "implicit_2d",
                "preset": preset,
                "bbox_m": bbox,
                "extents_m": [bbox[1][0] - bbox[0][0], bbox[1][1] - bbox[0][1]],
                "grid_resolution": [res, res],
                "solid_area_m2": area_m2,
                "solid_area_mm2": area_m2 * 1e6,
                "bbox_fill_fraction": fill,
                "sdf_min_m": phi_min,
                "sdf_max_m": phi_max,
                "elapsed_ms": round2(t0.elapsed().as_secs_f64() * 1e3)
            });
            if let Some(g) = geom_field {
                obj["geometry"] = g;
            }
            if let Some(note) = omit_note {
                obj["geometry_note"] = Json::String(note);
            }
            obj
        }
        ResolvedImplicit::Multi2D {
            multi,
            bbox,
            preset,
        } => {
            let res = u_arg(a, "resolution")?.unwrap_or(64).clamp(8, 256);
            let eff = multi
                .to_effective_implicit(blend_k)
                .ok_or("MultiRegionImplicit2D contains no solid regions")?;
            let (area_m2, fill, phi_min, phi_max) = integrate_sdf_2d(&eff, bbox, res);
            let reg_areas = multi.region_areas_grid(bbox, res, res);
            let regions: Vec<Json> = multi
                .regions
                .iter()
                .map(|r| {
                    let am2 = reg_areas.get(&r.id).copied().unwrap_or(0.0);
                    json!({
                        "id": r.id,
                        "name": r.name,
                        "role": role_label(&r.role),
                        "area_m2": am2,
                        "area_mm2": am2 * 1e6
                    })
                })
                .collect();
            let canon = serde_json::to_value(&multi).map_err(|e| e.to_string())?;
            let (geom_field, omit_note) = embed_canonical(&canon, include_geom);
            let mut obj = json!({
                "dim": "2d",
                "representation": "multi_region_2d",
                "preset": preset,
                "bbox_m": bbox,
                "extents_m": [bbox[1][0] - bbox[0][0], bbox[1][1] - bbox[0][1]],
                "grid_resolution": [res, res],
                "solid_area_m2": area_m2,
                "solid_area_mm2": area_m2 * 1e6,
                "bbox_fill_fraction": fill,
                "sdf_min_m": phi_min,
                "sdf_max_m": phi_max,
                "regions": regions,
                "elapsed_ms": round2(t0.elapsed().as_secs_f64() * 1e3)
            });
            if let Some(g) = geom_field {
                obj["geometry"] = g;
            }
            if let Some(note) = omit_note {
                obj["geometry_note"] = Json::String(note);
            }
            obj
        }
        ResolvedImplicit::Single3D { sdf, bbox, preset } => {
            let res = u_arg(a, "resolution")?.unwrap_or(24).clamp(8, 64);
            let (vol_m3, fill, phi_min, phi_max) = integrate_sdf_3d(&sdf, bbox, res);
            let canon = serde_json::to_value(&sdf).map_err(|e| e.to_string())?;
            let (geom_field, omit_note) = embed_canonical(&canon, include_geom);
            let mut obj = json!({
                "dim": "3d",
                "representation": "implicit_3d",
                "preset": preset,
                "bbox_m": bbox,
                "extents_m": [
                    bbox[1][0] - bbox[0][0],
                    bbox[1][1] - bbox[0][1],
                    bbox[1][2] - bbox[0][2]
                ],
                "grid_resolution": [res, res, res],
                "solid_volume_m3": vol_m3,
                "solid_volume_cm3": vol_m3 * 1e6,
                "bbox_fill_fraction": fill,
                "sdf_min_m": phi_min,
                "sdf_max_m": phi_max,
                "elapsed_ms": round2(t0.elapsed().as_secs_f64() * 1e3)
            });
            if let Some(g) = geom_field {
                obj["geometry"] = g;
            }
            if let Some(note) = omit_note {
                obj["geometry_note"] = Json::String(note);
            }
            obj
        }
        ResolvedImplicit::Multi3D {
            multi,
            bbox,
            preset,
            assembly_id,
            ..
        } => {
            let res = u_arg(a, "resolution")?.unwrap_or(24).clamp(8, 64);
            let eff = multi
                .to_effective_implicit(blend_k)
                .ok_or("MultiRegionImplicit3D contains no solid regions")?;
            let (vol_m3, fill, phi_min, phi_max) = integrate_sdf_3d(&eff, bbox, res);
            let reg_vols = multi.region_volumes_grid(bbox, res, res, res);
            let regions: Vec<Json> = multi
                .regions
                .iter()
                .map(|r| {
                    let vm3 = reg_vols.get(&r.id).copied().unwrap_or(0.0);
                    json!({
                        "id": r.id,
                        "name": r.name,
                        "role": role_label(&r.role),
                        "volume_m3": vm3,
                        "volume_cm3": vm3 * 1e6
                    })
                })
                .collect();
            let canon = serde_json::to_value(&multi).map_err(|e| e.to_string())?;
            let (geom_field, omit_note) = embed_canonical(&canon, include_geom);
            let mut obj = json!({
                "dim": "3d",
                "representation": "multi_region_3d",
                "preset": preset,
                "bbox_m": bbox,
                "extents_m": [
                    bbox[1][0] - bbox[0][0],
                    bbox[1][1] - bbox[0][1],
                    bbox[1][2] - bbox[0][2]
                ],
                "grid_resolution": [res, res, res],
                "solid_volume_m3": vol_m3,
                "solid_volume_cm3": vol_m3 * 1e6,
                "bbox_fill_fraction": fill,
                "sdf_min_m": phi_min,
                "sdf_max_m": phi_max,
                "regions": regions,
                "elapsed_ms": round2(t0.elapsed().as_secs_f64() * 1e3)
            });
            if let Some(aid) = assembly_id {
                obj["assembly_id"] = Json::String(aid);
            }
            if let Some(g) = geom_field {
                obj["geometry"] = g;
            }
            if let Some(note) = omit_note {
                obj["geometry_note"] = Json::String(note);
            }
            obj
        }
    };

    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

// =================================================================================================
// Tool 2: check_implicit_dfm
// =================================================================================================

fn build_dfm_spec(a: &Json, is_3d: bool) -> Result<DfmSpec, String> {
    let mut spec = DfmSpec::default();
    if let Some(v) = f_arg(a, "min_wall_mm")? {
        if v <= 0.0 {
            return Err("'min_wall_mm' must be positive".into());
        }
        spec.min_wall_m = Some(v * 1e-3);
    }
    if let Some(v) = f_arg(a, "max_wall_mm")? {
        if v <= 0.0 {
            return Err("'max_wall_mm' must be positive".into());
        }
        spec.max_wall_m = Some(v * 1e-3);
    }
    if let Some(v) = f_arg(a, "min_fillet_radius_mm")? {
        if v <= 0.0 {
            return Err("'min_fillet_radius_mm' must be positive".into());
        }
        spec.min_curvature_radius_m = Some(v * 1e-3);
    }
    if let Some(v) = f_arg(a, "min_clearance_mm")? {
        if v < 0.0 {
            return Err("'min_clearance_mm' must be non-negative".into());
        }
        spec.min_clearance_m = Some(v * 1e-3);
    }
    if let Some(v) = f_arg(a, "max_overhang_deg")? {
        if !(0.0..=90.0).contains(&v) {
            return Err("'max_overhang_deg' must lie in [0, 90] deg".into());
        }
        spec.max_overhang_deg = Some(v);
    }
    if let Some(bd) = arg(a, "build_dir") {
        spec.build_dir = parse_vec3(bd, "build_dir")?;
    }
    if let Some(z_mm) = f_arg(a, "baseplate_z_mm")? {
        spec.baseplate_z = Some(z_mm * 1e-3);
    }
    if let Some(v) = f_arg(a, "min_draft_deg")? {
        if !(0.0..=90.0).contains(&v) {
            return Err("'min_draft_deg' must lie in [0, 90] deg".into());
        }
        spec.min_draft_deg = Some(v);
    }
    if let Some(dd) = arg(a, "draw_dir") {
        spec.draw_dir = parse_vec3(dd, "draw_dir")?;
    }
    if let Some(tp) = b_arg(a, "draft_two_part_mold")? {
        spec.draft_two_part_mold = tp;
    }
    if let Some(ci) = b_arg(a, "check_islands")? {
        spec.check_islands = ci;
    }
    if let Some(cv) = b_arg(a, "check_trapped_voids")? {
        spec.check_trapped_voids = cv;
    }
    if let Some(res) = u_arg(a, "resolution")? {
        if is_3d {
            let r = res.clamp(8, 64);
            spec.grid_res_3d = [r, r, r];
        } else {
            let r = res.clamp(16, 256);
            spec.grid_res_2d = [r, r];
        }
    }
    Ok(spec)
}

fn dfm_report_to_json(
    report: &DfmReport,
    dim: &str,
    bbox: Json,
    elapsed_ms: f64,
) -> Result<Json, String> {
    let mut val = serde_json::to_value(report).map_err(|e| e.to_string())?;
    if let Some(map) = val.as_object_mut() {
        map.insert("dim".into(), Json::String(dim.into()));
        map.insert(
            "criterion_status".into(),
            Json::String(
                if report.passed {
                    "meets_criterion"
                } else {
                    "outside_criterion"
                }
                .into(),
            ),
        );
        map.insert("bbox_m".into(), bbox);
        if report.min_wall_m.is_finite() {
            map.insert("min_wall_mm".into(), json!(report.min_wall_m * 1e3));
        }
        if report.max_wall_m.is_finite() {
            map.insert("max_wall_mm".into(), json!(report.max_wall_m * 1e3));
        }
        if report.min_curvature_radius_m.is_finite() {
            map.insert(
                "min_curvature_radius_mm".into(),
                json!(report.min_curvature_radius_m * 1e3),
            );
        }
        if report.min_clearance_m.is_finite() {
            map.insert(
                "min_clearance_mm".into(),
                json!(report.min_clearance_m * 1e3),
            );
        }
        map.insert("elapsed_ms".into(), json!(round2(elapsed_ms)));
    }
    Ok(val)
}

fn tool_check_implicit_dfm(acc: Option<&dyn Access>, a: &Json) -> Result<String, String> {
    let t0 = Instant::now();
    let resolved = resolve_implicit(acc, a)?;
    let blend_k = f_arg(a, "blend_k")?.unwrap_or(0.0).max(0.0);

    let (report, dim, bbox_json, assembly_id) = match resolved {
        ResolvedImplicit::Single2D { sdf, bbox, .. } => {
            let spec = build_dfm_spec(a, false)?;
            (evaluate_dfm_2d(&sdf, bbox, &spec), "2d", json!(bbox), None)
        }
        ResolvedImplicit::Multi2D { multi, bbox, .. } => {
            let spec = build_dfm_spec(a, false)?;
            (
                evaluate_dfm_multi_2d(&multi, bbox, &spec, blend_k),
                "2d",
                json!(bbox),
                None,
            )
        }
        ResolvedImplicit::Single3D { sdf, bbox, .. } => {
            let spec = build_dfm_spec(a, true)?;
            (evaluate_dfm_3d(&sdf, bbox, &spec), "3d", json!(bbox), None)
        }
        ResolvedImplicit::Multi3D {
            multi,
            bbox,
            assembly_id,
            ..
        } => {
            let spec = build_dfm_spec(a, true)?;
            (
                evaluate_dfm_multi_3d(&multi, bbox, &spec, blend_k),
                "3d",
                json!(bbox),
                assembly_id,
            )
        }
    };

    let mut out = dfm_report_to_json(&report, dim, bbox_json, t0.elapsed().as_secs_f64() * 1e3)?;
    if let Some(aid) = assembly_id {
        out["assembly_id"] = Json::String(aid);
    }
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

// =================================================================================================
// Tool 3: run_topopt_workflow
// =================================================================================================

fn parse_search_method(s: Option<&str>) -> Result<TopOptSearchMethod, String> {
    match s
        .unwrap_or("auto")
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_")
        .as_str()
    {
        "auto" => Ok(TopOptSearchMethod::Auto),
        "cascade_bo_ehvi" | "bo" | "ehvi" => Ok(TopOptSearchMethod::CascadeBoEhvi),
        "surrogate_nsga2" | "nsga2" => Ok(TopOptSearchMethod::SurrogateNsga2),
        "cascade_cma_es" | "cmaes" | "cma_es" => Ok(TopOptSearchMethod::CascadeCmaEs),
        "hybrid_bo_then_adjoint" | "hybrid" => Ok(TopOptSearchMethod::HybridBoThenAdjoint),
        other => Err(format!(
            "unknown search_method '{other}' (expected auto | cascade_bo_ehvi | surrogate_nsga2 | cascade_cma_es | hybrid_bo_then_adjoint)"
        )),
    }
}

fn summarize_study_result(
    workflow: &str,
    stages: &[crate::topopt::EvalStageSpec],
    res: &TopOptStudyResult,
) -> Json {
    let obj_map = |vals: &[f64]| -> Json {
        let mut m = serde_json::Map::new();
        for ((name, _, _), &v) in res.objective_specs.iter().zip(vals.iter()) {
            m.insert(name.clone(), json!(v));
        }
        Json::Object(m)
    };

    let baseline_json = res.baseline_candidate.as_ref().map(|c| {
        json!({
            "feasible": c.feasible,
            "max_violation": c.max_violation,
            "objectives": obj_map(&c.objectives),
            "highest_stage_reached": c.highest_stage_reached
        })
    });

    let best_cand = res
        .best_feasible_index
        .and_then(|idx| res.candidates.get(idx))
        .or_else(|| {
            res.candidates
                .iter()
                .min_by(|a, b| a.max_violation.total_cmp(&b.max_violation))
        });

    let best_json = best_cand.map(|c| {
        let mut params = serde_json::Map::new();
        for (vn, &val) in res.var_names.iter().zip(c.theta.iter()) {
            params.insert(vn.clone(), json!(val));
        }
        json!({
            "candidate_id": c.id,
            "feasible": c.feasible,
            "max_violation": c.max_violation,
            "objectives": obj_map(&c.objectives),
            "params": Json::Object(params),
            "metrics": c.metrics
        })
    });

    let pareto_front: Vec<Json> = res
        .pareto_indices
        .iter()
        .take(12)
        .filter_map(|&idx| res.candidates.get(idx))
        .map(|c| {
            json!({
                "candidate_id": c.id,
                "objectives": obj_map(&c.objectives)
            })
        })
        .collect();

    let binding_constraints: Vec<Json> = best_cand
        .map(|c| {
            let mut cs = c.constraints.clone();
            cs.sort_by(|a, b| b.violation.total_cmp(&a.violation));
            cs.into_iter()
                .take(10)
                .map(|cm| {
                    json!({
                        "name": cm.name,
                        "measured": cm.measured,
                        "limit": cm.limit,
                        "violation": cm.violation,
                        "unit": cm.unit,
                        "status": if cm.is_feasible() { "meets_criterion" } else { "outside_criterion" }
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let stage_cascade: Vec<Json> = stages
        .iter()
        .enumerate()
        .map(|(i, s)| {
            json!({
                "stage": i,
                "name": s.name,
                "gate": s.gate,
                "evals": res.stage_eval_counts.get(i).copied().unwrap_or(0),
                "passed": res.stage_pass_counts.get(i).copied().unwrap_or(0)
            })
        })
        .collect();

    let total_builds = res.total_evals.max(1);
    let rebuild_rate = res.rebuild_success_count as f64 / total_builds as f64;

    let feasible_count = res.candidates.iter().filter(|c| c.feasible).count();
    let status = if res.best_feasible_index.is_some() {
        "meets_criterion"
    } else {
        "outside_criterion"
    };

    json!({
        "workflow": workflow,
        "problem_name": res.problem_name,
        "status": status,
        "total_evals": res.total_evals,
        "feasible_evals": feasible_count,
        "elapsed_ms": round2(res.total_elapsed_ms),
        "objective_specs": res.objective_specs.iter().map(|(n, min, u)| json!({
            "name": n,
            "direction": if *min { "minimize" } else { "maximize" },
            "unit": u
        })).collect::<Vec<_>>(),
        "baseline": baseline_json,
        "best": best_json,
        "pareto_front_count": res.pareto_indices.len(),
        "pareto_front": pareto_front,
        "binding_constraints": binding_constraints,
        "stage_cascade": stage_cascade,
        "rebuild_reliability": {
            "exact_builds": res.rebuild_success_count,
            "total_builds": res.total_evals,
            "rate": rebuild_rate
        },
        "uq": res.uq_report,
        "disclaimer": crate::attest::DISCLAIMER
    })
}

fn fast_motor_harness_opts() -> MotorHarnessOptions {
    MotorHarnessOptions {
        stator_mesh_size_m: 0.0040,
        rotor_mesh_size_m: 0.0032,
        stator_n_arc: 24,
        stator_n_rad: 6,
        rotor_n_arc: 24,
        rotor_n_rad: 6,
        rotor_refine_passes: 2,
        n_angles: 3,
        id_grid_n: 3,
        iq_grid_n: 3,
        effmap_n_speed: 15,
        effmap_n_torque: 13,
        snapshot_nx: 32,
        snapshot_ny: 32,
    }
}

fn select_best_candidate(res: &TopOptStudyResult) -> Option<&crate::topopt::TopOptCandidate> {
    res.best_feasible_index
        .and_then(|idx| res.candidates.get(idx))
        .or_else(|| {
            res.candidates
                .iter()
                .min_by(|a, b| a.max_violation.total_cmp(&b.max_violation))
        })
}

fn parse_workflow_export(a: &Json) -> Result<Option<(PathBuf, String)>, String> {
    let path_opt = s_arg(a, "export_path").map(str::trim);
    let fmt_opt = s_arg(a, "export_format").map(|s| s.trim().to_ascii_lowercase());
    let Some(raw_path) = path_opt else {
        if fmt_opt.is_some() {
            return Err("'export_path' is required when 'export_format' is provided".into());
        }
        return Ok(None);
    };
    if raw_path.is_empty() {
        return Err("'export_path' must not be empty".into());
    }
    let path = PathBuf::from(raw_path);
    let fmt = match fmt_opt {
        Some(f) if !f.is_empty() => f,
        _ => match path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref()
        {
            Some("step") | Some("stp") => "step".to_string(),
            Some("stl") => "stl_binary".to_string(),
            Some("3mf") => "3mf".to_string(),
            Some("glb") => "glb".to_string(),
            Some("obj") => "obj".to_string(),
            Some("dxf") => "dxf".to_string(),
            Some("svg") => "svg".to_string(),
            Some("vtu") => "vtu".to_string(),
            _ => {
                return Err(
                    "could not infer 'export_format' from 'export_path' extension; pass 'export_format' (step | stl_binary | 3mf | glb | obj | dxf | svg | vtu)"
                        .into(),
                );
            }
        },
    };
    match fmt.as_str() {
        "step" | "stl_binary" | "stl_ascii" | "3mf" | "3mf_xml" | "glb" | "obj" | "dxf" | "svg"
        | "vtu" => Ok(Some((path, fmt))),
        other => Err(format!(
            "unsupported export_format '{other}' (expected step | stl_binary | 3mf | glb | obj | dxf | svg | vtu)"
        )),
    }
}

fn run_motor_workflow(
    workflow: &str,
    mut spec: MotorTopOptSpec,
    a: &Json,
    export_req: Option<(&Path, &str)>,
    cancel: &AtomicBool,
) -> Result<Json, String> {
    if let Some(sa) = f_arg(a, "sigma_allow_mpa")? {
        spec.sigma_allow_mpa = sa.max(10.0);
    }
    if let Some(mb) = f_arg(a, "min_bridge_mm")? {
        spec.dfm.min_outer_bridge_m = (mb * 1e-3).max(0.0004);
    }
    if let Some(t_pm) = f_arg(a, "pm_temp_c")? {
        spec.pm_temp_c = t_pm.clamp(-40.0, 220.0);
    }
    let mut topopt_mode = TopOptMode::ImplicitMmv;
    if let Some(m) = s_arg(a, "mode") {
        match m.trim().to_ascii_lowercase().as_str() {
            "mmv" | "mmv_vshape" => {
                spec.mode = MotorParamMode::MmvVShape { n_layers: 1 };
                topopt_mode = TopOptMode::ImplicitMmv;
            }
            "bspline" | "bspline_vshape" => {
                spec.mode = MotorParamMode::BSplineVShape {
                    nu: 4,
                    nv: 4,
                    theta_margin_rad: 0.03,
                };
                topopt_mode = TopOptMode::ImplicitLevelSet;
            }
            other => {
                return Err(format!(
                    "unknown motor mode '{other}' (expected 'mmv' or 'bspline')"
                ));
            }
        }
    }
    spec.wltc_rop_k = 12;
    let stack_length_m = spec.stack_length_m;

    let harness = CachedStatorMotorHarness::new(spec, fast_motor_harness_opts())?;
    let max_evals = u_arg(a, "max_evals")?.unwrap_or(10).clamp(2, 120);
    let method = parse_search_method(s_arg(a, "search_method"))?;
    let run_uq = b_arg(a, "run_uq")?.unwrap_or(false);
    let seed = u_arg(a, "seed")?.unwrap_or(42) as u64;
    let cfg = TopOptStudyConfig {
        mode: topopt_mode,
        method,
        max_evals,
        init_doe: (max_evals / 2).clamp(2, 16),
        batch_size: 4,
        seed,
        enable_stage0_rejection: true,
        polish_best: matches!(method, TopOptSearchMethod::HybridBoThenAdjoint),
        polish_max_evals: 8,
        run_tolerance_uq: run_uq,
        uq_samples: 12,
        uq_rel_sigma: 0.02,
        store_snapshots: export_req.is_some(),
    };
    let stages = harness.stages();
    let res = run_topopt_study(&harness, &cfg, cancel, None)?;
    let mut out = summarize_study_result(workflow, &stages, &res);
    if let Some((path, fmt)) = export_req {
        let best = select_best_candidate(&res)
            .ok_or_else(|| "motor workflow produced no candidate to export".to_string())?;
        let mut snap = best.snapshot.clone().unwrap_or_default();
        harness.render_full_motor_snapshot_and_3d(&best.theta, &mut snap);
        out["exported"] = export_snapshot_geometry(
            &snap,
            path,
            fmt,
            workflow,
            stack_length_m,
            Some("rotor_iron"),
        )?;
    }
    Ok(out)
}

fn run_gearbox_workflow(
    a: &Json,
    export_req: Option<(&Path, &str)>,
    cancel: &AtomicBool,
) -> Result<Json, String> {
    let mut prob = GearboxHousingTopOpt::default();
    prob.mesh_size_m = 0.024;
    prob.mesh_min_size_m = 0.018;
    prob.mesh_refine_passes = 0;
    prob.enable_modal_stage = false;

    if let Some(sa) = f_arg(a, "sigma_allow_mpa")? {
        prob.sigma_allow_pa = sa.max(10.0) * 1e6;
    }
    if let Some(mw) = f_arg(a, "min_bridge_mm")? {
        prob.dfm_spec.min_wall_m = Some((mw * 1e-3).max(0.001));
    }

    let max_evals = u_arg(a, "max_evals")?.unwrap_or(10).clamp(2, 100);
    let method = parse_search_method(s_arg(a, "search_method"))?;
    let run_uq = b_arg(a, "run_uq")?.unwrap_or(false);
    let seed = u_arg(a, "seed")?.unwrap_or(42) as u64;
    let cfg = TopOptStudyConfig {
        mode: TopOptMode::ImplicitMmv,
        method,
        max_evals,
        init_doe: (max_evals / 2).clamp(2, 12),
        batch_size: 4,
        seed,
        enable_stage0_rejection: true,
        polish_best: matches!(method, TopOptSearchMethod::HybridBoThenAdjoint),
        polish_max_evals: 8,
        run_tolerance_uq: run_uq,
        uq_samples: 10,
        uq_rel_sigma: 0.02,
        store_snapshots: export_req.is_some(),
    };
    let stages = prob.stages();
    let res = run_topopt_study(&prob, &cfg, cancel, None)?;
    let mut out = summarize_study_result("gearbox_housing_3d", &stages, &res);
    if let Some((path, fmt)) = export_req {
        let best = select_best_candidate(&res)
            .ok_or_else(|| "gearbox_housing_3d produced no candidate to export".to_string())?;
        out["exported"] = if fmt == "step" {
            let params = prob.params_from_theta(&best.theta)?;
            export_gearbox_step(&params, path, "gearbox_housing_3d")?
        } else if matches!(fmt, "dxf" | "svg") {
            let snap = best.snapshot.as_ref().ok_or_else(|| {
                "gearbox_housing_3d winning candidate has no 2D cross-section snapshot".to_string()
            })?;
            export_snapshot_geometry(snap, path, fmt, "gearbox_housing_3d", 0.01, None)?
        } else {
            let mut snap = best.snapshot.clone().unwrap_or_default();
            if let Some((preview, _summary)) = prob.eval_winner_high_res_preview(&best.theta) {
                snap.mesh_3d = Some(preview);
            }
            export_snapshot_geometry(&snap, path, fmt, "gearbox_housing_3d", 0.01, None)?
        };
    }
    Ok(out)
}

fn run_tpms_workflow(
    a: &Json,
    export_req: Option<(&Path, &str)>,
    cancel: &AtomicBool,
) -> Result<Json, String> {
    let mut prob = GradedTpmsPanelTopOpt::default();
    prob.mesh_size_m = 0.0055;
    prob.mesh_min_size_m = 0.0045;
    prob.mesh_refine_passes = 0;

    if let Some(sa) = f_arg(a, "sigma_allow_mpa")? {
        prob.sigma_allow_pa = sa.max(10.0) * 1e6;
    }
    if let Some(ms) = f_arg(a, "min_bridge_mm")? {
        prob.min_strut_m = (ms * 1e-3).max(0.0004);
    }
    if let Some(m) = s_arg(a, "mode") {
        prob.tpms_kind = parse_tpms_kind(m)?;
    }

    let max_evals = u_arg(a, "max_evals")?.unwrap_or(10).clamp(2, 100);
    let method = parse_search_method(s_arg(a, "search_method"))?;
    let run_uq = b_arg(a, "run_uq")?.unwrap_or(false);
    let seed = u_arg(a, "seed")?.unwrap_or(42) as u64;
    let cfg = TopOptStudyConfig {
        mode: TopOptMode::GradedTpms,
        method,
        max_evals,
        init_doe: (max_evals / 2).clamp(2, 12),
        batch_size: 4,
        seed,
        enable_stage0_rejection: true,
        polish_best: matches!(method, TopOptSearchMethod::HybridBoThenAdjoint),
        polish_max_evals: 8,
        run_tolerance_uq: run_uq,
        uq_samples: 10,
        uq_rel_sigma: 0.02,
        store_snapshots: export_req.is_some(),
    };
    let stages = prob.stages();
    let res = run_topopt_study(&prob, &cfg, cancel, None)?;
    let mut out = summarize_study_result("tpms_panel_3d", &stages, &res);
    if let Some((path, fmt)) = export_req {
        let best = select_best_candidate(&res)
            .ok_or_else(|| "tpms_panel_3d produced no candidate to export".to_string())?;
        out["exported"] = if matches!(fmt, "dxf" | "svg") {
            let snap = best.snapshot.as_ref().ok_or_else(|| {
                "tpms_panel_3d winning candidate has no 2D mid-plane snapshot".to_string()
            })?;
            export_snapshot_geometry(snap, path, fmt, "tpms_panel_3d", 0.01, None)?
        } else {
            let mut snap = best.snapshot.clone().unwrap_or_default();
            if let Some((preview, _summary)) = prob.eval_winner_high_res_preview(&best.theta) {
                snap.mesh_3d = Some(preview);
            }
            export_snapshot_geometry(&snap, path, fmt, "tpms_panel_3d", 0.01, None)?
        };
    }
    Ok(out)
}

fn run_fluid_workflow(
    workflow: &str,
    is_cht: bool,
    a: &Json,
    export_req: Option<(&Path, &str)>,
) -> Result<Json, String> {
    let t0 = Instant::now();
    let vf = f_arg(a, "vol_frac")?.unwrap_or(if is_cht { 0.40 } else { 0.35 });
    if !(0.05..=0.95).contains(&vf) {
        return Err("'vol_frac' must lie in [0.05, 0.95]".into());
    }
    let max_iter = u_arg(a, "max_iter")?
        .or(u_arg(a, "max_evals")?)
        .unwrap_or(28)
        .clamp(4, 120);

    let mut prob = if is_cht {
        FluidChtProblem::cold_plate_cht_2d(22, 14, vf)
    } else {
        FluidChtProblem::pipe_bend_2d(18, 18, vf)
    };
    prob.topopt_cfg.max_iter = max_iter;

    let mut cache = crate::topopt::FluidChtSolverCache::default();
    let x_init = vec![vf; prob.n_cells()];
    let base_ev = eval_fluid_cht(&prob, &x_init, false, &mut cache)?;
    let res = solve_fluid_cht_topopt(&prob)?;
    let vf_viol = res.final_vol_frac - vf;

    let mut out = json!({
        "workflow": workflow,
        "status": if vf_viol <= 1e-3 { "meets_criterion" } else { "outside_criterion" },
        "grid": [prob.nx, prob.ny],
        "iterations": res.iterations,
        "converged": res.converged,
        "elapsed_ms": round2(t0.elapsed().as_secs_f64() * 1e3),
        "baseline": {
            "objective": base_ev.objective_value,
            "power_dissipation_w": base_ev.power_dissipation_w,
            "pressure_drop_pa": base_ev.pressure_drop_pa,
            "ks_peak_temp_k": base_ev.ks_peak_temp_k,
            "mean_heated_temp_k": base_ev.mean_heated_temp_k,
            "vol_frac": vf
        },
        "best": {
            "objective": res.eval.objective_value,
            "power_dissipation_w": res.eval.power_dissipation_w,
            "pressure_drop_pa": res.eval.pressure_drop_pa,
            "ks_peak_temp_k": res.eval.ks_peak_temp_k,
            "mean_heated_temp_k": res.eval.mean_heated_temp_k,
            "vol_frac": res.final_vol_frac,
            "mass_imbalance_rel": res.eval.mass_imbalance_rel,
            "energy_imbalance_rel": res.eval.energy_imbalance_rel
        },
        "pareto_front": [],
        "binding_constraints": [{
            "name": "fluid_volume_fraction",
            "measured": res.final_vol_frac,
            "limit": vf,
            "violation": vf_viol,
            "unit": "-",
            "status": if vf_viol <= 1e-3 { "meets_criterion" } else { "outside_criterion" }
        }],
        "stage_cascade": [{
            "stage": 0,
            "name": if is_cht { "2D MAC Navier-Stokes + CHT Adjoint MMA" } else { "2D MAC Darcy-Brinkman Stokes Adjoint MMA" },
            "gate": false,
            "evals": res.iterations,
            "passed": res.iterations
        }],
        "rebuild_reliability": {
            "exact_builds": res.iterations,
            "total_builds": res.iterations,
            "rate": 1.0
        },
        "disclaimer": crate::attest::DISCLAIMER
    });
    if let Some((path, fmt)) = export_req {
        let bbox = ([0.0, 0.0], [prob.lx_m, prob.ly_m]);
        let contours =
            extract_density_contours_2d(bbox, prob.nx, prob.ny, &res.rho_phys, 0.5, "fluid_channel");
        let thickness = if is_cht { 0.005 } else { 0.02 };
        let snap = TopologySnapshot {
            bbox_2d: bbox,
            grid_nx: prob.nx,
            grid_ny: prob.ny,
            contours,
            extrusion_thickness_m: Some(thickness),
            ..Default::default()
        };
        out["exported"] = export_snapshot_geometry(&snap, path, fmt, workflow, thickness, None)?;
    }
    Ok(out)
}

fn run_rf_workflow(
    workflow: &str,
    is_mode_conv: bool,
    a: &Json,
    export_req: Option<(&Path, &str)>,
) -> Result<Json, String> {
    let t0 = Instant::now();
    let max_iter = u_arg(a, "max_iter")?
        .or(u_arg(a, "max_evals")?)
        .unwrap_or(20)
        .clamp(3, 100);
    let vol_frac = f_arg(a, "vol_frac")?;

    let mut prob = if is_mode_conv {
        RfTopOptProblem::wr90_mode_converter(&[15.0e9], 1, 2)
    } else {
        RfTopOptProblem::wr90_bandpass_filter(&[9.8e9], &[8.2e9, 11.6e9])
    };
    prob.nx_phys = 28;
    prob.ny_phys = 10;
    let dx = prob.length / prob.nx_phys as f64;
    prob.design_box = [6.0 * dx, 22.0 * dx, 0.0, prob.width];
    prob.opt.filter = crate::topopt::WaveFilterKind::Cone { r_min: 1.5 * dx };
    prob.opt.max_iter = max_iter;
    if let Some(vf) = vol_frac {
        if !(0.05..=0.95).contains(&vf) {
            return Err("'vol_frac' must lie in [0.05, 0.95]".into());
        }
        prob.opt.max_vol_frac = Some(vf);
    }

    let res = solve_rf_topopt(&prob)?;
    let n_des = res.physical_rho.len();
    let mut cache = crate::topopt::SparseComplexCache::new();
    let base_ev = eval_rf_objective(&prob, &vec![prob.opt.init_rho; n_des], false, &mut cache)?;

    let samples_json = |samps: &[crate::topopt::RfFreqSample]| -> Vec<Json> {
        samps
            .iter()
            .map(|s| {
                json!({
                    "freq_ghz": s.freq_hz * 1e-9,
                    "s11_db": round2(s.s11_db),
                    "s21_db": round2(s.s21_db),
                    "s21_power": s.s21_sq
                })
            })
            .collect()
    };

    let vf_lim = prob.opt.max_vol_frac;
    let binding: Vec<Json> = vf_lim
        .map(|lim| {
            let viol = res.volume_fraction - lim;
            vec![json!({
                "name": "dielectric_volume_fraction",
                "measured": res.volume_fraction,
                "limit": lim,
                "violation": viol,
                "unit": "-",
                "status": if viol <= 1e-3 { "meets_criterion" } else { "outside_criterion" }
            })]
        })
        .unwrap_or_default();

    let improved = res.objective <= base_ev.objective;
    let mut out = json!({
        "workflow": workflow,
        "status": if improved { "meets_criterion" } else { "outside_criterion" },
        "iterations": res.iterations,
        "converged": res.converged,
        "elapsed_ms": round2(t0.elapsed().as_secs_f64() * 1e3),
        "baseline": {
            "objective": base_ev.objective,
            "samples": samples_json(&base_ev.samples)
        },
        "best": {
            "objective": res.objective,
            "volume_fraction": res.volume_fraction,
            "samples": samples_json(&res.samples)
        },
        "pareto_front": [],
        "binding_constraints": binding,
        "stage_cascade": [{
            "stage": 0,
            "name": "2D Q4 Helmholtz + UPML Wirtinger Adjoint MMA",
            "gate": false,
            "evals": res.iterations,
            "passed": res.iterations
        }],
        "rebuild_reliability": {
            "exact_builds": res.iterations,
            "total_builds": res.iterations,
            "rate": 1.0
        },
        "disclaimer": crate::attest::DISCLAIMER
    });
    if let Some((path, fmt)) = export_req {
        let nx_p = prob.nx_phys;
        let ny_p = prob.ny_phys;
        let dy = prob.width / ny_p as f64;
        let mut eps_col = vec![prob.eps_void; nx_p * ny_p];
        for ix in 0..nx_p {
            let xc = (ix as f64 + 0.5) * dx;
            for iy in 0..ny_p {
                let yc = (iy as f64 + 0.5) * dy;
                for reg in &prob.fixed_regions {
                    if xc >= reg.x_min && xc <= reg.x_max && yc >= reg.y_min && yc <= reg.y_max {
                        eps_col[ix * ny_p + iy] = reg.eps_r;
                    }
                }
            }
        }
        for (&(ix_tot, iy_tot), &rho) in res.design_elem_indices.iter().zip(&res.physical_rho) {
            if ix_tot >= prob.pml_x_cells && iy_tot >= prob.pml_y_cells {
                let ix = ix_tot - prob.pml_x_cells;
                let iy = iy_tot - prob.pml_y_cells;
                if ix < nx_p && iy < ny_p {
                    eps_col[ix * ny_p + iy] =
                        prob.eps_void + rho * (prob.eps_solid - prob.eps_void);
                }
            }
        }
        let bbox = ([0.0, 0.0], [prob.length, prob.width]);
        let iso_eps = 0.5 * (prob.eps_void + prob.eps_solid);
        let contours = extract_density_contours_2d(
            bbox,
            nx_p,
            ny_p,
            &eps_col,
            iso_eps,
            "dielectric_structure",
        );
        let snap = TopologySnapshot {
            bbox_2d: bbox,
            grid_nx: nx_p,
            grid_ny: ny_p,
            contours,
            extrusion_thickness_m: Some(0.01016),
            ..Default::default()
        };
        out["exported"] = export_snapshot_geometry(&snap, path, fmt, workflow, 0.01016, None)?;
    }
    Ok(out)
}

fn run_acoustic_workflow(
    a: &Json,
    export_req: Option<(&Path, &str)>,
) -> Result<Json, String> {
    let t0 = Instant::now();
    let vf = f_arg(a, "vol_frac")?.unwrap_or(0.40);
    if !(0.05..=0.95).contains(&vf) {
        return Err("'vol_frac' must lie in [0.05, 0.95]".into());
    }
    let max_iter = u_arg(a, "max_iter")?
        .or(u_arg(a, "max_evals")?)
        .unwrap_or(20)
        .clamp(3, 100);

    let mut prob = AcousticTopOptProblem::duct_muffler_2d(&[450.0, 550.0], vf);
    prob.opt.max_iter = max_iter;

    let res = solve_acoustic_topopt(&prob)?;
    let n_des = res.physical_rho.len();
    let mut cache = crate::topopt::SparseComplexCache::new();
    let base_ev =
        eval_acoustic_objective(&prob, &vec![prob.opt.init_rho; n_des], false, &mut cache)?;

    let samples_json = |samps: &[crate::topopt::AcousticFreqSample]| -> Vec<Json> {
        samps
            .iter()
            .map(|s| {
                json!({
                    "freq_hz": s.freq_hz,
                    "tl_db": s.tl_db.map(round2),
                    "loss": s.loss
                })
            })
            .collect()
    };

    let vf_viol = res.volume_fraction - vf;
    let mut out = json!({
        "workflow": "acoustic_muffler",
        "status": if vf_viol <= 1e-3 && res.objective <= base_ev.objective { "meets_criterion" } else { "outside_criterion" },
        "iterations": res.iterations,
        "converged": res.converged,
        "elapsed_ms": round2(t0.elapsed().as_secs_f64() * 1e3),
        "baseline": {
            "objective": base_ev.objective,
            "samples": samples_json(&base_ev.samples)
        },
        "best": {
            "objective": res.objective,
            "volume_fraction": res.volume_fraction,
            "samples": samples_json(&res.samples)
        },
        "pareto_front": [],
        "binding_constraints": [{
            "name": "solid_volume_fraction",
            "measured": res.volume_fraction,
            "limit": vf,
            "violation": vf_viol,
            "unit": "-",
            "status": if vf_viol <= 1e-3 { "meets_criterion" } else { "outside_criterion" }
        }],
        "stage_cascade": [{
            "stage": 0,
            "name": "2D Acoustic Helmholtz + UPML Wirtinger Adjoint MMA",
            "gate": false,
            "evals": res.iterations,
            "passed": res.iterations
        }],
        "rebuild_reliability": {
            "exact_builds": res.iterations,
            "total_builds": res.iterations,
            "rate": 1.0
        },
        "disclaimer": crate::attest::DISCLAIMER
    });
    if let Some((path, fmt)) = export_req {
        let nx = prob.nx_phys;
        let ny = prob.ny_phys;
        let mut rho_col = vec![0.0_f64; nx * ny];
        for (&(ix_tot, iy_tot), &rho) in res.design_elem_indices.iter().zip(&res.physical_rho) {
            if ix_tot >= prob.pml_cells {
                let ix = ix_tot - prob.pml_cells;
                if ix < nx && iy_tot < ny {
                    rho_col[ix * ny + iy_tot] = rho;
                }
            }
        }
        let bbox = ([0.0, 0.0], [prob.length, prob.height]);
        let contours =
            extract_density_contours_2d(bbox, nx, ny, &rho_col, 0.5, "acoustic_obstacle");
        let snap = TopologySnapshot {
            bbox_2d: bbox,
            grid_nx: nx,
            grid_ny: ny,
            contours,
            extrusion_thickness_m: Some(0.05),
            ..Default::default()
        };
        out["exported"] =
            export_snapshot_geometry(&snap, path, fmt, "acoustic_muffler", 0.05, None)?;
    }
    Ok(out)
}

/// Builds a structured `(nx, ny)` rectangle of `2 * nx * ny` `Tri3` elements in `[0, lx] x [0, ly]`.
/// Cell `(i, j)` owns triangles `2 * (i * ny + j)` and `2 * (i * ny + j) + 1`.
fn build_structured_tri3_rect(nx: usize, ny: usize, lx: f64, ly: f64) -> Mesh {
    let dx = lx / nx as f64;
    let dy = ly / ny as f64;
    let nny = ny + 1;
    let mut nodes = Vec::with_capacity((nx + 1) * nny);
    for i in 0..=nx {
        let x = i as f64 * dx;
        for j in 0..=ny {
            let y = j as f64 * dy;
            nodes.push([x, y, 0.0]);
        }
    }
    let nid = |i: usize, j: usize| (i * nny + j) as u32;
    let mut elems = Vec::with_capacity(2 * nx * ny);
    for i in 0..nx {
        for j in 0..ny {
            let n00 = nid(i, j);
            let n10 = nid(i + 1, j);
            let n11 = nid(i + 1, j + 1);
            let n01 = nid(i, j + 1);
            elems.push(vec![n00, n10, n11]);
            elems.push(vec![n00, n11, n01]);
        }
    }
    let n_elems = elems.len();
    Mesh {
        nodes,
        elems,
        shape: ElemShape::Tri3,
        elem_region: vec![1; n_elems],
        ..Default::default()
    }
}

fn expand_cells_to_tris(cells: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(cells.len() * 2);
    for &c in cells {
        out.push(c);
        out.push(c);
    }
    out
}

fn contract_tris_to_cells(tris: &[f64]) -> Vec<f64> {
    let nc = tris.len() / 2;
    (0..nc).map(|c| tris[2 * c] + tris[2 * c + 1]).collect()
}

fn run_structural_stress_am_workflow(
    a: &Json,
    export_req: Option<(&Path, &str)>,
    cancel: &AtomicBool,
) -> Result<Json, String> {
    let t0 = Instant::now();
    let vf_lim = f_arg(a, "vol_frac")?.unwrap_or(0.45);
    if !(0.10..=0.90).contains(&vf_lim) {
        return Err("'vol_frac' must lie in [0.10, 0.90]".into());
    }
    let sigma_allow_mpa = f_arg(a, "sigma_allow_mpa")?.unwrap_or(220.0).max(10.0);
    let sigma_allow_pa = sigma_allow_mpa * 1e6;
    let max_iter = u_arg(a, "max_iter")?
        .or(u_arg(a, "max_evals")?)
        .unwrap_or(24)
        .clamp(4, 100);

    let (nx, ny) = (24usize, 12usize);
    let (lx, ly) = (0.12, 0.06);
    let dx = lx / nx as f64;
    let dy = ly / ny as f64;
    let mesh = build_structured_tri3_rect(nx, ny, lx, ly);
    let ws = SolidFemWorkspace::new(&mesh, 0.30, PlaneKind::Stress, 0.01, 0.0)?;
    let n_cells = nx * ny;

    // Clamped left wall (x = 0), downward tip shear at right mid-height (x = lx, y ~ ly/2)
    let mut fixed = Vec::new();
    for j in 0..=ny {
        let nd = j; // i = 0
        fixed.push((2 * nd, 0.0));
        fixed.push((2 * nd + 1, 0.0));
    }
    let mut loads = vec![0.0; ws.ndof()];
    let tip_nd = nx * (ny + 1) + ny / 2;
    loads[2 * tip_nd + 1] = -2_500.0;

    let centroids: Vec<[f64; 3]> = (0..nx)
        .flat_map(|i| (0..ny).map(move |j| [(i as f64 + 0.5) * dx, (j as f64 + 0.5) * dy, 0.0]))
        .collect();
    let cell_vols = vec![dx * dy; n_cells];
    let cone = ConeFilter::new(&centroids, &cell_vols, 1.6 * dx.max(dy))?;
    let am_filter = LangelaarAmFilter::new_2d(nx, ny, BuildDirection::PosY)?;
    let beta_sched = BetaSchedule {
        beta_init: 1.0,
        beta_max: 16.0,
        factor: 2.0,
        step_iters: 10,
        start_iter: 8,
    };

    let interp = StiffnessInterpolation::Simp {
        p: 3.0,
        e0: 110.0e9,
        e_min: 110.0e3,
    };
    let solver_opts = SolidSolverOptions::default();
    let mut cache = SolidSolverCache::default();

    let mut x = vec![vf_lim; n_cells];
    let xi0 = am_filter.forward(&cone.forward(&x));
    let rho0_tri = expand_cells_to_tris(&xi0);
    let (base_comp, _) = eval_compliance_density(
        &ws,
        &rho0_tri,
        interp,
        &fixed,
        None,
        &[LoadCase {
            forces: &loads,
            weight: 1.0,
        }],
        &solver_opts,
        &mut cache,
    )?;
    let base_stress = eval_ks_stress_unstructured(
        &ws,
        &rho0_tri,
        interp,
        0.5,
        StressAggregation::Ks {
            rho_ks: 10.0,
            sigma_ref: sigma_allow_pa,
        },
        &fixed,
        None,
        &loads,
        &solver_opts,
        &mut cache,
    )?;

    let c_scale = base_comp.compliance.abs().max(1e-9);
    let mut mma_cfg = MmaConfig::new(n_cells, 2);
    mma_cfg.move_limit = 0.2;
    let mut mma = MmaSolver::new(mma_cfg)?;

    let mut best_comp = base_comp.compliance;
    let mut best_max_vm_mpa = base_stress.max_stress_pa * 1e-6;
    let mut best_ks_vm_mpa = base_stress.aggregated_stress_pa * 1e-6;
    let mut best_vf = xi0.iter().sum::<f64>() / n_cells as f64;
    let mut best_xi = xi0.clone();
    let mut iters_done = 0usize;

    for it in 0..max_iter {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        iters_done = it + 1;
        if beta_sched.is_update_iter(it) {
            mma.reset_asymptotes();
        }
        let beta = if it < beta_sched.start_iter {
            0.0
        } else {
            beta_sched.beta_at(it)
        };
        let proj = HeavisideProjection::new(beta, 0.5)?;
        let x_tilde = cone.forward(&x);
        let (x_bar, dbar_dtilde) = proj.forward_with_grad(&x_tilde);
        let xi = am_filter.forward(&x_bar);
        let rho_tri = expand_cells_to_tris(&xi);

        let (comp_res, dc_dtri) = eval_compliance_density(
            &ws,
            &rho_tri,
            interp,
            &fixed,
            None,
            &[LoadCase {
                forces: &loads,
                weight: 1.0,
            }],
            &solver_opts,
            &mut cache,
        )?;
        let stress_res = eval_ks_stress_unstructured(
            &ws,
            &rho_tri,
            interp,
            0.5,
            StressAggregation::Ks {
                rho_ks: 10.0,
                sigma_ref: sigma_allow_pa,
            },
            &fixed,
            None,
            &loads,
            &solver_opts,
            &mut cache,
        )?;

        let vf = xi.iter().sum::<f64>() / n_cells as f64;
        best_comp = comp_res.compliance;
        best_max_vm_mpa = stress_res.max_stress_pa * 1e-6;
        best_ks_vm_mpa = stress_res.aggregated_stress_pa * 1e-6;
        best_vf = vf;
        best_xi = xi;

        let pullback = |df_dxi: &[f64]| -> Vec<f64> {
            let df_dbar = am_filter.backward(&x_bar, df_dxi);
            let df_dtilde: Vec<f64> = df_dbar
                .iter()
                .zip(&dbar_dtilde)
                .map(|(g, d)| g * d)
                .collect();
            cone.backward(&df_dtilde)
        };

        let dc_dxi: Vec<f64> = contract_tris_to_cells(&dc_dtri)
            .into_iter()
            .map(|g| g / c_scale)
            .collect();
        let df0 = pullback(&dc_dxi);

        let dvf_dxi = vec![1.0 / n_cells as f64; n_cells];
        let g_vf = vf - vf_lim;
        let dg_vf = pullback(&dvf_dxi);

        let ds_dxi: Vec<f64> = contract_tris_to_cells(&stress_res.d_stress_d_rho)
            .into_iter()
            .map(|g| g / sigma_allow_pa)
            .collect();
        let g_stress = stress_res.aggregated_stress_pa / sigma_allow_pa - 1.0;
        let dg_stress = pullback(&ds_dxi);

        x = mma.step(
            &x,
            comp_res.compliance / c_scale,
            &df0,
            &[g_vf, g_stress],
            &[dg_vf, dg_stress],
        )?;
    }

    let vf_viol = best_vf - vf_lim;
    let stress_viol_mpa = best_ks_vm_mpa - sigma_allow_mpa;
    let meets = vf_viol <= 5e-3 && stress_viol_mpa <= 1.0;

    let mut out = json!({
        "workflow": "structural_stress_am",
        "status": if meets { "meets_criterion" } else { "outside_criterion" },
        "grid": [nx, ny],
        "am_overhang_filter": "Langelaar 45-deg (+Y)",
        "iterations": iters_done,
        "elapsed_ms": round2(t0.elapsed().as_secs_f64() * 1e3),
        "baseline": {
            "compliance_j": base_comp.compliance,
            "ks_von_mises_mpa": base_stress.aggregated_stress_pa * 1e-6,
            "max_von_mises_mpa": base_stress.max_stress_pa * 1e-6,
            "vol_frac": xi0.iter().sum::<f64>() / n_cells as f64
        },
        "best": {
            "compliance_j": best_comp,
            "ks_von_mises_mpa": best_ks_vm_mpa,
            "max_von_mises_mpa": best_max_vm_mpa,
            "vol_frac": best_vf
        },
        "pareto_front": [],
        "binding_constraints": [
            {
                "name": "volume_fraction",
                "measured": best_vf,
                "limit": vf_lim,
                "violation": vf_viol,
                "unit": "-",
                "status": if vf_viol <= 5e-3 { "meets_criterion" } else { "outside_criterion" }
            },
            {
                "name": "ks_von_mises_mpa",
                "measured": best_ks_vm_mpa,
                "limit": sigma_allow_mpa,
                "violation": stress_viol_mpa,
                "unit": "MPa",
                "status": if stress_viol_mpa <= 1.0 { "meets_criterion" } else { "outside_criterion" }
            }
        ],
        "stage_cascade": [{
            "stage": 0,
            "name": "2D Tri3 Stress-Constrained Langelaar AM Adjoint MMA",
            "gate": false,
            "evals": iters_done,
            "passed": iters_done
        }],
        "rebuild_reliability": {
            "exact_builds": iters_done,
            "total_builds": iters_done,
            "rate": 1.0
        },
        "disclaimer": crate::attest::DISCLAIMER
    });
    if let Some((path, fmt)) = export_req {
        let bbox = ([0.0, 0.0], [lx, ly]);
        let contours = extract_density_contours_2d(bbox, nx, ny, &best_xi, 0.5, "bracket_solid");
        let snap = TopologySnapshot {
            bbox_2d: bbox,
            grid_nx: nx,
            grid_ny: ny,
            contours,
            extrusion_thickness_m: Some(0.01),
            ..Default::default()
        };
        out["exported"] =
            export_snapshot_geometry(&snap, path, fmt, "structural_stress_am", 0.01, None)?;
    }
    Ok(out)
}

fn run_compliant_gripper_workflow(
    a: &Json,
    export_req: Option<(&Path, &str)>,
    cancel: &AtomicBool,
) -> Result<Json, String> {
    let t0 = Instant::now();
    let vf_lim = f_arg(a, "vol_frac")?.unwrap_or(0.30);
    if !(0.10..=0.80).contains(&vf_lim) {
        return Err("'vol_frac' must lie in [0.10, 0.80]".into());
    }
    let max_iter = u_arg(a, "max_iter")?
        .or(u_arg(a, "max_evals")?)
        .unwrap_or(24)
        .clamp(4, 100);

    // Classic half-symmetry compliant force inverter / gripper domain [0, 0.10] x [0, 0.05] m
    let (nx, ny) = (24usize, 12usize);
    let (lx, ly) = (0.10, 0.05);
    let dx = lx / nx as f64;
    let dy = ly / ny as f64;
    let mesh = build_structured_tri3_rect(nx, ny, lx, ly);
    let ws = SolidFemWorkspace::new(&mesh, 0.30, PlaneKind::Stress, 0.005, 0.0)?;
    let n_cells = nx * ny;

    // Symmetry along bottom edge (y = 0 -> u_y = 0); fixed top-left anchor (x = 0, y >= 0.8*ly)
    let mut fixed = Vec::new();
    for i in 0..=nx {
        let nd_bot = i * (ny + 1); // j = 0
        fixed.push((2 * nd_bot + 1, 0.0));
    }
    for j in (ny - 2)..=ny {
        let nd_anc = j; // i = 0
        fixed.push((2 * nd_anc, 0.0));
        fixed.push((2 * nd_anc + 1, 0.0));
    }

    // Input actuator force +X at (0, 0); desired output displacement -X at (lx, 0) (force inverter)
    let nd_in = 0usize;
    let nd_out = nx * (ny + 1);
    let mut f_in = vec![0.0; ws.ndof()];
    f_in[2 * nd_in] = 100.0;
    let mut l_out = vec![0.0; ws.ndof()];
    l_out[2 * nd_out] = -1.0; // maximize (-u_out_x) <=> minimize u_out_x

    let ports = [
        PortSpring {
            dof: 2 * nd_in,
            stiffness: 5.0e4,
        },
        PortSpring {
            dof: 2 * nd_out,
            stiffness: 5.0e3,
        },
    ];

    let centroids: Vec<[f64; 3]> = (0..nx)
        .flat_map(|i| (0..ny).map(move |j| [(i as f64 + 0.5) * dx, (j as f64 + 0.5) * dy, 0.0]))
        .collect();
    let cell_vols = vec![dx * dy; n_cells];
    let cone = ConeFilter::new(&centroids, &cell_vols, 1.6 * dx.max(dy))?;
    let interp = StiffnessInterpolation::Simp {
        p: 3.0,
        e0: 3.0e9, // Nylon / polymer compliant flexure
        e_min: 3.0e3,
    };
    let solver_opts = SolidSolverOptions::default();
    let mut cache = SolidSolverCache::default();

    let eval_mech = |rho_cells: &[f64],
                     cache: &mut SolidSolverCache|
     -> Result<(f64, f64, Vec<f64>), String> {
        let rho_tri = expand_cells_to_tris(rho_cells);
        let mut moduli = Vec::with_capacity(rho_tri.len());
        let mut dmod = Vec::with_capacity(rho_tri.len());
        for &r in &rho_tri {
            let (e, de) = interp.eval(r);
            moduli.push(e);
            dmod.push(de);
        }
        let res = eval_compliant_mechanism_unstructured(
            &ws,
            &moduli,
            &fixed,
            None,
            &f_in,
            &l_out,
            &ports,
            &solver_opts,
            cache,
        )?;
        // Objective = -u_out (minimize to maximize inward jaw stroke along l_out)
        let grad_tri: Vec<f64> = res
            .d_u_out_d_e
            .iter()
            .zip(&dmod)
            .map(|(g, de)| -g * de)
            .collect();
        Ok((-res.u_out, res.input_compliance, contract_tris_to_cells(&grad_tri)))
    };

    let mut x = vec![vf_lim; n_cells];
    let x0_f = cone.forward(&x);
    let (base_obj, base_cin, _) = eval_mech(&x0_f, &mut cache)?;
    let scale = base_obj.abs().max(1e-6);

    let mut mma_cfg = MmaConfig::new(n_cells, 1);
    mma_cfg.move_limit = 0.2;
    let mut mma = MmaSolver::new(mma_cfg)?;

    let mut best_u_out = -base_obj;
    let mut best_cin = base_cin;
    let mut best_vf = vf_lim;
    let mut best_xf = x0_f;
    let mut iters_done = 0usize;

    for it in 0..max_iter {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        iters_done = it + 1;
        let x_f = cone.forward(&x);
        let (obj, cin, df_dxf) = eval_mech(&x_f, &mut cache)?;
        let vf = x_f.iter().sum::<f64>() / n_cells as f64;
        best_u_out = -obj;
        best_cin = cin;
        best_vf = vf;
        best_xf = x_f;

        let df_dx = cone.backward(&df_dxf.iter().map(|&g| g / scale).collect::<Vec<_>>());
        let dvf_dx = cone.backward(&vec![1.0 / n_cells as f64; n_cells]);
        x = mma.step(&x, obj / scale, &df_dx, &[vf - vf_lim], &[dvf_dx])?;
    }

    let vf_viol = best_vf - vf_lim;
    let improved = best_u_out > -base_obj;

    let mut out = json!({
        "workflow": "compliant_gripper",
        "status": if vf_viol <= 5e-3 && improved { "meets_criterion" } else { "outside_criterion" },
        "grid": [nx, ny],
        "iterations": iters_done,
        "elapsed_ms": round2(t0.elapsed().as_secs_f64() * 1e3),
        "baseline": {
            "output_stroke_mm": (-base_obj) * 1e3,
            "input_compliance_j": base_cin,
            "vol_frac": vf_lim
        },
        "best": {
            "output_stroke_mm": best_u_out * 1e3,
            "input_compliance_j": best_cin,
            "vol_frac": best_vf
        },
        "pareto_front": [],
        "binding_constraints": [{
            "name": "volume_fraction",
            "measured": best_vf,
            "limit": vf_lim,
            "violation": vf_viol,
            "unit": "-",
            "status": if vf_viol <= 5e-3 { "meets_criterion" } else { "outside_criterion" }
        }],
        "stage_cascade": [{
            "stage": 0,
            "name": "2D Tri3 Compliant Mechanism Adjoint MMA",
            "gate": false,
            "evals": iters_done,
            "passed": iters_done
        }],
        "rebuild_reliability": {
            "exact_builds": iters_done,
            "total_builds": iters_done,
            "rate": 1.0
        },
        "disclaimer": crate::attest::DISCLAIMER
    });
    if let Some((path, fmt)) = export_req {
        let bbox = ([0.0, 0.0], [lx, ly]);
        let contours =
            extract_density_contours_2d(bbox, nx, ny, &best_xf, 0.5, "compliant_gripper");
        let snap = TopologySnapshot {
            bbox_2d: bbox,
            grid_nx: nx,
            grid_ny: ny,
            contours,
            extrusion_thickness_m: Some(0.005),
            ..Default::default()
        };
        out["exported"] =
            export_snapshot_geometry(&snap, path, fmt, "compliant_gripper", 0.005, None)?;
    }
    Ok(out)
}

fn run_rebuild_bench_workflow(
    a: &Json,
    export_req: Option<(&Path, &str)>,
) -> Result<Json, String> {
    let n = u_arg(a, "max_evals")?
        .or(u_arg(a, "max_iter")?)
        .unwrap_or(10)
        .clamp(1, 200);
    let rep = run_lights_out_rebuild_benchmark(n);
    let all_ok = rep.exact_builds == rep.n_samples
        && rep.watertight_surfaces == rep.n_samples
        && rep.zero_inverted_tet_meshes == rep.n_samples;
    let mut out = json!({
        "workflow": "lights_out_rebuild_bench",
        "status": if all_ok { "meets_criterion" } else { "outside_criterion" },
        "elapsed_ms": round2(rep.total_elapsed_ms),
        "baseline": null,
        "best": {
            "n_samples": rep.n_samples,
            "watertight_surfaces": rep.watertight_surfaces,
            "zero_inverted_tet_meshes": rep.zero_inverted_tet_meshes,
            "mean_rebuild_ms": round2(rep.mean_rebuild_ms),
            "mean_surface_ms": round2(rep.mean_surface_ms),
            "mean_tet_mesh_ms": round2(rep.mean_tet_mesh_ms),
            "min_volume_cm3": round2(rep.min_volume_cm3),
            "max_volume_cm3": round2(rep.max_volume_cm3)
        },
        "pareto_front": [],
        "binding_constraints": [
            {
                "name": "watertight_surface_failures",
                "measured": (rep.n_samples - rep.watertight_surfaces) as f64,
                "limit": 0.0,
                "violation": (rep.n_samples - rep.watertight_surfaces) as f64,
                "unit": "count",
                "status": if rep.watertight_surfaces == rep.n_samples { "meets_criterion" } else { "outside_criterion" }
            },
            {
                "name": "inverted_tet_mesh_failures",
                "measured": (rep.n_samples - rep.zero_inverted_tet_meshes) as f64,
                "limit": 0.0,
                "violation": (rep.n_samples - rep.zero_inverted_tet_meshes) as f64,
                "unit": "count",
                "status": if rep.zero_inverted_tet_meshes == rep.n_samples { "meets_criterion" } else { "outside_criterion" }
            }
        ],
        "stage_cascade": [
            {"stage": 0, "name": "3D SDF Lights-Out Rebuild", "gate": true, "evals": rep.n_samples, "passed": rep.exact_builds},
            {"stage": 1, "name": "Watertight Marching Tetrahedra", "gate": true, "evals": rep.n_samples, "passed": rep.watertight_surfaces},
            {"stage": 2, "name": "Conforming 3D Tet4 Lattice Cleaving", "gate": true, "evals": rep.n_samples, "passed": rep.zero_inverted_tet_meshes}
        ],
        "rebuild_reliability": {
            "exact_builds": rep.exact_builds,
            "total_builds": rep.n_samples,
            "rate": rep.exact_builds as f64 / rep.n_samples.max(1) as f64
        },
        "disclaimer": crate::attest::DISCLAIMER
    });
    if let Some((path, fmt)) = export_req {
        let params = GearboxHousingParams::default();
        out["exported"] = if fmt == "step" {
            export_gearbox_step(&params, path, "lights_out_gearbox")?
        } else if matches!(fmt, "dxf" | "svg") {
            return Err(
                "lights_out_rebuild_bench is a 3D gearbox housing benchmark; export as 'step', 'stl_binary', '3mf', 'glb', or 'obj'"
                    .into(),
            );
        } else {
            let multi = ribbed_gearbox_housing_3d(&params);
            let eff = multi
                .to_effective_implicit(0.0)
                .ok_or("ribbed_gearbox_housing_3d produced an empty implicit stack")?;
            let raw_bb = multi
                .bbox()
                .unwrap_or([[-0.18, -0.15, -0.12], [0.18, 0.15, 0.12]]);
            let bbox = pad_bbox_3d(raw_bb, 0.06, 0.008);
            let mut mesh = extract_surface_3d(&eff, bbox, 48, 40, 36, 0.0, 2);
            fair_surface_taubin(&mut mesh, 2, 0.28, -0.29, 0.70);
            let bytes = encode_surface_mesh_3d(
                &mesh,
                fmt,
                "lights_out_gearbox",
                None,
                [182, 192, 204, 255],
                None,
            )?;
            write_bytes_creating_parents(path, &bytes)?;
            let vol_m3 = mesh.volume();
            json!({
                "format": fmt,
                "output_path": path.display().to_string(),
                "bytes_written": bytes.len(),
                "vertex_count": mesh.verts.len(),
                "triangle_count": mesh.tris.len(),
                "volume_m3": vol_m3,
                "volume_cm3": vol_m3 * 1e6,
                "surface_area_m2": mesh.surface_area(),
                "watertight_manifold": mesh.is_watertight_manifold()
            })
        };
    }
    Ok(out)
}

fn parse_mcp_iso_method(a: &Json) -> IsoExtractMethod {
    match s_arg(a, "iso_method")
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "dual_contouring" | "dual" | "dc" => IsoExtractMethod::DualContouring,
        _ => IsoExtractMethod::MarchingTetrahedra,
    }
}

fn extract_padded_grid_mesh_3d(
    orig: [f64; 3],
    h: [f64; 3],
    nx: usize,
    ny: usize,
    nz: usize,
    rho: &[f64],
    iso: f64,
    method: IsoExtractMethod,
) -> SurfaceMesh3D {
    let (pnx, pny, pnz) = (nx + 2, ny + 2, nz + 2);
    let mut padded = vec![0.0_f64; pnx * pny * pnz];
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                padded[((ix + 1) * pny + (iy + 1)) * pnz + (iz + 1)] =
                    rho[(ix * ny + iy) * nz + iz].clamp(0.0, 1.0);
            }
        }
    }
    let sdf = Implicit3D::DensityGrid3D {
        origin: [
            orig[0] - 0.5 * h[0],
            orig[1] - 0.5 * h[1],
            orig[2] - 0.5 * h[2],
        ],
        dx: h[0],
        dy: h[1],
        dz: h[2],
        nx: pnx,
        ny: pny,
        nz: pnz,
        rho: padded,
        iso,
    };
    let bbox = [
        [orig[0] - h[0], orig[1] - h[1], orig[2] - h[2]],
        [
            orig[0] + (nx + 1) as f64 * h[0],
            orig[1] + (ny + 1) as f64 * h[1],
            orig[2] + (nz + 1) as f64 * h[2],
        ],
    ];
    let mut mesh = extract_surface_3d_with_method(
        &sdf,
        bbox,
        (pnx * 2).clamp(16, 48),
        (pny * 2).clamp(12, 40),
        (pnz * 2).clamp(12, 40),
        0.0,
        1,
        method,
    );
    if !mesh.tris.is_empty() {
        fair_surface_taubin(&mut mesh, 2, 0.25, -0.26, 0.65);
    }
    mesh
}

fn run_structural_3d_workflow(
    workflow: &str,
    default_am: bool,
    a: &Json,
    export_req: Option<(&Path, &str)>,
    cancel: &AtomicBool,
) -> Result<Json, String> {
    let t0 = Instant::now();
    let nx = u_arg(a, "nx")?.unwrap_or(14).clamp(4, 48);
    let ny = u_arg(a, "ny")?.unwrap_or(6).clamp(2, 32);
    let nz = u_arg(a, "nz")?.unwrap_or(8).clamp(2, 32);
    let vf = f_arg(a, "vol_frac")?.unwrap_or(0.32);
    if !(0.05..=0.95).contains(&vf) {
        return Err("'vol_frac' must lie in [0.05, 0.95]".into());
    }
    let max_iter = u_arg(a, "max_iter")?
        .or(u_arg(a, "max_evals")?)
        .unwrap_or(28)
        .clamp(4, 120);
    let am_overhang = b_arg(a, "am_overhang")?.unwrap_or(default_am);
    let max_member_vf = f_arg(a, "max_member_vol_frac")?.unwrap_or(0.0).max(0.0);
    let iso_method = parse_mcp_iso_method(a);

    let mut prob = TopOptProblem::cantilever_3d(nx, ny, nz, vf, 1.5);
    prob.h = [0.16 / nx as f64, 0.06 / ny as f64, 0.08 / nz as f64];
    prob.e0 = 110.0e9;
    prob.e_min = 1e-9 * prob.e0;
    prob.nu = 0.33;
    for v in &mut prob.loads {
        *v *= 4_000.0;
    }
    prob.filter = TopOptFilter::ConeDensity;
    prob.heaviside_beta_max = Some(8.0);
    prob.max_iter = max_iter;
    prob.solver = TopOptSolver::Auto;

    let mut cfg = TopOptConfig::default();
    if am_overhang {
        cfg.filter_hooks.push(DensityFilterHook::LangelaarAm(
            LangelaarAmFilter::new_3d(nx, ny, nz, BuildDirection::PosZ)?,
        ));
        prob.updater = TopOptUpdater::Mma;
    }
    if max_member_vf > 0.0 {
        let h_max = prob.h[0].max(prob.h[1]).max(prob.h[2]);
        cfg.local_volume_cap = Some(LocalVolumeCapFilter::from_grid_3d(
            nx,
            ny,
            nz,
            prob.h[0],
            prob.h[1],
            prob.h[2],
            2.4 * h_max,
            max_member_vf.clamp(0.15, 0.99),
            12.0,
        )?);
        prob.updater = TopOptUpdater::Mma;
    }
    if cancel.load(Ordering::Relaxed) {
        return Err("workflow cancelled".into());
    }
    let sol = solve_topopt_with_config(&prob, &cfg)?;
    let vm_mpa: Vec<f64> = sol.vm_stress.iter().map(|&s| s * 1e-6).collect();
    let max_vm_mpa = vm_mpa
        .iter()
        .zip(&sol.x_phys)
        .filter(|&(_, &r)| r >= 0.45)
        .map(|(&s, _)| s)
        .fold(0.0_f64, f64::max);
    let max_disp_mm = sol
        .displacements
        .chunks_exact(3)
        .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt() * 1e3)
        .fold(0.0_f64, f64::max);
    let vf_viol = sol.volume_fraction - vf;

    let mut out = json!({
        "workflow": workflow,
        "status": if vf_viol <= 5e-3 && sol.compliance < sol.initial_compliance { "meets_criterion" } else { "outside_criterion" },
        "grid": [nx, ny, nz],
        "am_overhang": am_overhang,
        "iterations": sol.iterations,
        "elapsed_ms": round2(t0.elapsed().as_secs_f64() * 1e3),
        "baseline": {
            "compliance_j": sol.initial_compliance,
            "vol_frac": vf
        },
        "best": {
            "compliance_j": sol.compliance,
            "max_von_mises_mpa": round2(max_vm_mpa),
            "max_disp_mm": round2(max_disp_mm),
            "vol_frac": sol.volume_fraction
        },
        "pareto_front": [],
        "binding_constraints": [{
            "name": "solid_volume_fraction",
            "measured": sol.volume_fraction,
            "limit": vf,
            "violation": vf_viol,
            "unit": "-",
            "status": if vf_viol <= 5e-3 { "meets_criterion" } else { "outside_criterion" }
        }],
        "stage_cascade": [{
            "stage": 0,
            "name": if am_overhang { "3D Hex8 SIMP + Langelaar 45-deg AM Overhang MMA" } else { "3D Hex8 SIMP Continuum Elasticity" },
            "gate": false,
            "evals": sol.iterations,
            "passed": sol.iterations
        }],
        "rebuild_reliability": {
            "exact_builds": sol.iterations,
            "total_builds": sol.iterations,
            "rate": 1.0
        },
        "disclaimer": crate::attest::DISCLAIMER
    });

    if let Some((path, fmt)) = export_req {
        let orig = [0.0; 3];
        let mesh = extract_padded_grid_mesh_3d(orig, prob.h, nx, ny, nz, &sol.x_phys, 0.5, iso_method);
        let preview = build_surface_mesh_preview_multi(
            &mesh,
            [176, 190, 208, 255],
            workflow,
            std::collections::BTreeMap::new(),
            None,
        );
        let mut extra_vol = std::collections::BTreeMap::new();
        extra_vol.insert(
            "von_mises_mpa".into(),
            (vm_mpa.iter().map(|&v| v as f32).collect(), "MPa".into()),
        );
        let vf3d = VolumeField3D {
            nx,
            ny,
            nz,
            origin: [
                (0.5 * prob.h[0]) as f32,
                (0.5 * prob.h[1]) as f32,
                (0.5 * prob.h[2]) as f32,
            ],
            spacing: [prob.h[0] as f32, prob.h[1] as f32, prob.h[2] as f32],
            density: sol.x_phys.iter().map(|&v| v as f32).collect(),
            extra_fields: extra_vol,
        };
        let snap = TopologySnapshot {
            mesh_3d: Some(preview),
            volume_field_3d: Some(vf3d),
            ..Default::default()
        };
        out["exported"] = export_snapshot_geometry(&snap, path, fmt, workflow, 0.01, None)?;
    }
    Ok(out)
}

fn run_fluid_cht_3d_workflow(
    a: &Json,
    export_req: Option<(&Path, &str)>,
    cancel: &AtomicBool,
) -> Result<Json, String> {
    let t0 = Instant::now();
    let mode = s_arg(a, "mode")
        .unwrap_or("cold_plate")
        .trim()
        .to_ascii_lowercase();
    let nx = u_arg(a, "nx")?.unwrap_or(10).clamp(4, 32);
    let ny = u_arg(a, "ny")?.unwrap_or(8).clamp(4, 24);
    let nz = u_arg(a, "nz")?.unwrap_or(5).clamp(3, 20);
    let vf = f_arg(a, "vol_frac")?.unwrap_or(0.45);
    if !(0.05..=0.95).contains(&vf) {
        return Err("'vol_frac' must lie in [0.05, 0.95]".into());
    }
    let max_iter = u_arg(a, "max_iter")?
        .or(u_arg(a, "max_evals")?)
        .unwrap_or(18)
        .clamp(4, 80);

    let mut prob = match mode.as_str() {
        "pipe_bend" | "bend" => FluidChtProblem3D::pipe_bend_3d(nx, ny, nz, vf),
        "manifold_splitter" | "manifold" => FluidChtProblem3D::manifold_splitter_3d(nx, ny, nz, vf),
        _ => FluidChtProblem3D::cold_plate_cht_3d(nx, ny, nz, vf),
    };
    prob.solver_backend = FluidChtSolverBackend3D::Auto;
    prob.filter_kind = FluidChtFilter3D::Cone;
    prob.topopt_cfg.max_iter = max_iter;

    if cancel.load(Ordering::Relaxed) {
        return Err("workflow cancelled".into());
    }
    let mut cache = FluidChtSolverCache3D::default();
    let base_ev = eval_fluid_cht_3d(&prob, &vec![vf; prob.n_cells()], false, &mut cache)?;
    let sol = solve_fluid_cht_topopt_3d(&prob)?;
    let vf_viol = sol.final_vol_frac - vf;

    let mut out = json!({
        "workflow": "fluid_cht_3d",
        "mode": mode,
        "status": if vf_viol <= 5e-3 { "meets_criterion" } else { "outside_criterion" },
        "grid": [nx, ny, nz],
        "solver_backend": sol.eval.solver_backend_used,
        "iterations": sol.iterations,
        "converged": sol.converged,
        "elapsed_ms": round2(t0.elapsed().as_secs_f64() * 1e3),
        "baseline": {
            "objective": base_ev.objective_value,
            "power_dissipation_w": base_ev.power_dissipation_w,
            "pressure_drop_pa": base_ev.pressure_drop_pa,
            "ks_peak_temp_k": base_ev.ks_peak_temp_k,
            "vol_frac": vf
        },
        "best": {
            "objective": sol.eval.objective_value,
            "power_dissipation_w": sol.eval.power_dissipation_w,
            "pressure_drop_pa": sol.eval.pressure_drop_pa,
            "ks_peak_temp_k": sol.eval.ks_peak_temp_k,
            "max_heated_temp_k": sol.eval.max_heated_temp_k,
            "vol_frac": sol.final_vol_frac,
            "mass_imbalance_rel": sol.eval.mass_imbalance_rel,
            "energy_imbalance_rel": sol.eval.energy_imbalance_rel
        },
        "pareto_front": [],
        "binding_constraints": [{
            "name": "fluid_volume_fraction",
            "measured": sol.final_vol_frac,
            "limit": vf,
            "violation": vf_viol,
            "unit": "-",
            "status": if vf_viol <= 5e-3 { "meets_criterion" } else { "outside_criterion" }
        }],
        "stage_cascade": [{
            "stage": 0,
            "name": "3D MAC Darcy-Brinkman + CHT Coupled Discrete Adjoint MMA",
            "gate": false,
            "evals": sol.iterations,
            "passed": sol.iterations
        }],
        "rebuild_reliability": {
            "exact_builds": sol.iterations,
            "total_builds": sol.iterations,
            "rate": 1.0
        },
        "disclaimer": crate::attest::DISCLAIMER
    });

    if let Some((path, fmt)) = export_req {
        let iso_method = parse_mcp_iso_method(a);
        let h = [prob.dx(), prob.dy(), prob.dz()];
        let mesh = extract_padded_grid_mesh_3d([0.0; 3], h, nx, ny, nz, &sol.rho_phys, 0.5, iso_method);
        let preview = build_surface_mesh_preview_multi(
            &mesh,
            [68, 168, 236, 235],
            "fluid_cht_3d",
            std::collections::BTreeMap::new(),
            None,
        );
        let vf3d = sol.to_volume_fields(&prob);
        let snap = TopologySnapshot {
            mesh_3d: Some(preview),
            volume_field_3d: Some(vf3d),
            ..Default::default()
        };
        out["exported"] = export_snapshot_geometry(&snap, path, fmt, "fluid_cht_3d", 0.01, None)?;
    }
    Ok(out)
}

fn run_custom_cad_3d_workflow(
    acc: Option<&dyn Access>,
    a: &Json,
    export_req: Option<(&Path, &str)>,
    cancel: &AtomicBool,
) -> Result<Json, String> {
    let cad = if let Some(asm_id) = s_arg(a, "assembly_id") {
        let acc = acc.ok_or_else(|| {
            "'assembly_id' for custom_cad_3d requires an active project session".to_string()
        })?;
        let slot: Arc<Mutex<Option<CadDomainSdf3D>>> = Arc::new(Mutex::new(None));
        let slot_cl = Arc::clone(&slot);
        let query = asm_id.to_string();
        acc.edit(
            "cad_assembly_to_multiregion_sdf_3d",
            Box::new(move |c| {
                let dom = cad_assembly_to_multiregion_sdf_3d(c.project, &query, [28, 24, 20])?;
                *slot_cl.lock().unwrap_or_else(|e| e.into_inner()) = Some(dom);
                Ok(Json::Null)
            }),
        )?;
        slot.lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .ok_or_else(|| "failed to extract 3D CAD assembly SDF".to_string())?
    } else {
        // Standalone default 3D CAD bracket with PassiveSolid root flange and PassiveVoid bolt bore.
        let dom = MultiRegionImplicit3D::new(vec![
            ImplicitRegion3D {
                id: 1,
                name: "bracket_body".to_string(),
                role: DomainRole::DesignZone,
                sdf: Implicit3D::Box {
                    center: [0.04, 0.015, 0.015],
                    half_extents: [0.04, 0.015, 0.015],
                },
                bbox: [[0.0, 0.0, 0.0], [0.08, 0.03, 0.03]],
            },
            ImplicitRegion3D {
                id: 2,
                name: "fixed_mount".to_string(),
                role: DomainRole::PassiveSolid,
                sdf: Implicit3D::Box {
                    center: [0.006, 0.015, 0.015],
                    half_extents: [0.006, 0.015, 0.015],
                },
                bbox: [[0.0, 0.0, 0.0], [0.012, 0.03, 0.03]],
            },
            ImplicitRegion3D {
                id: 3,
                name: "bolt_hole".to_string(),
                role: DomainRole::PassiveVoid,
                sdf: Implicit3D::Cylinder {
                    a: [0.006, 0.015, -0.005],
                    b: [0.006, 0.015, 0.035],
                    radius: 0.003,
                },
                bbox: [[0.0, 0.0, 0.0], [0.012, 0.03, 0.03]],
            },
        ]);
        CadDomainSdf3D {
            sdf: dom,
            bbox: [[0.0, 0.0, 0.0], [0.08, 0.03, 0.03]],
            volume_m3: 0.08 * 0.03 * 0.03,
            part_names: vec![
                "bracket_body".into(),
                "fixed_mount".into(),
                "bolt_hole".into(),
            ],
        }
    };

    let span = (cad.bbox[1][0] - cad.bbox[0][0])
        .max(cad.bbox[1][1] - cad.bbox[0][1])
        .max(cad.bbox[1][2] - cad.bbox[0][2])
        .max(0.02);
    let mode_str = s_arg(a, "mode")
        .unwrap_or("bspline")
        .trim()
        .to_ascii_lowercase();
    let (param_mode, topopt_mode) = match mode_str.as_str() {
        "tpms" | "gyroid" => (
            CustomSolid3DParamMode::GradedTpmsInfill {
                kind: TpmsKind::Gyroid,
                cell_size: [(0.28 * span).clamp(0.012, 0.04); 3],
                shell_thickness_bounds: (0.0018, (0.06 * span).max(0.0045)),
                strut_thickness_bounds: (0.0018, (0.06 * span).max(0.0045)),
                blend_k: (0.015 * span).clamp(0.001, 0.004),
            },
            TopOptMode::GradedTpms,
        ),
        "capsules" | "mmv" => (
            CustomSolid3DParamMode::ParametricCapsules {
                n_capsules: 2,
                radius_bounds: ((0.04 * span).max(0.003), (0.18 * span).max(0.012)),
                blend_k: (0.02 * span).clamp(0.001, 0.005),
            },
            TopOptMode::ImplicitMmv,
        ),
        _ => (
            CustomSolid3DParamMode::BSplineVoid {
                grid: [3, 2, 2],
                coeff_bounds: (-(0.12 * span).clamp(0.004, 0.03), (0.12 * span).clamp(0.004, 0.03)),
                blend_k: (0.02 * span).clamp(0.001, 0.005),
            },
            TopOptMode::ImplicitLevelSet,
        ),
    };

    let bc_spec = CustomSolid3DBcSpec {
        fixed_zones: vec![(
            CustomSolid3DZone::PlaneSlice {
                axis: 0,
                coord: cad.bbox[0][0],
                tol: 0.06 * span,
            },
            "Fixed Mount".into(),
        )],
        load_zones: vec![CustomSolid3DLoadZone {
            zone: CustomSolid3DZone::PlaneSlice {
                axis: 0,
                coord: cad.bbox[1][0],
                tol: 0.08 * span,
            },
            force_n: [0.0, 0.0, -500.0],
            label: "Tip Load".into(),
        }],
    };

    let mut prob = CustomSolid3DTopOpt::from_cad_domain("custom_cad_3d", cad, param_mode, bc_spec);
    if let Some(sa) = f_arg(a, "sigma_allow_mpa")? {
        prob.sigma_allow_pa = sa.max(10.0) * 1e6;
    }
    prob.extract_method = parse_mcp_iso_method(a);
    prob.mesh_refine_passes = 0;

    let max_evals = u_arg(a, "max_evals")?.unwrap_or(8).clamp(2, 80);
    let method = parse_search_method(s_arg(a, "search_method"))?;
    let run_uq = b_arg(a, "run_uq")?.unwrap_or(false);
    let verify_tet10 = b_arg(a, "verify_tet10")?.unwrap_or(false);
    let seed = u_arg(a, "seed")?.unwrap_or(42) as u64;
    let cfg = TopOptStudyConfig {
        mode: topopt_mode,
        method,
        max_evals,
        init_doe: (max_evals / 2).clamp(2, 10),
        batch_size: 4,
        seed,
        enable_stage0_rejection: true,
        polish_best: matches!(method, TopOptSearchMethod::HybridBoThenAdjoint),
        polish_max_evals: 6,
        run_tolerance_uq: run_uq,
        uq_samples: if run_uq { 10 } else { 0 },
        uq_rel_sigma: 0.02,
        store_snapshots: export_req.is_some() || verify_tet10,
    };

    let stages = prob.stages();
    let res = run_topopt_study(&prob, &cfg, cancel, None)?;
    let mut out = summarize_study_result("custom_cad_3d", &stages, &res);

    if verify_tet10
        && let Some(best) = select_best_candidate(&res)
        && !best.theta.is_empty()
    {
        if let Ok(rep) = prob.verify_candidate_high_fidelity_tet10(&best.theta, cancel) {
            out["tet10_verification"] = json!({
                "elem_shape": rep.elem_shape,
                "n_nodes": rep.n_nodes,
                "n_elems": rep.n_elems,
                "inverted_tets": rep.inverted_tets,
                "mass_kg": rep.mass_kg,
                "compliance_j": rep.compliance_j,
                "max_von_mises_mpa": round2(rep.max_von_mises_mpa),
                "max_disp_mm": round2(rep.max_disp_mm),
                "modal_freqs_hz": rep.modal_freqs_hz,
                "meets_stress_limit": rep.meets_stress_limit,
                "watertight_surface": rep.watertight_surface
            });
        }
    }

    if let Some((path, fmt)) = export_req {
        let best = select_best_candidate(&res)
            .ok_or_else(|| "custom_cad_3d produced no candidate to export".to_string())?;
        let snap = best
            .snapshot
            .as_ref()
            .ok_or_else(|| "custom_cad_3d winning candidate has no snapshot to export".to_string())?;
        out["exported"] = export_snapshot_geometry(snap, path, fmt, "custom_cad_3d", 0.01, None)?;
    }
    Ok(out)
}

fn tool_run_topopt_workflow(
    acc: Option<&dyn Access>,
    a: &Json,
    cancel: &AtomicBool,
) -> Result<String, String> {
    let wf = s_arg(a, "workflow")
        .ok_or("'workflow' is required")?
        .trim()
        .to_ascii_lowercase();
    let export_parsed = parse_workflow_export(a)?;
    let export_req = export_parsed
        .as_ref()
        .map(|(p, f)| (p.as_path(), f.as_str()));

    let res = match wf.as_str() {
        "ipm_motor_wltc" => run_motor_workflow(
            "ipm_motor_wltc",
            MotorTopOptSpec::ev_150kw_hairpin_ipm(),
            a,
            export_req,
            cancel,
        )?,
        "ipm_motor_prius" => run_motor_workflow(
            "ipm_motor_prius",
            MotorTopOptSpec::prius_2010_ipm(),
            a,
            export_req,
            cancel,
        )?,
        "gearbox_housing_3d" => run_gearbox_workflow(a, export_req, cancel)?,
        "tpms_panel_3d" => run_tpms_workflow(a, export_req, cancel)?,
        "structural_3d_stress_am" => {
            run_structural_3d_workflow("structural_3d_stress_am", true, a, export_req, cancel)?
        }
        "bracket_3d_simp" => {
            run_structural_3d_workflow("bracket_3d_simp", false, a, export_req, cancel)?
        }
        "fluid_cht_3d" => run_fluid_cht_3d_workflow(a, export_req, cancel)?,
        "custom_cad_3d" => run_custom_cad_3d_workflow(acc, a, export_req, cancel)?,
        "fluid_pipe_bend" => run_fluid_workflow("fluid_pipe_bend", false, a, export_req)?,
        "fluid_cold_plate_cht" => run_fluid_workflow("fluid_cold_plate_cht", true, a, export_req)?,
        "rf_bandpass_filter" => run_rf_workflow("rf_bandpass_filter", false, a, export_req)?,
        "rf_mode_converter" => run_rf_workflow("rf_mode_converter", true, a, export_req)?,
        "acoustic_muffler" => run_acoustic_workflow(a, export_req)?,
        "structural_stress_am" => run_structural_stress_am_workflow(a, export_req, cancel)?,
        "compliant_gripper" => run_compliant_gripper_workflow(a, export_req, cancel)?,
        "lights_out_rebuild_bench" => run_rebuild_bench_workflow(a, export_req)?,
        other => {
            return Err(format!(
                "unknown workflow '{other}'; valid workflows: ipm_motor_wltc, ipm_motor_prius, gearbox_housing_3d, tpms_panel_3d, structural_3d_stress_am, bracket_3d_simp, fluid_cht_3d, custom_cad_3d, fluid_pipe_bend, fluid_cold_plate_cht, rf_bandpass_filter, rf_mode_converter, acoustic_muffler, structural_stress_am, compliant_gripper, lights_out_rebuild_bench"
            ));
        }
    };
    serde_json::to_string_pretty(&res).map_err(|e| e.to_string())
}

// =================================================================================================
// Tool 4: export_implicit_cad & Shared CAD / AM Export Helpers
// =================================================================================================

fn ensure_parent_dirs(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            format!(
                "failed to create output directory '{}': {e}",
                parent.display()
            )
        })?;
    }
    Ok(())
}

fn write_bytes_creating_parents(path: &Path, bytes: &[u8]) -> Result<(), String> {
    ensure_parent_dirs(path)?;
    std::fs::write(path, bytes)
        .map_err(|e| format!("failed to write '{}': {e}", path.display()))
}

fn encode_surface_mesh_3d(
    mesh: &SurfaceMesh3D,
    fmt: &str,
    name: &str,
    unit_str: Option<&str>,
    color: [u8; 4],
    vertex_scalars: Option<&[f32]>,
) -> Result<Vec<u8>, String> {
    let unit = match unit_str {
        Some("m") | Some("meter") => ThreeMfUnit::Meter,
        _ => ThreeMfUnit::Millimeter,
    };
    match fmt {
        "stl_binary" => Ok(export_stl_binary_3d(mesh, name)),
        "stl_ascii" => Ok(export_stl_ascii_3d(mesh, name).into_bytes()),
        "3mf" => Ok(export_3mf_zip_bytes(mesh, unit, name)),
        "3mf_xml" => Ok(export_3mf_model_xml(mesh, name, unit).into_bytes()),
        "obj" => Ok(export_obj_3d(mesh, name).into_bytes()),
        "glb" => Ok(export_glb_3d(mesh, color, vertex_scalars, name)),
        other => Err(format!(
            "unsupported 3D surface mesh format '{other}' (expected stl_binary | stl_ascii | 3mf | 3mf_xml | obj | glb)"
        )),
    }
}

fn export_gearbox_step(
    params: &GearboxHousingParams,
    out_path: &Path,
    name: &str,
) -> Result<Json, String> {
    ensure_parent_dirs(out_path)?;
    let mut host = gearbox_params_to_solidcraft_host(params, name)?;
    let path_str = out_path.to_string_lossy().to_string();
    host.export_step(&path_str)?;
    let bytes_written = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
    let bodies = host.bodies_si();
    let volume_m3: f64 = bodies.iter().map(|b| b.volume_m3.abs()).sum();
    Ok(json!({
        "format": "step",
        "representation": "solidcraft_brep",
        "output_path": path_str,
        "bytes_written": bytes_written,
        "body_count": bodies.len(),
        "volume_m3": volume_m3,
        "volume_cm3": volume_m3 * 1e6
    }))
}

fn export_snapshot_geometry(
    snap: &TopologySnapshot,
    out_path: &Path,
    fmt: &str,
    part_name: &str,
    fallback_thickness_m: f64,
    prefer_region: Option<&str>,
) -> Result<Json, String> {
    match fmt {
        "dxf" | "svg" => {
            if snap.contours.is_empty() {
                return Err(format!(
                    "winning candidate for '{part_name}' contains no 2D contours for '{fmt}' export"
                ));
            }
            let all_contours: Vec<Contour2D> = snap
                .contours
                .iter()
                .map(|c| Contour2D {
                    points: c.pts.clone(),
                    closed: c.closed,
                })
                .collect();
            let closed_count = all_contours.iter().filter(|c| c.closed).count();
            let text = if fmt == "dxf" {
                let mut grouped: Vec<(String, Vec<Contour2D>)> = Vec::new();
                for c in &snap.contours {
                    let layer = if c.region.trim().is_empty() {
                        part_name.to_string()
                    } else {
                        c.region.clone()
                    };
                    let c2 = Contour2D {
                        points: c.pts.clone(),
                        closed: c.closed,
                    };
                    if let Some((_, list)) = grouped.iter_mut().find(|(n, _)| n == &layer) {
                        list.push(c2);
                    } else {
                        grouped.push((layer, vec![c2]));
                    }
                }
                if grouped.len() > 1 {
                    let refs: Vec<(&str, &[Contour2D])> = grouped
                        .iter()
                        .map(|(n, cs)| (n.as_str(), cs.as_slice()))
                        .collect();
                    export_dxf_multi_2d(&refs, 1.0, 6)
                } else {
                    export_dxf_2d(&all_contours, part_name)
                }
            } else {
                export_svg_2d(&all_contours, 800.0, 1.5)
            };
            write_bytes_creating_parents(out_path, text.as_bytes())?;
            Ok(json!({
                "format": fmt,
                "output_path": out_path.display().to_string(),
                "bytes_written": text.len(),
                "contour_count": all_contours.len(),
                "closed_contours": closed_count
            }))
        }
        "step" => {
            let is_true_3d = snap.extrusion_thickness_m.is_none() && snap.mesh_3d.is_some();
            if is_true_3d
                && let Some(mesh) = snapshot_to_surface_mesh_3d(snap)
            {
                ensure_parent_dirs(out_path)?;
                export_surface_mesh_3d_to_step(&mesh, out_path, part_name)?;
                let bytes_written = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
                let vol_m3 = mesh.volume();
                return Ok(json!({
                    "format": "step",
                    "representation": "ap242_faceted_brep",
                    "output_path": out_path.display().to_string(),
                    "bytes_written": bytes_written,
                    "vertex_count": mesh.verts.len(),
                    "triangle_count": mesh.tris.len(),
                    "volume_m3": vol_m3,
                    "volume_cm3": vol_m3 * 1e6,
                    "watertight_manifold": mesh.is_watertight_manifold()
                }));
            }
            let mut closed_contours: Vec<Contour2D> = Vec::new();
            if let Some(pref) = prefer_region {
                closed_contours = snap
                    .contours
                    .iter()
                    .filter(|c| c.closed && c.pts.len() >= 3 && c.region == pref)
                    .map(|c| Contour2D {
                        points: c.pts.clone(),
                        closed: true,
                    })
                    .collect();
            }
            if closed_contours.is_empty() {
                closed_contours = snap
                    .contours
                    .iter()
                    .filter(|c| c.closed && c.pts.len() >= 3)
                    .map(|c| Contour2D {
                        points: c.pts.clone(),
                        closed: true,
                    })
                    .collect();
            }
            if !closed_contours.is_empty() {
                let thickness_m = snap
                    .extrusion_thickness_m
                    .unwrap_or(fallback_thickness_m)
                    .max(1e-4);
                ensure_parent_dirs(out_path)?;
                export_contours_2d_to_step(&closed_contours, thickness_m, part_name, out_path)?;
                let bytes_written = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
                Ok(json!({
                    "format": "step",
                    "representation": "solidcraft_brep",
                    "output_path": out_path.display().to_string(),
                    "bytes_written": bytes_written,
                    "extrude_thickness_mm": thickness_m * 1e3,
                    "contour_count": closed_contours.len()
                }))
            } else if let Some(mesh) = snapshot_to_surface_mesh_3d(snap) {
                ensure_parent_dirs(out_path)?;
                export_surface_mesh_3d_to_step(&mesh, out_path, part_name)?;
                let bytes_written = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
                let vol_m3 = mesh.volume();
                Ok(json!({
                    "format": "step",
                    "representation": "ap242_faceted_brep",
                    "output_path": out_path.display().to_string(),
                    "bytes_written": bytes_written,
                    "vertex_count": mesh.verts.len(),
                    "triangle_count": mesh.tris.len(),
                    "volume_m3": vol_m3,
                    "volume_cm3": vol_m3 * 1e6,
                    "watertight_manifold": mesh.is_watertight_manifold()
                }))
            } else {
                Err(format!(
                    "winning candidate for '{part_name}' has neither closed 2D contours nor a 3D surface mesh for STEP export"
                ))
            }
        }
        "vtu" => {
            let vf = snap.volume_field_3d.as_ref().ok_or_else(|| {
                format!(
                    "winning candidate for '{part_name}' has no 3D VolumeField3D for VTU export"
                )
            })?;
            ensure_parent_dirs(out_path)?;
            export_volume_field_3d_vtu(vf, out_path)?;
            let bytes_written = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
            Ok(json!({
                "format": "vtu",
                "dim": "3d",
                "output_path": out_path.display().to_string(),
                "bytes_written": bytes_written,
                "resolution": [vf.nx, vf.ny, vf.nz],
                "cells": vf.nx * vf.ny * vf.nz,
                "extra_fields": vf.extra_fields.keys().cloned().collect::<Vec<_>>()
            }))
        }
        "stl_binary" | "stl_ascii" | "3mf" | "3mf_xml" | "obj" | "glb" => {
            let mesh = snapshot_to_surface_mesh_3d(snap).ok_or_else(|| {
                format!(
                    "winning candidate for '{part_name}' produced neither a 3D surface mesh nor closed 2D contours to extrude"
                )
            })?;
            let (color, scalars) = match snap.mesh_3d.as_ref() {
                Some(p) if p.verts.len() == mesh.verts.len() => (
                    p.color,
                    (!p.vertex_scalars.is_empty() && p.vertex_scalars.len() == mesh.verts.len())
                        .then_some(p.vertex_scalars.as_slice()),
                ),
                _ => ([182, 192, 204, 255], None),
            };
            let bytes =
                encode_surface_mesh_3d(&mesh, fmt, part_name, None, color, scalars)?;
            write_bytes_creating_parents(out_path, &bytes)?;
            let vol_m3 = mesh.volume();
            Ok(json!({
                "format": fmt,
                "output_path": out_path.display().to_string(),
                "bytes_written": bytes.len(),
                "vertex_count": mesh.verts.len(),
                "triangle_count": mesh.tris.len(),
                "volume_m3": vol_m3,
                "volume_cm3": vol_m3 * 1e6,
                "surface_area_m2": mesh.surface_area(),
                "watertight_manifold": mesh.is_watertight_manifold()
            }))
        }
        other => Err(format!(
            "unsupported workflow export format '{other}' (expected step | stl_binary | 3mf | glb | obj | dxf | svg)"
        )),
    }
}

fn tool_export_implicit_cad(acc: Option<&dyn Access>, a: &Json) -> Result<String, String> {
    let t0 = Instant::now();
    let resolved = resolve_implicit(acc, a)?;
    let fmt = s_arg(a, "format")
        .ok_or("'format' is required (dxf | svg | stl_binary | stl_ascii | 3mf | 3mf_xml | obj | glb | step | vtu)")?
        .trim()
        .to_ascii_lowercase();
    let out_path_str = s_arg(a, "output_path")
        .ok_or("'output_path' is required")?
        .trim();
    if out_path_str.is_empty() {
        return Err("'output_path' must not be empty".into());
    }
    let out_path = Path::new(out_path_str);
    let blend_k = f_arg(a, "blend_k")?.unwrap_or(0.0).max(0.0);
    let proj_iters = u_arg(a, "project_iters")?.unwrap_or(2).min(6);
    let extrude_thickness_mm = f_arg(a, "extrude_thickness_mm")?.unwrap_or(10.0);
    if !extrude_thickness_mm.is_finite() || extrude_thickness_mm <= 0.0 {
        return Err("'extrude_thickness_mm' must be a positive finite number [mm]".into());
    }
    let taubin_iters_opt = u_arg(a, "taubin_iters")?.map(|n| n.min(8));
    let layer_name = s_arg(a, "layer_name").unwrap_or("implicit_part");
    let unit_str = s_arg(a, "unit").map(|u| u.trim().to_ascii_lowercase());

    match resolved {
        ResolvedImplicit::Single2D { sdf, bbox, .. } => {
            let res = u_arg(a, "resolution")?.unwrap_or(96).clamp(8, 384);
            export_2d_impl(
                &sdf,
                None,
                bbox,
                &fmt,
                out_path,
                res,
                proj_iters,
                extrude_thickness_mm,
                taubin_iters_opt.unwrap_or(0),
                layer_name,
                unit_str.as_deref(),
                t0,
            )
        }
        ResolvedImplicit::Multi2D { multi, bbox, .. } => {
            let res = u_arg(a, "resolution")?.unwrap_or(96).clamp(8, 384);
            let eff = multi
                .to_effective_implicit(blend_k)
                .ok_or("MultiRegionImplicit2D contains no solid regions")?;
            export_2d_impl(
                &eff,
                Some(&multi),
                bbox,
                &fmt,
                out_path,
                res,
                proj_iters,
                extrude_thickness_mm,
                taubin_iters_opt.unwrap_or(0),
                layer_name,
                unit_str.as_deref(),
                t0,
            )
        }
        ResolvedImplicit::Single3D { sdf, bbox, .. } => {
            let res = u_arg(a, "resolution")?.unwrap_or(48).clamp(6, 160);
            export_3d_impl(
                &sdf,
                bbox,
                None,
                None,
                &fmt,
                out_path,
                res,
                proj_iters,
                taubin_iters_opt.unwrap_or(2),
                layer_name,
                unit_str.as_deref(),
                t0,
            )
        }
        ResolvedImplicit::Multi3D {
            multi,
            bbox,
            gearbox_params,
            assembly_id,
            ..
        } => {
            let res = u_arg(a, "resolution")?.unwrap_or(48).clamp(6, 160);
            let eff = multi
                .to_effective_implicit(blend_k)
                .ok_or("MultiRegionImplicit3D contains no solid regions")?;
            export_3d_impl(
                &eff,
                bbox,
                gearbox_params.as_ref(),
                assembly_id.as_deref(),
                &fmt,
                out_path,
                res,
                proj_iters,
                taubin_iters_opt.unwrap_or(2),
                layer_name,
                unit_str.as_deref(),
                t0,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn export_2d_impl(
    eff: &Implicit2D,
    multi: Option<&MultiRegionImplicit2D>,
    bbox: [V2; 2],
    fmt: &str,
    out_path: &Path,
    res: usize,
    proj_iters: usize,
    extrude_thickness_mm: f64,
    taubin_iters: usize,
    layer_name: &str,
    unit_str: Option<&str>,
    t0: Instant,
) -> Result<String, String> {
    match fmt {
        "dxf" | "svg" => {
            let contours = extract_contours_2d(eff, bbox, res, res, 0.0, proj_iters);
            let closed_count = contours.iter().filter(|c| c.closed).count();
            let total_verts: usize = contours.iter().map(|c| c.points.len()).sum();
            let signed_area: f64 = contours.iter().map(|c| c.signed_area()).sum();
            let perimeter: f64 = contours.iter().map(|c| c.perimeter()).sum();

            let text = if fmt == "dxf" {
                let (scale, insunits) = match unit_str {
                    Some("mm") | Some("millimeter") => (1000.0, 4u16),
                    _ => (1.0, 6u16),
                };
                if let Some(m) = multi {
                    let per_reg: Vec<(String, Vec<_>)> = m
                        .regions
                        .iter()
                        .map(|r| {
                            (
                                r.name.clone(),
                                extract_contours_2d(&r.sdf, bbox, res, res, 0.0, proj_iters),
                            )
                        })
                        .collect();
                    let refs: Vec<(&str, &[_])> = per_reg
                        .iter()
                        .map(|(n, cs)| (n.as_str(), cs.as_slice()))
                        .collect();
                    export_dxf_multi_2d(&refs, scale, insunits)
                } else if (scale - 1.0).abs() < 1e-12 {
                    export_dxf_2d(&contours, layer_name)
                } else {
                    export_dxf_multi_2d(&[(layer_name, &contours)], scale, insunits)
                }
            } else {
                export_svg_2d(&contours, 800.0, 1.5)
            };

            write_bytes_creating_parents(out_path, text.as_bytes())?;
            let out = json!({
                "format": fmt,
                "dim": "2d",
                "output_path": out_path.display().to_string(),
                "bytes_written": text.len(),
                "bbox_m": bbox,
                "resolution": [res, res],
                "contour_count": contours.len(),
                "closed_contours": closed_count,
                "total_vertices": total_verts,
                "signed_area_m2": signed_area,
                "signed_area_mm2": signed_area * 1e6,
                "total_perimeter_m": perimeter,
                "elapsed_ms": round2(t0.elapsed().as_secs_f64() * 1e3)
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "vtu" => {
            let text = export_vtu_scalar_field_2d(eff, bbox, res, res, layer_name);
            write_bytes_creating_parents(out_path, text.as_bytes())?;
            let (area_m2, _, _, _) = integrate_sdf_2d(eff, bbox, res.min(64));
            let out = json!({
                "format": "vtu",
                "dim": "2d",
                "output_path": out_path.display().to_string(),
                "bytes_written": text.len(),
                "bbox_m": bbox,
                "resolution": [res, res],
                "cells": res * res,
                "estimated_area_m2": area_m2,
                "estimated_area_mm2": area_m2 * 1e6,
                "elapsed_ms": round2(t0.elapsed().as_secs_f64() * 1e3)
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "step" => {
            let contours = extract_contours_2d(eff, bbox, res, res, 0.0, proj_iters);
            let closed_count = contours.iter().filter(|c| c.closed).count();
            let signed_area: f64 = contours.iter().map(|c| c.signed_area()).sum();
            let thickness_m = extrude_thickness_mm * 1e-3;
            ensure_parent_dirs(out_path)?;
            export_contours_2d_to_step(&contours, thickness_m, layer_name, out_path)?;
            let bytes_written = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
            let est_vol_m3 = signed_area.abs() * thickness_m;
            let out = json!({
                "format": "step",
                "dim": "2d_extruded",
                "representation": "solidcraft_brep",
                "output_path": out_path.display().to_string(),
                "bytes_written": bytes_written,
                "bbox_m": bbox,
                "resolution": [res, res],
                "extrude_thickness_mm": extrude_thickness_mm,
                "contour_count": contours.len(),
                "closed_contours": closed_count,
                "signed_area_m2": signed_area,
                "volume_m3": est_vol_m3,
                "volume_cm3": est_vol_m3 * 1e6,
                "elapsed_ms": round2(t0.elapsed().as_secs_f64() * 1e3)
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "stl_binary" | "stl_ascii" | "3mf" | "3mf_xml" | "obj" | "glb" => {
            let contours = extract_contours_2d(eff, bbox, res, res, 0.0, proj_iters);
            let thickness_m = extrude_thickness_mm * 1e-3;
            let mut mesh = extrude_contours_2d_to_mesh(&contours, 0.0, thickness_m);
            if mesh.tris.is_empty() {
                return Err(
                    "2D profile produced no closed contours to extrude into a 3D mesh; verify 'bbox' encompasses the solid"
                        .into(),
                );
            }
            if taubin_iters > 0 {
                fair_surface_taubin(&mut mesh, taubin_iters, 0.28, -0.29, 0.70);
            }
            let watertight = mesh.is_watertight_manifold();
            let volume_m3 = mesh.volume();
            let surface_area_m2 = mesh.surface_area();
            let bytes = encode_surface_mesh_3d(
                &mesh,
                fmt,
                layer_name,
                unit_str,
                [182, 192, 204, 255],
                None,
            )?;
            write_bytes_creating_parents(out_path, &bytes)?;
            let out = json!({
                "format": fmt,
                "dim": "2d_extruded",
                "output_path": out_path.display().to_string(),
                "bytes_written": bytes.len(),
                "bbox_m": bbox,
                "resolution": [res, res],
                "extrude_thickness_mm": extrude_thickness_mm,
                "taubin_iters": taubin_iters,
                "contour_count": contours.len(),
                "vertex_count": mesh.verts.len(),
                "triangle_count": mesh.tris.len(),
                "volume_m3": volume_m3,
                "volume_cm3": volume_m3 * 1e6,
                "surface_area_m2": surface_area_m2,
                "watertight_manifold": watertight,
                "elapsed_ms": round2(t0.elapsed().as_secs_f64() * 1e3)
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        other => Err(format!(
            "unsupported format '{other}' (expected dxf | svg | stl_binary | stl_ascii | 3mf | 3mf_xml | obj | glb | step | vtu)"
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn export_3d_impl(
    eff: &Implicit3D,
    bbox: [V3; 2],
    gearbox_params: Option<&GearboxHousingParams>,
    assembly_id: Option<&str>,
    fmt: &str,
    out_path: &Path,
    res: usize,
    proj_iters: usize,
    taubin_iters: usize,
    layer_name: &str,
    unit_str: Option<&str>,
    t0: Instant,
) -> Result<String, String> {
    match fmt {
        "stl_binary" | "stl_ascii" | "3mf" | "3mf_xml" | "obj" | "glb" => {
            let mut mesh = extract_surface_3d(eff, bbox, res, res, res, 0.0, proj_iters);
            if taubin_iters > 0 {
                fair_surface_taubin(&mut mesh, taubin_iters, 0.28, -0.29, 0.70);
            }
            let watertight = mesh.is_watertight_manifold();
            let volume_m3 = mesh.volume();
            let surface_area_m2 = mesh.surface_area();

            let bytes = encode_surface_mesh_3d(
                &mesh,
                fmt,
                layer_name,
                unit_str,
                [182, 192, 204, 255],
                None,
            )?;
            write_bytes_creating_parents(out_path, &bytes)?;
            let mut out = json!({
                "format": fmt,
                "dim": "3d",
                "output_path": out_path.display().to_string(),
                "bytes_written": bytes.len(),
                "bbox_m": bbox,
                "resolution": [res, res, res],
                "taubin_iters": taubin_iters,
                "vertex_count": mesh.verts.len(),
                "triangle_count": mesh.tris.len(),
                "volume_m3": volume_m3,
                "volume_cm3": volume_m3 * 1e6,
                "surface_area_m2": surface_area_m2,
                "watertight_manifold": watertight,
                "elapsed_ms": round2(t0.elapsed().as_secs_f64() * 1e3)
            });
            if let Some(aid) = assembly_id {
                out["assembly_id"] = Json::String(aid.to_string());
            }
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "step" => {
            if let Some(params) = gearbox_params {
                let mut out = export_gearbox_step(params, out_path, layer_name)?;
                out["dim"] = Json::String("3d".into());
                out["preset"] = Json::String("ribbed_gearbox_3d".into());
                out["elapsed_ms"] = json!(round2(t0.elapsed().as_secs_f64() * 1e3));
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
            } else {
                let mut mesh = extract_surface_3d(eff, bbox, res, res, res, 0.0, proj_iters);
                if taubin_iters > 0 {
                    fair_surface_taubin(&mut mesh, taubin_iters, 0.28, -0.29, 0.70);
                }
                ensure_parent_dirs(out_path)?;
                export_surface_mesh_3d_to_step(&mesh, out_path, layer_name)?;
                let bytes_written = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
                let vol_m3 = mesh.volume();
                let mut out = json!({
                    "format": "step",
                    "dim": "3d",
                    "representation": "ap242_faceted_brep",
                    "output_path": out_path.display().to_string(),
                    "bytes_written": bytes_written,
                    "bbox_m": bbox,
                    "resolution": [res, res, res],
                    "vertex_count": mesh.verts.len(),
                    "triangle_count": mesh.tris.len(),
                    "volume_m3": vol_m3,
                    "volume_cm3": vol_m3 * 1e6,
                    "surface_area_m2": mesh.surface_area(),
                    "watertight_manifold": mesh.is_watertight_manifold(),
                    "elapsed_ms": round2(t0.elapsed().as_secs_f64() * 1e3)
                });
                if let Some(aid) = assembly_id {
                    out["assembly_id"] = Json::String(aid.to_string());
                }
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
            }
        }
        "vtu" => {
            let vtu_res = res.min(48);
            let text = export_vtu_scalar_field_3d(eff, bbox, vtu_res, vtu_res, vtu_res, layer_name);
            write_bytes_creating_parents(out_path, text.as_bytes())?;
            let (vol_m3, _, _, _) = integrate_sdf_3d(eff, bbox, vtu_res.min(24));
            let mut out = json!({
                "format": "vtu",
                "dim": "3d",
                "output_path": out_path.display().to_string(),
                "bytes_written": text.len(),
                "bbox_m": bbox,
                "resolution": [vtu_res, vtu_res, vtu_res],
                "cells": vtu_res * vtu_res * vtu_res,
                "estimated_volume_m3": vol_m3,
                "estimated_volume_cm3": vol_m3 * 1e6,
                "elapsed_ms": round2(t0.elapsed().as_secs_f64() * 1e3)
            });
            if let Some(aid) = assembly_id {
                out["assembly_id"] = Json::String(aid.to_string());
            }
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "dxf" | "svg" => Err(format!(
            "format '{fmt}' is a 2D contour format (got 3D geometry); use 'stl_binary', 'stl_ascii', '3mf', '3mf_xml', 'obj', 'glb', 'step', or 'vtu'"
        )),
        other => Err(format!(
            "unsupported format '{other}' (expected dxf | svg | stl_binary | stl_ascii | 3mf | 3mf_xml | obj | glb | step | vtu)"
        )),
    }
}

#[inline]
fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defs_registers_four_tools_with_valid_schemas() {
        let ds = defs();
        let names: Vec<&str> = ds.iter().map(|d| d.name).collect();
        assert_eq!(
            names,
            vec![
                "define_implicit_geometry",
                "check_implicit_dfm",
                "run_topopt_workflow",
                "export_implicit_cad",
            ]
        );
        for d in &ds {
            let mcp = d.mcp();
            assert!(mcp["inputSchema"]["properties"].is_object());
        }
    }

    #[test]
    fn define_and_dfm_presets_and_raw_sdf_roundtrip() {
        let cancel = AtomicBool::new(false);
        for preset in [
            "ipm_rotor_mmv",
            "ipm_rotor_bspline",
            "ribbed_gearbox_3d",
            "tpms_gyroid_panel",
        ] {
            let out = call_standalone(
                "define_implicit_geometry",
                &json!({"preset": preset, "resolution": 16}),
                &cancel,
            )
            .expect("handled")
            .expect("preset ok");
            let v: Json = serde_json::from_str(&out).expect("valid json");
            assert!(v["bbox_m"].is_array());
        }

        // Raw 2D annulus SDF
        let ann = json!({
            "kind": "Annulus",
            "center": [0.0, 0.0],
            "inner_radius": 0.015,
            "outer_radius": 0.030
        });
        let def_out = call_standalone(
            "define_implicit_geometry",
            &json!({"geometry": ann, "resolution": 48}),
            &cancel,
        )
        .unwrap()
        .unwrap();
        let def_v: Json = serde_json::from_str(&def_out).unwrap();
        assert_eq!(def_v["dim"], "2d");
        assert!(def_v["solid_area_m2"].as_f64().unwrap() > 0.0018);

        let dfm_out = call_standalone(
            "check_implicit_dfm",
            &json!({
                "geometry": ann,
                "min_wall_mm": 10.0,
                "check_islands": true,
                "check_trapped_voids": false,
                "resolution": 48
            }),
            &cancel,
        )
        .unwrap()
        .unwrap();
        let dfm_v: Json = serde_json::from_str(&dfm_out).unwrap();
        assert_eq!(dfm_v["passed"], true);
        assert_eq!(dfm_v["criterion_status"], "meets_criterion");
    }

    #[test]
    fn export_implicit_cad_writes_dxf_and_stl() {
        let cancel = AtomicBool::new(false);
        let dir = std::env::temp_dir().join("omp_mcp_topopt_export_test");
        let dxf_path = dir.join("ring.dxf");
        let stl_path = dir.join("sphere.stl");

        let dxf_res = call_standalone(
            "export_implicit_cad",
            &json!({
                "geometry": {"kind": "Annulus", "center": [0.0, 0.0], "inner_radius": 0.01, "outer_radius": 0.02},
                "format": "dxf",
                "output_path": dxf_path.to_string_lossy(),
                "resolution": 32
            }),
            &cancel,
        )
        .unwrap()
        .unwrap();
        let dv: Json = serde_json::from_str(&dxf_res).unwrap();
        assert_eq!(dv["contour_count"], 2);
        assert!(dxf_path.exists());

        let stl_res = call_standalone(
            "export_implicit_cad",
            &json!({
                "geometry": {"kind": "Sphere", "center": [0.0, 0.0, 0.0], "radius": 0.02},
                "format": "stl_binary",
                "output_path": stl_path.to_string_lossy(),
                "resolution": 14
            }),
            &cancel,
        )
        .unwrap()
        .unwrap();
        let sv: Json = serde_json::from_str(&stl_res).unwrap();
        assert_eq!(sv["watertight_manifold"], true);
        assert!(sv["triangle_count"].as_u64().unwrap() > 100);
        assert!(stl_path.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_implicit_cad_supports_3mf_zip_obj_glb_step_and_2d_extrusion() {
        let cancel = AtomicBool::new(false);
        let dir = std::env::temp_dir().join("omp_mcp_topopt_export_formats_test");
        let sphere = json!({"kind": "Sphere", "center": [0.0, 0.0, 0.0], "radius": 0.02});
        let ann = json!({"kind": "Annulus", "center": [0.0, 0.0], "inner_radius": 0.01, "outer_radius": 0.025});

        // 1. Valid OPC-ZIP .3mf archive
        let p_3mf = dir.join("sphere.3mf");
        let r_3mf = call_standalone(
            "export_implicit_cad",
            &json!({
                "geometry": sphere,
                "format": "3mf",
                "output_path": p_3mf.to_string_lossy(),
                "resolution": 14,
                "taubin_iters": 2
            }),
            &cancel,
        )
        .unwrap()
        .unwrap();
        let v_3mf: Json = serde_json::from_str(&r_3mf).unwrap();
        assert_eq!(v_3mf["watertight_manifold"], true);
        assert_eq!(v_3mf["taubin_iters"], 2);
        let b_3mf = std::fs::read(&p_3mf).unwrap();
        assert_eq!(&b_3mf[..4], b"PK\x03\x04", "3mf must be a valid OPC-ZIP archive");

        // 2. Raw 3mf_xml still works
        let p_3mf_xml = dir.join("sphere_model.xml");
        call_standalone(
            "export_implicit_cad",
            &json!({
                "geometry": sphere,
                "format": "3mf_xml",
                "output_path": p_3mf_xml.to_string_lossy(),
                "resolution": 12
            }),
            &cancel,
        )
        .unwrap()
        .unwrap();
        let txt_xml = std::fs::read_to_string(&p_3mf_xml).unwrap();
        assert!(txt_xml.contains("<model"));

        // 3. Wavefront OBJ & binary glTF 2.0 (GLB)
        let p_obj = dir.join("sphere.obj");
        call_standalone(
            "export_implicit_cad",
            &json!({
                "geometry": sphere,
                "format": "obj",
                "output_path": p_obj.to_string_lossy(),
                "resolution": 12
            }),
            &cancel,
        )
        .unwrap()
        .unwrap();
        let txt_obj = std::fs::read_to_string(&p_obj).unwrap();
        assert!(txt_obj.contains("v ") && txt_obj.contains("vn "));

        let p_glb = dir.join("sphere.glb");
        call_standalone(
            "export_implicit_cad",
            &json!({
                "geometry": sphere,
                "format": "glb",
                "output_path": p_glb.to_string_lossy(),
                "resolution": 12
            }),
            &cancel,
        )
        .unwrap()
        .unwrap();
        let b_glb = std::fs::read(&p_glb).unwrap();
        assert_eq!(&b_glb[..4], b"glTF", "glb must start with glTF binary header");

        // 4. 2D -> 3D automatic extrusion to binary STL and SolidCraft B-Rep STEP
        let p_ext_stl = dir.join("ring_extruded.stl");
        let r_ext = call_standalone(
            "export_implicit_cad",
            &json!({
                "geometry": ann,
                "format": "stl_binary",
                "output_path": p_ext_stl.to_string_lossy(),
                "extrude_thickness_mm": 12.0,
                "resolution": 32
            }),
            &cancel,
        )
        .unwrap()
        .unwrap();
        let v_ext: Json = serde_json::from_str(&r_ext).unwrap();
        assert_eq!(v_ext["dim"], "2d_extruded");
        assert_eq!(v_ext["watertight_manifold"], true);
        assert!(p_ext_stl.exists());

        let p_ext_step = dir.join("ring_extruded.step");
        let r_step = call_standalone(
            "export_implicit_cad",
            &json!({
                "geometry": ann,
                "format": "step",
                "output_path": p_ext_step.to_string_lossy(),
                "extrude_thickness_mm": 15.0,
                "resolution": 32
            }),
            &cancel,
        )
        .unwrap()
        .unwrap();
        let v_step: Json = serde_json::from_str(&r_step).unwrap();
        assert_eq!(v_step["representation"], "solidcraft_brep");
        let step_txt = std::fs::read_to_string(&p_ext_step).unwrap();
        assert!(step_txt.contains("ISO-10303-21"));

        // 5. Parametric 3D ribbed_gearbox_3d preset -> SolidCraft B-Rep STEP
        let p_gb_step = dir.join("gearbox.step");
        let r_gb = call_standalone(
            "export_implicit_cad",
            &json!({
                "preset": "ribbed_gearbox_3d",
                "format": "step",
                "output_path": p_gb_step.to_string_lossy()
            }),
            &cancel,
        )
        .unwrap()
        .unwrap();
        let v_gb: Json = serde_json::from_str(&r_gb).unwrap();
        assert_eq!(v_gb["format"], "step");
        assert!(v_gb["volume_m3"].as_f64().unwrap() > 1e-5);
        assert!(std::fs::read_to_string(&p_gb_step).unwrap().contains("ISO-10303-21"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn assembly_id_bridges_project_cad_to_define_dfm_and_export() {
        use super::super::tools::Local;
        use omp_cad::{
            AssemblyAsset, CadFeatureKind, CadPart, DimValue, FeatureOp, PartInstance,
            PhysicsRole, Transform3D,
        };

        let acc = Local::new();
        acc.edit(
            "seed_test_assembly",
            Box::new(|c| {
                let mut asm = AssemblyAsset::new("BracketCad");
                let mut part = CadPart::new("plate", "plate");
                part.add_feature(
                    "block",
                    CadFeatureKind::PrimitiveBox {
                        center: [0.0, 0.0, 0.0],
                        size: [
                            DimValue::Value(0.06),
                            DimValue::Value(0.04),
                            DimValue::Value(0.02),
                        ],
                        op: FeatureOp::NewBody,
                    },
                );
                asm.parts.push(part);
                asm.instances.push(PartInstance {
                    id: "plate".into(),
                    name: "plate".into(),
                    part_id: "plate".into(),
                    transform: Transform3D::identity(),
                    fixed: true,
                    material_override: None,
                    physics_role: PhysicsRole::FeSolid,
                });
                c.project.assemblies.push(asm);
                Ok(Json::Null)
            }),
        )
        .unwrap();

        let cancel = Arc::new(AtomicBool::new(false));
        let def_out = call(
            &acc,
            "define_implicit_geometry",
            &json!({"assembly_id": "BracketCad", "resolution": 16}),
            &cancel,
        )
        .unwrap()
        .unwrap();
        let def_v: Json = serde_json::from_str(&def_out).unwrap();
        assert_eq!(def_v["assembly_id"], "BracketCad");
        assert!(def_v["solid_volume_m3"].as_f64().unwrap() > 3.0e-5);

        let dfm_out = call(
            &acc,
            "check_implicit_dfm",
            &json!({
                "assembly_id": "BracketCad",
                "min_wall_mm": 5.0,
                "resolution": 16
            }),
            &cancel,
        )
        .unwrap()
        .unwrap();
        let dfm_v: Json = serde_json::from_str(&dfm_out).unwrap();
        assert_eq!(dfm_v["assembly_id"], "BracketCad");
        assert_eq!(dfm_v["passed"], true);

        let dir = std::env::temp_dir().join("omp_mcp_topopt_asm_export_test");
        let p_glb = dir.join("bracket.glb");
        let exp_out = call(
            &acc,
            "export_implicit_cad",
            &json!({
                "assembly_id": "BracketCad",
                "format": "glb",
                "output_path": p_glb.to_string_lossy(),
                "resolution": 14
            }),
            &cancel,
        )
        .unwrap()
        .unwrap();
        let exp_v: Json = serde_json::from_str(&exp_out).unwrap();
        assert_eq!(exp_v["assembly_id"], "BracketCad");
        assert_eq!(&std::fs::read(&p_glb).unwrap()[..4], b"glTF");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_topopt_workflow_exports_winning_geometry_one_shot() {
        let cancel = AtomicBool::new(false);
        let dir = std::env::temp_dir().join("omp_mcp_topopt_wf_export_test");
        let p_glb = dir.join("bracket_opt.glb");
        let out = call_standalone(
            "run_topopt_workflow",
            &json!({
                "workflow": "structural_stress_am",
                "max_iter": 4,
                "export_path": p_glb.to_string_lossy(),
                "export_format": "glb"
            }),
            &cancel,
        )
        .unwrap()
        .unwrap();
        let v: Json = serde_json::from_str(&out).unwrap();
        assert_eq!(v["exported"]["format"], "glb");
        assert!(v["exported"]["triangle_count"].as_u64().unwrap() > 10);
        assert_eq!(&std::fs::read(&p_glb).unwrap()[..4], b"glTF");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

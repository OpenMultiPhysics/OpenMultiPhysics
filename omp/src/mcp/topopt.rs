//! MCP tools for code-first Implicit Geometry, DFM/DfAM checking, Multi-Physics Topology
//! Optimization, and smooth CAD/AM export:
//! - `define_implicit_geometry`: construct or inspect 2D/3D single- or multi-region implicit SDFs
//! - `check_implicit_dfm`: sub-millisecond continuous DFM / DfAM checks on implicit geometries
//! - `run_topopt_workflow`: bounded headless multi-physics topology optimization workflows
//! - `export_implicit_cad`: watertight STL/3MF, DXF/SVG, and VTU export from implicit SDFs

use super::tools::{Access, Effect, ToolDef, arg, b_arg, bo, f_arg, int, nu, obj, s_arg, st, u_arg};
use crate::fe::geom::{V2, V3};
use crate::fe::{ElemShape, Mesh};
use crate::geom::dfm::{
    DfmReport, DfmSpec, evaluate_dfm_2d, evaluate_dfm_3d, evaluate_dfm_multi_2d,
    evaluate_dfm_multi_3d,
};
use crate::geom::export_implicit::{
    ThreeMfUnit, export_3mf_model_xml, export_dxf_2d, export_dxf_multi_2d, export_stl_ascii_3d,
    export_stl_binary_3d, export_svg_2d, export_vtu_scalar_field_2d, export_vtu_scalar_field_3d,
    extract_contours_2d, extract_surface_3d,
};
use crate::geom::implicit::{
    BSplineDomain2D, DomainRole, GearboxHousingParams, Implicit2D, Implicit3D, IpmRotorParams,
    MultiRegionImplicit2D, MultiRegionImplicit3D, TpmsKind, ipm_rotor_sector_implicit,
    ribbed_gearbox_housing_3d,
};
use crate::pde::solid::mat::PlaneKind;
use crate::topopt::{
    AcousticTopOptProblem, BetaSchedule, BuildDirection, CachedStatorMotorHarness, ConeFilter,
    FluidChtProblem, GearboxHousingTopOpt, GradedTpmsPanelTopOpt, HeavisideProjection,
    LangelaarAmFilter, LoadCase, MmaConfig, MmaSolver, MotorHarnessOptions, MotorParamMode,
    MotorTopOptSpec, PortSpring, RfTopOptProblem, SolidFemWorkspace, SolidSolverCache,
    SolidSolverOptions, StiffnessInterpolation, StressAggregation, TopOptMode, TopOptPhysics,
    TopOptSearchMethod, TopOptStudyConfig, TopOptStudyResult, eval_acoustic_objective,
    eval_compliance_density, eval_compliant_mechanism_unstructured, eval_fluid_cht,
    eval_ks_stress_unstructured, eval_rf_objective, run_lights_out_rebuild_benchmark,
    run_topopt_study, solve_acoustic_topopt, solve_fluid_cht_topopt, solve_rf_topopt,
};
use serde_json::{Value as Json, json};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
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
            "Construct or inspect a 2D/3D differentiable implicit SDF (Implicit2D, Implicit3D, MultiRegionImplicit2D, or MultiRegionImplicit3D) from raw JSON or a named preset ('ipm_rotor_mmv' | 'ipm_rotor_bspline' | 'ribbed_gearbox_3d' | 'tpms_gyroid_panel' with optional parameter overrides). Evaluates bounding box [m], solid area [m^2] or volume [m^3], per-region breakdown, and returns canonical serialized implicit JSON.",
            obj(
                json!({
                    "geometry": json!({"type": "object", "description": "raw Implicit2D / Implicit3D / MultiRegionImplicit2D / MultiRegionImplicit3D JSON spec (SI meters [m], radians [rad], phi < 0 inside solid)"}),
                    "preset": st("named preset alternative to geometry: ipm_rotor_mmv | ipm_rotor_bspline | ribbed_gearbox_3d | tpms_gyroid_panel"),
                    "params": json!({"type": "object", "description": "optional parameter overrides for the chosen preset (SI meters [m], radians [rad])"}),
                    "dim": st("optional dimension hint when passing custom geometry JSON: 2d | 3d"),
                    "bbox": json!({"type": "array", "description": "optional explicit evaluation bounding box [[xmin, ymin], [xmax, ymax]] (2D) or [[xmin, ymin, zmin], [xmax, ymax, zmax]] (3D) [m]"}),
                    "resolution": int("grid cells per axis for area/volume quadrature (default 64 in 2D, 24 in 3D)"),
                    "blend_k": nu("smooth C2 boolean blend radius k [m] when combining multi-region stacks (default 0.0)"),
                    "include_geometry": bo("embed canonical serialized implicit JSON in the response (default true; omitted automatically if payload exceeds MCP budget)")
                }),
                &[],
            ),
        ),
        t(
            "check_implicit_dfm",
            ReadOnly,
            "Run sub-millisecond Design-for-Manufacturing (DFM) and Design-for-Additive-Manufacturing (DfAM) checks directly on a 2D/3D implicit geometry or preset. Evaluates continuous signed violations (<= 0 feasible margin, > 0 violation) for minimum/maximum wall thickness, minimum fillet curvature radius, pairwise region clearance, 3D AM overhang angle, casting/milling draft angle, disconnected floating islands, and enclosed trapped voids.",
            obj(
                json!({
                    "geometry": json!({"type": "object", "description": "raw Implicit2D / Implicit3D / MultiRegionImplicit2D / MultiRegionImplicit3D JSON spec (SI meters [m])"}),
                    "preset": st("named preset alternative to geometry: ipm_rotor_mmv | ipm_rotor_bspline | ribbed_gearbox_3d | tpms_gyroid_panel"),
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
            "Run a bounded headless multi-physics topology optimization workflow: electric motor WLTC/Prius IPM rotor (cascaded DFM -> overspeed stress -> sliding-band torque/demag -> WLTC efficiency), 3D ribbed cast gearbox housing, 3D graded TPMS sandwich panel, Darcy-Brinkman fluid pipe bend or CHT cold plate, RF waveguide bandpass filter or mode converter, acoustic duct muffler, 2D stress-constrained AM structural bracket, compliant gripper mechanism, or 3D lights-out rebuild reliability benchmark. Returns compact JSON with baseline vs best objectives, Pareto front summary, binding constraints, stage cascade counts, rebuild reliability, and V&V disclaimer.",
            obj(
                json!({
                    "workflow": json!({
                        "type": "string",
                        "enum": [
                            "ipm_motor_wltc",
                            "ipm_motor_prius",
                            "gearbox_housing_3d",
                            "tpms_panel_3d",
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
                    "max_iter": int("maximum MMA / GCMMA iterations for continuum workflows (fluid_*, rf_*, acoustic_*, structural_stress_am, compliant_gripper)"),
                    "vol_frac": nu("upper volume fraction limit in (0.05, 0.95) for continuum workflows"),
                    "sigma_allow_mpa": nu("allowable peak von Mises stress [MPa] (motor, gearbox_housing_3d, tpms_panel_3d, structural_stress_am)"),
                    "min_bridge_mm": nu("minimum bridge / wall / strut thickness [mm] (motor, gearbox_housing_3d, tpms_panel_3d)"),
                    "pm_temp_c": nu("worst-case permanent magnet operating temperature [degC] (ipm_motor_wltc, ipm_motor_prius)"),
                    "search_method": st("orchestrator search strategy: auto | cascade_bo_ehvi | surrogate_nsga2 | cascade_cma_es | hybrid_bo_then_adjoint (default auto)"),
                    "run_uq": bo("run Tier-3 manufacturing tolerance UQ around the winning design for orchestrator workflows (default false)"),
                    "seed": int("deterministic PRNG / QMC seed (default 42)"),
                    "mode": st("optional workflow sub-mode: mmv | bspline (for motor workflows) or gyroid | schwarz_p | diamond | lidinoid (for tpms_panel_3d)")
                }),
                &["workflow"],
            ),
        ),
        t(
            "export_implicit_cad",
            Files,
            "Extract smooth iso-contours (2D Marching Squares) or watertight manifold surfaces (3D Kuhn 6-tet Marching Tetrahedra) or VTU scalar grids from a 2D/3D implicit geometry or preset and write DXF, SVG, binary/ASCII STL, 3MF XML, or VTU to disk. Returns contour/triangle count, area/volume, watertightness check, and output path.",
            obj(
                json!({
                    "geometry": json!({"type": "object", "description": "raw Implicit2D / Implicit3D / MultiRegionImplicit2D / MultiRegionImplicit3D JSON spec (SI meters [m])"}),
                    "preset": st("named preset alternative to geometry: ipm_rotor_mmv | ipm_rotor_bspline | ribbed_gearbox_3d | tpms_gyroid_panel"),
                    "params": json!({"type": "object", "description": "optional parameter overrides for the chosen preset"}),
                    "dim": st("optional dimension hint: 2d | 3d"),
                    "bbox": json!({"type": "array", "description": "optional explicit extraction bounding box [m]"}),
                    "blend_k": nu("smooth C2 boolean blend radius k [m] for multi-region stacks (default 0.0)"),
                    "format": json!({
                        "type": "string",
                        "enum": ["dxf", "svg", "stl_binary", "stl_ascii", "3mf", "vtu"],
                        "description": "output CAD / AM / field format (2D: dxf, svg, vtu; 3D: stl_binary, stl_ascii, 3mf, vtu)"
                    }),
                    "output_path": st("destination file path on disk (parent directories are created if needed)"),
                    "resolution": int("grid cells per axis for extraction (default 96 in 2D, 28 in 3D)"),
                    "project_iters": int("Newton iso-surface projection iterations (0..=6, default 2)"),
                    "unit": st("coordinate unit for DXF or 3MF output: mm | m (default mm for 3mf, m for dxf)"),
                    "layer_name": st("layer, solid, object, or VTU scalar field name (default 'implicit_part')")
                }),
                &["format", "output_path"],
            ),
        ),
    ]
}

/// Dispatches implicit geometry & topology optimization tools from [`super::tools::call_tool`].
pub(super) fn call(
    _acc: &dyn Access,
    name: &str,
    a: &Json,
    cancel: &Arc<AtomicBool>,
) -> Option<Result<String, String>> {
    call_standalone(name, a, cancel.as_ref())
}

/// Standalone dispatch usable from both `call_tool` and direct integration tests.
pub fn call_standalone(
    name: &str,
    a: &Json,
    cancel: &AtomicBool,
) -> Option<Result<String, String>> {
    Some(match name {
        "define_implicit_geometry" => tool_define_implicit_geometry(a),
        "check_implicit_dfm" => tool_check_implicit_dfm(a),
        "run_topopt_workflow" => tool_run_topopt_workflow(a, cancel),
        "export_implicit_cad" => tool_export_implicit_cad(a),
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

fn resolve_implicit(a: &Json) -> Result<ResolvedImplicit, String> {
    let dim_hint = s_arg(a, "dim").map(|d| d.trim().to_ascii_lowercase());
    if let Some(ref d) = dim_hint
        && d != "2d"
        && d != "3d"
    {
        return Err(format!("'dim' must be '2d' or '3d' (got '{d}')"));
    }

    let mut resolved = if let Some(preset) = s_arg(a, "preset") {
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
            "provide either 'geometry' (Implicit2D/3D or MultiRegionImplicit2D/3D JSON) or 'preset' ('ipm_rotor_mmv' | 'ipm_rotor_bspline' | 'ribbed_gearbox_3d' | 'tpms_gyroid_panel')"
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

fn tool_define_implicit_geometry(a: &Json) -> Result<String, String> {
    let t0 = Instant::now();
    let resolved = resolve_implicit(a)?;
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

fn tool_check_implicit_dfm(a: &Json) -> Result<String, String> {
    let t0 = Instant::now();
    let resolved = resolve_implicit(a)?;
    let blend_k = f_arg(a, "blend_k")?.unwrap_or(0.0).max(0.0);

    let (report, dim, bbox_json) = match resolved {
        ResolvedImplicit::Single2D { sdf, bbox, .. } => {
            let spec = build_dfm_spec(a, false)?;
            (evaluate_dfm_2d(&sdf, bbox, &spec), "2d", json!(bbox))
        }
        ResolvedImplicit::Multi2D { multi, bbox, .. } => {
            let spec = build_dfm_spec(a, false)?;
            (
                evaluate_dfm_multi_2d(&multi, bbox, &spec, blend_k),
                "2d",
                json!(bbox),
            )
        }
        ResolvedImplicit::Single3D { sdf, bbox, .. } => {
            let spec = build_dfm_spec(a, true)?;
            (evaluate_dfm_3d(&sdf, bbox, &spec), "3d", json!(bbox))
        }
        ResolvedImplicit::Multi3D { multi, bbox, .. } => {
            let spec = build_dfm_spec(a, true)?;
            (
                evaluate_dfm_multi_3d(&multi, bbox, &spec, blend_k),
                "3d",
                json!(bbox),
            )
        }
    };

    let out = dfm_report_to_json(&report, dim, bbox_json, t0.elapsed().as_secs_f64() * 1e3)?;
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

fn run_motor_workflow(
    workflow: &str,
    mut spec: MotorTopOptSpec,
    a: &Json,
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
        store_snapshots: false,
    };
    let stages = harness.stages();
    let res = run_topopt_study(&harness, &cfg, cancel, None)?;
    Ok(summarize_study_result(workflow, &stages, &res))
}

fn run_gearbox_workflow(a: &Json, cancel: &AtomicBool) -> Result<Json, String> {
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
        store_snapshots: false,
    };
    let stages = prob.stages();
    let res = run_topopt_study(&prob, &cfg, cancel, None)?;
    Ok(summarize_study_result("gearbox_housing_3d", &stages, &res))
}

fn run_tpms_workflow(a: &Json, cancel: &AtomicBool) -> Result<Json, String> {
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
        store_snapshots: false,
    };
    let stages = prob.stages();
    let res = run_topopt_study(&prob, &cfg, cancel, None)?;
    Ok(summarize_study_result("tpms_panel_3d", &stages, &res))
}

fn run_fluid_workflow(workflow: &str, is_cht: bool, a: &Json) -> Result<Json, String> {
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

    Ok(json!({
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
    }))
}

fn run_rf_workflow(workflow: &str, is_mode_conv: bool, a: &Json) -> Result<Json, String> {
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
    Ok(json!({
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
    }))
}

fn run_acoustic_workflow(a: &Json) -> Result<Json, String> {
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
    Ok(json!({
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
    }))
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

fn run_structural_stress_am_workflow(a: &Json, cancel: &AtomicBool) -> Result<Json, String> {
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

    Ok(json!({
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
    }))
}

fn run_compliant_gripper_workflow(a: &Json, cancel: &AtomicBool) -> Result<Json, String> {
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

        let df_dx = cone.backward(&df_dxf.iter().map(|&g| g / scale).collect::<Vec<_>>());
        let dvf_dx = cone.backward(&vec![1.0 / n_cells as f64; n_cells]);
        x = mma.step(&x, obj / scale, &df_dx, &[vf - vf_lim], &[dvf_dx])?;
    }

    let vf_viol = best_vf - vf_lim;
    let improved = best_u_out > -base_obj;

    Ok(json!({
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
    }))
}

fn run_rebuild_bench_workflow(a: &Json) -> Result<Json, String> {
    let n = u_arg(a, "max_evals")?
        .or(u_arg(a, "max_iter")?)
        .unwrap_or(10)
        .clamp(1, 200);
    let rep = run_lights_out_rebuild_benchmark(n);
    let all_ok = rep.exact_builds == rep.n_samples
        && rep.watertight_surfaces == rep.n_samples
        && rep.zero_inverted_tet_meshes == rep.n_samples;
    Ok(json!({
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
    }))
}

fn tool_run_topopt_workflow(a: &Json, cancel: &AtomicBool) -> Result<String, String> {
    let wf = s_arg(a, "workflow")
        .ok_or("'workflow' is required")?
        .trim()
        .to_ascii_lowercase();
    let res = match wf.as_str() {
        "ipm_motor_wltc" => {
            run_motor_workflow("ipm_motor_wltc", MotorTopOptSpec::ev_150kw_hairpin_ipm(), a, cancel)?
        }
        "ipm_motor_prius" => {
            run_motor_workflow("ipm_motor_prius", MotorTopOptSpec::prius_2010_ipm(), a, cancel)?
        }
        "gearbox_housing_3d" => run_gearbox_workflow(a, cancel)?,
        "tpms_panel_3d" => run_tpms_workflow(a, cancel)?,
        "fluid_pipe_bend" => run_fluid_workflow("fluid_pipe_bend", false, a)?,
        "fluid_cold_plate_cht" => run_fluid_workflow("fluid_cold_plate_cht", true, a)?,
        "rf_bandpass_filter" => run_rf_workflow("rf_bandpass_filter", false, a)?,
        "rf_mode_converter" => run_rf_workflow("rf_mode_converter", true, a)?,
        "acoustic_muffler" => run_acoustic_workflow(a)?,
        "structural_stress_am" => run_structural_stress_am_workflow(a, cancel)?,
        "compliant_gripper" => run_compliant_gripper_workflow(a, cancel)?,
        "lights_out_rebuild_bench" => run_rebuild_bench_workflow(a)?,
        other => {
            return Err(format!(
                "unknown workflow '{other}'; valid workflows: ipm_motor_wltc, ipm_motor_prius, gearbox_housing_3d, tpms_panel_3d, fluid_pipe_bend, fluid_cold_plate_cht, rf_bandpass_filter, rf_mode_converter, acoustic_muffler, structural_stress_am, compliant_gripper, lights_out_rebuild_bench"
            ));
        }
    };
    serde_json::to_string_pretty(&res).map_err(|e| e.to_string())
}

// =================================================================================================
// Tool 4: export_implicit_cad
// =================================================================================================

fn write_bytes_creating_parents(path: &Path, bytes: &[u8]) -> Result<(), String> {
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
    std::fs::write(path, bytes)
        .map_err(|e| format!("failed to write '{}': {e}", path.display()))
}

fn tool_export_implicit_cad(a: &Json) -> Result<String, String> {
    let t0 = Instant::now();
    let resolved = resolve_implicit(a)?;
    let fmt = s_arg(a, "format")
        .ok_or("'format' is required (dxf | svg | stl_binary | stl_ascii | 3mf | vtu)")?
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
                layer_name,
                unit_str.as_deref(),
                t0,
            )
        }
        ResolvedImplicit::Single3D { sdf, bbox, .. } => {
            let res = u_arg(a, "resolution")?.unwrap_or(28).clamp(6, 96);
            export_3d_impl(
                &sdf,
                bbox,
                &fmt,
                out_path,
                res,
                proj_iters,
                layer_name,
                unit_str.as_deref(),
                t0,
            )
        }
        ResolvedImplicit::Multi3D { multi, bbox, .. } => {
            let res = u_arg(a, "resolution")?.unwrap_or(28).clamp(6, 96);
            let eff = multi
                .to_effective_implicit(blend_k)
                .ok_or("MultiRegionImplicit3D contains no solid regions")?;
            export_3d_impl(
                &eff,
                bbox,
                &fmt,
                out_path,
                res,
                proj_iters,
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
        "stl_binary" | "stl_ascii" | "3mf" => Err(format!(
            "format '{fmt}' requires a 3D implicit geometry (got 2D); wrap the 2D profile in Implicit3D::ExtrudeZ or export as 'dxf' / 'svg' / 'vtu'"
        )),
        other => Err(format!(
            "unsupported format '{other}' (expected dxf | svg | stl_binary | stl_ascii | 3mf | vtu)"
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn export_3d_impl(
    eff: &Implicit3D,
    bbox: [V3; 2],
    fmt: &str,
    out_path: &Path,
    res: usize,
    proj_iters: usize,
    layer_name: &str,
    unit_str: Option<&str>,
    t0: Instant,
) -> Result<String, String> {
    match fmt {
        "stl_binary" | "stl_ascii" | "3mf" => {
            let mesh = extract_surface_3d(eff, bbox, res, res, res, 0.0, proj_iters);
            let watertight = mesh.is_watertight_manifold();
            let volume_m3 = mesh.volume();
            let surface_area_m2 = mesh.surface_area();

            let bytes: Vec<u8> = match fmt {
                "stl_binary" => export_stl_binary_3d(&mesh, layer_name),
                "stl_ascii" => export_stl_ascii_3d(&mesh, layer_name).into_bytes(),
                "3mf" => {
                    let unit = match unit_str {
                        Some("m") | Some("meter") => ThreeMfUnit::Meter,
                        _ => ThreeMfUnit::Millimeter,
                    };
                    export_3mf_model_xml(&mesh, layer_name, unit).into_bytes()
                }
                _ => unreachable!(),
            };
            write_bytes_creating_parents(out_path, &bytes)?;
            let out = json!({
                "format": fmt,
                "dim": "3d",
                "output_path": out_path.display().to_string(),
                "bytes_written": bytes.len(),
                "bbox_m": bbox,
                "resolution": [res, res, res],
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
        "vtu" => {
            let vtu_res = res.min(48);
            let text = export_vtu_scalar_field_3d(eff, bbox, vtu_res, vtu_res, vtu_res, layer_name);
            write_bytes_creating_parents(out_path, text.as_bytes())?;
            let (vol_m3, _, _, _) = integrate_sdf_3d(eff, bbox, vtu_res.min(24));
            let out = json!({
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
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "dxf" | "svg" => Err(format!(
            "format '{fmt}' is a 2D contour format (got 3D geometry); use 'stl_binary', 'stl_ascii', '3mf', or 'vtu'"
        )),
        other => Err(format!(
            "unsupported format '{other}' (expected dxf | svg | stl_binary | stl_ascii | 3mf | vtu)"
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
}

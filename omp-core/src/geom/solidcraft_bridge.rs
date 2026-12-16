//! SolidCraft (`solidcraft-embed` submodule fork) ↔ OpenMultiPhysics bridge.
//!
//! Connects SolidCraft's real `solidcore` NURBS/B-rep solid modeling kernel, 2D parametric
//! constraint sketcher, parametric timeline & expression engine, assembly joints, and STEP/STL/
//! OBJ/3MF/URDF I/O directly to OMP's:
//! - [`GeometryAsset`] & persistent `GeomSelector::CadFace`/`CadEdge`/`CadVertex` interfaces
//! - [`PreviewMesh`] for live 3D viewport display inside OMP's Geometry Editor
//! - [`omp_cad::AssemblyAsset`] & one-click `convert_assembly_to_project` (Chrono bodies + joints)
//! - Unified `E1` [`MaterialDef`] assignments & exact mass/inertia tensors
//! - Live [`CaseSetup`] geometric parameter overrides & parametric rebuild per physics case.

use super::{
    BoolOpOrMod, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset,
    ImportSource, MeshSpec, PreviewMesh, RegionTag, v3_num,
};
use crate::chrono::cad::CadMassProps;
use crate::fe::ElemShape;
#[cfg(feature = "cad-solidcraft")]
use crate::model::CaseParam;
use crate::model::{CaseSetup, Project};
use omp_cad::{AssemblyAsset, CadEntityId, CadPart, EvaluatedSolid, JointKind, build_evaluated_solid};
#[cfg(feature = "cad-solidcraft")]
use omp_cad::{AssemblyJoint, CadFeatureKind, CadParam, ExposedCadParam, PartInstance, PhysicsRole, Transform3D};
use serde_json::Value;
#[cfg(feature = "cad-solidcraft")]
use serde_json::json;
#[cfg(feature = "cad-solidcraft")]
use solidcraft_embed::{
    BatchReport, BodyTessSi, BodyTopologySi, JointSummarySi, M_TO_MM, MeasureSummarySi, RouteFeatureSummarySi,
    SolidCraftHost, WeldFeatureSummarySi,
};
use std::collections::BTreeMap;
#[cfg(feature = "cad-solidcraft")]
use std::collections::HashSet;

#[cfg(not(feature = "cad-solidcraft"))]
const CAD_DISABLED_ERR: &str =
    "SolidCraft CAD kernel is not enabled in this headless build (enable feature `cad-solidcraft`)";

/// Opaque stub handle used when `omp-core` is compiled without the `cad-solidcraft` feature.
#[cfg(not(feature = "cad-solidcraft"))]
#[derive(Clone, Debug, Default)]
pub struct SolidCraftHost;

/// Stub mirror of `solidcraft_embed::JointSummarySi` used when `cad-solidcraft` is disabled.
#[cfg(not(feature = "cad-solidcraft"))]
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct JointSummarySi {
    pub id: u64,
    pub name: String,
    pub kind: String,
    pub occ_a: u64,
    pub occ_b: u64,
    pub origin_m: [f64; 3],
    pub axis: [f64; 3],
    pub limits: Vec<Option<(f64, f64)>>,
    pub suppressed: bool,
}

/// Stub mirror of `solidcraft_embed::BodyMeasureSi` used when `cad-solidcraft` is disabled.
#[cfg(not(feature = "cad-solidcraft"))]
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct BodyMeasureSi {
    pub name: String,
    pub is_closed: bool,
    pub volume_m3: f64,
    pub area_m2: f64,
    pub centroid_m: [f64; 3],
    pub bbox_min_m: [f64; 3],
    pub bbox_max_m: [f64; 3],
}

/// Stub mirror of `solidcraft_embed::MeasureSummarySi` used when `cad-solidcraft` is disabled.
#[cfg(not(feature = "cad-solidcraft"))]
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MeasureSummarySi {
    pub body_count: usize,
    pub closed_count: usize,
    pub total_volume_m3: f64,
    pub total_area_m2: f64,
    pub centroid_m: [f64; 3],
    pub bbox_min_m: [f64; 3],
    pub bbox_max_m: [f64; 3],
    pub bodies: Vec<BodyMeasureSi>,
}

/// Stub mirror of `solidcraft_embed::BatchReport` used when `cad-solidcraft` is disabled.
#[cfg(not(feature = "cad-solidcraft"))]
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct BatchReport {
    pub steps_executed: usize,
    pub rolled_back: bool,
    pub results: Vec<Value>,
    pub measure: MeasureSummarySi,
    pub assertions_passed: usize,
}

/// Stub mirror of `solidcraft_embed::FaceTopologySi` used when `cad-solidcraft` is disabled.
#[cfg(not(feature = "cad-solidcraft"))]
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct FaceTopologySi {
    pub face_id: u32,
    pub body: String,
    pub surface_kind: String,
    pub area_m2: f64,
    pub centroid_m: [f64; 3],
    pub normal: [f64; 3],
    pub bbox_min_m: [f64; 3],
    pub bbox_max_m: [f64; 3],
    pub adj_faces: Vec<u32>,
}

/// Stub mirror of `solidcraft_embed::EdgeTopologySi` used when `cad-solidcraft` is disabled.
#[cfg(not(feature = "cad-solidcraft"))]
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct EdgeTopologySi {
    pub edge_id: u32,
    pub body: String,
    pub length_m: f64,
    pub start_m: [f64; 3],
    pub end_m: [f64; 3],
    pub midpoint_m: [f64; 3],
    pub bbox_min_m: [f64; 3],
    pub bbox_max_m: [f64; 3],
}

/// Stub mirror of `solidcraft_embed::BodyTopologySi` used when `cad-solidcraft` is disabled.
#[cfg(not(feature = "cad-solidcraft"))]
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct BodyTopologySi {
    pub body: String,
    pub faces: Vec<FaceTopologySi>,
    pub edges: Vec<EdgeTopologySi>,
}

/// Stub mirror of `solidcraft_embed::WeldFeatureSummarySi` used when `cad-solidcraft` is disabled.
#[cfg(not(feature = "cad-solidcraft"))]
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct WeldFeatureSummarySi {
    pub id: u64,
    pub name: String,
    pub kind: String,
    pub path_m: Vec<[f64; 3]>,
    pub normal: [f64; 3],
    pub size_m: f64,
    pub body_a: Option<String>,
    pub body_b: Option<String>,
}

/// Stub mirror of `solidcraft_embed::RouteFeatureSummarySi` used when `cad-solidcraft` is disabled.
#[cfg(not(feature = "cad-solidcraft"))]
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct RouteFeatureSummarySi {
    pub id: u64,
    pub name: String,
    pub anchors_m: Vec<[f64; 3]>,
    pub diameter_m: f64,
    pub min_bend_radius_m: f64,
    pub length_m: f64,
    pub max_turn_deg: f64,
}

/// Stub mirror of `solidcraft_embed::BodyTessSi` used when `cad-solidcraft` is disabled.
#[cfg(not(feature = "cad-solidcraft"))]
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct BodyTessSi {
    pub name: String,
    pub feature_id: u64,
    pub is_closed: bool,
    pub is_surface: bool,
    pub verts_m: Vec<[f64; 3]>,
    pub normals: Vec<[f64; 3]>,
    pub tris: Vec<[u32; 3]>,
    pub tri_face: Vec<u32>,
    pub edges_m: Vec<Vec<[f64; 3]>>,
    pub volume_m3: f64,
    pub area_m2: f64,
    pub centroid_m: [f64; 3],
    pub bbox_min_m: [f64; 3],
    pub bbox_max_m: [f64; 3],
    pub faces_count: usize,
    pub edges_count: usize,
    pub vertices_count: usize,
    pub inertia_unit_m5: [f64; 6],
}

/// Convert an evaluated SolidCraft B-rep body (`BodyTessSi`, SI metres) into an OMP [`PreviewMesh`]
/// with persistent B-rep face IDs, sharp feature edge polylines, and exact `solidcore` mass props.
pub fn body_to_preview_mesh(body: &BodyTessSi) -> PreviewMesh {
    let face_ids =
        if body.tri_face.len() == body.tris.len() { body.tri_face.clone() } else { vec![0u32; body.tris.len()] };

    let mut edge_pts = Vec::new();
    let mut edge_segs = Vec::new();
    let mut edge_ids = Vec::new();
    for (eid, poly) in body.edges_m.iter().enumerate() {
        for pair in poly.windows(2) {
            let base = edge_pts.len() as u32;
            edge_pts.push(pair[0]);
            edge_pts.push(pair[1]);
            edge_segs.push([base, base + 1]);
            edge_ids.push(eid as u32);
        }
    }

    let props = CadMassProps {
        volume: body.volume_m3,
        area: body.area_m2,
        centroid: body.centroid_m,
        inertia: body.inertia_unit_m5,
    };

    PreviewMesh {
        verts: body.verts_m.clone(),
        tris: body.tris.clone(),
        face_ids,
        edge_pts,
        edge_segs,
        edge_ids,
        vertices: Vec::new(),
        open_profiles: BTreeMap::new(),
        props,
        used_occt: false,
    }
}

/// Merge all evaluated SolidCraft bodies from a host into a single combined [`PreviewMesh`]
/// suitable for OMP's `View3D` viewport.
#[cfg(feature = "cad-solidcraft")]
pub fn host_to_preview_mesh(host: &mut SolidCraftHost) -> (PreviewMesh, Vec<BodyTessSi>) {
    let bodies = host.bodies_si();
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    let mut face_ids = Vec::new();
    let mut edge_pts = Vec::new();
    let mut edge_segs = Vec::new();
    let mut edge_ids = Vec::new();
    let mut total_vol = 0.0;
    let mut total_area = 0.0;
    let mut com_num = [0.0; 3];
    let mut face_offset = 0u32;
    let mut edge_offset = 0u32;

    for body in &bodies {
        let vbase = verts.len() as u32;
        verts.extend_from_slice(&body.verts_m);
        for t in &body.tris {
            tris.push([t[0] + vbase, t[1] + vbase, t[2] + vbase]);
        }
        let mut max_f = 0u32;
        if body.tri_face.len() == body.tris.len() {
            for &f in &body.tri_face {
                max_f = max_f.max(f + 1);
                face_ids.push(f + face_offset);
            }
        } else {
            max_f = 1;
            face_ids.extend(std::iter::repeat_n(face_offset, body.tris.len()));
        }
        face_offset += max_f.max(1);

        for (eid, poly) in body.edges_m.iter().enumerate() {
            for pair in poly.windows(2) {
                let b = edge_pts.len() as u32;
                edge_pts.push(pair[0]);
                edge_pts.push(pair[1]);
                edge_segs.push([b, b + 1]);
                edge_ids.push(edge_offset + eid as u32);
            }
        }
        edge_offset += body.edges_m.len().max(1) as u32;

        total_vol += body.volume_m3;
        total_area += body.area_m2;
        for k in 0..3 {
            com_num[k] += body.volume_m3 * body.centroid_m[k];
        }
    }

    let centroid = if total_vol > 1e-18 {
        [com_num[0] / total_vol, com_num[1] / total_vol, com_num[2] / total_vol]
    } else {
        [0.0; 3]
    };
    let inertia = bodies.first().map(|b| b.inertia_unit_m5).unwrap_or([0.0; 6]);

    let mesh = PreviewMesh {
        verts,
        tris,
        face_ids,
        edge_pts,
        edge_segs,
        edge_ids,
        vertices: Vec::new(),
        open_profiles: BTreeMap::new(),
        props: CadMassProps { volume: total_vol, area: total_area, centroid, inertia },
        used_occt: false,
    };
    (mesh, bodies)
}

/// Merge all evaluated SolidCraft bodies from a host into a single combined [`PreviewMesh`]
/// suitable for OMP's `View3D` viewport.
#[cfg(not(feature = "cad-solidcraft"))]
pub fn host_to_preview_mesh(host: &mut SolidCraftHost) -> (PreviewMesh, Vec<BodyTessSi>) {
    let _ = host;
    (PreviewMesh::default(), Vec::new())
}

/// Convert a SolidCraft B-rep body (`BodyTessSi`) into an [`omp_cad::EvaluatedSolid`] preserving
/// per-triangle face tags for G4 simulation prep (`defeature`, `midsurface`, `beam`, `fluid volume`)
/// and OMP model conversion.
pub fn body_to_evaluated_solid(body: &BodyTessSi) -> EvaluatedSolid {
    let feat_id = (body.feature_id.min(u32::MAX as u64)) as u32;
    let face_tags: Vec<CadEntityId> = if body.tri_face.len() == body.tris.len() {
        body.tri_face.iter().map(|&f| CadEntityId::face(feat_id, format!("sc_face_{f}"))).collect()
    } else {
        vec![CadEntityId::face(feat_id, "sc_face_0".to_string()); body.tris.len()]
    };
    build_evaluated_solid(body.verts_m.clone(), body.tris.clone(), face_tags, body.feature_id)
}

/// Convert an evaluated SolidCraft B-rep body into a 3D OMP [`GeometryAsset`] with face-grouped OBJ
/// triangles and persistent `GeomSelector::CadFace` interfaces.
pub fn body_to_geometry_asset(body: &BodyTessSi, material_id: Option<&str>) -> GeometryAsset {
    let solid = body_to_evaluated_solid(body);
    let mut part = CadPart::new(sanitize_id(&body.name), &body.name);
    part.material_id = material_id.map(str::to_string);
    super::cad_bridge::solid_to_geometry_asset(&part, &solid, material_id)
}

/// Map a SolidCraft joint kind string to OMP's [`omp_cad::JointKind`].
pub fn map_solidcraft_joint_kind(kind: &str) -> JointKind {
    match kind.to_ascii_lowercase().replace([' ', '-', '_'], "").as_str() {
        "rigid" => JointKind::Fixed,
        "revolute" | "rotate" => JointKind::Revolute,
        "slider" | "slide" | "prismatic" => JointKind::Prismatic,
        "cylindrical" => JointKind::Cylindrical,
        "planar" => JointKind::Planar,
        "ball" | "spherical" => JointKind::Spherical,
        "pinslot" => JointKind::PointOnLine,
        "pointonplane" | "pointonface" => JointKind::PointOnPlane,
        "pointonline" | "pointonaxis" => JointKind::PointOnLine,
        "parallel" => JointKind::Parallel,
        "perpendicular" | "square" => JointKind::Orthogonal,
        _ => JointKind::Fixed,
    }
}

/// Convert a live [`SolidCraftHost`] document (its B-rep bodies, parameters, and assembly joints)
/// into an OMP [`AssemblyAsset`] ready for E1 materials, Mate Migration Wizard, `CaseSetup` sweeps,
/// and one-click `convert_assembly_to_project`.
#[cfg(feature = "cad-solidcraft")]
pub fn host_to_assembly_asset(
    host: &mut SolidCraftHost,
    asm_name: &str,
    default_material_id: Option<&str>,
) -> AssemblyAsset {
    let bodies = host.bodies_si();
    let params = host.parameters();
    let sc_joints = host.joints_si();

    let mut asm = AssemblyAsset::new(asm_name);
    asm.solidcraft_json = host.to_design_json().ok();

    let mut used_ids = HashSet::new();
    let mut part_ids = Vec::new();

    for (idx, body) in bodies.iter().enumerate() {
        let base_id = sanitize_id(&body.name);
        let mut pid = if base_id.is_empty() { format!("body_{}", idx + 1) } else { base_id };
        while !used_ids.insert(pid.clone()) {
            pid.push_str(&format!("_{}", idx + 1));
        }

        let mut part = CadPart::new(&pid, &body.name);
        part.material_id = default_material_id.map(str::to_string);
        // Embed the exact evaluated solidcore B-rep mesh into the part's ImportMesh feature so
        // downstream OMP evaluation, interference checking, G4 prep, and Chrono mass properties
        // use the exact solidcore NURBS/B-rep geometry directly.
        part.add_feature(
            &body.name,
            CadFeatureKind::ImportedMesh {
                verts: body.verts_m.clone(),
                tris: body.tris.clone(),
                face_ids: body.tri_face.clone(),
                tag: body.name.clone(),
            },
        );
        for p in &params {
            let unit = if p.unit == "mm" { "m".to_string() } else { p.unit.clone() };
            part.parameters.insert(p.name.clone(), CadParam::new(&p.name, p.value_si, unit));
        }
        asm.parts.push(part);
        asm.instances.push(PartInstance {
            id: pid.clone(),
            name: body.name.clone(),
            part_id: pid.clone(),
            transform: Transform3D::identity(),
            fixed: idx == 0 && bodies.len() > 1,
            material_override: default_material_id.map(str::to_string),
            physics_role: if body.is_surface { PhysicsRole::FeShell } else { PhysicsRole::RigidBody },
        });
        part_ids.push(pid);
    }

    // Map SolidCraft assembly joints into OMP AssemblyJoint definitions.
    for (ji, j) in sc_joints.iter().enumerate() {
        if j.suppressed {
            continue;
        }
        let body_a = part_ids.get(j.occ_a as usize).cloned().or_else(|| part_ids.first().cloned());
        let body_b = part_ids
            .get(j.occ_b as usize)
            .cloned()
            .or_else(|| part_ids.get(1).cloned())
            .or_else(|| part_ids.first().cloned());
        let (Some(a), Some(b)) = (body_a, body_b) else {
            continue;
        };
        let limits = j.limits.first().and_then(|x| *x).map(|(lo, hi)| [lo, hi]);
        asm.joints.push(AssemblyJoint {
            id: format!("sc_joint_{}", j.id),
            name: if j.name.is_empty() { format!("Joint {}", ji + 1) } else { j.name.clone() },
            kind: map_solidcraft_joint_kind(&j.kind),
            part_a: Some(a),
            part_b: b,
            frame_origin: j.origin_m,
            axis: j.axis,
            axis_b: None,
            limits,
            motor: None,
            offset_param: None,
            source_mate: format!("solidcraft:{}", j.kind),
        });
    }

    // Expose all SolidCraft user parameters at the assembly level.
    let first_part = part_ids.first().cloned().unwrap_or_else(|| "part_1".to_string());
    for p in params {
        asm.exposed_params.push(ExposedCadParam {
            name: p.name.clone(),
            part_id: first_part.clone(),
            param_name: p.name,
            value: p.value_si,
            unit: if p.unit == "mm" { "m".to_string() } else { p.unit },
            min: None,
            max: None,
        });
    }

    asm
}

/// Convert a live [`SolidCraftHost`] document into an OMP [`AssemblyAsset`].
#[cfg(not(feature = "cad-solidcraft"))]
pub fn host_to_assembly_asset(
    host: &mut SolidCraftHost,
    asm_name: &str,
    default_material_id: Option<&str>,
) -> AssemblyAsset {
    let _ = (host, default_material_id);
    AssemblyAsset::new(asm_name)
}

/// Expose all SolidCraft user parameters into OMP's `Project::cases.params` (`CaseSetup`) so
/// parameter sweeps, DOE, optimization, and UQ can drive SolidCraft geometry directly.
#[cfg(feature = "cad-solidcraft")]
pub fn expose_solidcraft_params_to_project(host: &SolidCraftHost, project: &mut Project) -> usize {
    let n_cases = project.cases.cases.len().max(1);
    let mut added = 0;
    for p in host.parameters() {
        let unit = if p.unit == "mm" || p.unit == "cm" || p.unit == "in" { "m".to_string() } else { p.unit.clone() };
        if let Some(existing) = project.cases.params.iter_mut().find(|cp| cp.name == p.name) {
            if existing.values.is_empty() {
                existing.values = vec![p.value_si; n_cases];
            } else {
                existing.values[0] = p.value_si;
            }
            if existing.unit.is_empty() {
                existing.unit = unit;
            }
        } else {
            project.cases.params.push(CaseParam {
                name: p.name.clone(),
                unit,
                description: if p.comment.is_empty() {
                    "CAD geometric parameter".to_string()
                } else {
                    p.comment.clone()
                },
                values: vec![p.value_si; n_cases],
            });
            added += 1;
        }
    }
    added
}

/// Expose all SolidCraft user parameters into OMP's `Project::cases.params` (`CaseSetup`).
#[cfg(not(feature = "cad-solidcraft"))]
pub fn expose_solidcraft_params_to_project(host: &SolidCraftHost, project: &mut Project) -> usize {
    let _ = (host, project);
    0
}

/// Apply active OMP `CaseSetup` parameter values for `case_index` into a live [`SolidCraftHost`],
/// converting SI metres back to SolidCraft millimetres when the SolidCraft parameter unit is `mm`,
/// and triggering an incremental `solidcore` B-rep rebuild.
#[cfg(feature = "cad-solidcraft")]
pub fn apply_casesetup_to_solidcraft(
    host: &mut SolidCraftHost,
    cases: &CaseSetup,
    case_index: usize,
) -> Result<usize, String> {
    let env = super::eval::case_env(cases, case_index);
    let sc_params = host.parameters();
    let mut updated = 0usize;
    for sp in sc_params {
        if let Some((val_si, _)) = env.get(&sp.name) {
            let expr = match sp.unit.as_str() {
                "mm" => format!("{:.6} mm", val_si * M_TO_MM),
                "cm" => format!("{:.6} cm", val_si * 100.0),
                "m" => format!("{:.6} m", val_si),
                "deg" => format!("{:.6} deg", val_si.to_degrees()),
                _ => format!("{:.6}", val_si),
            };
            host.set_parameter(&sp.name, &expr)?;
            updated += 1;
        }
    }
    Ok(updated)
}

/// Apply active OMP `CaseSetup` parameter values for `case_index` into a live [`SolidCraftHost`].
#[cfg(not(feature = "cad-solidcraft"))]
pub fn apply_casesetup_to_solidcraft(
    host: &mut SolidCraftHost,
    cases: &CaseSetup,
    case_index: usize,
) -> Result<usize, String> {
    let _ = (host, cases, case_index);
    Err(CAD_DISABLED_ERR.to_string())
}

/// Evaluated SolidCraft assembly snapshot for a specific simulation case or parameter override set.
#[derive(Clone, Debug)]
pub struct EvaluatedSolidCraftAssembly {
    /// Per-instance SI [`PreviewMesh`] keyed by stable instance ID (or body name fallback).
    pub instances: BTreeMap<String, PreviewMesh>,
    /// Evaluated SolidCraft assembly joints converted to SI units (`m` / `rad`).
    pub joints: Vec<JointSummarySi>,
    /// Aggregate SI mass/geometry measurement summary across all bodies.
    pub measure: MeasureSummarySi,
}

/// Re-evaluate an [`AssemblyAsset`] whose `solidcraft_json` is populated using a map of SI
/// parameter overrides (`name -> value_si`), converting SI metres/radians back to SolidCraft's
/// native parameter unit (`ParamSummary::unit`) before triggering a live `solidcore` rebuild.
#[cfg(feature = "cad-solidcraft")]
pub fn evaluate_solidcraft_assembly_for_case(
    asm: &AssemblyAsset,
    overrides: &BTreeMap<String, f64>,
) -> Result<EvaluatedSolidCraftAssembly, String> {
    let json_str = asm
        .solidcraft_json
        .as_deref()
        .ok_or_else(|| format!("assembly '{}' has no embedded CAD document", asm.name))?;
    let mut host = SolidCraftHost::from_design_json(json_str)?;

    // Map exposed assembly parameter aliases (`ExposedCadParam::name -> param_name`) so callers can
    // override by either exposed assembly name or native SolidCraft parameter name.
    let mut alias_to_sc: BTreeMap<&str, &str> = BTreeMap::new();
    for ep in &asm.exposed_params {
        alias_to_sc.insert(ep.param_name.as_str(), ep.name.as_str());
    }

    let sc_params = host.parameters();
    for sp in sc_params {
        let override_val = overrides
            .get(&sp.name)
            .copied()
            .or_else(|| alias_to_sc.get(sp.name.as_str()).and_then(|exposed| overrides.get(*exposed).copied()));
        if let Some(val_si) = override_val {
            let expr = format_si_param_expr(val_si, &sp.unit);
            host.set_parameter(&sp.name, &expr)?;
        }
    }

    let bodies = host.bodies_si();
    let joints = host.joints_si();
    let measure = host.measure_si();

    let mut used_keys = HashSet::new();
    let mut instances = BTreeMap::new();
    for (idx, body) in bodies.iter().enumerate() {
        let base_san = sanitize_id(&body.name);
        let matched_id = asm
            .instances
            .iter()
            .find(|inst| {
                !used_keys.contains(&inst.id)
                    && (inst.name == body.name
                        || (!base_san.is_empty() && (inst.id == base_san || inst.part_id == base_san)))
            })
            .map(|inst| inst.id.clone());

        let mut key = matched_id.unwrap_or_else(|| {
            if !base_san.is_empty() {
                base_san
            } else if !body.name.is_empty() {
                body.name.clone()
            } else {
                format!("body_{}", idx + 1)
            }
        });
        while !used_keys.insert(key.clone()) {
            key.push_str(&format!("_{}", idx + 1));
        }

        instances.insert(key, body_to_preview_mesh(body));
    }

    Ok(EvaluatedSolidCraftAssembly { instances, joints, measure })
}

/// Re-evaluate an [`AssemblyAsset`] whose `solidcraft_json` is populated using a map of SI
/// parameter overrides (`name -> value_si`).
#[cfg(not(feature = "cad-solidcraft"))]
pub fn evaluate_solidcraft_assembly_for_case(
    asm: &AssemblyAsset,
    overrides: &BTreeMap<String, f64>,
) -> Result<EvaluatedSolidCraftAssembly, String> {
    let _ = (asm, overrides);
    Err(CAD_DISABLED_ERR.to_string())
}

#[cfg(feature = "cad-solidcraft")]
fn format_si_param_expr(val_si: f64, unit: &str) -> String {
    match unit {
        "mm" => format!("{:.9} mm", val_si * M_TO_MM),
        "cm" => format!("{:.9} cm", val_si * 100.0),
        "m" => format!("{:.9} m", val_si),
        "in" => format!("{:.9} in", val_si / 0.0254),
        "deg" => format!("{:.9} deg", val_si.to_degrees()),
        "rad" => format!("{:.9} rad", val_si),
        _ => format!("{:.9}", val_si),
    }
}

/// Build a parametric SolidCraft starter bracket using real SolidCraft commands (`parameters.add`,
/// `sketch.create`, `sketch.rect`, `sketch.finish`, `solid.extrude`, `solid.cylinder` cut) so users
/// and demos start with an editable parametric `solidcore` B-rep solid immediately.
#[cfg(feature = "cad-solidcraft")]
pub fn create_starter_parametric_part(name: &str) -> Result<SolidCraftHost, String> {
    let mut host = SolidCraftHost::new(name);
    host.add_parameter("length", "120 mm", "mm", "Bracket length")?;
    host.add_parameter("width", "60 mm", "mm", "Bracket width")?;
    host.add_parameter("thickness", "20 mm", "mm", "Bracket thickness")?;
    host.add_parameter("bore_r", "12 mm", "mm", "Center bore radius")?;

    host.execute(
        "solid.box",
        json!({
            "length": "length",
            "width": "width",
            "height": "thickness",
            "center": [0.0, 0.0, 0.0],
            "operation": "new",
            "body_name": "Bracket"
        }),
    )?;
    host.execute(
        "solid.cylinder",
        json!({
            "radius": "bore_r",
            "height": "thickness + 10 mm",
            "base": [0.0, 0.0, -15.0],
            "operation": "cut"
        }),
    )?;
    Ok(host)
}

/// Build a parametric SolidCraft starter bracket.
#[cfg(not(feature = "cad-solidcraft"))]
pub fn create_starter_parametric_part(name: &str) -> Result<SolidCraftHost, String> {
    let _ = name;
    Err(CAD_DISABLED_ERR.to_string())
}

/// Import a STEP (`.step` / `.stp`) file via SolidCraft's real `solidcore-step` reader and convert it
/// into an OMP [`AssemblyAsset`] with exact B-rep tessellation and `solidcraft_json`.
#[cfg(feature = "cad-solidcraft")]
pub fn import_step_to_assembly(path: &str, name: &str, material_id: Option<&str>) -> Result<AssemblyAsset, String> {
    let mut host = SolidCraftHost::new(name);
    host.import_step(path)?;
    Ok(host_to_assembly_asset(&mut host, name, material_id))
}

/// Import a STEP (`.step` / `.stp`) file into an OMP [`AssemblyAsset`].
#[cfg(not(feature = "cad-solidcraft"))]
pub fn import_step_to_assembly(path: &str, name: &str, material_id: Option<&str>) -> Result<AssemblyAsset, String> {
    let _ = (path, name, material_id);
    Err(CAD_DISABLED_ERR.to_string())
}

/// Non-destructively merge an evaluated [`SolidCraftHost`] into an existing [`AssemblyAsset`].
///
/// Matches bodies/parts/instances by stable name or ID so existing `PhysicsRole`, `material_id` /
/// `material_override`, `transform` overrides, `fixed` flags, user/custom joints, and
/// `exposed_params` bounds (`min`/`max`) are preserved across SolidCraft edits and batch rebuilds.
#[cfg(feature = "cad-solidcraft")]
fn merge_host_into_assembly(host: &mut SolidCraftHost, asm: &mut AssemblyAsset) {
    let default_mat = asm.parts.first().and_then(|p| p.material_id.clone());
    let refreshed = host_to_assembly_asset(host, &asm.name, default_mat.as_deref());
    asm.solidcraft_json = refreshed.solidcraft_json;

    // 1. Non-destructively merge parts & instances by matching stable body/part name or id.
    let mut id_remap: BTreeMap<String, String> = BTreeMap::new();
    if !refreshed.parts.is_empty() {
        let old_parts = std::mem::take(&mut asm.parts);
        let old_instances = std::mem::take(&mut asm.instances);
        let mut used_old_parts = vec![false; old_parts.len()];
        let mut used_old_insts = vec![false; old_instances.len()];

        let mut merged_parts = Vec::with_capacity(refreshed.parts.len());
        let mut merged_instances = Vec::with_capacity(refreshed.instances.len());

        for (mut new_part, mut new_inst) in refreshed.parts.into_iter().zip(refreshed.instances.into_iter()) {
            let new_pid = new_part.id.clone();

            let matched_part_idx = old_parts
                .iter()
                .enumerate()
                .find(|(i, p)| !used_old_parts[*i] && (p.name == new_part.name || p.id == new_part.id))
                .map(|(i, _)| i);

            let canonical_pid = if let Some(pi) = matched_part_idx {
                used_old_parts[pi] = true;
                let old_p = &old_parts[pi];
                let kept_id = old_p.id.clone();
                if kept_id != new_pid {
                    id_remap.insert(new_pid.clone(), kept_id.clone());
                }
                new_part.id = kept_id.clone();
                if old_p.material_id.is_some() {
                    new_part.material_id = old_p.material_id.clone();
                }
                // Merge parameters: preserve min/max/exposed_to_omp and any custom parameters.
                let mut merged_params = old_p.parameters.clone();
                for (k, np) in new_part.parameters {
                    if let Some(existing) = merged_params.get_mut(&k) {
                        existing.value = np.value;
                        if !np.unit.is_empty() {
                            existing.unit = np.unit;
                        }
                    } else {
                        merged_params.insert(k, np);
                    }
                }
                new_part.parameters = merged_params;
                kept_id
            } else {
                new_pid.clone()
            };

            let matched_inst_idx = old_instances
                .iter()
                .enumerate()
                .find(|(i, inst)| {
                    !used_old_insts[*i]
                        && (inst.name == new_inst.name || inst.id == new_inst.id || inst.part_id == canonical_pid)
                })
                .map(|(i, _)| i);

            if let Some(ii) = matched_inst_idx {
                used_old_insts[ii] = true;
                let old_i = &old_instances[ii];
                if old_i.id != new_inst.id {
                    id_remap.insert(new_inst.id.clone(), old_i.id.clone());
                }
                new_inst.id = old_i.id.clone();
                new_inst.part_id = canonical_pid;
                new_inst.transform = old_i.transform;
                new_inst.fixed = old_i.fixed;
                new_inst.material_override = old_i.material_override.clone();
                new_inst.physics_role = old_i.physics_role;
            } else {
                new_inst.part_id = canonical_pid;
            }

            merged_parts.push(new_part);
            merged_instances.push(new_inst);
        }

        // Preserve any non-SolidCraft native OMP parts (those with no `ImportedMesh` feature)
        // and their instances so mixed assemblies remain intact.
        let mut kept_native_part_ids = HashSet::new();
        for (i, p) in old_parts.into_iter().enumerate() {
            if !used_old_parts[i] {
                let is_imported_mesh = p.features.iter().any(|f| matches!(f.kind, CadFeatureKind::ImportedMesh { .. }));
                if !is_imported_mesh {
                    kept_native_part_ids.insert(p.id.clone());
                    merged_parts.push(p);
                }
            }
        }
        for (i, inst) in old_instances.into_iter().enumerate() {
            if !used_old_insts[i] && kept_native_part_ids.contains(&inst.part_id) {
                merged_instances.push(inst);
            }
        }

        asm.parts = merged_parts;
        asm.instances = merged_instances;
    }

    // 2. Non-destructively merge joints: preserve all custom/user joints (`!id.starts_with("sc_joint_")`)
    //    and preserve user-configured motor/limits/offset_param on refreshed SolidCraft joints.
    let remap_id = |id: String| -> String { id_remap.get(&id).cloned().unwrap_or(id) };
    let old_joints = std::mem::take(&mut asm.joints);
    let mut old_sc_joints: Vec<AssemblyJoint> = Vec::new();
    let mut merged_joints: Vec<AssemblyJoint> = Vec::new();
    for j in old_joints {
        if j.id.starts_with("sc_joint_") {
            old_sc_joints.push(j);
        } else {
            merged_joints.push(j);
        }
    }
    for mut nj in refreshed.joints {
        nj.part_a = nj.part_a.map(&remap_id);
        nj.part_b = remap_id(nj.part_b);
        if let Some(old_j) = old_sc_joints.iter().find(|o| o.id == nj.id || o.name == nj.name) {
            if nj.limits.is_none() {
                nj.limits = old_j.limits;
            }
            if nj.motor.is_none() {
                nj.motor = old_j.motor.clone();
            }
            if nj.offset_param.is_none() {
                nj.offset_param = old_j.offset_param.clone();
            }
            if nj.axis_b.is_none() {
                nj.axis_b = old_j.axis_b;
            }
        }
        merged_joints.push(nj);
    }
    asm.joints = merged_joints;

    // 3. Non-destructively merge exposed_params: preserve min/max bounds and custom exposed params.
    let valid_part_ids: HashSet<String> = asm.parts.iter().map(|p| p.id.clone()).collect();
    let fallback_part = asm.parts.first().map(|p| p.id.clone()).unwrap_or_else(|| "part_1".to_string());
    for mut rp in refreshed.exposed_params {
        rp.part_id = remap_id(rp.part_id);
        if !valid_part_ids.contains(&rp.part_id) {
            rp.part_id = fallback_part.clone();
        }
        if let Some(ep) = asm.exposed_params.iter_mut().find(|e| e.name == rp.name || e.param_name == rp.param_name) {
            ep.value = rp.value;
            if !rp.unit.is_empty() {
                ep.unit = rp.unit;
            }
            if !valid_part_ids.contains(&ep.part_id) {
                ep.part_id = rp.part_id;
            }
        } else {
            asm.exposed_params.push(rp);
        }
    }
}

/// Execute an arbitrary SolidCraft command on an [`AssemblyAsset`]'s embedded SolidCraft document
/// (creating a fresh SolidCraft document if none is attached yet), non-destructively merging
/// updated `parts`, `instances`, `joints`, `exposed_params`, and `solidcraft_json`.
#[cfg(feature = "cad-solidcraft")]
pub fn run_solidcraft_command_on_assembly(
    asm: &mut AssemblyAsset,
    cmd_id: &str,
    params: Value,
) -> Result<(Value, Vec<BodyTessSi>), String> {
    let mut host = match asm.solidcraft_json.as_deref() {
        Some(js) => SolidCraftHost::from_design_json(js)?,
        None => SolidCraftHost::new(&asm.name),
    };
    let reply = host.execute(cmd_id, params)?;
    let bodies = host.bodies_si();
    merge_host_into_assembly(&mut host, asm);
    Ok((reply, bodies))
}

/// Execute an arbitrary SolidCraft command on an [`AssemblyAsset`]'s embedded SolidCraft document.
#[cfg(not(feature = "cad-solidcraft"))]
pub fn run_solidcraft_command_on_assembly(
    asm: &mut AssemblyAsset,
    cmd_id: &str,
    params: Value,
) -> Result<(Value, Vec<BodyTessSi>), String> {
    let _ = (asm, cmd_id, params);
    Err(CAD_DISABLED_ERR.to_string())
}

/// Execute a transactional SolidCraft batch (`vars`, `repeat`, `$select`, `assertions`) on an
/// [`AssemblyAsset`]'s embedded SolidCraft document, updating `solidcraft_json` and
/// non-destructively merging into `asm`.
#[cfg(feature = "cad-solidcraft")]
pub fn run_solidcraft_batch_on_assembly(asm: &mut AssemblyAsset, batch_json: &Value) -> Result<BatchReport, String> {
    let mut host = match asm.solidcraft_json.as_deref() {
        Some(js) => SolidCraftHost::from_design_json(js)?,
        None => SolidCraftHost::new(&asm.name),
    };
    let report = host.execute_batch(batch_json)?;
    if !report.rolled_back {
        merge_host_into_assembly(&mut host, asm);
    }
    Ok(report)
}

/// Execute a transactional SolidCraft batch on an [`AssemblyAsset`]'s embedded SolidCraft document.
#[cfg(not(feature = "cad-solidcraft"))]
pub fn run_solidcraft_batch_on_assembly(asm: &mut AssemblyAsset, batch_json: &Value) -> Result<BatchReport, String> {
    let _ = (asm, batch_json);
    Err(CAD_DISABLED_ERR.to_string())
}

/// Return aggregate SI measurements for an [`AssemblyAsset`]'s embedded SolidCraft document.
#[cfg(feature = "cad-solidcraft")]
pub fn measure_solidcraft_assembly(asm: &AssemblyAsset) -> Result<MeasureSummarySi, String> {
    let js = asm
        .solidcraft_json
        .as_deref()
        .ok_or_else(|| format!("assembly '{}' has no embedded CAD document", asm.name))?;
    let mut host = SolidCraftHost::from_design_json(js)?;
    Ok(host.measure_si())
}

/// Return aggregate SI measurements for an [`AssemblyAsset`]'s embedded SolidCraft document.
#[cfg(not(feature = "cad-solidcraft"))]
pub fn measure_solidcraft_assembly(asm: &AssemblyAsset) -> Result<MeasureSummarySi, String> {
    let _ = asm;
    Err(CAD_DISABLED_ERR.to_string())
}

/// Return per-body SI face and edge topology summaries for an [`AssemblyAsset`]'s embedded
/// SolidCraft document.
#[cfg(feature = "cad-solidcraft")]
pub fn topology_solidcraft_assembly(asm: &AssemblyAsset) -> Result<Vec<BodyTopologySi>, String> {
    let js = asm
        .solidcraft_json
        .as_deref()
        .ok_or_else(|| format!("assembly '{}' has no embedded CAD document", asm.name))?;
    let mut host = SolidCraftHost::from_design_json(js)?;
    Ok(host.topology_summary_si())
}

/// Return per-body SI face and edge topology summaries for an [`AssemblyAsset`]'s embedded
/// SolidCraft document.
#[cfg(not(feature = "cad-solidcraft"))]
pub fn topology_solidcraft_assembly(asm: &AssemblyAsset) -> Result<Vec<BodyTopologySi>, String> {
    let _ = asm;
    Err(CAD_DISABLED_ERR.to_string())
}

/// Run a semantic SI topology query (`top_face`, `bottom_face`, `largest_planar_face`,
/// `coplanar_with`, `cylindrical_faces`, `edges_along_axis`, `nearest_face`, `nearest_edge`)
/// against an [`AssemblyAsset`]'s embedded SolidCraft document.
#[cfg(feature = "cad-solidcraft")]
pub fn query_solidcraft_topology(asm: &AssemblyAsset, query: &Value) -> Result<Value, String> {
    let js = asm
        .solidcraft_json
        .as_deref()
        .ok_or_else(|| format!("assembly '{}' has no embedded CAD document", asm.name))?;
    let mut host = SolidCraftHost::from_design_json(js)?;
    host.query_topology_si(query)
}

/// Run a semantic SI topology query against an [`AssemblyAsset`]'s embedded SolidCraft document.
#[cfg(not(feature = "cad-solidcraft"))]
pub fn query_solidcraft_topology(asm: &AssemblyAsset, query: &Value) -> Result<Value, String> {
    let _ = (asm, query);
    Err(CAD_DISABLED_ERR.to_string())
}

/// Extract SolidCraft `feature-weld` seam, fillet, butt, and spot weld paths from an
/// [`AssemblyAsset`]'s embedded SolidCraft document in SI metres (`m`).
///
/// Returns an empty `Vec` if the assembly has no embedded SolidCraft document or defines no welds.
#[cfg(feature = "cad-solidcraft")]
pub fn extract_weld_paths(asm: &AssemblyAsset) -> Result<Vec<WeldFeatureSummarySi>, String> {
    let Some(js) = asm.solidcraft_json.as_deref() else {
        return Ok(Vec::new());
    };
    let host = SolidCraftHost::from_design_json(js)?;
    Ok(host.weld_features_si())
}

/// Extract SolidCraft `feature-weld` seam, fillet, butt, and spot weld paths from an
/// [`AssemblyAsset`]'s embedded SolidCraft document in SI metres (`m`).
///
/// Returns an empty `Vec` if the assembly has no embedded SolidCraft document.
#[cfg(not(feature = "cad-solidcraft"))]
pub fn extract_weld_paths(asm: &AssemblyAsset) -> Result<Vec<WeldFeatureSummarySi>, String> {
    if asm.solidcraft_json.is_none() {
        return Ok(Vec::new());
    }
    Err(CAD_DISABLED_ERR.to_string())
}

/// Extract SolidCraft `feature-route` cable/hose routes (world anchors, diameter, min bend radius,
/// length, and max turn angle) from an [`AssemblyAsset`]'s embedded SolidCraft document in SI units.
///
/// Returns an empty `Vec` if the assembly has no embedded SolidCraft document or defines no routes.
#[cfg(feature = "cad-solidcraft")]
pub fn extract_cable_routes(asm: &AssemblyAsset) -> Result<Vec<RouteFeatureSummarySi>, String> {
    let Some(js) = asm.solidcraft_json.as_deref() else {
        return Ok(Vec::new());
    };
    let host = SolidCraftHost::from_design_json(js)?;
    Ok(host.route_features_si())
}

/// Extract SolidCraft `feature-route` cable/hose routes from an [`AssemblyAsset`]'s embedded
/// SolidCraft document in SI units.
///
/// Returns an empty `Vec` if the assembly has no embedded SolidCraft document.
#[cfg(not(feature = "cad-solidcraft"))]
pub fn extract_cable_routes(asm: &AssemblyAsset) -> Result<Vec<RouteFeatureSummarySi>, String> {
    if asm.solidcraft_json.is_none() {
        return Ok(Vec::new());
    }
    Err(CAD_DISABLED_ERR.to_string())
}

/// Helper: convert a SolidCraft body into a standalone minimal [`GeometryAsset`] with `MeshSpec`
/// when pushing directly into OMP's Meshing & Interfaces stage.
pub fn body_to_minimal_asset(body: &BodyTessSi) -> GeometryAsset {
    if body.verts_m.is_empty() || body.tris.is_empty() {
        return GeometryAsset {
            id: 1,
            name: body.name.clone(),
            dim: GeomDim::D3,
            plane: crate::fe::Plane::default(),
            features: vec![GeomFeature {
                id: 1,
                name: body.name.clone(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Box { center: v3_num([0.0; 3]), size: v3_num([0.01; 3]), rot_deg: v3_num([0.0; 3]) },
            }],
            regions: Vec::new(),
            interfaces: Vec::new(),
            mesh_spec: Some(MeshSpec { shape: ElemShape::Tet4, ..MeshSpec::default() }),
            node_overrides: Vec::new(),
            next_feature_id: 2,
            cad_link: None,
            external_script: None,
        };
    }
    body_to_geometry_asset(body, None)
}

fn sanitize_id(name: &str) -> String {
    let mut s: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c.to_ascii_lowercase() } else { '_' })
        .collect();
    while s.contains("__") {
        s = s.replace("__", "_");
    }
    s.trim_matches('_').to_string()
}

#[allow(dead_code)]
fn _unused_check(_j: &JointSummarySi, _i: &GeomInterfaceDef, _r: &RegionTag, _s: &ImportSource) {
    let _ = (GeomEntityKind::Face, GeomSelector::All);
}

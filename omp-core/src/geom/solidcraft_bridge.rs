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

#[cfg(feature = "cad-solidcraft")]
use super::{ExtrudeTarget, ParamNum};
use super::{
    BoolOpOrMod, CadDocument, CadSourceRef, CadSourceTarget, GeomDim, GeomFeature, GeomOp, GeomSelector, GeometryAsset, ImportSource, MeshSpec, ParamEnv, PreviewMesh,
    v3_num,
};
use crate::chrono::cad::CadMassProps;
use crate::fe::ElemShape;
#[cfg(feature = "cad-solidcraft")]
use crate::model::CaseParam;
use crate::model::{CaseSetup, Project};
use omp_cad::{AssemblyAsset, AssemblyJoint, CadPart, EvaluatedSolid, JointKind, build_evaluated_solid};
#[cfg(feature = "cad-solidcraft")]
use omp_cad::{CadParam, ExposedCadParam, PartInstance, PhysicsRole, Transform3D};
use serde_json::Value;
#[cfg(feature = "cad-solidcraft")]
use serde_json::json;
#[cfg(feature = "cad-solidcraft")]
use solidcraft_embed::{
    BatchReport, BodyTessSi, BodyTopologySi, JointSummarySi, M_TO_MM, MM_TO_M, MeasureSummarySi, OutlineSegSi,
    OutlineSi, RouteFeatureSummarySi, SketchAreaSi, SolidCraftHost, WeldFeatureSummarySi,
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
    #[serde(default)]
    pub comp_a: u64,
    #[serde(default)]
    pub comp_b: u64,
    pub origin_m: [f64; 3],
    pub axis: [f64; 3],
    pub limits: Vec<Option<(f64, f64)>>,
    pub suppressed: bool,
    #[serde(default)]
    pub copy: usize,
    #[serde(default)]
    pub axis_x: [f64; 3],
    #[serde(default)]
    pub axis_b: [f64; 3],
    #[serde(default)]
    pub values: Vec<f64>,
    #[serde(default)]
    pub path_a: Vec<u64>,
    #[serde(default)]
    pub path_b: Vec<u64>,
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

/// Stub mirror of `solidcraft_embed::SketchAreaSi` used when `cad-solidcraft` is disabled.
#[cfg(not(feature = "cad-solidcraft"))]
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct SketchAreaSi {
    pub feature_id: u64,
    pub name: String,
}

/// Stub mirror of `solidcraft_embed::BodyTessSi` used when `cad-solidcraft` is disabled.
#[cfg(not(feature = "cad-solidcraft"))]
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct BodyTessSi {
    pub name: String,
    pub feature_id: u64,
    #[serde(default)]
    pub component_id: u64,
    #[serde(default)]
    pub occurrence_id: u64,
    #[serde(default)]
    pub source_name: Option<String>,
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
    #[serde(default)]
    pub face_names: Vec<String>,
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
        face_names: body.face_names.clone(),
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
    let mut face_names = Vec::new();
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
        let span = max_f.max(1) as usize;
        for local_fid in 0..span {
            face_names.push(body.face_names.get(local_fid).cloned().unwrap_or_default());
        }
        face_offset += span as u32;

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
        face_names,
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
    build_evaluated_solid(body.verts_m.clone(), body.tris.clone(), &body.tri_face, feat_id, "sc_face")
}

/// Convert an evaluated SolidCraft B-rep body into a 3D OMP [`GeometryAsset`] with face-grouped OBJ
/// triangles, persistent `GeomSelector::CadFace` interfaces, and retained `persistent_face_names`.
pub fn body_to_geometry_asset(body: &BodyTessSi, material_id: Option<&str>) -> GeometryAsset {
    let solid = body_to_evaluated_solid(body);
    let mut part = CadPart::new(sanitize_id(&body.name), &body.name);
    part.material_id = material_id.map(str::to_string);
    let mut asset = super::cad_bridge::solid_to_geometry_asset(&part, &solid, material_id);
    asset.persistent_face_names = body.face_names.clone();
    asset
}

/// OMP's [`omp_cad::JointKind`] for a SolidCraft joint kind; `None` if no single constraint does the same.
pub fn map_solidcraft_joint_kind(kind: &str) -> Option<JointKind> {
    Some(match kind.to_ascii_lowercase().replace([' ', '-', '_'], "").as_str() {
        "rigid" => JointKind::Fixed,
        "revolute" | "rotate" => JointKind::Revolute,
        "slider" | "slide" | "prismatic" => JointKind::Prismatic,
        "cylindrical" => JointKind::Cylindrical,
        "planar" => JointKind::Planar,
        "ball" | "spherical" => JointKind::Spherical,
        "pinslot" => JointKind::PinSlot,
        "pointonplane" | "pointonface" => JointKind::PointOnPlane,
        "pointonline" | "pointonaxis" => {
            // the line is the axis of the joint
            JointKind::Generic6Dof { lock_t: [true, true, false], lock_r: [false; 3] }
        }
        "parallel" => JointKind::Parallel,
        "perpendicular" | "square" => JointKind::Orthogonal,
        _ => return None,
    })
}

/// Component-independent id of a CAD joint, the same after every rebuild.
#[cfg(feature = "cad-solidcraft")]
fn cad_joint_id(id: u64, copy: usize) -> String {
    if copy == 0 { format!("sc_joint_{id}") } else { format!("sc_joint_{id}_copy_{copy}") }
}

/// The CAD joint (its number in the design) that the assembly joint `id` stands for.
#[cfg(feature = "cad-solidcraft")]
fn cad_joint_number(id: &str) -> Option<u64> {
    let rest = id.strip_prefix("sc_joint_")?;
    rest.split_once("_copy_").map_or(rest, |(n, _)| n).parse().ok()
}

/// The joints, rigid connections and motion couplings between `bodies`, whose parts are called `part_ids`, and notes on
/// what has no counterpart.
#[cfg(feature = "cad-solidcraft")]
fn assembly_joints(
    cad: &solidcraft_embed::AssemblySi,
    bodies: &[BodyTessSi],
    part_ids: &[String],
) -> (Vec<AssemblyJoint>, Vec<String>) {
    use crate::fe::geom::{cross, dot, norm, scale, sub};
    let mut out: Vec<AssemblyJoint> = Vec::new();
    let mut notes = cad.notes.clone();
    let part = |i: usize| part_ids.get(i).cloned();
    let blank = |id: String, name: String, kind: JointKind, part_a: Option<String>, part_b: String| AssemblyJoint {
        id,
        name,
        kind,
        part_a,
        part_b,
        frame_origin: [0.0; 3],
        axis: [0.0, 0.0, 1.0],
        axis_b: None,
        shaft_b: None,
        flipped: false,
        limits: None,
        motor: None,
        offset_param: None,
        source_mate: String::new(),
    };

    // bodies that move as one piece have one number
    let mut piece: Vec<usize> = (1..=bodies.len()).collect();
    for h in &cad.holds {
        if let (Some(&keep), Some(&drop)) = (piece.get(h.body_a), piece.get(h.body_b)) {
            piece.iter_mut().filter(|p| **p == drop).for_each(|p| *p = keep);
        }
    }

    for (j, &(body_a, body_b)) in cad.joints.iter().zip(&cad.joint_bodies) {
        if j.suppressed {
            continue;
        }
        if let (Some(a), Some(b)) = (body_a, body_b)
            && a != b
            && piece.get(a) == piece.get(b)
        {
            continue; // the design says why (`AssemblySi::notes`)
        }
        let mut name = if j.name.is_empty() { format!("Joint {}", j.id) } else { j.name.clone() };
        if j.copy > 0 {
            name.push_str(&format!(" ({})", j.copy + 1));
        }
        let lost = |path: &[u64], body: Option<usize>| !path.is_empty() && body.is_none();
        if lost(&j.path_a, body_a) || lost(&j.path_b, body_b) {
            notes.push(format!("Joint '{name}' was left out: one of its parts has no body."));
            continue;
        }
        let (a, b, flipped) = match (body_a.and_then(part), body_b.and_then(part)) {
            (Some(a), Some(b)) if a == b => {
                notes.push(format!("Joint '{name}' was left out: both sides are on '{}'.", j.name));
                continue;
            }
            (a, Some(b)) => (a, b, false),
            (Some(a), None) => (None, a, true),
            (None, None) => {
                notes.push(format!("Joint '{name}' was left out: both sides are on the ground."));
                continue;
            }
        };
        let id = cad_joint_id(j.id, j.copy);
        let tilt = dot(j.axis, j.axis_b);
        let kinds: Vec<(String, JointKind)> = match (map_solidcraft_joint_kind(&j.kind), j.kind.as_str()) {
            // the line stays in the plane: one point of it, and its direction
            (_, "line_on_plane") => {
                vec![(id.clone(), JointKind::PointOnPlane), (format!("{id}_dir"), JointKind::Orthogonal)]
            }
            (_, "angle") if tilt.abs() < 1e-6 => vec![(id.clone(), JointKind::Orthogonal)],
            (_, "angle") if tilt.abs() > 1.0 - 1e-9 => vec![(id.clone(), JointKind::Parallel)],
            // a screw on the two motions of one cylindrical joint
            (Some(JointKind::Cylindrical), _) => {
                let screw = cad.links.iter().find(|l| l.joint_a == j.id && l.joint_b == j.id && l.value_a != l.value_b);
                let kind = match screw {
                    Some(l) if l.ratio != 0.0 => {
                        let travel = if l.value_a == 0 { l.ratio } else { 1.0 / l.ratio };
                        JointKind::Screw { pitch: travel * std::f64::consts::TAU }
                    }
                    _ => JointKind::Cylindrical,
                };
                vec![(id.clone(), kind)]
            }
            (Some(kind), _) => vec![(id.clone(), kind)],
            (None, kind) => {
                notes.push(format!(
                    "Joint '{name}' ({}) was left out: there is no component that does the same.",
                    kind.replace('_', " ")
                ));
                continue;
            }
        };
        let limits = match kinds.first().map(|k| &k.1) {
            Some(JointKind::Revolute | JointKind::Prismatic) => {
                // the model counts from where the joint stands
                let at = j.values.first().copied().unwrap_or(0.0);
                j.limits.first().and_then(|l| *l).map(|(lo, hi)| [lo - at, hi - at])
            }
            _ => {
                if j.limits.iter().any(Option::is_some) {
                    notes.push(format!("The limits of joint '{name}' were left out: only revolute and slider joints have them."));
                }
                None
            }
        };
        for (k, (id, kind)) in kinds.into_iter().enumerate() {
            let axis_b = match kind {
                JointKind::PinSlot => Some(j.axis_x),
                JointKind::Orthogonal => Some(j.axis_b),
                _ => None,
            };
            let name = if k == 0 { name.clone() } else { format!("{name} direction") };
            out.push(AssemblyJoint {
                frame_origin: j.origin_m,
                axis: j.axis,
                axis_b,
                flipped,
                limits,
                source_mate: format!("solidcraft:{}", j.kind),
                ..blank(id, name, kind, a.clone(), b.clone())
            });
        }
    }

    for h in &cad.holds {
        let (Some(a), Some(b), Some(held), Some(body)) =
            (part(h.body_a), part(h.body_b), bodies.get(h.body_a), bodies.get(h.body_b))
        else {
            continue;
        };
        out.push(AssemblyJoint {
            frame_origin: body.centroid_m,
            source_mate: "solidcraft:same_component".into(),
            ..blank(
                format!("sc_joint_{}", h.key),
                format!("{} to {}", held.name, body.name),
                JointKind::Fixed,
                Some(a),
                b,
            )
        });
    }

    // all pieces that stand still are the ground
    for (p, still) in piece.iter_mut().zip(&cad.grounded) {
        if *still {
            *p = 0;
        }
    }
    let piece_of = |b: Option<usize>| b.and_then(|i| piece.get(i)).copied().unwrap_or(0);

    for l in cad.links.iter().filter(|l| !(l.joint_a == l.joint_b)) {
        for (ja, &sides_a) in cad.joints.iter().zip(&cad.joint_bodies).filter(|(j, _)| j.id == l.joint_a) {
            let Some((jb, &sides_b)) =
                cad.joints.iter().zip(&cad.joint_bodies).find(|(j, _)| j.id == l.joint_b && j.copy == ja.copy)
            else {
                continue;
            };
            let single = |j: &JointSummarySi| {
                matches!(map_solidcraft_joint_kind(&j.kind), Some(JointKind::Revolute | JointKind::Prismatic))
            };
            let what = match l.kind.as_str() {
                "gear" => "Gears",
                "rack_pinion" => "Rack and pinion",
                "screw" => "Screw",
                _ => "Link",
            };
            let name = format!("{what} {} - {}", ja.name, jb.name);
            let (id_a, id_b) = (cad_joint_id(ja.id, ja.copy), cad_joint_id(jb.id, jb.copy));
            if !out.iter().any(|j| j.id == id_a) || !out.iter().any(|j| j.id == id_b) {
                notes.push(format!("{name} was left out: one of its joints is not in the model."));
                continue;
            }
            if !(single(ja) && single(jb)) {
                notes.push(format!(
                    "{name} was left out: only the motions of revolute and slider joints can drive each other."
                ));
                continue;
            }
            let id = if ja.copy == 0 {
                format!("sc_link_{}", l.index)
            } else {
                format!("sc_link_{}_copy_{}", l.index, ja.copy)
            };

            // the part of each joint that is not the housing both share, and whether it is side B of its joint
            let ((a0, b0), (a1, b1)) = (sides_a, sides_b);
            let free = [(b0, a0, b1, a1, true, true), (b0, a0, a1, b1, true, false), (a0, b0, b1, a1, false, true), (a0, b0, a1, b1, false, false)]
                .into_iter()
                .find(|&(_, h0, _, h1, ..)| piece_of(h0) == piece_of(h1))
                .and_then(|(m0, _, m1, _, s0, s1)| Some((part(m0?)?, part(m1?)?, s0, s1)))
                .filter(|(a, b, ..)| a != b);
            let mut made = None;
            if let Some((pa, pb, side_a, side_b)) = free {
                let sign = |side: bool| if side { 1.0 } else { -1.0 };
                // motion of the second part per motion of the first, each along the axis of its joint
                let ratio = l.ratio * sign(side_a) * sign(side_b);
                let between = sub(jb.origin_m, ja.origin_m);
                let across = sub(between, scale(ja.axis, dot(between, ja.axis)));
                let d = norm(across);
                let same = dot(ja.axis, jb.axis);
                if l.kind == "gear" && same.abs() > 1.0 - 1e-6 && d > 1e-6 {
                    let k = ratio * same.signum();
                    // inner teeth turn both the same way
                    if (k > 0.0) == l.internal && (k.abs() - 1.0).abs() > if l.internal { 1e-6 } else { -1.0 } {
                        let rb = if l.internal { d / (k.abs() - 1.0).abs() } else { d / (1.0 + k.abs()) };
                        let ra = rb * k.abs();
                        made = Some(AssemblyJoint {
                            frame_origin: ja.origin_m,
                            axis: ja.axis,
                            shaft_b: Some(jb.origin_m),
                            source_mate: "solidcraft:gear".into(),
                            ..blank(
                                id.clone(),
                                name.clone(),
                                JointKind::Gear {
                                    ratio: if l.internal { -rb / ra } else { rb / ra },
                                    radius_a: Some(ra),
                                    radius_b: Some(rb),
                                },
                                Some(pa),
                                pb,
                            )
                        });
                    }
                } else if l.kind == "rack_pinion" {
                    let turn_first = matches!(map_solidcraft_joint_kind(&ja.kind), Some(JointKind::Revolute));
                    let (pin, rack, pinion, bar) = if turn_first { (ja, jb, pa, pb) } else { (jb, ja, pb, pa) };
                    let travel = if turn_first { ratio } else { 1.0 / ratio };
                    // the teeth mesh on the side of the pinion where the rack is
                    let bar_at = part_ids.iter().position(|p| *p == bar).and_then(|i| bodies.get(i)).map(|b| b.centroid_m);
                    let side = cross(pin.axis, rack.axis);
                    let off = bar_at.map_or(0.0, |c| dot(sub(c, pin.origin_m), side));
                    let radius = travel.abs();
                    let speed = dot(cross(pin.axis, scale(side, radius * off.signum())), rack.axis);
                    if dot(pin.axis, rack.axis).abs() < 1e-6
                        && off.abs() > 1e-6
                        && (speed - travel).abs() < 1e-6 * radius
                    {
                        made = Some(AssemblyJoint {
                            frame_origin: pin.origin_m,
                            axis: pin.axis,
                            axis_b: Some(rack.axis),
                            source_mate: "solidcraft:rack_pinion".into(),
                            ..blank(id.clone(), name.clone(), JointKind::RackPinion { radius }, Some(pinion), bar)
                        });
                    }
                }
            }
            let coupled = made.or_else(|| {
                // the general case: one joint follows the other
                let moving = b1.or(a1).and_then(part)?;
                Some(AssemblyJoint {
                    frame_origin: jb.origin_m,
                    source_mate: format!("solidcraft:{}", l.kind),
                    ..blank(id, name, JointKind::Mimic { master: id_a, slave: id_b, ratio: l.ratio }, None, moving)
                })
            });
            out.extend(coupled);
        }
    }
    (out, notes)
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
    assembly_with_notes(host, &bodies, asm_name, default_material_id).0
}

/// [`host_to_assembly_asset`] for the bodies that the design has, and notes on what has no counterpart.
#[cfg(feature = "cad-solidcraft")]
fn assembly_with_notes(
    host: &SolidCraftHost,
    bodies: &[BodyTessSi],
    asm_name: &str,
    default_material_id: Option<&str>,
) -> (AssemblyAsset, Vec<String>) {
    let params = host.parameters();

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
        // Embed the exact evaluated solidcore B-rep mesh on the part so downstream OMP
        // evaluation, interference checking, G4 prep, and Chrono mass properties use the exact
        // solidcore NURBS/B-rep geometry directly.
        part.set_mesh(
            body.verts_m.clone(),
            body.tris.clone(),
            body.tri_face.clone(),
            format!("solidcraft:{}", body.name),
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
            fixed: body.grounded,
            material_override: default_material_id.map(str::to_string),
            physics_role: if body.is_surface { PhysicsRole::FeShell } else { PhysicsRole::RigidBody },
        });
        part_ids.push(pid);
    }

    let (joints, notes) = assembly_joints(&host.assembly_si(bodies), bodies, &part_ids);
    asm.joints = joints;
    drop_holds_between_fixed(&mut asm);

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

    (asm, notes)
}

/// Bodies that both stand still need nothing between them.
#[cfg(feature = "cad-solidcraft")]
fn drop_holds_between_fixed(asm: &mut AssemblyAsset) {
    let fixed: HashSet<String> = asm.instances.iter().filter(|i| i.fixed).map(|i| i.id.clone()).collect();
    asm.joints.retain(|j| {
        j.kind != JointKind::Fixed || !(j.part_a.as_ref().is_none_or(|a| fixed.contains(a)) && fixed.contains(&j.part_b))
    });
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

    let failed_before = failed_feature_ids(&host);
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
    check_rebuild(&host, &bodies, &failed_before, &asm.name)?;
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
fn failed_feature_ids(host: &SolidCraftHost) -> HashSet<u64> {
    host.features().into_iter().filter(|f| f.has_error && !f.suppressed).map(|f| f.id).collect()
}

/// Refuses a rebuild with new parameter values in which a feature failed that worked before, or that left a body
/// without volume. A run would otherwise continue with geometry that does not belong to its parameter values.
#[cfg(feature = "cad-solidcraft")]
fn check_rebuild(
    host: &SolidCraftHost,
    bodies: &[BodyTessSi],
    failed_before: &HashSet<u64>,
    design: &str,
) -> Result<(), String> {
    if let Some(f) =
        host.features().into_iter().find(|f| f.has_error && !f.suppressed && !failed_before.contains(&f.id))
    {
        return Err(format!(
            "CAD design '{design}' cannot be built with the parameter values of this case: '{}': {}",
            f.name,
            f.error.unwrap_or_else(|| "the feature failed".into())
        ));
    }
    if let Some(b) = bodies.iter().find(|b| !b.is_surface && !(b.volume_m3.is_finite() && b.volume_m3 > 0.0)) {
        return Err(format!(
            "CAD design '{design}' cannot be built with the parameter values of this case: body '{}' has no volume",
            b.name
        ));
    }
    Ok(())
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
                // Merge parameters: preserve min/max and any custom parameters.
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

        // Preserve any non-SolidCraft native OMP parts (those not tagged as SolidCraft-derived
        // meshes) and their instances so mixed assemblies remain intact.
        let mut kept_native_part_ids = HashSet::new();
        for (i, p) in old_parts.into_iter().enumerate() {
            if !used_old_parts[i] {
                let is_solidcraft_mesh = p.mesh_tag.starts_with("solidcraft:") || p.mesh_tag == p.name;
                if !is_solidcraft_mesh {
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
            cad_source: None,
            persistent_face_names: body.face_names.clone(),
            external_script: None,
        };
    }
    body_to_geometry_asset(body, None)
}

// =========================================================================
// First-Class CadDocument Conversion, Body Sync, and Parameter Auto-Linking
// =========================================================================

/// Returns `true` when `name` is an unnamed SolidCraft auto-dimension (`d1`, `d2`, ... matching `^d[0-9]+$`).
pub fn is_auto_dim_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix('d') else {
        return false;
    };
    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
}

/// Stable identifier slug derived from a [`CadDocument`]'s name (falling back to its ID).
pub fn cad_doc_slug(doc: &CadDocument) -> String {
    let s = sanitize_id(&doc.name);
    if !s.is_empty() {
        s
    } else {
        let fallback = sanitize_id(&doc.id);
        if !fallback.is_empty() { fallback } else { "cad".to_string() }
    }
}

/// Converts an OMP [`GeometryAsset`] into a native parametric SolidCraft [`CadDocument`].
///
/// Supported conversions:
/// - 3D solids: `Box`, `Cylinder`, `Sphere`, `Cone`, `Torus`, `Extrude2D`, `Revolve2D`, `Fillet`,
///   `Chamfer`, and `Transform`.
/// - 2D profiles: `Rect`, `Circle`, `Ellipse`, `Polygon`, `RegularPolygon`, `AirfoilNaca`,
///   `Sketch`, and `Polyline` into a native SolidCraft 2D sketch.
/// - 1D curves: `Line`, `Polyline`, `Arc`, `Spline`, and `Helix` into a native 3D sketch wire
///   (`sketch.create3d`).
/// - `ParamNum::Expr` expressions are registered as native SolidCraft user parameters
///   (`parameters.add`) in `mm` / `deg` with SI expressions scaled cleanly.
///
/// Unsupported shapes (`Ellipsoid`, `PointsCsv` / point-cloud hull, `VolumeImport` / volume mesh,
/// imported surface/shell meshes without STEP source, `CompoundPartition`) return a clear `Err`
/// message explaining that the asset stays as an import/OMP feature.
///
/// Parameter values are read with the units of `env`, and a solid whose volume or size would come out different from
/// the original is refused.
#[cfg(feature = "cad-solidcraft")]
pub fn geom_asset_to_cad_document(asset: &GeometryAsset, env: &ParamEnv) -> Result<CadDocument, String> {
    let enabled: Vec<&GeomFeature> = asset.features.iter().filter(|f| f.enabled).collect();
    if enabled.is_empty() {
        return Err(format!("GeometryAsset '{}' has no enabled features to convert", asset.name));
    }

    // 1. Validate support up front so partial conversions never silently drop features.
    for feat in &enabled {
        validate_convertible_op(&feat.shape)?;
    }

    let doc_name = if asset.name.trim().is_empty() { "Part1".to_string() } else { asset.name.clone() };
    let mut host = SolidCraftHost::new(&doc_name);

    // 2. Register referenced ParamNum::Expr parameters as native SolidCraft user parameters.
    let mut param_units: BTreeMap<String, &'static str> = BTreeMap::new();
    for feat in &enabled {
        collect_op_param_units(&feat.shape, &mut param_units);
    }
    let mut length_params: HashSet<String> = HashSet::new();
    for (pname, unit) in &param_units {
        let v = ParamNum::expr(pname)
            .eval_unit(env, unit)
            .map_err(|e| format!("parameter '{pname}' has no usable value in the case setup: {e}"))?;
        let (expr, sc_unit) = match *unit {
            "m" => {
                length_params.insert(pname.clone());
                (format!("{} mm", plain_num(v * M_TO_MM)), "mm")
            }
            "deg" => (format!("{} deg", plain_num(v)), "deg"),
            _ => (plain_num(v), ""),
        };
        host.add_parameter(pname, &expr, sc_unit, "Case parameter")
            .map_err(|e| format!("parameter '{pname}' cannot be used in CAD: {e}"))?;
    }
    let param_env = env;

    // 3. Emit native SolidCraft timeline commands according to asset dimension.
    match asset.dim {
        GeomDim::D3 => {
            emit_3d_features_to_host(&mut host, &doc_name, &enabled, param_env, &length_params)?;
            check_same_solid(&mut host, asset, param_env)?;
        }
        GeomDim::D2 => {
            let sketch_name = format!("{}Sketch", sanitize_id(&doc_name));
            let plane_val = omp_plane_to_sc_json(&asset.plane);
            host.execute("sketch.create", json!({ "plane": plane_val, "name": sketch_name }))?;
            for feat in &enabled {
                emit_2d_op_into_sketch(&mut host, &feat.shape, param_env, &length_params)?;
            }
            host.execute("sketch.finish", json!({}))?;
            check_same_area(&mut host, asset, param_env)?;
        }
        GeomDim::D1 => {
            let sketch_name = format!("{}Wire", sanitize_id(&doc_name));
            host.execute("sketch.create3d", json!({ "name": sketch_name }))?;
            for feat in &enabled {
                emit_1d_op_into_sketch3d(&mut host, &feat.shape, param_env)?;
            }
            host.execute("sketch.finish", json!({}))?;
        }
    }

    let design_json = host.to_design_json()?;
    Ok(CadDocument {
        id: String::new(),
        name: doc_name,
        design_json,
        body_physics: BTreeMap::new(),
        joint_motors: BTreeMap::new(),
        default_material_id: None,
    })
}

/// A number as typed text, without rounding it to a fixed number of decimals.
#[cfg(feature = "cad-solidcraft")]
fn plain_num(v: f64) -> String {
    // 12 significant digits, so that 0.0123 m becomes 12.3 mm and not 12.299999999999999 mm
    let mag = if v == 0.0 { 0 } else { v.abs().log10().floor() as i32 };
    let s = format!("{v:.*}", (11 - mag).clamp(0, 30) as usize);
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
}

/// Refuses a conversion whose solid differs from the one that the features of `asset` make.
#[cfg(feature = "cad-solidcraft")]
fn check_same_solid(host: &mut SolidCraftHost, asset: &GeometryAsset, env: &ParamEnv) -> Result<(), String> {
    let Ok(before) = super::eval::eval_preview(asset, env, None) else {
        return Ok(()); // the original does not evaluate by itself, so there is nothing to compare with
    };
    let bodies = host.bodies_si();
    let vol: f64 = bodies.iter().map(|b| b.volume_m3).sum();
    let bounds = |pts: &mut dyn Iterator<Item = [f64; 3]>| {
        pts.fold(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |(mut lo, mut hi), p| {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
            (lo, hi)
        })
    };
    let (lo0, hi0) = bounds(&mut before.verts.iter().copied());
    let (lo1, hi1) = bounds(&mut bodies.iter().flat_map(|b| b.verts_m.iter().copied()));
    let size = crate::fe::geom::dist(lo0, hi0);
    let vol0 = before.props.volume;
    // the original may be faceted, so round shapes agree only to a few percent
    let same_size = (0..3).all(|k| (lo0[k] - lo1[k]).abs() <= 0.02 * size && (hi0[k] - hi1[k]).abs() <= 0.02 * size);
    if bodies.is_empty() || !same_size || (vol - vol0).abs() > 0.03 * vol0.abs() {
        return Err(format!(
            "'{}' would change its shape in CAD (volume {} m³ instead of {} m³), so it was left as it is",
            asset.name,
            crate::model::fmt_num(vol),
            crate::model::fmt_num(vol0)
        ));
    }
    Ok(())
}

/// Refuses a 2D conversion whose sketch does not close the same area as the features of `asset`.
#[cfg(feature = "cad-solidcraft")]
fn check_same_area(host: &mut SolidCraftHost, asset: &GeometryAsset, env: &ParamEnv) -> Result<(), String> {
    let sketches = host.sketch_areas_si();
    let Some(area) = sketches.first() else {
        return Err(format!("'{}' has no closed outline that CAD can use", asset.name));
    };
    let mut converted = asset.clone();
    apply_sketch_area(&mut converted, area);
    let (Ok(before), Ok(after)) =
        (super::eval::eval_preview(asset, env, None), super::eval::eval_preview(&converted, env, None))
    else {
        return Ok(());
    };
    let (a0, a1) = (before.props.area, after.props.area);
    if a0 > 0.0 && (a1 - a0).abs() > 0.02 * a0 {
        return Err(format!(
            "'{}' would change its shape in CAD (area {} m² instead of {} m²), so it was left as it is",
            asset.name,
            crate::model::fmt_num(a1),
            crate::model::fmt_num(a0)
        ));
    }
    Ok(())
}

/// Lists the case parameters of `asset` that no longer drive the shape of `doc`, the CAD document it was converted
/// into: positions and directions that CAD takes as plain numbers.
#[cfg(feature = "cad-solidcraft")]
pub fn params_lost_in_cad(asset: &GeometryAsset, doc: &CadDocument, env: &ParamEnv) -> Vec<String> {
    let shape = |verts: &[[f64; 3]], vol: f64| {
        let n = verts.len().max(1) as f64;
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for v in verts {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
        (lo, hi, vol, n)
    };
    let moved = |a: &([f64; 3], [f64; 3], f64, f64), b: &([f64; 3], [f64; 3], f64, f64)| {
        let size = crate::fe::geom::dist(a.0, a.1).max(1e-12);
        (0..3).any(|k| (a.0[k] - b.0[k]).abs() > 1e-4 * size || (a.1[k] - b.1[k]).abs() > 1e-4 * size)
            || (a.2 - b.2).abs() > 1e-4 * a.2.abs()
    };
    let omp = |env: &ParamEnv| {
        super::eval::eval_preview(asset, env, None).ok().map(|p| {
            let m = if asset.dim == GeomDim::D3 { p.props.volume } else { p.props.area };
            shape(&p.verts, m)
        })
    };
    let cad = |vals: &BTreeMap<String, f64>| {
        let ev = evaluate_cad_document_for_case(doc, vals).ok()?;
        if asset.dim == GeomDim::D3 {
            let verts: Vec<[f64; 3]> = ev.bodies.iter().flat_map(|b| b.verts_m.iter().copied()).collect();
            return Some(shape(&verts, ev.bodies.iter().map(|b| b.volume_m3).sum()));
        }
        let mut probe = asset.clone();
        apply_sketch_area(&mut probe, ev.sketches.first()?);
        super::eval::eval_preview(&probe, env, None).ok().map(|p| shape(&p.verts, p.props.area))
    };
    let (Some(omp0), Some(cad0)) = (omp(env), cad(&BTreeMap::new())) else {
        return Vec::new();
    };
    let mut units: BTreeMap<String, &'static str> = BTreeMap::new();
    for f in asset.features.iter().filter(|f| f.enabled) {
        collect_op_param_units(&f.shape, &mut units);
    }
    units
        .into_iter()
        .filter(|(name, unit)| {
            let Some(&(raw, ref raw_unit)) = env.get(name) else { return false };
            let raw1 = if raw == 0.0 { 1e-3 } else { raw * 1.05 };
            let mut env1 = env.clone();
            env1.insert(name.clone(), (raw1, raw_unit.clone()));
            let Ok(v1) = ParamNum::expr(name).eval_unit(&env1, unit) else { return false };
            let v1 = if *unit == "deg" { v1.to_radians() } else { v1 };
            let Some(omp1) = omp(&env1) else { return false };
            moved(&omp0, &omp1) && cad(&BTreeMap::from([(name.clone(), v1)])).is_none_or(|c| !moved(&cad0, &c))
        })
        .map(|(name, _)| name)
        .collect()
}

/// Lists the case parameters that a conversion to CAD lost.
#[cfg(not(feature = "cad-solidcraft"))]
pub fn params_lost_in_cad(asset: &GeometryAsset, doc: &CadDocument, env: &ParamEnv) -> Vec<String> {
    let _ = (asset, doc, env);
    Vec::new()
}

/// Converts an OMP [`GeometryAsset`] into a native parametric SolidCraft [`CadDocument`].
#[cfg(not(feature = "cad-solidcraft"))]
pub fn geom_asset_to_cad_document(asset: &GeometryAsset, env: &ParamEnv) -> Result<CadDocument, String> {
    let _ = (asset, env);
    Err(CAD_DISABLED_ERR.to_string())
}

#[cfg(feature = "cad-solidcraft")]
fn validate_convertible_op(op: &GeomOp) -> Result<(), String> {
    match op {
        GeomOp::Ellipsoid { .. } => {
            Err("Ellipsoid cannot be converted to a native SolidCraft feature; it remains an OMP primitive/import".into())
        }
        GeomOp::Gear { .. } | GeomOp::GearRack { .. } => Err(
            "Gear / GearRack cannot be converted to a native SolidCraft feature; it remains an OMP parametric gear primitive"
                .into(),
        ),
        GeomOp::PointsCsv { .. } => Err(
            "PointCloudHull / PointsCsv cannot be converted to a native SolidCraft feature; it remains an import/OMP feature"
                .into(),
        ),
        GeomOp::VolumeImport { .. } => Err(
            "VolumeMesh / VolumeImport cannot be converted to a native SolidCraft feature; it remains an import/OMP feature"
                .into(),
        ),
        GeomOp::SurfaceImport { src } => {
            let lower = src.path.to_ascii_lowercase();
            if lower.ends_with(".step") || lower.ends_with(".stp") {
                Ok(())
            } else {
                Err("Imported mesh surface cannot be converted to a parametric SolidCraft timeline; it remains an import/OMP feature".into())
            }
        }
        GeomOp::ShellMeshImport { .. } => Err(
            "Imported shell mesh cannot be converted to a native SolidCraft sketch; it remains an import/OMP feature"
                .into(),
        ),
        GeomOp::CompoundPartition { .. } => {
            Err("CompoundPartition cannot be converted directly to a SolidCraft feature; it remains an OMP feature".into())
        }
        GeomOp::Unknown => Err("Unknown geometry operation cannot be converted to SolidCraft".into()),
        GeomOp::Extrude2D { profile, .. } | GeomOp::Revolve2D { profile, .. } => match profile.as_ref() {
            ExtrudeTarget::Inline { features } => {
                for f in features.iter().filter(|f| f.enabled) {
                    validate_convertible_op(&f.shape)?;
                }
                Ok(())
            }
            ExtrudeTarget::Profile { asset_id, .. } => Err(format!(
                "Cross-asset ExtrudeTarget::Profile (asset #{asset_id}) cannot be converted standalone without inlining"
            )),
        },
        _ => Ok(()),
    }
}

#[cfg(feature = "cad-solidcraft")]
fn collect_param_unit(p: &ParamNum, unit: &'static str, out: &mut BTreeMap<String, &'static str>) {
    for name in p.param_names() {
        out.entry(name).or_insert(unit);
    }
}

#[cfg(feature = "cad-solidcraft")]
fn collect_op_param_units(op: &GeomOp, out: &mut BTreeMap<String, &'static str>) {
    fn v2(p: &[ParamNum; 2], u: &'static str, out: &mut BTreeMap<String, &'static str>) {
        collect_param_unit(&p[0], u, out);
        collect_param_unit(&p[1], u, out);
    }
    fn v3(p: &[ParamNum; 3], u: &'static str, out: &mut BTreeMap<String, &'static str>) {
        collect_param_unit(&p[0], u, out);
        collect_param_unit(&p[1], u, out);
        collect_param_unit(&p[2], u, out);
    }
    match op {
        GeomOp::Line { a, b } => {
            v3(a, "m", out);
            v3(b, "m", out);
        }
        GeomOp::Arc { center, start, axis, angle_deg } => {
            v3(center, "m", out);
            v3(start, "m", out);
            v3(axis, "", out);
            collect_param_unit(angle_deg, "deg", out);
        }
        GeomOp::Polyline { pts, .. } => {
            for p in pts {
                v3(p, "m", out);
            }
        }
        GeomOp::Helix { center, axis, radius, pitch, turns } => {
            v3(center, "m", out);
            v3(axis, "", out);
            collect_param_unit(radius, "m", out);
            collect_param_unit(pitch, "m", out);
            collect_param_unit(turns, "", out);
        }
        GeomOp::Spline { ctrl, .. } => {
            for p in ctrl {
                v3(p, "m", out);
            }
        }
        GeomOp::Rect { center, size, angle_deg } => {
            v2(center, "m", out);
            v2(size, "m", out);
            collect_param_unit(angle_deg, "deg", out);
        }
        GeomOp::Circle { center, radius } => {
            v2(center, "m", out);
            collect_param_unit(radius, "m", out);
        }
        GeomOp::Ellipse { center, semi, angle_deg } => {
            v2(center, "m", out);
            v2(semi, "m", out);
            collect_param_unit(angle_deg, "deg", out);
        }
        GeomOp::Polygon { pts } => {
            for p in pts {
                v2(p, "m", out);
            }
        }
        GeomOp::RegularPolygon { center, radius, angle_deg, .. } => {
            v2(center, "m", out);
            collect_param_unit(radius, "m", out);
            collect_param_unit(angle_deg, "deg", out);
        }
        GeomOp::AirfoilNaca { chord, origin, angle_deg, .. } => {
            collect_param_unit(chord, "m", out);
            v2(origin, "m", out);
            collect_param_unit(angle_deg, "deg", out);
        }
        GeomOp::Sketch { start, .. } => v2(start, "m", out),
        GeomOp::Box { center, size, rot_deg } => {
            v3(center, "m", out);
            v3(size, "m", out);
            v3(rot_deg, "deg", out);
        }
        GeomOp::Sphere { center, radius } => {
            v3(center, "m", out);
            collect_param_unit(radius, "m", out);
        }
        GeomOp::Cylinder { a, b, radius } => {
            v3(a, "m", out);
            v3(b, "m", out);
            collect_param_unit(radius, "m", out);
        }
        GeomOp::Cone { a, b, ra, rb } => {
            v3(a, "m", out);
            v3(b, "m", out);
            collect_param_unit(ra, "m", out);
            collect_param_unit(rb, "m", out);
        }
        GeomOp::Torus { center, axis, major, minor } => {
            v3(center, "m", out);
            v3(axis, "", out);
            collect_param_unit(major, "m", out);
            collect_param_unit(minor, "m", out);
        }
        GeomOp::Gear {
            module_m,
            pressure_angle_deg,
            helix_angle_deg,
            shaft_angle_deg,
            face_width_m,
            profile_shift,
            ha_star,
            hf_star,
            rho_fp_star,
            backlash_m,
            tip_relief_m,
            tip_relief_len_frac,
            tip_relief_exp,
            root_relief_m,
            profile_crowning_m,
            lead_crowning_m,
            end_relief_m,
            helix_slope_mod_m,
            tip_chamfer_m,
            edge_chamfer_m,
            bore_radius_m,
            rim_thickness_m,
            hub_radius_m,
            hub_length_m,
            web_thickness_m,
            lightening_hole_radius_m,
            center,
            rot_deg,
            phase_deg,
            ..
        } => {
            collect_param_unit(module_m, "m", out);
            collect_param_unit(pressure_angle_deg, "deg", out);
            collect_param_unit(helix_angle_deg, "deg", out);
            collect_param_unit(shaft_angle_deg, "deg", out);
            collect_param_unit(face_width_m, "m", out);
            collect_param_unit(profile_shift, "", out);
            collect_param_unit(ha_star, "", out);
            collect_param_unit(hf_star, "", out);
            collect_param_unit(rho_fp_star, "", out);
            collect_param_unit(backlash_m, "m", out);
            collect_param_unit(tip_relief_m, "m", out);
            collect_param_unit(tip_relief_len_frac, "", out);
            collect_param_unit(tip_relief_exp, "", out);
            collect_param_unit(root_relief_m, "m", out);
            collect_param_unit(profile_crowning_m, "m", out);
            collect_param_unit(lead_crowning_m, "m", out);
            collect_param_unit(end_relief_m, "m", out);
            collect_param_unit(helix_slope_mod_m, "m", out);
            collect_param_unit(tip_chamfer_m, "m", out);
            collect_param_unit(edge_chamfer_m, "m", out);
            collect_param_unit(bore_radius_m, "m", out);
            collect_param_unit(rim_thickness_m, "m", out);
            collect_param_unit(hub_radius_m, "m", out);
            collect_param_unit(hub_length_m, "m", out);
            collect_param_unit(web_thickness_m, "m", out);
            collect_param_unit(lightening_hole_radius_m, "m", out);
            v3(center, "m", out);
            v3(rot_deg, "deg", out);
            collect_param_unit(phase_deg, "deg", out);
        }
        GeomOp::GearRack {
            module_m,
            pressure_angle_deg,
            helix_angle_deg,
            face_width_m,
            backing_height_m,
            ha_star,
            hf_star,
            backlash_m,
            tip_relief_m,
            lead_crowning_m,
            edge_chamfer_m,
            center,
            rot_deg,
            ..
        } => {
            collect_param_unit(module_m, "m", out);
            collect_param_unit(pressure_angle_deg, "deg", out);
            collect_param_unit(helix_angle_deg, "deg", out);
            collect_param_unit(face_width_m, "m", out);
            collect_param_unit(backing_height_m, "m", out);
            collect_param_unit(ha_star, "", out);
            collect_param_unit(hf_star, "", out);
            collect_param_unit(backlash_m, "m", out);
            collect_param_unit(tip_relief_m, "m", out);
            collect_param_unit(lead_crowning_m, "m", out);
            collect_param_unit(edge_chamfer_m, "m", out);
            v3(center, "m", out);
            v3(rot_deg, "deg", out);
        }
        GeomOp::Extrude2D { profile, origin, rot_deg, dir } => {
            v3(origin, "m", out);
            v3(rot_deg, "deg", out);
            v3(dir, "m", out);
            if let ExtrudeTarget::Inline { features } = profile.as_ref() {
                for f in features.iter().filter(|f| f.enabled) {
                    collect_op_param_units(&f.shape, out);
                }
            }
        }
        GeomOp::Revolve2D { profile, origin, rot_deg, axis_origin, axis_dir, angle_deg } => {
            v3(origin, "m", out);
            v3(rot_deg, "deg", out);
            v3(axis_origin, "m", out);
            v3(axis_dir, "", out);
            collect_param_unit(angle_deg, "deg", out);
            if let ExtrudeTarget::Inline { features } = profile.as_ref() {
                for f in features.iter().filter(|f| f.enabled) {
                    collect_op_param_units(&f.shape, out);
                }
            }
        }
        GeomOp::Transform { translate, rot_deg, scale } => {
            v3(translate, "m", out);
            v3(rot_deg, "deg", out);
            collect_param_unit(scale, "", out);
        }
        GeomOp::Fillet { radius, .. } => collect_param_unit(radius, "m", out),
        GeomOp::Chamfer { dist, .. } => collect_param_unit(dist, "m", out),
        _ => {}
    }
}

/// Converts an OMP length `ParamNum` (SI metres) to a SolidCraft JSON field (mm number or expression).
#[cfg(feature = "cad-solidcraft")]
fn param_len_to_sc(p: &ParamNum, env: &ParamEnv, length_params: &HashSet<String>) -> Result<Value, String> {
    match p {
        ParamNum::Num(v) => Ok(json!(v * M_TO_MM)),
        ParamNum::Expr(s) => {
            let trimmed = s.trim();
            if length_params.contains(trimmed) {
                return Ok(json!(trimmed));
            }
            if let Ok(node) = crate::expr::parse(trimmed) {
                let expr_mm = format_node_for_sc_length(&node, length_params);
                if !expr_mm.is_empty() {
                    return Ok(json!(expr_mm));
                }
            }
            let val_m = p.eval_unit(env, "m")?;
            Ok(json!(val_m * M_TO_MM))
        }
    }
}

/// Formats an OMP `expr::Node` into a SolidCraft length expression where length parameters are
/// already in `mm` and bare SI-metre additive constants are converted to `mm`.
#[cfg(feature = "cad-solidcraft")]
fn format_node_for_sc_length(node: &crate::expr::Node, length_params: &HashSet<String>) -> String {
    fn has_len_param(n: &crate::expr::Node, lp: &HashSet<String>) -> bool {
        match n {
            crate::expr::Node::Var(v) => lp.contains(v),
            crate::expr::Node::Neg(a) | crate::expr::Node::Unit(a, ..) => has_len_param(a, lp),
            crate::expr::Node::Bin(_, a, b) => has_len_param(a, lp) || has_len_param(b, lp),
            crate::expr::Node::Call(_, args) => args.iter().any(|a| has_len_param(a, lp)),
            _ => false,
        }
    }
    fn fmt_raw(n: &crate::expr::Node, lp: &HashSet<String>, in_length_slot: bool) -> String {
        use crate::expr::{Node, Op};
        match n {
            Node::Num(v) => {
                if in_length_slot {
                    format!("{:.9} mm", v * M_TO_MM)
                } else {
                    format!("{v}")
                }
            }
            Node::Const(v) => format!("{v:.15}"),
            Node::Var(name) => name.clone(),
            Node::Neg(a) => format!("(-{})", fmt_raw(a, lp, in_length_slot)),
            Node::Unit(a, _, unit_name) => {
                let inner = fmt_raw(a, lp, false);
                format!("({inner} {unit_name})")
            }
            Node::Bin(op, a, b) => {
                let sym = match op {
                    Op::Add => "+",
                    Op::Sub => "-",
                    Op::Mul => "*",
                    Op::Div => "/",
                    Op::Pow => "^",
                };
                match op {
                    Op::Add | Op::Sub => {
                        format!("({} {sym} {})", fmt_raw(a, lp, in_length_slot), fmt_raw(b, lp, in_length_slot))
                    }
                    Op::Mul => {
                        let a_len = has_len_param(a, lp);
                        let b_len = has_len_param(b, lp);
                        if in_length_slot && !a_len && !b_len {
                            format!("(({} * {}) * 1000 mm)", fmt_raw(a, lp, false), fmt_raw(b, lp, false))
                        } else {
                            format!("({} * {})", fmt_raw(a, lp, false), fmt_raw(b, lp, false))
                        }
                    }
                    Op::Div => {
                        let a_len = has_len_param(a, lp);
                        if in_length_slot && !a_len {
                            format!("(({} / {}) * 1000 mm)", fmt_raw(a, lp, false), fmt_raw(b, lp, false))
                        } else {
                            format!("({} / {})", fmt_raw(a, lp, false), fmt_raw(b, lp, false))
                        }
                    }
                    Op::Pow => format!("({} ^ {})", fmt_raw(a, lp, false), fmt_raw(b, lp, false)),
                }
            }
            Node::Call(name, args) => {
                let a_str: Vec<String> = args.iter().map(|a| fmt_raw(a, lp, false)).collect();
                format!("{name}({})", a_str.join(", "))
            }
            Node::Str(_) => String::new(),
        }
    }
    fmt_raw(node, length_params, true)
}

#[cfg(feature = "cad-solidcraft")]
fn param_deg_to_sc(p: &ParamNum, env: &ParamEnv) -> Result<Value, String> {
    match p {
        ParamNum::Num(v) => Ok(json!(format!("{v:.6} deg"))),
        ParamNum::Expr(s) => {
            let trimmed = s.trim();
            if trimmed.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                Ok(json!(trimmed))
            } else {
                let v = p.eval_unit(env, "deg")?;
                Ok(json!(format!("{v:.6} deg")))
            }
        }
    }
}

#[cfg(feature = "cad-solidcraft")]
fn sc_bool_op(op: BoolOpOrMod, is_first: bool) -> &'static str {
    if is_first {
        return "new";
    }
    match op {
        BoolOpOrMod::Union | BoolOpOrMod::Partition | BoolOpOrMod::Modify => "join",
        BoolOpOrMod::Subtract => "cut",
        BoolOpOrMod::Intersect => "intersect",
    }
}

#[cfg(feature = "cad-solidcraft")]
fn omp_plane_to_sc_json(plane: &crate::fe::Plane) -> Value {
    plane_from_origin_rot_json(plane.origin, plane.rot)
}

#[cfg(feature = "cad-solidcraft")]
fn plane_from_origin_rot_json(origin_m: [f64; 3], rot_deg: [f64; 3]) -> Value {
    let orig_zero = origin_m.iter().all(|v| v.abs() < 1e-12);
    let rot_zero = rot_deg.iter().all(|v| v.abs() < 1e-12);
    if orig_zero && rot_zero {
        return json!("XY");
    }
    let rm = crate::fe::geom::rot_matrix(rot_deg);
    let x_dir = [rm[0][0], rm[1][0], rm[2][0]];
    let y_dir = [rm[0][1], rm[1][1], rm[2][1]];
    json!({
        "origin": [origin_m[0] * M_TO_MM, origin_m[1] * M_TO_MM, origin_m[2] * M_TO_MM],
        "x_dir": x_dir,
        "y_dir": y_dir,
    })
}

#[cfg(feature = "cad-solidcraft")]
fn emit_3d_features_to_host(
    host: &mut SolidCraftHost,
    body_name: &str,
    feats: &[&GeomFeature],
    env: &ParamEnv,
    length_params: &HashSet<String>,
) -> Result<(), String> {
    let mut has_body = false;
    for (idx, feat) in feats.iter().enumerate() {
        let fname = if feat.name.trim().is_empty() { format!("Feat_{}", idx + 1) } else { feat.name.clone() };
        let op_str = sc_bool_op(feat.op, !has_body);
        match &feat.shape {
            GeomOp::Box { center, size, rot_deg } => {
                let r = super::eval_v3(rot_deg, env, "deg")?;
                if r.iter().any(|a| a.abs() > 1e-9) {
                    // Drawn in its own plane: a box that is turned after a cut or a join takes the whole body along.
                    let c_m = super::eval_v3(center, env, "m")?;
                    let sk_name = format!("{}_Sketch_{}", sanitize_id(&fname), idx + 1);
                    host.execute(
                        "sketch.create",
                        json!({ "plane": plane_from_origin_rot_json(c_m, r), "name": sk_name }),
                    )?;
                    let outline = GeomOp::Rect {
                        center: super::v2_num([0.0; 2]),
                        size: [size[0].clone(), size[1].clone()],
                        angle_deg: ParamNum::num(0.0),
                    };
                    emit_2d_op_into_sketch(host, &outline, env, length_params)?;
                    host.execute("sketch.finish", json!({}))?;
                    let mut params = json!({
                        "sketch": sk_name,
                        "distance": param_len_to_sc(&size[2], env, length_params)?,
                        "direction": "symmetric",
                        "convention": "total_distance",
                        "operation": op_str,
                        "name": fname,
                    });
                    if op_str == "new" {
                        params["body_name"] = json!(body_name);
                    }
                    host.execute("solid.extrude", params)?;
                    has_body = true;
                    continue;
                }
                let len_v = param_len_to_sc(&size[0], env, length_params)?;
                let wid_v = param_len_to_sc(&size[1], env, length_params)?;
                let hgt_v = param_len_to_sc(&size[2], env, length_params)?;
                let cx = param_len_to_sc(&center[0], env, length_params)?;
                let cy = param_len_to_sc(&center[1], env, length_params)?;
                let cz = param_len_to_sc(&center[2], env, length_params)?;
                let mut params = json!({
                    "length": len_v,
                    "width": wid_v,
                    "height": hgt_v,
                    "center": [cx, cy, cz],
                    "operation": op_str,
                    "name": fname,
                });
                if op_str == "new" {
                    params["body_name"] = json!(body_name);
                }
                host.execute("solid.box", params)?;
                has_body = true;

            }
            GeomOp::Sphere { center, radius } => {
                let rad_v = param_len_to_sc(radius, env, length_params)?;
                let cx = param_len_to_sc(&center[0], env, length_params)?;
                let cy = param_len_to_sc(&center[1], env, length_params)?;
                let cz = param_len_to_sc(&center[2], env, length_params)?;
                let mut params = json!({
                    "radius": rad_v,
                    "center": [cx, cy, cz],
                    "operation": op_str,
                    "name": fname,
                });
                if op_str == "new" {
                    params["body_name"] = json!(body_name);
                }
                host.execute("solid.sphere", params)?;
                has_body = true;
            }
            GeomOp::Cylinder { a, b, radius } => {
                let pa = super::eval_v3(a, env, "m")?;
                let pb = super::eval_v3(b, env, "m")?;
                let diff = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
                let h_m = (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]).sqrt();
                if !(h_m.is_finite() && h_m > 1e-12) {
                    return Err(format!("{fname}: cylinder endpoints coincide"));
                }
                let axis = [diff[0] / h_m, diff[1] / h_m, diff[2] / h_m];
                let rad_v = param_len_to_sc(radius, env, length_params)?;
                let bx = param_len_to_sc(&a[0], env, length_params)?;
                let by = param_len_to_sc(&a[1], env, length_params)?;
                let bz = param_len_to_sc(&a[2], env, length_params)?;
                let height_v = axis_aligned_span_expr(a, b, pa, pb, h_m, env, length_params)?;
                let mut params = json!({
                    "radius": rad_v,
                    "height": height_v,
                    "base": [bx, by, bz],
                    "axis": axis,
                    "operation": op_str,
                    "name": fname,
                });
                if op_str == "new" {
                    params["body_name"] = json!(body_name);
                }
                host.execute("solid.cylinder", params)?;
                has_body = true;
            }
            GeomOp::Cone { a, b, ra, rb } => {
                let pa = super::eval_v3(a, env, "m")?;
                let pb = super::eval_v3(b, env, "m")?;
                let r0 = ra.eval_unit(env, "m")?;
                let r1 = rb.eval_unit(env, "m")?;
                let diff = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
                let h_m = (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]).sqrt();
                if !(h_m.is_finite() && h_m > 1e-12) {
                    return Err(format!("{fname}: cone endpoints coincide"));
                }
                // SolidCraft `solid.cone` requires positive base radius; flip if ra == 0 and rb > 0.
                let (base_p, other_p, base_r, top_r, ax) = if r0 <= 1e-12 && r1 > 1e-12 {
                    (b, a, rb, ra, [-diff[0] / h_m, -diff[1] / h_m, -diff[2] / h_m])
                } else {
                    (a, b, ra, rb, [diff[0] / h_m, diff[1] / h_m, diff[2] / h_m])
                };
                let rad_v = param_len_to_sc(base_r, env, length_params)?;
                let top_v = param_len_to_sc(top_r, env, length_params)?;
                let bx = param_len_to_sc(&base_p[0], env, length_params)?;
                let by = param_len_to_sc(&base_p[1], env, length_params)?;
                let bz = param_len_to_sc(&base_p[2], env, length_params)?;
                let p0 = super::eval_v3(base_p, env, "m")?;
                let p1 = super::eval_v3(other_p, env, "m")?;
                let height_v = axis_aligned_span_expr(base_p, other_p, p0, p1, h_m, env, length_params)?;
                let mut params = json!({
                    "radius": rad_v,
                    "top_radius": top_v,
                    "height": height_v,
                    "base": [bx, by, bz],
                    "axis": ax,
                    "operation": op_str,
                    "name": fname,
                });
                if op_str == "new" {
                    params["body_name"] = json!(body_name);
                }
                host.execute("solid.cone", params)?;
                has_body = true;
            }
            GeomOp::Torus { center, axis, major, minor } => {
                let ax = super::eval_v3(axis, env, "")?;
                let alen = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]).sqrt();
                if alen > 1e-12 && 1.0 - (ax[2] / alen).abs() > 1e-9 {
                    // a tilted ring is its section turned about the tilted axis
                    let u = [ax[0] / alen, ax[1] / alen, ax[2] / alen];
                    let side = crate::fe::geom::unit([-u[1], u[0], 0.0]);
                    let c_mm = super::eval_v3(center, env, "m")?.map(|v| v * M_TO_MM);
                    let sk_name = format!("{}_Sketch_{}", sanitize_id(&fname), idx + 1);
                    host.execute(
                        "sketch.create",
                        json!({ "plane": { "origin": c_mm, "x_dir": side, "y_dir": u }, "name": sk_name }),
                    )?;
                    let section = GeomOp::Circle { center: [major.clone(), ParamNum::num(0.0)], radius: minor.clone() };
                    emit_2d_op_into_sketch(host, &section, env, length_params)?;
                    host.execute("sketch.finish", json!({}))?;
                    let mut params = json!({
                        "sketch": sk_name,
                        "axis": { "origin": c_mm, "dir": u },
                        "angle": "360 deg",
                        "operation": op_str,
                        "name": fname,
                    });
                    if op_str == "new" {
                        params["body_name"] = json!(body_name);
                    }
                    host.execute("solid.revolve", params)?;
                    has_body = true;
                    continue;
                }
                let maj_v = param_len_to_sc(major, env, length_params)?;
                let min_v = param_len_to_sc(minor, env, length_params)?;
                let cx = param_len_to_sc(&center[0], env, length_params)?;
                let cy = param_len_to_sc(&center[1], env, length_params)?;
                let cz = param_len_to_sc(&center[2], env, length_params)?;
                let mut params = json!({
                    "major": maj_v,
                    "minor": min_v,
                    "center": [cx, cy, cz],
                    "operation": op_str,
                    "name": fname,
                });
                if op_str == "new" {
                    params["body_name"] = json!(body_name);
                }
                host.execute("solid.torus", params)?;
                has_body = true;
            }
            GeomOp::Extrude2D { profile, origin, rot_deg, dir } => {
                let ExtrudeTarget::Inline { features } = profile.as_ref() else {
                    return Err(format!("{fname}: cross-asset profile cannot be converted without inlining"));
                };
                let o_m = super::eval_v3(origin, env, "m")?;
                let r_deg = super::eval_v3(rot_deg, env, "deg")?;
                let d_m = super::eval_v3(dir, env, "m")?;
                let plane_val = plane_from_origin_rot_json(o_m, r_deg);
                let sk_name = format!("{}_Sketch_{}", sanitize_id(&fname), idx + 1);
                host.execute("sketch.create", json!({ "plane": plane_val, "name": sk_name }))?;
                for pf in features.iter().filter(|f| f.enabled) {
                    emit_2d_op_into_sketch(host, &pf.shape, env, length_params)?;
                }
                host.execute("sketch.finish", json!({}))?;

                let rm = crate::fe::geom::rot_matrix(r_deg);
                let n = [rm[0][2], rm[1][2], rm[2][2]];
                let dist_m = d_m[0] * n[0] + d_m[1] * n[1] + d_m[2] * n[2];
                let d_len = (d_m[0] * d_m[0] + d_m[1] * d_m[1] + d_m[2] * d_m[2]).sqrt();
                if dist_m.abs() < (1.0 - 1e-9) * d_len {
                    return Err(format!("{fname}: an extrusion at an angle to its profile cannot be converted to CAD"));
                }
                // The length stays an expression when the direction runs along one axis.
                let along = (0..3).find(|&k| d_m[k].abs() > (1.0 - 1e-9) * d_len);
                let dist_val = match along {
                    Some(k) if matches!(dir[k], ParamNum::Expr(_)) => {
                        let v = param_len_to_sc(&dir[k], env, length_params)?;
                        if n[k] > 0.0 { v } else { negated_sc_length(&v) }
                    }
                    _ => json!(dist_m * M_TO_MM),
                };
                let mut params = json!({
                    "sketch": sk_name,
                    "profiles": sketch_material_picks(host, &sk_name),
                    "distance": dist_val,
                    "operation": op_str,
                    "name": fname,
                });
                if op_str == "new" {
                    params["body_name"] = json!(body_name);
                }
                host.execute("solid.extrude", params)?;
                has_body = true;
            }
            GeomOp::Revolve2D { profile, origin, rot_deg, axis_origin, axis_dir, angle_deg } => {
                let ExtrudeTarget::Inline { features } = profile.as_ref() else {
                    return Err(format!("{fname}: cross-asset profile cannot be converted without inlining"));
                };
                let o_m = super::eval_v3(origin, env, "m")?;
                let r_deg = super::eval_v3(rot_deg, env, "deg")?;
                let ao_m = super::eval_v3(axis_origin, env, "m")?;
                let ad = super::eval_v3(axis_dir, env, "")?;
                let plane_val = plane_from_origin_rot_json(o_m, r_deg);
                let sk_name = format!("{}_Sketch_{}", sanitize_id(&fname), idx + 1);
                host.execute("sketch.create", json!({ "plane": plane_val, "name": sk_name }))?;
                for pf in features.iter().filter(|f| f.enabled) {
                    emit_2d_op_into_sketch(host, &pf.shape, env, length_params)?;
                }
                host.execute("sketch.finish", json!({}))?;

                let ang_v = param_deg_to_sc(angle_deg, env)?;
                let mut params = json!({
                    "sketch": sk_name,
                    "profiles": sketch_material_picks(host, &sk_name),
                    "axis": {
                        "origin": [ao_m[0] * M_TO_MM, ao_m[1] * M_TO_MM, ao_m[2] * M_TO_MM],
                        "dir": ad,
                    },
                    "angle": ang_v,
                    "operation": op_str,
                    "name": fname,
                });
                if op_str == "new" {
                    params["body_name"] = json!(body_name);
                }
                host.execute("solid.revolve", params)?;
                has_body = true;
            }
            GeomOp::Fillet { edge_ids, radius } => {
                let picks = resolve_edge_midpoints_mm(host, edge_ids);
                if picks.is_empty() {
                    return Err(format!("{fname}: fillet edge IDs {edge_ids:?} did not resolve to any SolidCraft edges"));
                }
                let rad_v = param_len_to_sc(radius, env, length_params)?;
                host.execute(
                    "solid.fillet",
                    json!({
                        "edges": picks,
                        "radius": rad_v,
                        "name": fname,
                    }),
                )?;
            }
            GeomOp::Chamfer { edge_ids, dist } => {
                let picks = resolve_edge_midpoints_mm(host, edge_ids);
                if picks.is_empty() {
                    return Err(format!("{fname}: chamfer edge IDs {edge_ids:?} did not resolve to any SolidCraft edges"));
                }
                let dist_v = param_len_to_sc(dist, env, length_params)?;
                host.execute(
                    "solid.chamfer",
                    json!({
                        "edges": picks,
                        "distance": dist_v,
                        "name": fname,
                    }),
                )?;
            }
            GeomOp::Transform { translate, rot_deg, scale } => {
                let sc = scale.eval(env)?;
                if (sc - 1.0).abs() > 1e-6 {
                    return Err(format!("{fname}: non-unit Transform scale ({sc}) is not supported in SolidCraft conversion"));
                }
                let tr_m = super::eval_v3(translate, env, "m")?;
                let r_deg = super::eval_v3(rot_deg, env, "deg")?;
                let bodies: Vec<String> = host.bodies_si().into_iter().map(|b| b.name).collect();
                if !bodies.is_empty() {
                    if r_deg.iter().any(|a| a.abs() > 1e-9) {
                        for b in &bodies {
                            rotate_body(host, b, [0.0; 3], r_deg)?;
                        }
                    }
                    if tr_m.iter().any(|t| t.abs() > 1e-12) {
                        let tx = param_len_to_sc(&translate[0], env, length_params)?;
                        let ty = param_len_to_sc(&translate[1], env, length_params)?;
                        let tz = param_len_to_sc(&translate[2], env, length_params)?;
                        host.execute(
                            "solid.move",
                            json!({
                                "bodies": bodies,
                                "translate": [tx, ty, tz],
                                "name": fname,
                            }),
                        )?;
                    }
                }
            }
            GeomOp::SurfaceImport { src } => {
                let path = super::eval::materialize_import_file(src)?;
                host.import_step(&path)?;
                has_body = true;
            }
            other => {
                return Err(format!("{fname}: unsupported 3D operation {other:?} for SolidCraft conversion"));
            }
        }
    }
    Ok(())
}

/// Picks for the regions of a sketch that are material, so that a hole drawn as its own closed curve stays a hole.
#[cfg(feature = "cad-solidcraft")]
fn sketch_material_picks(host: &mut SolidCraftHost, sketch: &str) -> Value {
    let picks: Vec<Value> = host
        .sketch_areas_si()
        .iter()
        .filter(|a| a.name == sketch)
        .flat_map(|a| a.inside_mm.iter().map(|p| json!({ "point": p })))
        .collect();
    if picks.is_empty() { json!("all") } else { json!(picks) }
}

/// The length `v` of a SolidCraft command in the opposite direction.
#[cfg(feature = "cad-solidcraft")]
fn negated_sc_length(v: &Value) -> Value {
    match v {
        Value::String(e) => json!(format!("-({e})")),
        Value::Number(n) => json!(-n.as_f64().unwrap_or(0.0)),
        other => other.clone(),
    }
}

#[cfg(feature = "cad-solidcraft")]
fn axis_aligned_span_expr(
    a: &[ParamNum; 3],
    b: &[ParamNum; 3],
    pa: [f64; 3],
    pb: [f64; 3],
    h_m: f64,
    env: &ParamEnv,
    length_params: &HashSet<String>,
) -> Result<Value, String> {
    let mut nonzero_axes = Vec::new();
    for k in 0..3 {
        if (pb[k] - pa[k]).abs() > 1e-12 {
            nonzero_axes.push(k);
        }
    }
    if nonzero_axes.len() == 1 {
        let k = nonzero_axes[0];
        if matches!(a[k], ParamNum::Expr(_)) || matches!(b[k], ParamNum::Expr(_)) {
            let av = param_len_to_sc(&a[k], env, length_params)?;
            let bv = param_len_to_sc(&b[k], env, length_params)?;
            let a_zero = matches!(a[k], ParamNum::Num(v) if v.abs() < 1e-12);
            if a_zero && pb[k] > pa[k] {
                return Ok(bv);
            }
            let as_s = |v: &Value| match v {
                Value::String(s) => s.clone(),
                Value::Number(n) => format!("{n} mm"),
                _ => "0 mm".to_string(),
            };
            let expr = if pb[k] >= pa[k] {
                format!("({}) - ({})", as_s(&bv), as_s(&av))
            } else {
                format!("({}) - ({})", as_s(&av), as_s(&bv))
            };
            return Ok(json!(expr));
        }
    }
    Ok(json!(h_m * M_TO_MM))
}

#[cfg(feature = "cad-solidcraft")]
fn rotate_body(
    host: &mut SolidCraftHost,
    body_name: &str,
    origin_m: [f64; 3],
    rot_deg: [f64; 3],
) -> Result<(), String> {
    let origin_mm = [origin_m[0] * M_TO_MM, origin_m[1] * M_TO_MM, origin_m[2] * M_TO_MM];
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for (k, ax) in axes.iter().enumerate() {
        if rot_deg[k].abs() > 1e-9 {
            host.execute(
                "solid.move",
                json!({
                    "bodies": [body_name],
                    "origin": origin_mm,
                    "axis": ax,
                    "angle": format!("{:.6} deg", rot_deg[k]),
                }),
            )?;
        }
    }
    Ok(())
}

#[cfg(feature = "cad-solidcraft")]
fn resolve_edge_midpoints_mm(host: &mut SolidCraftHost, edge_ids: &[u32]) -> Vec<[f64; 3]> {
    let bodies = host.bodies_si();
    let mut flat_edges: Vec<&Vec<[f64; 3]>> = Vec::new();
    for b in &bodies {
        for e in &b.edges_m {
            flat_edges.push(e);
        }
    }
    let mut picks = Vec::new();
    for &eid in edge_ids {
        if let Some(poly) = flat_edges.get(eid as usize)
            && !poly.is_empty()
        {
            let mid = poly[poly.len() / 2];
            picks.push([mid[0] * M_TO_MM, mid[1] * M_TO_MM, mid[2] * M_TO_MM]);
        }
    }
    picks
}

#[cfg(feature = "cad-solidcraft")]
fn emit_2d_op_into_sketch(
    host: &mut SolidCraftHost,
    op: &GeomOp,
    env: &ParamEnv,
    length_params: &HashSet<String>,
) -> Result<(), String> {
    match op {
        GeomOp::Rect { center, size, angle_deg } => {
            let c = super::eval_v2(center, env, "m")?;
            let s = super::eval_v2(size, env, "m")?;
            let ang = angle_deg.eval_unit(env, "deg")?;
            if ang.abs() < 1e-9 {
                let c_mm = [c[0] * M_TO_MM, c[1] * M_TO_MM];
                let corner_mm = [(c[0] + 0.5 * s[0]) * M_TO_MM, (c[1] + 0.5 * s[1]) * M_TO_MM];
                if matches!(size[0], ParamNum::Expr(_)) || matches!(size[1], ParamNum::Expr(_)) {
                    let w_v = param_len_to_sc(&size[0], env, length_params)?;
                    let h_v = param_len_to_sc(&size[1], env, length_params)?;
                    host.execute(
                        "sketch.draw.dimensioned",
                        json!({
                            "command": "sketch.rectangle.center",
                            "params": { "center": c_mm, "corner": corner_mm },
                            "dimensions": { "width": w_v, "height": h_v },
                        }),
                    )?;
                } else {
                    host.execute("sketch.rectangle.center", json!({ "center": c_mm, "corner": corner_mm }))?;
                }
            } else {
                let (sn, cs) = ang.to_radians().sin_cos();
                let hx = 0.5 * s[0] * M_TO_MM;
                let hy = 0.5 * s[1] * M_TO_MM;
                let cx = c[0] * M_TO_MM;
                let cy = c[1] * M_TO_MM;
                let corners: Vec<[f64; 2]> = [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]
                    .into_iter()
                    .map(|[lx, ly]| [cx + cs * lx - sn * ly, cy + sn * lx + cs * ly])
                    .collect();
                host.execute("sketch.line", json!({ "points": corners, "closed": true }))?;
            }
        }
        GeomOp::Circle { center, radius } => {
            let c = super::eval_v2(center, env, "m")?;
            let r = radius.eval_unit(env, "m")?;
            let c_mm = [c[0] * M_TO_MM, c[1] * M_TO_MM];
            if matches!(radius, ParamNum::Expr(_)) {
                let r_v = param_len_to_sc(radius, env, length_params)?;
                host.execute(
                    "sketch.draw.dimensioned",
                    json!({
                        "command": "sketch.circle.center",
                        "params": { "center": c_mm, "radius": r * M_TO_MM },
                        "dimensions": { "radius": r_v },
                    }),
                )?;
            } else {
                host.execute("sketch.circle.center", json!({ "center": c_mm, "radius": r * M_TO_MM }))?;
            }
        }
        GeomOp::Ellipse { center, semi, angle_deg } => {
            let c = super::eval_v2(center, env, "m")?;
            let s = super::eval_v2(semi, env, "m")?;
            let ang = angle_deg.eval_unit(env, "deg")?;
            let (sn, cs) = ang.to_radians().sin_cos();
            let (maj, min, dir) = if s[0] >= s[1] {
                (s[0] * M_TO_MM, s[1] * M_TO_MM, [cs, sn])
            } else {
                (s[1] * M_TO_MM, s[0] * M_TO_MM, [-sn, cs])
            };
            let cx = c[0] * M_TO_MM;
            let cy = c[1] * M_TO_MM;
            host.execute(
                "sketch.ellipse",
                json!({
                    "center": [cx, cy],
                    "major": [cx + dir[0] * maj, cy + dir[1] * maj],
                    "minor_radius": min,
                }),
            )?;
        }
        GeomOp::Polygon { pts } => {
            let pts_mm: Vec<[f64; 2]> = pts
                .iter()
                .map(|p| super::eval_v2(p, env, "m").map(|q| [q[0] * M_TO_MM, q[1] * M_TO_MM]))
                .collect::<Result<_, _>>()?;
            host.execute("sketch.line", json!({ "points": pts_mm, "closed": true }))?;
        }
        GeomOp::RegularPolygon { center, radius, sides, angle_deg } => {
            let c = super::eval_v2(center, env, "m")?;
            let r = radius.eval_unit(env, "m")? * M_TO_MM;
            let ang0 = angle_deg.eval_unit(env, "deg")?.to_radians();
            let n = (*sides).max(3);
            let pts_mm: Vec<[f64; 2]> = (0..n)
                .map(|i| {
                    let th = ang0 + 2.0 * std::f64::consts::PI * (i as f64 / n as f64);
                    [c[0] * M_TO_MM + r * th.cos(), c[1] * M_TO_MM + r * th.sin()]
                })
                .collect();
            host.execute("sketch.line", json!({ "points": pts_mm, "closed": true }))?;
        }
        GeomOp::AirfoilNaca { code, chord, origin, angle_deg, n_pts } => {
            let ch = chord.eval_unit(env, "m")?;
            let org = super::eval_v2(origin, env, "m")?;
            let ang = angle_deg.eval_unit(env, "deg")?;
            let (sn, cs) = ang.to_radians().sin_cos();
            let pts_raw = super::naca4(code, ch, (*n_pts).max(16))?;
            let pts_mm: Vec<[f64; 2]> = pts_raw
                .into_iter()
                .map(|p| {
                    let x = org[0] + cs * p[0] - sn * p[1];
                    let y = org[1] + sn * p[0] + cs * p[1];
                    [x * M_TO_MM, y * M_TO_MM]
                })
                .collect();
            if pts_mm.len() >= 4 {
                let mid = pts_mm.len() / 2;
                let upper = &pts_mm[..=mid];
                let lower = &pts_mm[mid..];
                let up_res = host.execute("sketch.spline.fit_point", json!({ "points": upper }));
                let lo_res = host.execute("sketch.spline.fit_point", json!({ "points": lower }));
                if up_res.is_err() || lo_res.is_err() {
                    host.execute("sketch.line", json!({ "points": pts_mm, "closed": true }))?;
                } else {
                    let first = pts_mm[0];
                    let last = *pts_mm.last().unwrap();
                    if ((first[0] - last[0]).hypot(first[1] - last[1])) > 1e-4 {
                        host.execute("sketch.line", json!({ "points": [last, first] }))?;
                    }
                }
            } else {
                host.execute("sketch.line", json!({ "points": pts_mm, "closed": true }))?;
            }
        }
        GeomOp::Sketch { start, segs, closed } => {
            let st = super::eval_v2(start, env, "m")?;
            let mut cur = [st[0] * M_TO_MM, st[1] * M_TO_MM];
            let start_mm = cur;
            for seg in segs {
                match seg {
                    crate::geom2d::Seg::Line { to } => {
                        let nxt = [to[0] * M_TO_MM, to[1] * M_TO_MM];
                        host.execute("sketch.line", json!({ "points": [cur, nxt] }))?;
                        cur = nxt;
                    }
                    crate::geom2d::Seg::Arc { mid, to } => {
                        let m = [mid[0] * M_TO_MM, mid[1] * M_TO_MM];
                        let nxt = [to[0] * M_TO_MM, to[1] * M_TO_MM];
                        host.execute("sketch.arc.three_point", json!({ "start": cur, "through": m, "end": nxt }))?;
                        cur = nxt;
                    }
                    crate::geom2d::Seg::Quad { c, to } => {
                        let cm = [c[0] * M_TO_MM, c[1] * M_TO_MM];
                        let nxt = [to[0] * M_TO_MM, to[1] * M_TO_MM];
                        let mid = [0.25 * cur[0] + 0.5 * cm[0] + 0.25 * nxt[0], 0.25 * cur[1] + 0.5 * cm[1] + 0.25 * nxt[1]];
                        host.execute("sketch.spline.fit_point", json!({ "points": [cur, mid, nxt] }))?;
                        cur = nxt;
                    }
                    crate::geom2d::Seg::Cubic { c1, c2, to } => {
                        let p1 = [c1[0] * M_TO_MM, c1[1] * M_TO_MM];
                        let p2 = [c2[0] * M_TO_MM, c2[1] * M_TO_MM];
                        let nxt = [to[0] * M_TO_MM, to[1] * M_TO_MM];
                        host.execute("sketch.spline.control_point", json!({ "points": [cur, p1, p2, nxt] }))?;
                        cur = nxt;
                    }
                    crate::geom2d::Seg::Spline { through } => {
                        let mut pts = vec![cur];
                        for p in through {
                            pts.push([p[0] * M_TO_MM, p[1] * M_TO_MM]);
                        }
                        if pts.len() >= 2 {
                            cur = *pts.last().unwrap();
                            host.execute("sketch.spline.fit_point", json!({ "points": pts }))?;
                        }
                    }
                }
            }
            if *closed && (cur[0] - start_mm[0]).hypot(cur[1] - start_mm[1]) > 1e-4 {
                host.execute("sketch.line", json!({ "points": [cur, start_mm] }))?;
            }
        }
        GeomOp::Polyline { pts, closed } => {
            let pts_mm: Vec<[f64; 2]> = pts
                .iter()
                .map(|p| super::eval_v3(p, env, "m").map(|q| [q[0] * M_TO_MM, q[1] * M_TO_MM]))
                .collect::<Result<_, _>>()?;
            host.execute("sketch.line", json!({ "points": pts_mm, "closed": *closed }))?;
        }
        other => {
            return Err(format!("unsupported 2D sketch operation {other:?} for SolidCraft conversion"));
        }
    }
    Ok(())
}

#[cfg(feature = "cad-solidcraft")]
fn emit_1d_op_into_sketch3d(host: &mut SolidCraftHost, op: &GeomOp, env: &ParamEnv) -> Result<(), String> {
    let to_mm = |p: [f64; 3]| [p[0] * M_TO_MM, p[1] * M_TO_MM, p[2] * M_TO_MM];
    match op {
        GeomOp::Line { a, b } => {
            let pa = to_mm(super::eval_v3(a, env, "m")?);
            let pb = to_mm(super::eval_v3(b, env, "m")?);
            host.execute("sketch.line3d", json!({ "points": [pa, pb] }))?;
        }
        GeomOp::Polyline { pts, closed } => {
            let mut pts_mm: Vec<[f64; 3]> =
                pts.iter().map(|p| super::eval_v3(p, env, "m").map(to_mm)).collect::<Result<_, _>>()?;
            if *closed && pts_mm.len() >= 2 {
                pts_mm.push(pts_mm[0]);
            }
            host.execute("sketch.line3d", json!({ "points": pts_mm }))?;
        }
        GeomOp::Arc { center, start, axis, angle_deg } => {
            let c = super::eval_v3(center, env, "m")?;
            let s = super::eval_v3(start, env, "m")?;
            let ax = crate::fe::geom::unit(super::eval_v3(axis, env, "")?);
            let ang = angle_deg.eval_unit(env, "deg")?.to_radians();
            let r0 = crate::fe::geom::sub(s, c);
            let rot = |th: f64| -> [f64; 3] {
                let (sn, cs) = th.sin_cos();
                let v = crate::fe::geom::add(
                    crate::fe::geom::add(
                        crate::fe::geom::scale(r0, cs),
                        crate::fe::geom::scale(crate::fe::geom::cross(ax, r0), sn),
                    ),
                    crate::fe::geom::scale(ax, crate::fe::geom::dot(ax, r0) * (1.0 - cs)),
                );
                to_mm(crate::fe::geom::add(c, v))
            };
            let p_start = to_mm(s);
            let p_mid = rot(0.5 * ang);
            let p_end = rot(ang);
            host.execute("sketch.arc3d", json!({ "start": p_start, "through": p_mid, "end": p_end }))?;
        }
        GeomOp::Spline { ctrl, closed, .. } => {
            let mut pts_mm: Vec<[f64; 3]> =
                ctrl.iter().map(|p| super::eval_v3(p, env, "m").map(to_mm)).collect::<Result<_, _>>()?;
            if *closed && pts_mm.len() >= 2 {
                pts_mm.push(pts_mm[0]);
            }
            host.execute("sketch.spline3d", json!({ "points": pts_mm }))?;
        }
        GeomOp::Helix { center, axis, radius, pitch, turns } => {
            let c = super::eval_v3(center, env, "m")?;
            let ax = super::eval_v3(axis, env, "")?;
            let r = radius.eval_unit(env, "m")?;
            let p = pitch.eval_unit(env, "m")?;
            let t = turns.eval(env)?;
            let fr = crate::fe::geom::frame_z(ax);
            let n = ((t.abs() * 36.0).ceil() as usize).clamp(8, 2000);
            let pts_mm: Vec<[f64; 3]> = (0..=n)
                .map(|i| {
                    let u = i as f64 / n as f64;
                    let th = 2.0 * std::f64::consts::PI * t * u;
                    let local = [r * th.cos(), r * th.sin(), p * t * u];
                    to_mm(crate::fe::geom::add(c, crate::fe::geom::mat_t_vec(fr, local)))
                })
                .collect();
            host.execute("sketch.spline3d", json!({ "points": pts_mm }))?;
        }
        other => {
            return Err(format!("unsupported 1D curve operation {other:?} for SolidCraft conversion"));
        }
    }
    Ok(())
}

/// Synchronizes evaluated SolidCraft bodies from `CadDocument` `doc_id` into `project.geometries`.
///
/// Updates every [`GeometryAsset`] that is linked to a body (preserving `interfaces`, `regions`, `mesh_spec`,
/// `node_overrides`, and `cad_link`) and creates one for each body that has none yet. A body that was renamed in CAD
/// is recognized by its faces and keeps its geometry and its physics settings.
/// Returns the IDs of all updated or newly created [`GeometryAsset`]s.
pub fn sync_cad_document_bodies(project: &mut Project, doc_id: &str, bodies: &[BodyTessSi]) -> Vec<u32> {
    follow_renamed_bodies(project, doc_id, bodies);
    let doc_meta = project.cad_document(doc_id).cloned();
    let mut touched_ids = Vec::with_capacity(bodies.len());

    for body in bodies {
        let target_src = CadSourceRef {
            doc_id: doc_id.to_string(),
            target: CadSourceTarget::Body { name: body.name.clone(), occurrence_id: body.occurrence_id },
        };
        let mat_id = doc_meta.as_ref().and_then(|d| d.body_material(&body.name)).map(str::to_string);
        let linked: Vec<u32> = project
            .geometries
            .iter()
            .filter(|g| linked_body_name(g, doc_id) == Some(body.name.as_str()))
            .map(|g| g.id)
            .collect();

        for &aid in &linked {
            let used = connected_interfaces(project, aid);
            let Some(asset) = project.geometry_mut(aid) else { continue };
            if !body.verts_m.is_empty() && !body.tris.is_empty() {
                set_body_mesh(asset, body);
            }
            if let Some(mid) = &mat_id {
                follow_body_material(asset, mid);
            }
            follow_face_names(asset, body, &used);
            asset.cad_source = Some(target_src.clone());
            touched_ids.push(aid);
        }
        if linked.is_empty() {
            let mut asset = if body.verts_m.is_empty() || body.tris.is_empty() {
                body_to_minimal_asset(body)
            } else {
                body_to_geometry_asset(body, mat_id.as_deref())
            };
            asset.cad_source = Some(target_src);
            asset.persistent_face_names = body.face_names.clone();
            // The user names the faces that the model needs; one for every face and edge would only be in the way.
            asset.interfaces.clear();
            if let Some(m) = asset.mesh_spec.as_mut() {
                m.preset = Some(super::MeshPreset::default());
            }
            touched_ids.push(project.add_geometry(asset));
        }
    }

    crate::geom::sync::sync_geometries(project);
    touched_ids
}

/// Name of the body of CAD document `doc_id` that `asset` shows, if it shows one.
fn linked_body_name<'a>(asset: &'a GeometryAsset, doc_id: &str) -> Option<&'a str> {
    match asset.cad_source.as_ref() {
        Some(CadSourceRef { doc_id: d, target: CadSourceTarget::Body { name, .. } }) if d == doc_id => Some(name),
        _ => None,
    }
}

/// Moves the geometry link and the physics settings of bodies that were renamed in CAD to their new names. A renamed
/// body has the same faces as a linked one whose name no longer exists.
fn follow_renamed_bodies(project: &mut Project, doc_id: &str, bodies: &[BodyTessSi]) {
    let mut renamed: Vec<(String, String)> = Vec::new();
    for body in bodies.iter().filter(|b| !b.face_names.is_empty()) {
        if project.geometries.iter().any(|g| linked_body_name(g, doc_id) == Some(body.name.as_str())) {
            continue;
        }
        let old = project.geometries.iter().find_map(|g| {
            let name = linked_body_name(g, doc_id)?;
            (g.persistent_face_names == body.face_names
                && !bodies.iter().any(|b| b.name == name)
                && !renamed.iter().any(|(o, _)| o == name))
            .then(|| name.to_string())
        });
        if let Some(old) = old {
            renamed.push((old, body.name.clone()));
        }
    }
    for (old, new) in renamed {
        for g in &mut project.geometries {
            if linked_body_name(g, doc_id) != Some(old.as_str()) {
                continue;
            }
            if let Some(CadSourceRef { target: CadSourceTarget::Body { name, .. }, .. }) = &mut g.cad_source {
                *name = new.clone();
            }
            if g.name == old {
                g.name = new.clone();
            }
            for iface in &mut g.interfaces {
                for sel in &mut iface.selectors {
                    if let GeomSelector::FaceName { body: Some(b), .. } = sel
                        && *b == old
                    {
                        *b = new.clone();
                    }
                }
            }
        }
        if let Some(doc) = project.cad_document_mut(doc_id)
            && let Some(phys) = doc.body_physics.remove(&old)
        {
            doc.body_physics.entry(new).or_insert(phys);
        }
    }
}

/// Names of the interfaces of geometry `asset_id` that a connection of the model uses.
fn connected_interfaces(project: &Project, asset_id: u32) -> std::collections::BTreeSet<String> {
    let users: std::collections::BTreeSet<u32> = project
        .components
        .iter()
        .filter(|c| c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id))
        .map(|c| c.id)
        .collect();
    project
        .connections
        .iter()
        .flat_map(|cn| [&cn.a, &cn.b])
        .filter(|end| users.contains(&end.comp))
        .map(|end| end.interface.clone())
        .collect()
}

/// Puts the tessellation of `body` into the imported surface of `asset`, or in place of its features.
fn set_body_mesh(asset: &mut GeometryAsset, body: &BodyTessSi) {
    let obj_text = super::cad_bridge::format_preview_mesh_obj(&body_to_preview_mesh(body));
    let new_src = ImportSource::from_embedded(format!("{}.obj", sanitize_id(&body.name)), obj_text.as_bytes());
    for feat in &mut asset.features {
        if let GeomOp::SurfaceImport { src } | GeomOp::ShellMeshImport { src } = &mut feat.shape {
            *src = new_src;
            return;
        }
    }
    let region = asset.features.iter().find_map(|f| f.region.clone()).or_else(|| asset.regions.first().map(|r| r.name.clone()));
    let id = asset.alloc_feature_id();
    let shape =
        if body.is_surface { GeomOp::ShellMeshImport { src: new_src } } else { GeomOp::SurfaceImport { src: new_src } };
    asset.features =
        vec![GeomFeature { id, name: body.name.clone(), enabled: true, op: BoolOpOrMod::Union, region, shape }];
}

/// Renames the material region that a CAD body was created with when the body gets another material.
fn follow_body_material(asset: &mut GeometryAsset, material_id: &str) {
    let [region] = asset.regions.as_mut_slice() else { return };
    if region.name == material_id || !region.note.starts_with("CAD part '") {
        return;
    }
    let old = std::mem::replace(&mut region.name, material_id.to_string());
    for f in &mut asset.features {
        if f.region.as_deref() == Some(old.as_str()) {
            f.region = Some(material_id.to_string());
        }
    }
}

/// Takes over the face names of the rebuilt `body`. Interfaces that pick a face by its number follow the face to its
/// new number. When the face is gone, an interface in `used` keeps its name, so that the model check reports it as
/// lost; an unused one that was generated for the face is removed.
pub(crate) fn follow_face_names(
    asset: &mut GeometryAsset,
    body: &BodyTessSi,
    used: &std::collections::BTreeSet<String>,
) {
    let old = std::mem::replace(&mut asset.persistent_face_names, body.face_names.clone());
    if old.is_empty() || old == body.face_names {
        return;
    }
    asset.interfaces.retain_mut(|iface| {
        let mut lost = false;
        for sel in &mut iface.selectors {
            let GeomSelector::CadFace { face, .. } = sel else { continue };
            let Some(name) = old.get(*face as usize).filter(|n| !n.is_empty()) else { continue };
            match body.face_names.iter().position(|n| n == name) {
                Some(i) => *face = i as u32,
                None => {
                    lost = true;
                    *sel = GeomSelector::FaceName { name: name.clone(), body: Some(body.name.clone()), hint_point: None };
                }
            }
        }
        !lost || used.contains(&iface.name) || !iface.name.starts_with("cad_face_")
    });
}

/// Replaces the features of the 2D geometry `asset` with the material area of a CAD sketch.
#[cfg(feature = "cad-solidcraft")]
pub fn apply_sketch_area(asset: &mut GeometryAsset, area: &SketchAreaSi) {
    let region = asset.features.iter().find_map(|f| f.region.clone());
    let first_id = asset.features.first().map(|f| f.id);
    let shape = |o: &OutlineSi| GeomOp::Sketch {
        start: super::v2_num(o.start),
        segs: o
            .segs
            .iter()
            .map(|s| match *s {
                OutlineSegSi::Line { to } => crate::geom2d::Seg::Line { to },
                OutlineSegSi::Arc { mid, to } => crate::geom2d::Seg::Arc { mid, to },
                OutlineSegSi::Cubic { c1, c2, to } => crate::geom2d::Seg::Cubic { c1, c2, to },
            })
            .collect(),
        closed: true,
    };
    let mut features = Vec::new();
    for (outer, holes) in &area.regions {
        let id = if features.is_empty() { first_id } else { None }.unwrap_or_else(|| asset.alloc_feature_id());
        features.push(GeomFeature {
            id,
            name: format!("Outline {}", features.len() + 1),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: region.clone(),
            shape: shape(outer),
        });
        for hole in holes {
            features.push(GeomFeature {
                id: asset.alloc_feature_id(),
                name: format!("Hole {}", features.len() + 1),
                enabled: true,
                op: BoolOpOrMod::Subtract,
                region: None,
                shape: shape(hole),
            });
        }
    }
    asset.features = features;
    asset.plane = crate::fe::Plane { origin: area.origin_m, rot: euler_xyz_deg(area.x_dir, area.y_dir) };
}

/// Euler angles (degrees, about X, then Y, then Z) of the frame with the unit axes `x` and `y`.
#[cfg(feature = "cad-solidcraft")]
fn euler_xyz_deg(x: [f64; 3], y: [f64; 3]) -> [f64; 3] {
    let z = crate::fe::geom::cross(x, y);
    let ry = (-x[2]).clamp(-1.0, 1.0).asin();
    let (rx, rz) = if x[2].abs() < 1.0 - 1e-12 {
        (y[2].atan2(z[2]), x[1].atan2(x[0]))
    } else {
        // looking along Z only the difference of the two angles matters
        ((-z[1]).atan2(y[1]), 0.0)
    };
    [rx, ry, rz].map(|a| {
        let d = a.to_degrees();
        if d.abs() < 1e-9 { 0.0 } else { d }
    })
}

/// Updates the 2D geometries that show a sketch of CAD document `doc_id`. Returns their IDs.
#[cfg(feature = "cad-solidcraft")]
pub fn sync_cad_document_sketches(project: &mut Project, doc_id: &str, sketches: &[SketchAreaSi]) -> Vec<u32> {
    let mut touched = Vec::new();
    for asset in &mut project.geometries {
        if let Some(CadSourceRef { doc_id: d, target: CadSourceTarget::SketchProfile { sketch_feature_id, .. } }) =
            &asset.cad_source
            && d == doc_id
            && let Some(area) = sketches.iter().find(|a| a.feature_id == *sketch_feature_id)
        {
            apply_sketch_area(asset, area);
            touched.push(asset.id);
        }
    }
    if !touched.is_empty() {
        crate::geom::sync::sync_geometries(project);
    }
    touched
}

/// Updates the 2D geometries that show a sketch of CAD document `doc_id`.
#[cfg(not(feature = "cad-solidcraft"))]
pub fn sync_cad_document_sketches(project: &mut Project, doc_id: &str, sketches: &[SketchAreaSi]) -> Vec<u32> {
    let _ = (project, doc_id, sketches);
    Vec::new()
}

/// Links geometry `asset_id`, from which CAD document `doc_id` was converted, to that document: to its body, or for a
/// 2D geometry to its sketch. Components, interfaces, regions and mesh settings stay with the geometry. Interfaces on
/// a numbered face are moved to the CAD face at the same place. Returns the names of the interfaces for which there is
/// no such face.
#[cfg(feature = "cad-solidcraft")]
pub fn link_converted_asset(
    project: &mut Project,
    asset_id: u32,
    doc_id: &str,
    bodies: &[BodyTessSi],
    sketches: &[SketchAreaSi],
    env: &ParamEnv,
) -> Result<Vec<String>, String> {
    let assets = project.geometries.clone();
    let asset = project.geometry_mut(asset_id).ok_or_else(|| format!("geometry #{asset_id} not found"))?;
    if asset.dim == GeomDim::D2 {
        let area = sketches.first().ok_or("the sketch has no closed outline")?;
        let target = CadSourceTarget::SketchProfile { sketch_feature_id: area.feature_id, profile_index: 0 };
        asset.cad_source = Some(CadSourceRef { doc_id: doc_id.to_string(), target });
        apply_sketch_area(asset, area);
        return Ok(Vec::new());
    }
    let [body] = bodies else {
        return Err(format!("the geometry makes {} separate bodies in CAD, and a geometry can show only one", bodies.len()));
    };
    let before = super::eval::eval_preview(asset, env, Some(&assets)).ok();
    let mut lost = Vec::new();
    for iface in &mut asset.interfaces {
        for sel in &mut iface.selectors {
            let GeomSelector::CadFace { face, .. } = sel else { continue };
            let at = before.as_ref().and_then(|m| face_center_normal(&m.verts, &m.tris, &m.face_ids, *face));
            let found = at.and_then(|(c, n)| nearest_face(body, c, n));
            match found.and_then(|i| body.face_names.get(i)) {
                Some(name) => {
                    *sel = GeomSelector::FaceName {
                        name: name.clone(),
                        body: Some(body.name.clone()),
                        hint_point: at.map(|(c, _)| c),
                    }
                }
                None => lost.push(iface.name.clone()),
            }
        }
    }
    asset.cad_source = Some(CadSourceRef {
        doc_id: doc_id.to_string(),
        target: CadSourceTarget::Body { name: body.name.clone(), occurrence_id: body.occurrence_id },
    });
    asset.persistent_face_names = body.face_names.clone();
    set_body_mesh(asset, body);
    lost.dedup();
    Ok(lost)
}

/// Area-weighted center and mean normal of the triangles with face number `face`.
#[cfg(feature = "cad-solidcraft")]
fn face_center_normal(
    verts: &[[f64; 3]],
    tris: &[[u32; 3]],
    face_ids: &[u32],
    face: u32,
) -> Option<([f64; 3], [f64; 3])> {
    use crate::fe::geom::{cross, norm, scale, sub};
    let (mut center, mut normal, mut area) = ([0.0; 3], [0.0; 3], 0.0);
    for (t, _) in tris.iter().zip(face_ids).filter(|(_, f)| **f == face) {
        let [a, b, c] = t.map(|i| verts.get(i as usize).copied().unwrap_or_default());
        let n = cross(sub(b, a), sub(c, a));
        let w = norm(n);
        for k in 0..3 {
            center[k] += w * (a[k] + b[k] + c[k]) / 3.0;
            normal[k] += n[k];
        }
        area += w;
    }
    (area > 0.0).then(|| (scale(center, 1.0 / area), scale(normal, 1.0 / area)))
}

/// Number of the face of `body` whose center and normal match `center` and `normal`.
#[cfg(feature = "cad-solidcraft")]
fn nearest_face(body: &BodyTessSi, center: [f64; 3], normal: [f64; 3]) -> Option<usize> {
    use crate::fe::geom::{dist, norm, sub};
    let size = dist(body.bbox_min_m, body.bbox_max_m);
    (0..body.face_names.len())
        .filter_map(|i| {
            let (c, n) = face_center_normal(&body.verts_m, &body.tris, &body.tri_face, i as u32)?;
            let off = dist(c, center);
            (off < 0.05 * size && norm(sub(n, normal)) < 0.3).then_some((i, off))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
}

/// Removes the interfaces that the conversion made for every face, edge and corner and that nothing is connected to.
#[cfg(feature = "cad-solidcraft")]
fn drop_unused_interfaces(project: &mut Project) {
    let used: std::collections::BTreeSet<(u32, String)> = project
        .connections
        .iter()
        .flat_map(|c| [&c.a, &c.b])
        .map(|end| (end.comp, end.interface.clone()))
        .collect();
    for asset in &mut project.geometries {
        let bound: Vec<u32> = project
            .components
            .iter()
            .filter(|c| c.geom.as_ref().is_some_and(|g| g.asset_id == asset.id))
            .map(|c| c.id)
            .collect();
        asset.interfaces.retain(|i| {
            !["cad_face_", "cad_edge_", "cad_vertex_"].iter().any(|p| i.name.starts_with(p))
                || bound.iter().any(|&c| used.contains(&(c, i.name.clone())))
        });
    }
    crate::geom::sync::sync_geometries(project);
}

/// Evaluates a first-class [`CadDocument`] via `SolidCraftHost`, applies its body physics
/// (material, role, fixed) and joint motors, and generates a complete validated
/// OMP [`Project`] with `cad_source`-linked [`GeometryAsset`]s and `persistent_face_names`.
#[cfg(feature = "cad-solidcraft")]
pub fn convert_cad_document_to_project(doc: &CadDocument, project: &Project) -> Result<Project, String> {
    convert_cad_document_with_notes(doc, project).map(|(p, _)| p)
}

/// [`convert_cad_document_to_project`] and what the user should know about it: joints and motion links of the design
/// that the model does not have.
#[cfg(feature = "cad-solidcraft")]
pub fn convert_cad_document_with_notes(
    doc: &CadDocument,
    project: &Project,
) -> Result<(Project, Vec<String>), String> {
    let mut host = SolidCraftHost::from_design_json(&doc.design_json)?;
    let bodies = host.bodies_si();
    let (mut asm, mut notes) = assembly_with_notes(&host, &bodies, &doc.name, doc.default_material_id.as_deref());
    // the bodies as the design holds them; those that the user fixes or frees are held to each other as needed
    let (joints, _) = assembly_joints(
        &host.assembly_si(&bodies),
        &bodies,
        &asm.instances.iter().map(|i| i.id.clone()).collect::<Vec<_>>(),
    );
    asm.joints = joints;

    // `host_to_assembly_asset` makes one part and one instance of every body, in the same order.
    for (idx, body) in bodies.iter().enumerate() {
        let material = doc.body_material(&body.name).map(str::to_string);
        if let Some(inst) = asm.instances.get_mut(idx) {
            inst.material_override = material.clone();
            inst.physics_role = doc.body_role(&body.name, body.is_surface);
            inst.fixed = doc.body_fixed(&body.name, body.grounded);
        }
        if let Some(part) = asm.parts.get_mut(idx) {
            part.material_id = material;
        }
    }
    drop_holds_between_fixed(&mut asm);
    for j in &mut asm.joints {
        let id = cad_joint_number(&j.id);
        j.motor = id.and_then(|id| doc.joint_motors.get(&id).cloned());
    }

    let solids = asm.instances.iter().filter(|i| i.physics_role == PhysicsRole::RigidBody);
    if solids.clone().count() > 1 && solids.clone().all(|i| i.fixed) {
        notes.push("All bodies are fixed, so nothing moves until you add joints in Design or clear Fixed.".into());
    }

    let report = super::cad_bridge::convert_assembly_to_project(
        &asm,
        &project.materials,
        // a ground that nothing is attached to would only be clutter
        &super::cad_bridge::ConvertOptions { include_ground: false, ..Default::default() },
    )?;
    notes.extend(report.skipped);
    let mut said = HashSet::new();
    notes.retain(|n| said.insert(n.clone()));
    let mut out = report.project;

    // the document itself, not the copy that the conversion made of the assembly
    out.cad_documents.clear();
    let doc_id = out.add_cad_document(doc.clone());

    // Link every generated GeometryAsset back to `doc_id` via `cad_source` and attach persistent face names.
    for (idx, body) in bodies.iter().enumerate() {
        let inst_id = asm.instances.get(idx).map(|i| i.id.as_str());
        for asset in &mut out.geometries {
            let same = match asset.cad_link.as_ref().and_then(|cl| cl.instance_id.as_deref()) {
                Some(id) => Some(id) == inst_id,
                None => asset.name == body.name,
            };
            if same {
                asset.cad_source = Some(CadSourceRef {
                    doc_id: doc_id.clone(),
                    target: CadSourceTarget::Body { name: body.name.clone(), occurrence_id: body.occurrence_id },
                });
                asset.persistent_face_names = body.face_names.clone();
            }
        }
    }
    drop_unused_interfaces(&mut out);

    // Keep CadDocument as the Format 5 source of truth rather than duplicating a legacy AssemblyAsset.
    out.assemblies.clear();
    // Point component cad_links to the stable CadDocument ID so per-case sync updates frames/mass cleanly.
    for comp in &mut out.components {
        if let Some(cl) = &mut comp.cad_link {
            cl.assembly_id = doc_id.clone();
        }
    }
    for asset in &mut out.geometries {
        if let Some(cl) = &mut asset.cad_link {
            cl.assembly_id = doc_id.clone();
        }
    }

    Ok((out, notes))
}

/// [`convert_cad_document_to_project`] with notes for the user.
#[cfg(not(feature = "cad-solidcraft"))]
pub fn convert_cad_document_with_notes(
    doc: &CadDocument,
    project: &Project,
) -> Result<(Project, Vec<String>), String> {
    let _ = (doc, project);
    Err(CAD_DISABLED_ERR.to_string())
}

/// Evaluates a first-class [`CadDocument`] into a complete validated OMP [`Project`].
#[cfg(not(feature = "cad-solidcraft"))]
pub fn convert_cad_document_to_project(doc: &CadDocument, project: &Project) -> Result<Project, String> {
    let _ = (doc, project);
    Err(CAD_DISABLED_ERR.to_string())
}

/// Collects named user parameters from every [`CadDocument`] in `project.cad_documents`,
/// skipping unnamed dimensions (`d1`, `d2`, ... that a dimension or a feature created).
///
/// When a parameter name collides across multiple documents it is scoped as `<doc_slug>.<param>`;
/// otherwise the bare `<param>` name is returned. Each tuple is `(name, value_si, unit_si, doc_id)`.
#[cfg(feature = "cad-solidcraft")]
pub fn collect_cad_document_params(project: &Project) -> Vec<(String, f64, String, String)> {
    struct RawDocParam {
        doc_id: String,
        doc_slug: String,
        name: String,
        value_si: f64,
        unit_si: String,
    }

    let mut raw: Vec<RawDocParam> = Vec::new();
    let mut name_doc_counts: BTreeMap<String, usize> = BTreeMap::new();

    for doc in &project.cad_documents {
        let Ok(sc_doc) = serde_json::from_str::<solidcraft_embed::doc::Document>(&doc.design_json) else {
            continue;
        };
        let defs: Vec<solidcraft_embed::doc::expr::ParamDef> = sc_doc
            .params
            .iter()
            .map(|p| solidcraft_embed::doc::expr::ParamDef {
                name: p.name.clone(),
                expr: p.expr.clone(),
                unit: p.unit.clone(),
            })
            .collect();
        let (env, _) = solidcraft_embed::doc::expr::eval_params(&defs, 1.0);
        let slug = cad_doc_slug(doc);
        let mut seen_in_doc: HashSet<String> = HashSet::new();

        for p in &sc_doc.params {
            if p.name.is_empty() || (p.model && is_auto_dim_name(&p.name)) {
                continue;
            }
            let val_native = env
                .get(&p.name)
                .map(|&v| solidcraft_embed::doc::expr::reported_value(v))
                .unwrap_or_else(|| p.expr.trim().parse::<f64>().unwrap_or(0.0));
            let (value_si, unit_si) = match p.unit.as_str() {
                "mm" => (val_native * MM_TO_M, "m".to_string()),
                "cm" => (val_native * 1e-2, "m".to_string()),
                "m" => (val_native, "m".to_string()),
                "in" => (val_native * 0.0254, "m".to_string()),
                "deg" => (val_native.to_radians(), "rad".to_string()),
                "rad" => (val_native, "rad".to_string()),
                other => (val_native, other.to_string()),
            };
            if seen_in_doc.insert(p.name.clone()) {
                *name_doc_counts.entry(p.name.clone()).or_insert(0) += 1;
            }
            raw.push(RawDocParam { doc_id: doc.id.clone(), doc_slug: slug.clone(), name: p.name.clone(), value_si, unit_si });
        }
    }

    raw.into_iter()
        .map(|r| {
            let exposed = if name_doc_counts.get(&r.name).copied().unwrap_or(0) > 1 {
                format!("{}.{}", r.doc_slug, r.name)
            } else {
                r.name
            };
            (exposed, r.value_si, r.unit_si, r.doc_id)
        })
        .collect()
}

/// Collects named user parameters from every [`CadDocument`] in `project.cad_documents`.
#[cfg(not(feature = "cad-solidcraft"))]
pub fn collect_cad_document_params(project: &Project) -> Vec<(String, f64, String, String)> {
    let _ = project;
    Vec::new()
}

/// Evaluated snapshot of a [`CadDocument`] rebuilt with SI parameter overrides for a simulation case.
#[derive(Clone, Debug)]
pub struct EvaluatedCadDocument {
    pub bodies: Vec<BodyTessSi>,
    /// The joints and couplings as in the conversion to a model. Their part names are of no use.
    pub joints: Vec<AssemblyJoint>,
    pub sketches: Vec<SketchAreaSi>,
    pub measure: MeasureSummarySi,
    pub params_applied: usize,
}

/// Re-evaluates a [`CadDocument`] using SI parameter overrides (`overrides` keyed by bare parameter
/// name or `<doc_slug>.<param>`), converting SI metres/radians back to each parameter's native
/// SolidCraft unit (`mm`/`deg`) and rebuilding the B-rep bodies and joints.
#[cfg(feature = "cad-solidcraft")]
pub fn evaluate_cad_document_for_case(
    doc: &CadDocument,
    overrides: &BTreeMap<String, f64>,
) -> Result<EvaluatedCadDocument, String> {
    let mut host = SolidCraftHost::from_design_json(&doc.design_json)?;
    let slug = cad_doc_slug(doc);
    let failed_before = failed_feature_ids(&host);
    let sc_params = host.parameters();
    let mut params_applied = 0usize;
    for sp in sc_params {
        if sp.model && is_auto_dim_name(&sp.name) {
            continue;
        }
        let scoped = format!("{slug}.{}", sp.name);
        let val_opt = overrides.get(&scoped).copied().or_else(|| overrides.get(&sp.name).copied());
        if let Some(val_si) = val_opt
            && val_si.is_finite()
        {
            let expr = format_si_param_expr(val_si, &sp.unit);
            host.set_parameter(&sp.name, &expr)?;
            params_applied += 1;
        }
    }
    let bodies = host.bodies_si();
    check_rebuild(&host, &bodies, &failed_before, &doc.name)?;
    let part_ids: Vec<String> = (0..bodies.len()).map(|i| i.to_string()).collect();
    let (joints, _) = assembly_joints(&host.assembly_si(&bodies), &bodies, &part_ids);
    let sketches = host.sketch_areas_si();
    let measure = host.measure_si();
    Ok(EvaluatedCadDocument { bodies, joints, sketches, measure, params_applied })
}

/// Re-evaluates a [`CadDocument`] using SI parameter overrides.
#[cfg(not(feature = "cad-solidcraft"))]
pub fn evaluate_cad_document_for_case(
    doc: &CadDocument,
    overrides: &BTreeMap<String, f64>,
) -> Result<EvaluatedCadDocument, String> {
    let _ = (doc, overrides);
    Err(CAD_DISABLED_ERR.to_string())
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

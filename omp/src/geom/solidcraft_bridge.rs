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
    BoolOpOrMod, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp, GeomSelector,
    GeometryAsset, ImportSource, MeshSpec, PreviewMesh, RegionTag, v3_num,
};
use crate::chrono::cad::CadMassProps;
use crate::fe::ElemShape;
use crate::model::{CaseParam, CaseSetup, Project};
use omp_cad::{
    AssemblyAsset, AssemblyJoint, CadEntityId, CadFeatureKind, CadParam, CadPart, EvaluatedSolid,
    ExposedCadParam, JointKind, PartInstance, PhysicsRole, Transform3D, build_evaluated_solid,
};
use serde_json::{Value, json};
use solidcraft_embed::{BodyTessSi, JointSummarySi, M_TO_MM, SolidCraftHost};
use std::collections::{BTreeMap, HashSet};

/// Convert an evaluated SolidCraft B-rep body (`BodyTessSi`, SI metres) into an OMP [`PreviewMesh`]
/// with persistent B-rep face IDs, sharp feature edge polylines, and exact `solidcore` mass props.
pub fn body_to_preview_mesh(body: &BodyTessSi) -> PreviewMesh {
    let face_ids = if body.tri_face.len() == body.tris.len() {
        body.tri_face.clone()
    } else {
        vec![0u32; body.tris.len()]
    };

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
        props: CadMassProps {
            volume: total_vol,
            area: total_area,
            centroid,
            inertia,
        },
        used_occt: false,
    };
    (mesh, bodies)
}

/// Convert a SolidCraft B-rep body (`BodyTessSi`) into an [`omp_cad::EvaluatedSolid`] preserving
/// per-triangle face tags for G4 simulation prep (`defeature`, `midsurface`, `beam`, `fluid volume`)
/// and OMP model conversion.
pub fn body_to_evaluated_solid(body: &BodyTessSi) -> EvaluatedSolid {
    let feat_id = (body.feature_id.min(u32::MAX as u64)) as u32;
    let face_tags: Vec<CadEntityId> = if body.tri_face.len() == body.tris.len() {
        body.tri_face
            .iter()
            .map(|&f| CadEntityId::face(feat_id, format!("sc_face_{f}")))
            .collect()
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

/// Expose all SolidCraft user parameters into OMP's `Project::cases.params` (`CaseSetup`) so
/// parameter sweeps, DOE, optimization, and UQ can drive SolidCraft geometry directly.
pub fn expose_solidcraft_params_to_project(host: &SolidCraftHost, project: &mut Project) -> usize {
    let n_cases = project.cases.cases.len().max(1);
    let mut added = 0;
    for p in host.parameters() {
        let unit = if p.unit == "mm" || p.unit == "cm" || p.unit == "in" {
            "m".to_string()
        } else {
            p.unit.clone()
        };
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

/// Apply active OMP `CaseSetup` parameter values for `case_index` into a live [`SolidCraftHost`],
/// converting SI metres back to SolidCraft millimetres when the SolidCraft parameter unit is `mm`,
/// and triggering an incremental `solidcore` B-rep rebuild.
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

/// Re-evaluate an [`AssemblyAsset`] whose `solidcraft_json` is populated using the live `CaseSetup`
/// parameter overrides for `case_index`, returning updated SI [`BodyTessSi`] solids directly from
/// SolidCraft's `solidcore` kernel.
pub fn evaluate_solidcraft_assembly_for_case(
    asm: &AssemblyAsset,
    cases: &CaseSetup,
    case_index: usize,
) -> Result<(SolidCraftHost, Vec<BodyTessSi>), String> {
    let json_str = asm
        .solidcraft_json
        .as_deref()
        .ok_or_else(|| format!("assembly '{}' has no embedded CAD document", asm.name))?;
    let mut host = SolidCraftHost::from_design_json(json_str)?;
    let _ = apply_casesetup_to_solidcraft(&mut host, cases, case_index)?;
    let bodies = host.bodies_si();
    Ok((host, bodies))
}

/// Build a parametric SolidCraft starter bracket using real SolidCraft commands (`parameters.add`,
/// `sketch.create`, `sketch.rect`, `sketch.finish`, `solid.extrude`, `solid.cylinder` cut) so users
/// and demos start with an editable parametric `solidcore` B-rep solid immediately.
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

/// Import a STEP (`.step` / `.stp`) file via SolidCraft's real `solidcore-step` reader and convert it
/// into an OMP [`AssemblyAsset`] with exact B-rep tessellation and `solidcraft_json`.
pub fn import_step_to_assembly(path: &str, name: &str, material_id: Option<&str>) -> Result<AssemblyAsset, String> {
    let mut host = SolidCraftHost::new(name);
    host.import_step(path)?;
    Ok(host_to_assembly_asset(&mut host, name, material_id))
}

/// Execute an arbitrary SolidCraft command on an [`AssemblyAsset`]'s embedded SolidCraft document
/// (creating a fresh SolidCraft document if none is attached yet), refreshing `parts`, `instances`,
/// `joints`, `exposed_params`, and `solidcraft_json`.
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
    let default_mat = asm.parts.first().and_then(|p| p.material_id.clone());
    let refreshed = host_to_assembly_asset(&mut host, &asm.name, default_mat.as_deref());
    asm.solidcraft_json = refreshed.solidcraft_json;
    if !refreshed.parts.is_empty() {
        asm.parts = refreshed.parts;
        asm.instances = refreshed.instances;
    }
    if !refreshed.joints.is_empty() {
        asm.joints = refreshed.joints;
    }
    if !refreshed.exposed_params.is_empty() {
        asm.exposed_params = refreshed.exposed_params;
    }
    Ok((reply, bodies))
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
                shape: GeomOp::Box {
                    center: v3_num([0.0; 3]),
                    size: v3_num([0.01; 3]),
                    rot_deg: v3_num([0.0; 3]),
                },
            }],
            regions: Vec::new(),
            interfaces: Vec::new(),
            mesh_spec: Some(MeshSpec {
                shape: ElemShape::Tet4,
                ..MeshSpec::default()
            }),
            node_overrides: Vec::new(),
            next_feature_id: 2,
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

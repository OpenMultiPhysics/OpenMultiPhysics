//! Bridge between the pure-Rust parametric CAD kernel (`omp-cad`) and OpenMultiPhysics'
//! geometry system ([`GeometryAsset`], [`GeomSelector`]), unified engineering materials
//! (`E1` [`MaterialDef`]), parametric [`CaseSetup`] / optimization / real-time evaluation, and
//! one-click / MCP **"Convert to OMP Model"** generator ([`convert_assembly_to_project`]).
//!
//! # Governing Equations & Units
//!
//! All physical quantities follow SI conventions: lengths in `m`, angles in `deg` on OMP component
//! placement attributes (`rot`, Euler extrinsic XYZ / ZYX Cardan) and `rad` in internal kinematics,
//! volume $V$ in `m^3`, surface area $A$ in `m^2`, density $\rho$ in `kg/m^3`, mass $m = \rho V$
//! in `kg`, and inertia tensors $\mathbf{I}$ in `kg·m^2`.
//!
//! * **Rigid-body inertia transformation to world coordinates:**
//!   Given a part's local center-of-mass $\mathbf{c}_{\text{loc}}$ and symmetric inertia tensor
//!   $\mathbf{I}_{\text{loc}}$ about $\mathbf{c}_{\text{loc}}$ (with Chrono/OCCT negative-product
//!   convention $I_{xy} = -\int x' y'\,\rho\,dV$) and instance rigid transform
//!   $(\mathbf{p}, \mathbf{R}(\mathbf{q}))$:
//!   $$\mathbf{c}_{\text{world}} = \mathbf{p} + \mathbf{R}\,\mathbf{c}_{\text{loc}}, \qquad
//!     \mathbf{I}_{\text{world}} = \mathbf{R}\,\mathbf{I}_{\text{loc}}\,\mathbf{R}^T.$$
//! * **Combined assembly center of mass:**
//!   $$M_{\text{tot}} = \sum_i m_i, \qquad
//!     \mathbf{c}_{\text{tot}} = \frac{1}{M_{\text{tot}}}\sum_i m_i \mathbf{c}_{\text{world}, i}.$$
//! * **Spatial Grübler–Kutzbach mobility** (delegated to `omp_cad::migrate_joints`):
//!   $$M = 6\,N_{\text{moving}} - \sum_{j=1}^{J} c_j.$$

use super::{
    BoolOpOrMod, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset,
    ImportSource, MeshSpec, PreviewMesh, RegionTag, v3_num,
};
use crate::chrono::cad::CadMassProps;
use crate::fe::ElemShape;
use crate::library::{self, ParamKind};
use crate::materials::{self, MaterialDef, MaterialState};
use crate::model::{CaseParam, CaseSetup, FnSpec, Project, Value};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

/// Default fallback density used when a part has no assigned `E1` material (structural steel) [kg/m³].
pub const DEFAULT_CAD_DENSITY: f64 = 7850.0;

// =========================================================================
// 1. EvaluatedSolid -> GeometryAsset & PreviewMesh Conversion
// =========================================================================

/// Converts an evaluated `omp-cad` B-rep solid into a 3D OMP [`GeometryAsset`] with an embedded
/// grouped Wavefront OBJ surface representation and persistent face, edge, and vertex
/// [`GeomInterfaceDef`]s mapped to [`GeomSelector::CadFace`], [`GeomSelector::CadEdge`], and
/// [`GeomSelector::CadVertex`].
///
/// Grouping triangles in deterministic `CadFace` order guarantees that `patch_of` indices produced
/// by OMP's surface patch reader match each `GeomSelector::CadFace { feature, face }` entry across
/// parametric rebuilds so boundary conditions, loads, and joints survive dimension edits.
pub fn solid_to_geometry_asset(
    part: &omp_cad::CadPart,
    solid: &omp_cad::EvaluatedSolid,
    material_id: Option<&str>,
) -> GeometryAsset {
    let asset_name = if part.name.trim().is_empty() { part.id.clone() } else { part.name.clone() };
    let effective_mat = material_id.or(part.material_id.as_deref()).map(str::trim).filter(|s| !s.is_empty());

    let mut regions = Vec::new();
    let region_name = effective_mat.map(|mid| {
        regions.push(RegionTag {
            name: mid.to_string(),
            color: None,
            note: format!("CAD part '{}' material '{}'", part.id, mid),
        });
        mid.to_string()
    });

    let features = if !solid.verts.is_empty() && !solid.tris.is_empty() {
        let obj_text = format_solid_obj_with_face_groups(solid);
        let file_hint = format!("{}.obj", sanitize_ident(&part.id));
        let src = ImportSource::from_embedded(file_hint, obj_text.as_bytes());
        vec![GeomFeature {
            id: 1,
            name: asset_name.clone(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: region_name,
            shape: GeomOp::SurfaceImport { src },
        }]
    } else {
        // Keep a valid minimal box primitive if the CAD part currently has no evaluated triangles
        // so downstream GeometryAsset validation does not reject an empty feature list.
        vec![GeomFeature {
            id: 1,
            name: asset_name.clone(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: region_name,
            shape: GeomOp::Box {
                center: v3_num([0.0; 3]),
                size: v3_num([0.01, 0.01, 0.01]),
                rot_deg: v3_num([0.0; 3]),
            },
        }]
    };

    // Reserve built-in mechanical component interface names so projected CAD interfaces never clash.
    let mut used_names: HashSet<String> = HashSet::new();
    used_names.insert("frame".to_string());
    let mut interfaces = Vec::with_capacity(solid.faces.len() + solid.edges.len() + solid.vertices.len());

    for (face_idx, face) in solid.faces.iter().enumerate() {
        let base = format!("cad_face_{}_{}", face.id.feature_id, sanitize_ident(&face.id.tag));
        let name = unique_iface_name(&mut used_names, &base);
        interfaces.push(GeomInterfaceDef {
            name,
            entity_kind: GeomEntityKind::Face,
            selectors: vec![GeomSelector::CadFace { feature: face.id.feature_id, face: face_idx as u32 }],
            surface_only: true,
            frame_axis: Some(face.normal),
            default_domain: None,
        });
    }

    for (edge_idx, edge) in solid.edges.iter().enumerate() {
        let base = format!("cad_edge_{}_{}", edge.id.feature_id, sanitize_ident(&edge.id.tag));
        let name = unique_iface_name(&mut used_names, &base);
        interfaces.push(GeomInterfaceDef {
            name,
            entity_kind: GeomEntityKind::Line,
            selectors: vec![GeomSelector::CadEdge { feature: edge.id.feature_id, edge: edge_idx as u32 }],
            surface_only: true,
            frame_axis: None,
            default_domain: None,
        });
    }

    for (v_idx, v) in solid.vertices.iter().enumerate() {
        let base = format!("cad_vertex_{}_{}", v.id.feature_id, sanitize_ident(&v.id.tag));
        let name = unique_iface_name(&mut used_names, &base);
        interfaces.push(GeomInterfaceDef {
            name,
            entity_kind: GeomEntityKind::Point,
            selectors: vec![GeomSelector::CadVertex { feature: v.id.feature_id, vertex: v_idx as u32 }],
            surface_only: true,
            frame_axis: None,
            default_domain: None,
        });
    }

    let mesh_spec = mesh_spec_for_bbox(GeomDim::D3, solid.bbox, ElemShape::Tet4);

    GeometryAsset {
        id: 1,
        name: asset_name,
        dim: GeomDim::D3,
        plane: crate::fe::Plane::default(),
        features,
        regions,
        interfaces,
        mesh_spec: Some(mesh_spec),
        node_overrides: Vec::new(),
        next_feature_id: 2,
        cad_link: None,
        cad_source: None,
        persistent_face_names: Vec::new(),
        external_script: None,
    }
}

/// Converts an `omp-cad` [`omp_cad::EvaluatedSolid`] directly into an OMP [`PreviewMesh`] with
/// face IDs, feature edge polylines, corner vertices, and unit-density mass properties.
pub fn solid_to_preview_mesh(solid: &omp_cad::EvaluatedSolid) -> PreviewMesh {
    let mut face_ids = vec![0u32; solid.tris.len()];
    for (face_idx, face) in solid.faces.iter().enumerate() {
        for &ti in &face.tris {
            if ti < face_ids.len() {
                face_ids[ti] = face_idx as u32;
            }
        }
    }

    let mut edge_pts = Vec::new();
    let mut edge_segs = Vec::new();
    let mut edge_ids = Vec::new();
    for (eid, edge) in solid.edges.iter().enumerate() {
        for pair in edge.verts.windows(2) {
            let (Some(&pa), Some(&pb)) = (solid.verts.get(pair[0]), solid.verts.get(pair[1])) else {
                continue;
            };
            let base = edge_pts.len() as u32;
            edge_pts.push(pa);
            edge_pts.push(pb);
            edge_segs.push([base, base + 1]);
            edge_ids.push(eid as u32);
        }
    }

    let vertices: Vec<[f64; 3]> = solid.vertices.iter().map(|v| v.pos).collect();
    let mp = omp_cad::compute_mass_props(solid, 1.0);
    let props = CadMassProps {
        volume: mp.volume,
        area: mp.surface_area,
        centroid: mp.com,
        inertia: mp.inertia_com,
    };

    PreviewMesh {
        verts: solid.verts.clone(),
        tris: solid.tris.clone(),
        face_ids,
        face_names: Vec::new(),
        edge_pts,
        edge_segs,
        edge_ids,
        vertices,
        open_profiles: BTreeMap::new(),
        props,
        used_occt: false,
    }
}

/// Converts an extracted `G4` [`omp_cad::MidsurfaceResult`] into a 2D (`GeomDim::D2`)
/// [`GeometryAsset`] backed by an embedded Wavefront OBJ `ShellMeshImport` suitable for `fe_shell`.
pub fn midsurface_to_geometry_asset(
    part: &omp_cad::CadPart,
    mid: &omp_cad::MidsurfaceResult,
    material_id: Option<&str>,
) -> GeometryAsset {
    let base_name = if part.name.trim().is_empty() { part.id.clone() } else { part.name.clone() };
    let asset_name = format!("{base_name} Midsurface");
    let effective_mat = material_id.or(part.material_id.as_deref()).map(str::trim).filter(|s| !s.is_empty());

    let mut regions = Vec::new();
    let region_name = effective_mat.map(|mid_id| {
        regions.push(RegionTag {
            name: mid_id.to_string(),
            color: None,
            note: format!("CAD midsurface '{}' material '{}'", part.id, mid_id),
        });
        mid_id.to_string()
    });

    let obj_text = format_mesh_obj(&mid.verts, &mid.tris, "midsurface");
    let file_hint = format!("{}_midsurface.obj", sanitize_ident(&part.id));
    let src = ImportSource::from_embedded(file_hint, obj_text.as_bytes());

    let bbox = compute_verts_bbox(&mid.verts);
    let mesh_spec = mesh_spec_for_bbox(GeomDim::D2, bbox, ElemShape::Tri3);

    GeometryAsset {
        id: 1,
        name: asset_name.clone(),
        dim: GeomDim::D2,
        plane: crate::fe::Plane::default(),
        features: vec![GeomFeature {
            id: 1,
            name: asset_name,
            enabled: true,
            op: BoolOpOrMod::Union,
            region: region_name,
            shape: GeomOp::ShellMeshImport { src },
        }],
        regions,
        interfaces: vec![GeomInterfaceDef {
            name: "shell_surface".into(),
            entity_kind: GeomEntityKind::Face,
            selectors: vec![GeomSelector::All],
            surface_only: true,
            frame_axis: None,
            default_domain: None,
        }],
        mesh_spec: Some(mesh_spec),
        node_overrides: Vec::new(),
        next_feature_id: 2,
        cad_link: None,
        cad_source: None,
        persistent_face_names: Vec::new(),
        external_script: None,
    }
}

// =========================================================================
// 2. Parameter-Hash Cached Assembly Evaluation
// =========================================================================

/// Evaluated part instance with resolved `E1` density and exact local/world mass properties.
#[derive(Clone, Debug)]
pub struct EvaluatedInstance {
    pub instance_id: String,
    pub name: String,
    pub part_id: String,
    pub transform: omp_cad::Transform3D,
    pub fixed: bool,
    pub physics_role: omp_cad::PhysicsRole,
    pub material_id: Option<String>,
    /// Resolved density at 293.15 K [kg/m³].
    pub density: f64,
    /// Exact polyhedral mass properties in the part's local frame (SI).
    pub local_mass_props: omp_cad::MassProps,
    /// World-frame center of mass [m].
    pub world_com: [f64; 3],
    /// World-frame inertia tensor about `world_com` [kg·m²]: $\mathbf{R}\mathbf{I}_{\text{loc}}\mathbf{R}^T$.
    pub world_inertia_com: [[f64; 3]; 3],
    /// World-frame mass properties bundle (`centroid = world_com`, `inertia_com = world_inertia_com`).
    pub world_mass_props: omp_cad::MassProps,
}

/// Complete evaluated CAD assembly for one [`CaseSetup`] case, backed by [`omp_cad::PartEvalCache`].
#[derive(Clone, Debug)]
pub struct EvaluatedAssembly {
    pub assembly_name: String,
    pub case_index: usize,
    /// Active exposed CAD parameter values (`name -> value`) used for this evaluation.
    pub active_params: BTreeMap<String, f64>,
    /// Evaluated local-frame B-rep solids keyed by `part_id`.
    pub solids: BTreeMap<String, omp_cad::EvaluatedSolid>,
    /// Evaluated instance entries in `AssemblyAsset::instances` order.
    pub instances: Vec<EvaluatedInstance>,
    /// Total mass across all non-`Ignore` instances [kg].
    pub total_mass: f64,
    /// Combined world-frame center of mass across all non-`Ignore` instances [m].
    pub total_com: [f64; 3],
}

impl EvaluatedAssembly {
    /// Look up an evaluated instance by `instance_id`.
    pub fn instance(&self, instance_id: &str) -> Option<&EvaluatedInstance> {
        self.instances.iter().find(|i| i.instance_id == instance_id)
    }
}

/// Evaluates an [`omp_cad::AssemblyAsset`] for `case` in [`CaseSetup`], rebuilding only parts
/// whose parameter hash changed in `cache`, resolving densities from `E1` [`MaterialDef`]s at
/// 293.15 K (falling back to [`DEFAULT_CAD_DENSITY`] = 7850 kg/m³), and computing exact local and
/// world [`omp_cad::MassProps`] per [`omp_cad::PartInstance`].
pub fn evaluate_assembly_for_case(
    asm: &omp_cad::AssemblyAsset,
    cases: &CaseSetup,
    case: usize,
    materials: &[MaterialDef],
    cache: &mut omp_cad::PartEvalCache,
) -> Result<EvaluatedAssembly, String> {
    let lk = cases.lookup(case);

    // 1. Collect active parameter overrides per part from `asm.exposed_params` and `CaseSetup`.
    let mut active_params: BTreeMap<String, f64> = BTreeMap::new();
    let mut part_overrides: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();

    for ep in &asm.exposed_params {
        let val = resolve_case_param(&lk, &ep.name, &ep.unit)
            .or_else(|| if ep.param_name != ep.name { resolve_case_param(&lk, &ep.param_name, &ep.unit) } else { None })
            .unwrap_or(ep.value);
        if !val.is_finite() {
            return Err(format!(
                "assembly '{}': exposed parameter '{}' evaluated to non-finite value",
                asm.name, ep.name
            ));
        }
        active_params.insert(ep.name.clone(), val);
        part_overrides.entry(ep.part_id.clone()).or_default().insert(ep.param_name.clone(), val);
    }

    // Also pick up any part-level parameters driven by `CaseSetup` even if not explicitly
    // duplicated into `asm.exposed_params`.
    for part in &asm.parts {
        for (pname, pdef) in &part.parameters {
            let already_set = part_overrides.get(&part.id).is_some_and(|m| m.contains_key(pname));
            if already_set {
                continue;
            }
            let scoped = format!("{}_{}", part.id, pname);
            let found =
                resolve_case_param(&lk, &scoped, &pdef.unit).or_else(|| resolve_case_param(&lk, pname, &pdef.unit));
            if let Some(val) = found
                && val.is_finite()
            {
                active_params.entry(pname.clone()).or_insert(val);
                part_overrides.entry(part.id.clone()).or_default().insert(pname.clone(), val);
            }
        }
    }

    // 2. Rebuild each part (SolidCraft B-rep when solidcraft_json is present and any parameter
    //    differs from its default or a part has no cached mesh, otherwise through `PartEvalCache`).
    let mut solids: BTreeMap<String, omp_cad::EvaluatedSolid> = BTreeMap::new();
    let empty_overrides = BTreeMap::new();
    let any_param_changed = asm
        .exposed_params
        .iter()
        .any(|ep| active_params.get(&ep.name).is_some_and(|&v| (v - ep.value).abs() > 1e-12))
        || asm.parts.iter().any(|part| {
            part_overrides.get(&part.id).is_some_and(|ov| {
                ov.iter().any(|(k, &v)| part.parameters.get(k).is_none_or(|p| (p.value - v).abs() > 1e-12))
            })
        });
    let need_sc_rebuild =
        asm.solidcraft_json.is_some() && (any_param_changed || asm.parts.iter().any(|p| !p.has_mesh()));
    if need_sc_rebuild
        && let Ok(sc) = crate::geom::solidcraft_bridge::evaluate_solidcraft_assembly_for_case(asm, &active_params)
    {
        for part in &asm.parts {
            let sc_mesh = sc.instances.get(&part.id).or_else(|| sc.instances.get(&part.name)).or_else(|| {
                asm.instances
                    .iter()
                    .find(|inst| inst.part_id == part.id)
                    .and_then(|inst| sc.instances.get(&inst.id).or_else(|| sc.instances.get(&inst.name)))
            });
            if let Some(pm) = sc_mesh
                && !pm.verts.is_empty()
                && !pm.tris.is_empty()
            {
                solids.insert(part.id.clone(), preview_mesh_to_evaluated_solid(pm));
            }
        }
    }
    for part in &asm.parts {
        if solids.contains_key(&part.id) {
            continue;
        }
        let ov = part_overrides.get(&part.id).unwrap_or(&empty_overrides);
        let solid = cache.eval_cached(part, ov)?.as_ref().clone();
        solids.insert(part.id.clone(), solid);
    }

    // 3. Resolve E1 material densities and compute exact local + world mass/inertia per instance.
    let ref_state = MaterialState::default(); // 293.15 K
    let mut instances = Vec::with_capacity(asm.instances.len());
    let mut total_mass = 0.0_f64;
    let mut weighted_com = [0.0_f64; 3];

    for inst in &asm.instances {
        let part = asm.part(&inst.part_id).ok_or_else(|| {
            format!("assembly '{}': instance '{}' references unknown part_id '{}'", asm.name, inst.id, inst.part_id)
        })?;
        let solid = solids.get(&inst.part_id).ok_or_else(|| {
            format!("assembly '{}': missing evaluated solid for part_id '{}'", asm.name, inst.part_id)
        })?;

        let material_id = inst.material_override.clone().or_else(|| part.material_id.clone());
        let density = resolve_density(materials, material_id.as_deref(), &ref_state);

        let local_mass_props = omp_cad::compute_mass_props(solid, density);
        let world_com = inst.transform.transform_point(local_mass_props.com);
        let r = quat_to_mat3(inst.transform.quat);
        let world_inertia_com = rotate_inertia_tensor(r, inertia_sym6_to_mat3(local_mass_props.inertia_com));
        let world_mass_props = omp_cad::MassProps {
            volume: local_mass_props.volume,
            surface_area: local_mass_props.surface_area,
            mass: local_mass_props.mass,
            com: world_com,
            inertia_com: inertia_mat3_to_sym6(world_inertia_com),
            is_watertight: local_mass_props.is_watertight,
        };

        if inst.physics_role != omp_cad::PhysicsRole::Ignore && local_mass_props.mass > 0.0 {
            total_mass += local_mass_props.mass;
            weighted_com[0] += local_mass_props.mass * world_com[0];
            weighted_com[1] += local_mass_props.mass * world_com[1];
            weighted_com[2] += local_mass_props.mass * world_com[2];
        }

        instances.push(EvaluatedInstance {
            instance_id: inst.id.clone(),
            name: inst.name.clone(),
            part_id: inst.part_id.clone(),
            transform: inst.transform,
            fixed: inst.fixed,
            physics_role: inst.physics_role,
            material_id,
            density,
            local_mass_props,
            world_com,
            world_inertia_com,
            world_mass_props,
        });
    }

    let total_com = if total_mass > 1e-30 {
        [weighted_com[0] / total_mass, weighted_com[1] / total_mass, weighted_com[2] / total_mass]
    } else {
        [0.0; 3]
    };

    Ok(EvaluatedAssembly {
        assembly_name: asm.name.clone(),
        case_index: case,
        active_params,
        solids,
        instances,
        total_mass,
        total_com,
    })
}

// =========================================================================
// 3. Unified E1 Material Assignment Sync
// =========================================================================

/// Diagnostic report returned by [`assign_material_to_assembly_part`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MaterialAssignReport {
    /// Canonical `MaterialDef::id` assigned.
    pub material_id: String,
    /// True if the material was auto-imported from the material library (`library_materials()`: the built-in
    /// presets and the installed material packages) into `project.materials`.
    pub imported_to_project: bool,
    /// Number of `CadPart` definitions updated in the target assembly.
    pub parts_updated: usize,
    /// Number of `PartInstance` material overrides updated in the target assembly.
    pub instances_updated: usize,
    /// IDs of linked `Component`s in `project.components` whose parameters were synchronized.
    pub components_updated: Vec<u32>,
}

/// Assigns an `E1` [`MaterialDef`] (auto-importing from the material library,
/// [`materials::library_materials`], into `project.materials` if not yet present; a material of an installed
/// package brings the tables it refers to into `project.tables`) onto a `CadPart` or `PartInstance` inside
/// `project.assemblies[assembly_index]`, and synchronizes all already-linked [`Component`]s in
/// `project.components` via [`materials::apply_material_to_component_params`] (including exact
/// recalculated rigid-body mass/inertia and thermal-mass values).
pub fn assign_material_to_assembly_part(
    project: &mut Project,
    assembly_index: usize,
    part_or_instance_id: &str,
    material_id_or_name: &str,
) -> Result<MaterialAssignReport, String> {
    let mat = materials::find_material(&project.materials, material_id_or_name)
        .ok_or_else(|| format!("material '{material_id_or_name}' not found in project or built-in library"))?;

    let imported_to_project = materials::adopt_library_material(&mut project.materials, &mut project.tables, &mat);

    let n_asm = project.assemblies.len();
    let asm = project
        .assemblies
        .get_mut(assembly_index)
        .ok_or_else(|| format!("assembly index {assembly_index} out of range (project has {n_asm} assemblies)",))?;

    let mut parts_updated = 0usize;
    let mut instances_updated = 0usize;
    let mut affected_instance_ids: HashSet<String> = HashSet::new();
    let mut affected_instance_names: HashSet<String> = HashSet::new();
    let mut affected_part_ids: HashSet<String> = HashSet::new();

    for part in &mut asm.parts {
        if part.id == part_or_instance_id {
            part.material_id = Some(mat.id.clone());
            parts_updated += 1;
            affected_part_ids.insert(part.id.clone());
        }
    }

    for inst in &mut asm.instances {
        if inst.id == part_or_instance_id {
            inst.material_override = Some(mat.id.clone());
            instances_updated += 1;
            affected_instance_ids.insert(inst.id.clone());
            affected_instance_names.insert(inst.name.clone());
        } else if affected_part_ids.contains(&inst.part_id) && inst.material_override.is_none() {
            affected_instance_ids.insert(inst.id.clone());
            affected_instance_names.insert(inst.name.clone());
        }
    }

    if parts_updated == 0 && instances_updated == 0 {
        return Err(format!("no part or instance '{part_or_instance_id}' found in assembly '{}'", asm.name));
    }

    // Re-evaluate affected mass properties so linked `body` and `th_mass` components get exact
    // updated mass and inertia tensors for the new material density.
    let asm_snapshot = project.assemblies[assembly_index].clone();
    let mut eval_cache = omp_cad::PartEvalCache::new();
    let eval_opt =
        evaluate_assembly_for_case(&asm_snapshot, &project.cases, 0, &project.materials, &mut eval_cache).ok();

    let ref_state = MaterialState::default();
    let tables_snapshot = project.tables.clone();
    let mut components_updated = Vec::new();
    let mut updated_geom_assets: Vec<u32> = Vec::new();

    for comp in &mut project.components {
        let linked_inst_id = parse_cad_note_field(&comp.note, "instance");
        let linked_part_id = parse_cad_note_field(&comp.note, "part");

        let is_linked = linked_inst_id.as_deref().is_some_and(|id| affected_instance_ids.contains(id))
            || (linked_inst_id.is_none()
                && linked_part_id.as_deref().is_some_and(|pid| affected_part_ids.contains(pid)))
            || affected_instance_ids.contains(&comp.name)
            || affected_instance_names.contains(&comp.name);

        if !is_linked {
            continue;
        }

        materials::apply_material_to_component_params(&mat, &ref_state, &tables_snapshot, &comp.kind, &mut comp.params);

        let matched_eval = eval_opt.as_ref().and_then(|ev| {
            linked_inst_id
                .as_deref()
                .and_then(|id| ev.instance(id))
                .or_else(|| ev.instances.iter().find(|i| i.instance_id == comp.name || i.name == comp.name))
        });

        if let Some(ev_inst) = matched_eval {
            let mp = &ev_inst.local_mass_props;
            match comp.kind.as_str() {
                "body" => {
                    comp.params.insert("density".into(), Value::Num(ev_inst.density));
                    if mp.mass > 0.0 && mp.mass.is_finite() {
                        comp.params.insert("mass".into(), Value::Num(mp.mass));
                        comp.params.insert("com".into(), Value::Vec3(mp.com));
                        comp.params.insert(
                            "inertia".into(),
                            Value::Vec3([mp.inertia_com[0], mp.inertia_com[1], mp.inertia_com[2]]),
                        );
                        comp.params.insert(
                            "inertia_xy".into(),
                            Value::Vec3([mp.inertia_com[3], mp.inertia_com[4], mp.inertia_com[5]]),
                        );
                    }
                }
                "th_mass" => {
                    if mp.mass > 0.0 && mp.mass.is_finite() {
                        comp.params.insert("mode".into(), Value::Choice("Mass × specific heat".into()));
                        comp.params.insert("m".into(), Value::Num(mp.mass));
                    }
                }
                _ => {}
            }
        }

        // Refresh embedded material provenance tag if present.
        if let Some(inst_id) = linked_inst_id
            && let Some(part_id) = linked_part_id
        {
            comp.note = format_cad_note(&part_id, &inst_id, Some(&mat.id));
        }

        if let Some(gr) = &comp.geom {
            updated_geom_assets.push(gr.asset_id);
        }
        components_updated.push(comp.id);
    }

    // Update region material metadata on bound GeometryAssets (if not already overridden by another region).
    for aid in updated_geom_assets {
        if let Some(asset) = project.geometry_mut(aid)
            && asset.regions.len() <= 1
        {
            asset.regions = vec![RegionTag {
                name: mat.id.clone(),
                color: Some([mat.color[0], mat.color[1], mat.color[2]]),
                note: format!("Assigned material '{}'", mat.name),
            }];
            for feat in &mut asset.features {
                feat.region = Some(mat.id.clone());
            }
        }
    }

    Ok(MaterialAssignReport {
        material_id: mat.id,
        imported_to_project,
        parts_updated,
        instances_updated,
        components_updated,
    })
}

// =========================================================================
// 4. One-Click & MCP "Convert to OMP Model" Generator
// =========================================================================

/// Configuration options for [`convert_assembly_to_project`].
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertOptions {
    /// Emit an explicit `ground` reference frame component (wired to joints with `part_a == None`).
    pub include_ground: bool,
    /// Honor `PhysicsRole::FeSolid` and `PhysicsRole::FeShell` (when false, emit rigid `body` instead).
    pub use_fe_for_tagged: bool,
    /// Horizontal component spacing on the 2D schematic canvas (canvas units).
    pub layout_spacing_x: f32,
    /// Vertical row spacing on the 2D schematic canvas (canvas units).
    pub layout_spacing_y: f32,
    /// Copy exposed CAD parameters into `project.cases.params` so Case Setup sweeps drive CAD geometry.
    pub expose_case_params: bool,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            include_ground: true,
            use_fe_for_tagged: true,
            layout_spacing_x: 160.0,
            layout_spacing_y: 120.0,
            expose_case_params: true,
        }
    }
}

/// Complete output and diagnostics produced by [`convert_assembly_to_project`].
#[derive(Clone, Debug)]
pub struct ConvertModelReport {
    pub project: Project,
    pub migration: omp_cad::MateMigrationReport,
    pub interference: Vec<omp_cad::InterferencePair>,
    pub bodies_created: usize,
    pub joints_created: usize,
    pub motors_created: usize,
    pub notes: Vec<String>,
    /// The joints that the model does not have, and why (also in `notes`).
    pub skipped: Vec<String>,
}

/// Converts a parametric [`omp_cad::AssemblyAsset`] into a complete, validated OMP [`Project`].
///
/// Pipeline:
/// 1. Imports all referenced `E1` [`MaterialDef`]s into `project.materials` and copies `asm` into
///    `project.assemblies`.
/// 2. Copies exposed CAD parameters into `project.cases.params` (`CaseParam`) when
///    `opts.expose_case_params` is enabled.
/// 3. Evaluates all parts & exact `MassProps` via [`evaluate_assembly_for_case`] and runs
///    broad-/narrow-phase Möller interference detection (`omp_cad::measure_interference`).
/// 4. Orders part instances along the kinematic tree and emits `body`, `fe_solid`, `fe_shell`
///    (auto-running `omp_cad::prep::extract_midsurface`), `th_mass`, or `cfd_body` (+ enclosing
///    `cfd_domain`) with bound `GeometryAsset`s and exact `E1` material properties.
/// 5. Runs `omp_cad::migrate_joints` across all 17 OMP/Chrono joint families plus optional
///    `motor_rot` / `motor_lin` actuators, wiring all connections cleanly on a non-overlapping
///    orthogonal 2D schematic grid.
pub fn convert_assembly_to_project(
    asm: &omp_cad::AssemblyAsset,
    materials: &[MaterialDef],
    opts: &ConvertOptions,
) -> Result<ConvertModelReport, String> {
    let mut project = Project::default();
    project.name = if asm.name.trim().is_empty() { "CAD Assembly".into() } else { asm.name.clone() };
    project.description = format!(
        "Generated from parametric CAD assembly '{}' ({} parts, {} instances, {} joints).",
        asm.name,
        asm.parts.len(),
        asm.instances.len(),
        asm.joints.len()
    );

    // 1. Copy assembly and referenced E1 materials into the generated project.
    project.assemblies.push(asm.clone());

    let mut referenced_mat_ids: Vec<String> = Vec::new();
    for p in &asm.parts {
        if let Some(mid) = &p.material_id {
            referenced_mat_ids.push(mid.clone());
        }
    }
    for inst in &asm.instances {
        if let Some(mid) = &inst.material_override {
            referenced_mat_ids.push(mid.clone());
        }
    }
    for mid in referenced_mat_ids {
        if let Some(mat) = materials::find_material(materials, &mid) {
            // a material of an installed package brings the tables it refers to
            materials::adopt_library_material(&mut project.materials, &mut project.tables, &mat);
        }
    }

    // 2. Expose CAD parameters into `project.cases.params` for sweeps, optimization & live runs.
    if opts.expose_case_params {
        for ep in &asm.exposed_params {
            if !project.cases.has_param(&ep.name) {
                project.cases.params.push(CaseParam {
                    name: ep.name.clone(),
                    unit: ep.unit.clone(),
                    description: format!("CAD parameter '{}.{}'", ep.part_id, ep.param_name),
                    values: vec![ep.value; project.cases.cases.len().max(1)],
                });
            }
        }
    }

    // 3. Evaluate all parts via parameter-hash cache, measure interference, and migrate joints.
    let mut cache = omp_cad::PartEvalCache::new();
    let eval_asm = evaluate_assembly_for_case(asm, &project.cases, 0, &project.materials, &mut cache)?;
    let interference = omp_cad::measure_interference(asm, &eval_asm.solids);
    let migration = omp_cad::migrate_joints(asm);

    let mut notes: Vec<String> = Vec::new();
    let spacing_x = opts.layout_spacing_x.max(96.0);
    let spacing_y = opts.layout_spacing_y.max(84.0);

    // 4. Optional ground component on the far left of the top row.
    let has_ground_joint =
        asm.joints.iter().any(|j| j.part_a.is_none() && !matches!(j.kind, omp_cad::JointKind::Mimic { .. }));
    let ground_id = if opts.include_ground || has_ground_joint {
        let gid = project.add("ground", [0.0, 0.0]);
        project.rename(gid, "Ground");
        Some(gid)
    } else {
        None
    };

    // Order instances by kinematic BFS from fixed/ground bodies so connected bodies sit adjacent.
    let ordered_indices = kinematic_instance_order(asm);

    // Track created mechanical / physics components per `instance_id`:
    // `(comp_id, x_pos, is_mech, default_mech_iface_name, fallback_ifaces)`.
    struct EmittedInst {
        comp_id: u32,
        x_pos: f32,
        is_mech: bool,
        mech_iface: String,
        /// Optional `(interface_name, world_centroid)` table for FE solids to pick nearest face per joint.
        face_anchors: Vec<(String, [f64; 3])>,
    }
    let mut inst_map: HashMap<String, EmittedInst> = HashMap::new();
    let mut cfd_body_ids: Vec<(u32, f32, ([f64; 3], [f64; 3]))> = Vec::new();
    let mut bodies_created = 0usize;
    let ref_state = MaterialState::default();
    let tables_empty = Vec::new();
    let mut col_idx = if ground_id.is_some() { 1usize } else { 0usize };

    for idx in ordered_indices {
        let inst = &asm.instances[idx];
        let ev = &eval_asm.instances[idx];
        if inst.physics_role == omp_cad::PhysicsRole::Ignore {
            notes.push(format!("Skipped instance '{}' (PhysicsRole::Ignore).", inst.id));
            continue;
        }
        let part = asm
            .part(&inst.part_id)
            .ok_or_else(|| format!("instance '{}' references missing part '{}'", inst.id, inst.part_id))?;
        let solid = eval_asm
            .solids
            .get(&inst.part_id)
            .ok_or_else(|| format!("missing evaluated solid for part '{}'", inst.part_id))?;

        let mat_def = ev.material_id.as_deref().and_then(|mid| materials::find_material(&project.materials, mid));

        let eff_role = match inst.physics_role {
            omp_cad::PhysicsRole::FeSolid | omp_cad::PhysicsRole::FeShell if !opts.use_fe_for_tagged => {
                omp_cad::PhysicsRole::RigidBody
            }
            other => other,
        };

        let x_pos = (col_idx as f32) * spacing_x;
        let pos_2d = [x_pos, 0.0];
        col_idx += 1;

        let comp_name =
            unique_component_name(&project, if inst.name.trim().is_empty() { &inst.id } else { &inst.name });
        let note_tag = format_cad_note(&inst.part_id, &inst.id, ev.material_id.as_deref());
        let inst_link = crate::model::CadLink {
            assembly_id: asm.name.clone(),
            instance_id: Some(inst.id.clone()),
            joint_id: None,
            sync_mesh: true,
            sync_mass: true,
            sync_frames: true,
        };

        match eff_role {
            omp_cad::PhysicsRole::RigidBody => {
                let cid = project.add("body", pos_2d);
                project.rename(cid, &comp_name);

                let mut asset = solid_to_geometry_asset(part, solid, ev.material_id.as_deref());
                asset.cad_link = Some(inst_link.clone());
                replace_component_geometry(&mut project, cid, asset);

                if let Some(comp) = project.comp_mut(cid) {
                    comp.note = note_tag;
                    comp.cad_link = Some(inst_link);
                    comp.material = mat_def.as_ref().map(|m| m.id.clone()).or_else(|| ev.material_id.clone());
                    if let Some(mat) = &mat_def {
                        materials::apply_material_to_component_params(
                            mat,
                            &ref_state,
                            &tables_empty,
                            "body",
                            &mut comp.params,
                        );
                    }
                    comp.params.insert("density".into(), Value::Num(ev.density));

                    let mp = &ev.local_mass_props;
                    let (mass, com, inertia_diag, inertia_xy) = if mp.mass > 0.0 && mp.mass.is_finite() {
                        (
                            mp.mass,
                            mp.com,
                            [
                                mp.inertia_com[0].max(1e-12),
                                mp.inertia_com[1].max(1e-12),
                                mp.inertia_com[2].max(1e-12),
                            ],
                            [mp.inertia_com[3], mp.inertia_com[4], mp.inertia_com[5]],
                        )
                    } else {
                        notes.push(format!(
                            "Instance '{}' had zero/degenerate volume; applied minimal fallback mass (1e-3 kg).",
                            inst.id
                        ));
                        (1e-3, [0.0; 3], [1e-6, 1e-6, 1e-6], [0.0; 3])
                    };

                    comp.params.insert("mass_mode".into(), Value::Choice("Given mass, COM and inertia".into()));
                    comp.params.insert("mass".into(), Value::Num(mass));
                    comp.params.insert("com".into(), Value::Vec3(com));
                    comp.params.insert("inertia".into(), Value::Vec3(inertia_diag));
                    comp.params.insert("inertia_xy".into(), Value::Vec3(inertia_xy));
                    comp.params.insert("pos".into(), Value::Vec3(inst.transform.pos));

                    let rpy = inst.transform.to_rpy();
                    comp.params.insert(
                        "rot".into(),
                        Value::Vec3([rpy[0].to_degrees(), rpy[1].to_degrees(), rpy[2].to_degrees()]),
                    );
                    comp.params.insert("fixed".into(), Value::Bool(inst.fixed));
                }

                inst_map.insert(
                    inst.id.clone(),
                    EmittedInst {
                        comp_id: cid,
                        x_pos,
                        is_mech: true,
                        mech_iface: "frame".into(),
                        face_anchors: Vec::new(),
                    },
                );
                bodies_created += 1;
            }
            omp_cad::PhysicsRole::FeSolid => {
                let cid = project.add("fe_solid", pos_2d);
                project.rename(cid, &comp_name);

                // FE solids carry world coordinates directly inside their bound GeometryAsset.
                let world_solid = transform_evaluated_solid(solid, &inst.transform);
                let mut asset = solid_to_geometry_asset(part, &world_solid, ev.material_id.as_deref());
                asset.cad_link = Some(inst_link.clone());
                let face_anchors: Vec<(String, [f64; 3])> = asset
                    .interfaces
                    .iter()
                    .filter_map(|iface| {
                        iface.selectors.iter().find_map(|s| match s {
                            GeomSelector::CadFace { face, .. } => {
                                world_solid.faces.get(*face as usize).map(|f| (iface.name.clone(), f.centroid))
                            }
                            _ => None,
                        })
                    })
                    .collect();
                let first_iface = asset.interfaces.first().map(|i| i.name.clone()).unwrap_or_default();
                replace_component_geometry(&mut project, cid, asset);

                if let Some(comp) = project.comp_mut(cid) {
                    comp.note = note_tag;
                    comp.cad_link = Some(inst_link);
                    comp.material = mat_def.as_ref().map(|m| m.id.clone()).or_else(|| ev.material_id.clone());
                    if let Some(mat) = &mat_def {
                        materials::apply_material_to_component_params(
                            mat,
                            &ref_state,
                            &tables_empty,
                            "fe_solid",
                            &mut comp.params,
                        );
                    } else {
                        comp.params.insert("rho".into(), Value::Num(ev.density));
                    }
                }

                inst_map.insert(
                    inst.id.clone(),
                    EmittedInst {
                        comp_id: cid,
                        x_pos,
                        is_mech: !first_iface.is_empty(),
                        mech_iface: first_iface,
                        face_anchors,
                    },
                );
                bodies_created += 1;
            }
            omp_cad::PhysicsRole::FeShell => {
                let cid = project.add("fe_shell", pos_2d);
                project.rename(cid, &comp_name);

                let world_solid = transform_evaluated_solid(solid, &inst.transform);
                let ext = [
                    (world_solid.bbox.1[0] - world_solid.bbox.0[0]).abs(),
                    (world_solid.bbox.1[1] - world_solid.bbox.0[1]).abs(),
                    (world_solid.bbox.1[2] - world_solid.bbox.0[2]).abs(),
                ];
                let min_ext = ext[0].min(ext[1]).min(ext[2]);
                let max_t = (min_ext * 1.15).max(0.05);

                let (mut asset, shell_t) = match omp_cad::prep::extract_midsurface(&world_solid, max_t) {
                    Ok(mid) => {
                        notes.push(format!(
                            "Extracted midsurface for FeShell '{}' ({} face pair(s), mean thickness {:.4} m).",
                            inst.id, mid.pair_count, mid.mean_thickness
                        ));
                        let t = mid.mean_thickness.max(1e-4);
                        (midsurface_to_geometry_asset(part, &mid, ev.material_id.as_deref()), t)
                    }
                    Err(err) => {
                        notes.push(format!(
                            "Midsurface extraction fallback for FeShell '{}' ({err}); using outer surface shell mesh (t = 0.005 m).",
                            inst.id
                        ));
                        let fallback_normals: Vec<[f64; 3]> = world_solid
                            .tris
                            .iter()
                            .map(|&[a, b, c]| {
                                let p0 = world_solid.verts[a as usize];
                                let p1 = world_solid.verts[b as usize];
                                let p2 = world_solid.verts[c as usize];
                                omp_cad::norm3(omp_cad::cross3(omp_cad::sub3(p1, p0), omp_cad::sub3(p2, p0)))
                            })
                            .collect();
                        let fallback_mid = omp_cad::MidsurfaceResult {
                            verts: world_solid.verts.clone(),
                            tris: world_solid.tris.clone(),
                            normals: fallback_normals,
                            thickness_per_tri: vec![0.005; world_solid.tris.len()],
                            mean_thickness: 0.005,
                            pair_count: 0,
                        };
                        (midsurface_to_geometry_asset(part, &fallback_mid, ev.material_id.as_deref()), 0.005)
                    }
                };

                let first_iface = asset.interfaces.first().map(|i| i.name.clone()).unwrap_or_default();
                asset.cad_link = Some(inst_link.clone());
                replace_component_geometry(&mut project, cid, asset);

                if let Some(comp) = project.comp_mut(cid) {
                    comp.note = note_tag;
                    comp.cad_link = Some(inst_link);
                    comp.material = mat_def.as_ref().map(|m| m.id.clone()).or_else(|| ev.material_id.clone());
                    // Match triangle midsurface mesh with triangular shell element.
                    comp.params.insert("element".into(), Value::Choice("BST thin shell (triangle)".into()));
                    comp.params.insert("t".into(), Value::Num(shell_t));
                    if let Some(mat) = &mat_def {
                        materials::apply_material_to_component_params(
                            mat,
                            &ref_state,
                            &tables_empty,
                            "fe_shell",
                            &mut comp.params,
                        );
                    } else {
                        comp.params.insert("rho".into(), Value::Num(ev.density));
                    }
                }

                inst_map.insert(
                    inst.id.clone(),
                    EmittedInst {
                        comp_id: cid,
                        x_pos,
                        is_mech: !first_iface.is_empty(),
                        mech_iface: first_iface,
                        face_anchors: Vec::new(),
                    },
                );
                bodies_created += 1;
            }
            omp_cad::PhysicsRole::ThermalSolid => {
                let cid = project.add("th_mass", pos_2d);
                project.rename(cid, &comp_name);

                if let Some(comp) = project.comp_mut(cid) {
                    comp.note = note_tag;
                    comp.cad_link = Some(inst_link);
                    comp.material = mat_def.as_ref().map(|m| m.id.clone()).or_else(|| ev.material_id.clone());
                    comp.params.insert("mode".into(), Value::Choice("Mass × specific heat".into()));
                    comp.params.insert("m".into(), Value::Num(ev.local_mass_props.mass.max(1e-6)));
                    if let Some(mat) = &mat_def {
                        materials::apply_material_to_component_params(
                            mat,
                            &ref_state,
                            &tables_empty,
                            "th_mass",
                            &mut comp.params,
                        );
                    }
                }

                inst_map.insert(
                    inst.id.clone(),
                    EmittedInst {
                        comp_id: cid,
                        x_pos,
                        is_mech: false,
                        mech_iface: String::new(),
                        face_anchors: Vec::new(),
                    },
                );
                bodies_created += 1;
            }
            omp_cad::PhysicsRole::CfdSolid | omp_cad::PhysicsRole::CfdFluid => {
                let cid = project.add("cfd_body", pos_2d);
                project.rename(cid, &comp_name);

                let world_solid = transform_evaluated_solid(solid, &inst.transform);
                let mut asset = solid_to_geometry_asset(part, &world_solid, ev.material_id.as_deref());
                asset.cad_link = Some(inst_link.clone());
                replace_component_geometry(&mut project, cid, asset);

                if let Some(comp) = project.comp_mut(cid) {
                    comp.note = note_tag;
                    comp.cad_link = Some(inst_link);
                    comp.material = mat_def.as_ref().map(|m| m.id.clone()).or_else(|| ev.material_id.clone());
                    comp.params.insert("source".into(), Value::Choice("Geometry asset".into()));
                }

                cfd_body_ids.push((cid, x_pos, world_solid.bbox));
                inst_map.insert(
                    inst.id.clone(),
                    EmittedInst {
                        comp_id: cid,
                        x_pos,
                        is_mech: false,
                        mech_iface: String::new(),
                        face_anchors: Vec::new(),
                    },
                );
                bodies_created += 1;
            }
            omp_cad::PhysicsRole::Ignore => unreachable!(),
        }
    }

    // Auto-create an enclosing 3D CFD Fluid Domain whenever `cfd_body` components were emitted
    // so the generated project satisfies `cfd::link::validate` with zero errors.
    if !cfd_body_ids.is_empty() {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut sum_x = 0.0_f32;
        for &(_, bx, (blo, bhi)) in &cfd_body_ids {
            sum_x += bx;
            for k in 0..3 {
                lo[k] = lo[k].min(blo[k]);
                hi[k] = hi[k].max(bhi[k]);
            }
        }
        let dom_x = sum_x / (cfd_body_ids.len() as f32);
        let dom_id = project.add("cfd_domain", [dom_x, -spacing_y]);
        project.rename(dom_id, "CFD-Domain");

        let center = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
        let span = [(hi[0] - lo[0]).max(0.1), (hi[1] - lo[1]).max(0.1), (hi[2] - lo[2]).max(0.1)];
        let dom_size = [span[0] * 3.0, span[1] * 3.0, span[2] * 3.0];
        let dom_asset = GeometryAsset {
            id: 1,
            name: "CFD Domain Box".into(),
            dim: GeomDim::D3,
            plane: crate::fe::Plane::default(),
            features: vec![GeomFeature {
                id: 1,
                name: "Domain Box".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Box { center: v3_num(center), size: v3_num(dom_size), rot_deg: v3_num([0.0; 3]) },
            }],
            regions: Vec::new(),
            interfaces: Vec::new(),
            mesh_spec: None,
            node_overrides: Vec::new(),
            next_feature_id: 2,
            cad_link: None,
            cad_source: None,
            persistent_face_names: Vec::new(),
            external_script: None,
        };
        replace_component_geometry(&mut project, dom_id, dom_asset);

        for &(cid, _, _) in &cfd_body_ids {
            project.connect_auto((cid, "domain"), (dom_id, "objects"));
        }
    }

    // 5. Emit all migrated OMP/Chrono joints and optional motors on clean rows below bodies.
    let mut joints_created = 0usize;
    let mut motors_created = 0usize;
    let mut occupied_joint_x: Vec<f32> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    let mut joint_comps: HashMap<String, u32> = HashMap::new();

    for (j_idx, (joint, mapping)) in asm.joints.iter().zip(migration.mappings.iter()).enumerate() {
        if matches!(joint.kind, omp_cad::JointKind::Mimic { .. }) {
            continue;
        }
        let Some(target_b) = inst_map.get(&joint.part_b) else {
            skipped.push(format!("Skipped joint '{}': target part_b '{}' was not emitted.", joint.name, joint.part_b));
            continue;
        };
        if !target_b.is_mech {
            skipped.push(format!(
                "Skipped joint '{}': part_b '{}' is not a mechanical component.",
                joint.name, joint.part_b
            ));
            continue;
        }

        let pick_iface = |inst_rec: &EmittedInst, pt: [f64; 3]| -> String {
            if inst_rec.face_anchors.is_empty() {
                return inst_rec.mech_iface.clone();
            }
            inst_rec
                .face_anchors
                .iter()
                .min_by(|a, b| {
                    let da = (a.1[0] - pt[0]).powi(2) + (a.1[1] - pt[1]).powi(2) + (a.1[2] - pt[2]).powi(2);
                    let db = (b.1[0] - pt[0]).powi(2) + (b.1[1] - pt[1]).powi(2) + (b.1[2] - pt[2]).powi(2);
                    da.total_cmp(&db)
                })
                .map(|(name, _)| name.clone())
                .unwrap_or_else(|| inst_rec.mech_iface.clone())
        };

        let target_a: Option<(u32, String, f32)> = match &joint.part_a {
            Some(pa_id) => {
                if pa_id == &joint.part_b {
                    skipped.push(format!("Skipped joint '{}': self-connection on '{}'.", joint.name, pa_id));
                    continue;
                }
                let Some(ea) = inst_map.get(pa_id) else {
                    skipped.push(format!("Skipped joint '{}': target part_a '{}' was not emitted.", joint.name, pa_id));
                    continue;
                };
                if !ea.is_mech {
                    skipped.push(format!(
                        "Skipped joint '{}': part_a '{}' is not a mechanical component.",
                        joint.name, pa_id
                    ));
                    continue;
                }
                Some((ea.comp_id, pick_iface(ea, joint.frame_origin), ea.x_pos))
            }
            None => ground_id.map(|gid| (gid, "frame".to_string(), 0.0)),
        };
        let target_b_iface = pick_iface(target_b, joint.frame_origin);

        let xa = target_a.as_ref().map_or(0.0, |t| t.2);
        let xb = target_b.x_pos;
        let ideal_x = 0.5 * (xa + xb);
        let jx = deconflict_x(ideal_x, &occupied_joint_x, spacing_x * 0.65);
        occupied_joint_x.push(jx);

        let j_pos = [jx, spacing_y];
        let j_cid = project.add(mapping.omp_kind, j_pos);
        let j_name =
            unique_component_name(&project, if joint.name.trim().is_empty() { &joint.id } else { &joint.name });
        project.rename(j_cid, &j_name);
        joint_comps.insert(joint.id.clone(), j_cid);

        let joint_link = crate::model::CadLink {
            assembly_id: asm.name.clone(),
            instance_id: None,
            joint_id: Some(joint.id.clone()),
            sync_mesh: false,
            sync_mass: false,
            sync_frames: true,
        };
        if let Some(comp) = project.comp_mut(j_cid) {
            comp.note = format!("Migrated from CAD mate '{}' ({})", joint.source_mate, joint.id);
            comp.cad_link = Some(joint_link.clone());
            apply_json_params(mapping.omp_kind, &mapping.params, &mut comp.params);
        }

        let (iface_a, iface_b) = joint_interface_names(mapping.omp_kind, joint.flipped);
        if let Some((aid, ref a_iface, _)) = target_a {
            project.connect_auto((j_cid, iface_a), (aid, a_iface));
        }
        project.connect_auto((j_cid, iface_b), (target_b.comp_id, &target_b_iface));
        joints_created += 1;

        // Optional paired motor (`motor_rot` / `motor_lin` with guide = "Free").
        if let (Some(motor_kind), Some(motor_params)) = (mapping.extra_motor_kind, &mapping.motor_params) {
            let m_pos = [jx, 2.0 * spacing_y];
            let m_cid = project.add(motor_kind, m_pos);
            let m_base = if joint.name.trim().is_empty() {
                format!("Motor-{}", j_idx + 1)
            } else {
                format!("{} motor", joint.name)
            };
            let m_name = unique_component_name(&project, &m_base);
            project.rename(m_cid, &m_name);

            if let Some(comp) = project.comp_mut(m_cid) {
                comp.note = format!("Actuator for CAD joint '{}'", joint.id);
                comp.cad_link = Some(joint_link);
                apply_json_params(motor_kind, motor_params, &mut comp.params);
            }

            // Library interface convention:
            // - `motor_rot`: `"rotor"` (moving B) relative to `"stator"` (base A / ground)
            // - `motor_lin`: `"slider"` (moving B) relative to `"guide"` (base A / ground)
            let (m_iface_a, m_iface_b) = motor_interface_names(motor_kind, joint.flipped);
            if let Some((aid, ref a_iface, _)) = target_a {
                project.connect_auto((m_cid, m_iface_a), (aid, a_iface));
            }
            project.connect_auto((m_cid, m_iface_b), (target_b.comp_id, &target_b_iface));
            motors_created += 1;
        }
    }

    // 6. Couplings between joints, which refer to them by name.
    for (joint, mapping) in asm.joints.iter().zip(&migration.mappings) {
        let omp_cad::JointKind::Mimic { master, slave, ratio } = &joint.kind else { continue };
        let made = |id: &str| joint_comps.get(id).copied().and_then(|c| project.comp(c).map(|c| (c.name.clone(), c.pos)));
        let (Some((m_name, m_pos)), Some((s_name, s_pos))) = (made(master), made(slave)) else {
            skipped.push(format!("Skipped '{}': one of its joints is not in the model.", joint.name));
            continue;
        };
        // stiff enough to follow within a fraction of a millisecond-scale time step, without shortening that step
        let inertia = |id: &str| -> f64 {
            let Some(j) = asm.joints.iter().find(|j| j.id == id) else { return f64::INFINITY };
            let of = |part: Option<&String>| -> f64 {
                let Some(k) = part.and_then(|p| asm.instances.iter().position(|i| &i.id == p && !i.fixed)) else {
                    return 0.0;
                };
                let ev = &eval_asm.instances[k];
                let mp = &ev.local_mass_props;
                let value = if j.kind == omp_cad::JointKind::Prismatic {
                    mp.mass
                } else {
                    let (u, i) = (j.axis, mp.inertia_com);
                    let r = crate::fe::geom::sub(ev.transform.transform_point(mp.com), j.frame_origin);
                    let arm = crate::fe::geom::norm(crate::fe::geom::cross(r, u));
                    (i[0] * u[0] * u[0] + i[1] * u[1] * u[1] + i[2] * u[2] * u[2])
                        + 2.0 * (i[3] * u[0] * u[1] + i[4] * u[0] * u[2] + i[5] * u[1] * u[2])
                        + mp.mass * arm * arm
                };
                if value > 0.0 { 1.0 / value } else { 0.0 }
            };
            let sum = of(j.part_a.as_ref()) + of(Some(&j.part_b));
            if sum > 0.0 { 1.0 / sum } else { f64::INFINITY }
        };
        let eff = 1.0 / (1.0 / inertia(slave) + ratio * ratio / inertia(master));
        let eff = if eff.is_finite() { eff } else { 1.0 };
        let pos = [0.5 * (m_pos[0] + s_pos[0]), m_pos[1].max(s_pos[1]) + 2.0 * spacing_y];
        let cid = project.add(mapping.omp_kind, pos);
        let name = unique_component_name(&project, &joint.name);
        project.rename(cid, &name);
        if let Some(comp) = project.comp_mut(cid) {
            comp.note = format!("Motion link of the CAD design ({})", joint.source_mate.trim_start_matches("solidcraft:"));
            comp.cad_link = Some(crate::model::CadLink {
                assembly_id: asm.name.clone(),
                instance_id: None,
                joint_id: Some(joint.id.clone()),
                sync_mesh: false,
                sync_mass: false,
                sync_frames: true,
            });
            apply_json_params(mapping.omp_kind, &mapping.params, &mut comp.params);
            comp.params.insert("master".into(), Value::Text(m_name));
            comp.params.insert("slave".into(), Value::Text(s_name));
            comp.params.insert("kp".into(), Value::Num(6.0e4 * eff));
            comp.params.insert("kd".into(), Value::Num(4.0e2 * eff));
        }
        joints_created += 1;
    }

    if !migration.warnings.is_empty() {
        notes.extend(migration.warnings.iter().cloned());
    }

    if asm.solidcraft_json.is_some() {
        let mut promote_log = Vec::new();
        crate::migrate::migrate_v4_to_v5(&mut project, &mut promote_log);
    }

    notes.extend(skipped.iter().cloned());
    Ok(ConvertModelReport {
        project,
        migration,
        interference,
        bodies_created,
        joints_created,
        motors_created,
        notes,
        skipped,
    })
}

// =========================================================================
// 5. Surgical Per-Case Parametric Assembly Regeneration & Caching
// =========================================================================

/// Diagnostic summary returned by [`sync_assemblies_for_case`].
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct AssemblySyncReport {
    pub assemblies_synced: usize,
    pub geometries_updated: usize,
    pub components_updated: usize,
    pub interference_count: usize,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug)]
struct SyncedJointFrame {
    id: String,
    name: String,
    origin_m: [f64; 3],
    axis: [f64; 3],
}

#[derive(Clone, Debug)]
enum CachedAssemblyEval {
    SolidCraft {
        instances: BTreeMap<String, PreviewMesh>,
        joints: Vec<SyncedJointFrame>,
        interference_count: usize,
        warnings: Vec<String>,
    },
    OmpCad {
        eval: EvaluatedAssembly,
        joints: Vec<SyncedJointFrame>,
        interference_count: usize,
        warnings: Vec<String>,
    },
}

const MAX_ASM_SYNC_CACHE: usize = 64;

struct BoundedAssemblyCache {
    order: VecDeque<u64>,
    map: HashMap<u64, CachedAssemblyEval>,
}

impl BoundedAssemblyCache {
    fn new() -> Self {
        Self { order: VecDeque::with_capacity(MAX_ASM_SYNC_CACHE), map: HashMap::with_capacity(MAX_ASM_SYNC_CACHE) }
    }

    fn get(&self, key: u64) -> Option<CachedAssemblyEval> {
        self.map.get(&key).cloned()
    }

    fn insert(&mut self, key: u64, val: CachedAssemblyEval) {
        if self.map.contains_key(&key) {
            self.map.insert(key, val);
            return;
        }
        if self.order.len() >= MAX_ASM_SYNC_CACHE
            && let Some(evict) = self.order.pop_front()
        {
            self.map.remove(&evict);
        }
        self.order.push_back(key);
        self.map.insert(key, val);
    }
}

fn assembly_sync_cache() -> &'static std::sync::Mutex<BoundedAssemblyCache> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<BoundedAssemblyCache>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(BoundedAssemblyCache::new()))
}

fn hash_assembly_sync_key(asm: &omp_cad::AssemblyAsset, overrides_si: &BTreeMap<String, f64>) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(asm.name.as_bytes());
    if let Some(ref sc) = asm.solidcraft_json {
        mix(b"solidcraft");
        mix(&(sc.len() as u64).to_le_bytes());
        mix(sc.as_bytes());
    } else {
        mix(b"ompcad");
        for p in &asm.parts {
            mix(&omp_cad::param_hash(p, &BTreeMap::new()).to_le_bytes());
        }
    }
    for (k, v) in overrides_si {
        mix(k.as_bytes());
        let norm_v = if *v == 0.0 { 0.0 } else { *v };
        mix(&norm_v.to_bits().to_le_bytes());
    }
    h
}

/// Converts a `CaseSetup` `ParamEnv` into an SI scalar map `name -> value_si`.
fn env_to_si_overrides(env: &super::ParamEnv) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for (name, (val, unit)) in env {
        let u = unit.trim();
        let val_si = if !u.is_empty()
            && let Ok(uv) = crate::units::parse_unit(u)
        {
            val * uv.factor + uv.offset
        } else {
            *val
        };
        if val_si.is_finite() {
            out.insert(name.clone(), val_si);
        }
    }
    out
}

/// Crate-internal wrapper for formatting a [`PreviewMesh`] as face-grouped Wavefront OBJ.
pub(crate) fn format_preview_mesh_obj(mesh: &PreviewMesh) -> String {
    format_preview_mesh_obj_with_face_groups(mesh)
}

/// Joins the points of `verts` that lie on each other: the points that are kept, and for each input point its number
/// among them. CAD triangulates every face on points of its own, which leaves a seam along each edge of a body.
fn weld(verts: &[[f64; 3]]) -> (Vec<[f64; 3]>, Vec<u32>) {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for v in verts {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    let size = (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f64::max);
    let tol = (size * 1e-7).max(1e-12);
    let cell = |v: &[f64; 3]| [0, 1, 2].map(|k| ((v[k] - lo[k]) / (2.0 * tol)).floor() as i64);
    let mut cells: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
    let mut kept: Vec<[f64; 3]> = Vec::new();
    let mut map = Vec::with_capacity(verts.len());
    for v in verts {
        let c = cell(v);
        let near = (0..27).find_map(|n| {
            let key = [c[0] + n % 3 - 1, c[1] + n / 3 % 3 - 1, c[2] + n / 9 - 1];
            cells.get(&key)?.iter().copied().find(|&i| {
                let w = kept[i as usize];
                (0..3).all(|k| (w[k] - v[k]).abs() <= tol)
            })
        });
        map.push(near.unwrap_or_else(|| {
            let i = kept.len() as u32;
            cells.entry(c).or_default().push(i);
            kept.push(*v);
            i
        }));
    }
    (kept, map)
}

/// Writes triangle `t` with the numbers of the welded points, unless welding left nothing of it.
fn write_face(obj: &mut String, t: [u32; 3], map: &[u32]) {
    use std::fmt::Write;
    let [a, b, c] = t.map(|i| map.get(i as usize).copied().unwrap_or(0) + 1);
    if a != b && b != c && c != a {
        let _ = writeln!(obj, "f {a} {b} {c}");
    }
}

/// Formats a [`PreviewMesh`] as Wavefront OBJ text with `g face_<fid>` groups ordered by
/// deterministic ascending `face_id` so downstream patch selectors preserve B-rep face IDs.
fn format_preview_mesh_obj_with_face_groups(mesh: &PreviewMesh) -> String {
    use std::fmt::Write;
    let mut obj = String::with_capacity(mesh.verts.len() * 44 + mesh.tris.len() * 28);
    let (verts, map) = weld(&mesh.verts);
    for v in &verts {
        let _ = writeln!(&mut obj, "v {:.15e} {:.15e} {:.15e}", v[0], v[1], v[2]);
    }
    if mesh.tris.is_empty() {
        return obj;
    }
    let has_faces = mesh.face_ids.len() == mesh.tris.len() && !mesh.face_ids.is_empty();
    if !has_faces {
        let _ = writeln!(&mut obj, "g face_0");
        for &[a, b, c] in &mesh.tris {
            write_face(&mut obj, [a, b, c], &map);
        }
        return obj;
    }
    let mut grouped: BTreeMap<u32, Vec<[u32; 3]>> = BTreeMap::new();
    for (&tri, &fid) in mesh.tris.iter().zip(mesh.face_ids.iter()) {
        grouped.entry(fid).or_default().push(tri);
    }
    for (fid, tris) in grouped {
        let _ = writeln!(&mut obj, "g face_{fid}");
        for [a, b, c] in tris {
            write_face(&mut obj, [a, b, c], &map);
        }
    }
    obj
}

fn transform_preview_mesh(mesh: &PreviewMesh, tf: &omp_cad::Transform3D) -> PreviewMesh {
    let mut out = mesh.clone();
    for v in &mut out.verts {
        *v = tf.transform_point(*v);
    }
    for p in &mut out.edge_pts {
        *p = tf.transform_point(*p);
    }
    for v in &mut out.vertices {
        *v = tf.transform_point(*v);
    }
    out
}

fn preview_mesh_to_evaluated_solid(mesh: &PreviewMesh) -> omp_cad::EvaluatedSolid {
    omp_cad::build_evaluated_solid(mesh.verts.clone(), mesh.tris.clone(), &mesh.face_ids, 1, "sc_face")
}

fn update_asset_surface_obj(asset: &mut GeometryAsset, file_hint: &str, obj_text: &str) -> bool {
    let new_src = ImportSource::from_embedded(file_hint, obj_text.as_bytes());
    for feat in &mut asset.features {
        match &mut feat.shape {
            GeomOp::SurfaceImport { src } | GeomOp::ShellMeshImport { src } => {
                *src = new_src;
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Surgically regenerates parametric CAD assemblies for `case_idx` and updates linked
/// [`GeometryAsset`] meshes (preserving face IDs and all user interfaces/regions/BCs),
/// linked rigid/thermal body mass properties (when `sync_mass == true`), and linked joint
/// frames (when `sync_frames == true`).
///
/// Evaluated assemblies are cached in a bounded LRU map keyed by `(assembly_id, param_vector)`
/// to eliminate redundant B-rep tessellation during parameter sweeps and optimization.
pub fn sync_assemblies_for_case(
    project: &mut crate::model::Project,
    case_idx: usize,
) -> Result<AssemblySyncReport, String> {
    let mut report = AssemblySyncReport::default();
    if project.assemblies.is_empty() && project.cad_documents.is_empty() {
        return Ok(report);
    }

    let env = super::eval::case_env(&project.cases, case_idx);
    let overrides_si = env_to_si_overrides(&env);

    // Determine which assemblies are referenced by CadLink or expose case parameters.
    let mut linked_asm_names: HashSet<String> = HashSet::new();
    for c in &project.components {
        if let Some(ref cl) = c.cad_link {
            linked_asm_names.insert(cl.assembly_id.clone());
        }
    }
    for g in &project.geometries {
        if let Some(ref cl) = g.cad_link {
            linked_asm_names.insert(cl.assembly_id.clone());
        }
    }

    // Track which GeometryAsset IDs are bound to world-space FE / CFD components (vs local-frame rigid bodies).
    let mut world_space_geom_ids: HashSet<u32> = HashSet::new();
    for c in &project.components {
        if matches!(c.kind.as_str(), "fe_solid" | "fe_shell" | "cfd_body")
            && let Some(ref gr) = c.geom
        {
            world_space_geom_ids.insert(gr.asset_id);
        }
    }

    let assemblies_snapshot = project.assemblies.clone();
    let materials_snapshot = project.materials.clone();
    let cases_snapshot = project.cases.clone();
    let ref_state = MaterialState::default();

    for asm in &assemblies_snapshot {
        let is_linked = linked_asm_names.contains(&asm.name);
        if !is_linked && asm.exposed_params.is_empty() {
            continue;
        }

        // Collect effective overrides vector relevant to this assembly for cache keying.
        let mut asm_overrides = overrides_si.clone();
        for ep in &asm.exposed_params {
            asm_overrides.entry(ep.name.clone()).or_insert(ep.value);
        }

        let cache_key = hash_assembly_sync_key(asm, &asm_overrides);
        let cached = assembly_sync_cache().lock().unwrap_or_else(|e| e.into_inner()).get(cache_key);

        let eval_entry = match cached {
            Some(hit) => hit,
            None => {
                let computed = if asm.solidcraft_json.is_some() {
                    let sc =
                        crate::geom::solidcraft_bridge::evaluate_solidcraft_assembly_for_case(asm, &asm_overrides)?;
                    let joints: Vec<SyncedJointFrame> = sc
                        .joints
                        .iter()
                        .filter(|j| !j.suppressed)
                        .map(|j| SyncedJointFrame {
                            id: format!("sc_joint_{}", j.id),
                            name: j.name.clone(),
                            origin_m: j.origin_m,
                            axis: j.axis,
                        })
                        .collect();

                    // Build solids map for interference check across SolidCraft instances.
                    let mut sc_solids: BTreeMap<String, omp_cad::EvaluatedSolid> = BTreeMap::new();
                    for inst in &asm.instances {
                        if let Some(pm) = sc
                            .instances
                            .get(&inst.id)
                            .or_else(|| sc.instances.get(&inst.part_id))
                            .or_else(|| sc.instances.get(&inst.name))
                        {
                            sc_solids
                                .entry(inst.part_id.clone())
                                .or_insert_with(|| preview_mesh_to_evaluated_solid(pm));
                        }
                    }
                    let pairs = omp_cad::measure_interference(asm, &sc_solids);
                    let mut warnings = Vec::new();
                    let mut interference_count = 0usize;
                    for pr in &pairs {
                        if pr.intersects {
                            interference_count += 1;
                            warnings.push(format!(
                                "assembly '{}': interference between '{}' and '{}' (penetration {:.4e} m)",
                                asm.name, pr.instance_a, pr.instance_b, pr.penetration_depth
                            ));
                        }
                    }

                    CachedAssemblyEval::SolidCraft { instances: sc.instances, joints, interference_count, warnings }
                } else {
                    let mut part_cache = omp_cad::PartEvalCache::new();
                    let ev = evaluate_assembly_for_case(
                        asm,
                        &cases_snapshot,
                        case_idx,
                        &materials_snapshot,
                        &mut part_cache,
                    )?;
                    let pairs = omp_cad::measure_interference(asm, &ev.solids);
                    let mut warnings = Vec::new();
                    let mut interference_count = 0usize;
                    for pr in &pairs {
                        if pr.intersects {
                            interference_count += 1;
                            warnings.push(format!(
                                "assembly '{}': interference between '{}' and '{}' (penetration {:.4e} m)",
                                asm.name, pr.instance_a, pr.instance_b, pr.penetration_depth
                            ));
                        }
                    }
                    let joints: Vec<SyncedJointFrame> = asm
                        .joints
                        .iter()
                        .map(|j| SyncedJointFrame {
                            id: j.id.clone(),
                            name: j.name.clone(),
                            origin_m: j.frame_origin,
                            axis: j.axis,
                        })
                        .collect();
                    CachedAssemblyEval::OmpCad { eval: ev, joints, interference_count, warnings }
                };
                assembly_sync_cache().lock().unwrap_or_else(|e| e.into_inner()).insert(cache_key, computed.clone());
                computed
            }
        };

        report.assemblies_synced += 1;
        match &eval_entry {
            CachedAssemblyEval::SolidCraft { interference_count, warnings, .. }
            | CachedAssemblyEval::OmpCad { interference_count, warnings, .. } => {
                report.interference_count += *interference_count;
                report.warnings.extend(warnings.iter().cloned());
            }
        }

        // 1. Surgically update linked GeometryAssets (mesh OBJ + preserved face IDs only).
        for asset in &mut project.geometries {
            let Some(link) = asset.cad_link.clone() else {
                continue;
            };
            if link.assembly_id != asm.name || !link.sync_mesh {
                continue;
            }
            let Some(ref inst_id) = link.instance_id else {
                continue;
            };
            let is_world = world_space_geom_ids.contains(&asset.id);
            let inst_tf = asm.instance(inst_id).map(|i| i.transform).unwrap_or_else(omp_cad::Transform3D::identity);

            match &eval_entry {
                CachedAssemblyEval::SolidCraft { instances, .. } => {
                    let inst_opt = asm.instance(inst_id);
                    let pm_opt = instances
                        .get(inst_id)
                        .or_else(|| inst_opt.and_then(|i| instances.get(&i.part_id)))
                        .or_else(|| inst_opt.and_then(|i| instances.get(&i.name)));
                    if let Some(pm) = pm_opt
                        && !pm.verts.is_empty()
                        && !pm.tris.is_empty()
                    {
                        let mesh = if is_world { transform_preview_mesh(pm, &inst_tf) } else { pm.clone() };
                        let obj = format_preview_mesh_obj_with_face_groups(&mesh);
                        let hint = format!("{}.obj", sanitize_ident(inst_id));
                        if update_asset_surface_obj(asset, &hint, &obj) {
                            report.geometries_updated += 1;
                        }
                    }
                }
                CachedAssemblyEval::OmpCad { eval, .. } => {
                    if let Some(ev_inst) = eval.instance(inst_id)
                        && let Some(solid) = eval.solids.get(&ev_inst.part_id)
                        && !solid.verts.is_empty()
                        && !solid.tris.is_empty()
                    {
                        let effective =
                            if is_world { transform_evaluated_solid(solid, &ev_inst.transform) } else { solid.clone() };
                        let obj = format_solid_obj_with_face_groups(&effective);
                        let hint = format!("{}.obj", sanitize_ident(&ev_inst.part_id));
                        if update_asset_surface_obj(asset, &hint, &obj) {
                            report.geometries_updated += 1;
                        }
                    }
                }
            }
        }

        // 2. Surgically update linked Components (mass/com/inertia when sync_mass, joint frames when sync_frames).
        let joints_ref: &[SyncedJointFrame] = match &eval_entry {
            CachedAssemblyEval::SolidCraft { joints, .. } | CachedAssemblyEval::OmpCad { joints, .. } => {
                joints.as_slice()
            }
        };

        for comp in &mut project.components {
            let Some(link) = comp.cad_link.clone() else {
                continue;
            };
            if link.assembly_id != asm.name {
                continue;
            }

            // Mass properties sync for linked body / thermal-mass components.
            if link.sync_mass
                && let Some(ref inst_id) = link.instance_id
            {
                let comp_density = match comp.params.get("density") {
                    Some(Value::Num(d)) if d.is_finite() && *d > 0.0 => Some(*d),
                    _ => {
                        comp.material.as_deref().map(|mid| resolve_density(&materials_snapshot, Some(mid), &ref_state))
                    }
                };

                let mass_bundle: Option<(f64, [f64; 3], [f64; 3], [f64; 3])> = match &eval_entry {
                    CachedAssemblyEval::SolidCraft { instances, .. } => {
                        let inst_opt = asm.instance(inst_id);
                        let pm_opt = instances
                            .get(inst_id)
                            .or_else(|| inst_opt.and_then(|i| instances.get(&i.part_id)))
                            .or_else(|| inst_opt.and_then(|i| instances.get(&i.name)));
                        pm_opt.and_then(|pm| {
                            if !(pm.props.volume.is_finite() && pm.props.volume > 0.0) {
                                return None;
                            }
                            let rho = comp_density.unwrap_or_else(|| {
                                let mat_id = inst_opt.and_then(|i| i.material_override.as_deref()).or_else(|| {
                                    inst_opt.and_then(|i| asm.part(&i.part_id)).and_then(|p| p.material_id.as_deref())
                                });
                                resolve_density(&materials_snapshot, mat_id, &ref_state)
                            });
                            let mass = rho * pm.props.volume;
                            let diag = [
                                (rho * pm.props.inertia[0]).max(1e-12),
                                (rho * pm.props.inertia[1]).max(1e-12),
                                (rho * pm.props.inertia[2]).max(1e-12),
                            ];
                            let off = [rho * pm.props.inertia[3], rho * pm.props.inertia[4], rho * pm.props.inertia[5]];
                            Some((mass, pm.props.centroid, diag, off))
                        })
                    }
                    CachedAssemblyEval::OmpCad { eval, .. } => eval.instance(inst_id).and_then(|ev_inst| {
                        let mp = &ev_inst.local_mass_props;
                        if !(mp.volume.is_finite() && mp.volume > 0.0) {
                            return None;
                        }
                        let scale_rho = comp_density.map(|d| d / ev_inst.density.max(1e-12)).unwrap_or(1.0);
                        let mass = mp.mass * scale_rho;
                        let diag = [
                            (mp.inertia_com[0] * scale_rho).max(1e-12),
                            (mp.inertia_com[1] * scale_rho).max(1e-12),
                            (mp.inertia_com[2] * scale_rho).max(1e-12),
                        ];
                        let off = [
                            mp.inertia_com[3] * scale_rho,
                            mp.inertia_com[4] * scale_rho,
                            mp.inertia_com[5] * scale_rho,
                        ];
                        Some((mass, mp.com, diag, off))
                    }),
                };

                if let Some((mass, com, inertia_diag, inertia_xy)) = mass_bundle {
                    match comp.kind.as_str() {
                        "body" => {
                            comp.params.insert("mass".into(), Value::Num(mass));
                            comp.params.insert("com".into(), Value::Vec3(com));
                            comp.params.insert("inertia".into(), Value::Vec3(inertia_diag));
                            comp.params.insert("inertia_xy".into(), Value::Vec3(inertia_xy));
                            report.components_updated += 1;
                        }
                        "th_mass" => {
                            comp.params.insert("m".into(), Value::Num(mass.max(1e-6)));
                            report.components_updated += 1;
                        }
                        _ => {}
                    }
                }
            }

            // Frame sync for linked joint and motor components.
            if link.sync_frames
                && let Some(ref jid) = link.joint_id
                && let Some(jf) = joints_ref.iter().find(|j| &j.id == jid || &j.name == jid)
            {
                let ax_len = (jf.axis[0] * jf.axis[0] + jf.axis[1] * jf.axis[1] + jf.axis[2] * jf.axis[2]).sqrt();
                let unit_ax = if ax_len > 1e-12 {
                    [jf.axis[0] / ax_len, jf.axis[1] / ax_len, jf.axis[2] / ax_len]
                } else {
                    [0.0, 0.0, 1.0]
                };
                match comp.kind.as_str() {
                    "rack_pinion" => {
                        comp.params.insert("pinion_pos".into(), Value::Vec3(jf.origin_m));
                        comp.params.insert("pinion_axis".into(), Value::Vec3(unit_ax));
                        report.components_updated += 1;
                    }
                    "gear_3d" => {
                        comp.params.insert("axis".into(), Value::Vec3(unit_ax));
                        report.components_updated += 1;
                    }
                    "fixed_joint" | "spherical" => {
                        comp.params.insert("pos".into(), Value::Vec3(jf.origin_m));
                        report.components_updated += 1;
                    }
                    _ => {
                        comp.params.insert("pos".into(), Value::Vec3(jf.origin_m));
                        if comp.params.contains_key("axis") {
                            comp.params.insert("axis".into(), Value::Vec3(unit_ax));
                        }
                        report.components_updated += 1;
                    }
                }
            }
        }
    }

    // 3. Auto-linked first-class CadDocument parametric rebuild for this case.
    if !project.cad_documents.is_empty() {
        // A case parameter without a unit that drives an angle is in degrees, as everywhere else in a geometry.
        let mut overrides_si = overrides_si;
        for (name, _, unit, _) in super::solidcraft_bridge::collect_cad_document_params(project) {
            if unit == "rad"
                && let Some((v, u)) = env.get(&name)
                && u.trim().is_empty()
            {
                overrides_si.insert(name, v.to_radians());
            }
        }
        sync_cad_documents_with_overrides(project, &overrides_si, &mut report)?;
    }

    Ok(report)
}

fn cad_doc_sync_cache() -> &'static std::sync::Mutex<BoundedCadDocCache> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<BoundedCadDocCache>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(BoundedCadDocCache::new()))
}

struct BoundedCadDocCache {
    order: VecDeque<u64>,
    map: HashMap<u64, super::solidcraft_bridge::EvaluatedCadDocument>,
}

impl BoundedCadDocCache {
    fn new() -> Self {
        Self { order: VecDeque::with_capacity(MAX_ASM_SYNC_CACHE), map: HashMap::with_capacity(MAX_ASM_SYNC_CACHE) }
    }

    fn get(&self, key: u64) -> Option<super::solidcraft_bridge::EvaluatedCadDocument> {
        self.map.get(&key).cloned()
    }

    fn insert(&mut self, key: u64, val: super::solidcraft_bridge::EvaluatedCadDocument) {
        if self.map.contains_key(&key) {
            self.map.insert(key, val);
            return;
        }
        if self.order.len() >= MAX_ASM_SYNC_CACHE
            && let Some(evict) = self.order.pop_front()
        {
            self.map.remove(&evict);
        }
        self.order.push_back(key);
        self.map.insert(key, val);
    }
}

fn hash_cad_doc_sync_key(doc: &super::CadDocument, overrides_si: &BTreeMap<String, f64>) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(doc.id.as_bytes());
    mix(&(doc.design_json.len() as u64).to_le_bytes());
    mix(doc.design_json.as_bytes());
    for (k, v) in overrides_si {
        mix(k.as_bytes());
        let norm_v = if *v == 0.0 { 0.0 } else { *v };
        mix(&norm_v.to_bits().to_le_bytes());
    }
    h
}

/// Attributes of joints and couplings that say where they are and how large.
const JOINT_FRAME_KEYS: &[&str] = &[
    "pos", "axis", "axis_b", "pa", "pb", "dir_x", "pos_a", "pos_b", "ra", "rb", "radius", "pinion_pos", "pinion_axis",
    "rack_dir", "pitch", "ratio",
];

/// Rebuilds any [`super::CadDocument`] in `project.cad_documents` whose named parameters match an
/// override in `overrides_si` (by bare name or `<doc_slug>.<param>`), updating its `cad_source`-
/// linked [`GeometryAsset`]s, bound rigid/thermal body mass properties, and linked joint frames.
pub(crate) fn sync_cad_documents_with_overrides(
    project: &mut crate::model::Project,
    overrides_si: &BTreeMap<String, f64>,
    report: &mut AssemblySyncReport,
) -> Result<(), String> {
    if project.cad_documents.is_empty() || overrides_si.is_empty() {
        return Ok(());
    }

    // in a run every interface counts as used: none may disappear between cases
    let all_interfaces: std::collections::BTreeSet<String> =
        project.geometries.iter().flat_map(|g| g.interfaces.iter().map(|i| i.name.clone())).collect();
    let doc_params = super::solidcraft_bridge::collect_cad_document_params(project);
    let docs_snapshot = project.cad_documents.clone();
    let materials_snapshot = project.materials.clone();
    let ref_state = MaterialState::default();

    for doc in &docs_snapshot {
        // Skip CadDocuments already synchronized via a legacy AssemblyAsset carrying the same JSON.
        if project
            .assemblies
            .iter()
            .any(|a| a.name == doc.name && a.solidcraft_json.as_deref() == Some(doc.design_json.as_str()))
        {
            continue;
        }
        let slug = super::solidcraft_bridge::cad_doc_slug(doc);
        let mut relevant: BTreeMap<String, f64> = BTreeMap::new();
        for (exposed, _, _, did) in &doc_params {
            if did != &doc.id {
                continue;
            }
            let bare = exposed.split_once('.').map_or(exposed.as_str(), |(_, p)| p);
            let scoped = format!("{slug}.{bare}");
            if let Some(&v) = overrides_si
                .get(&scoped)
                .or_else(|| overrides_si.get(exposed))
                .or_else(|| overrides_si.get(bare))
            {
                relevant.insert(scoped, v);
                relevant.insert(bare.to_string(), v);
            }
        }
        if relevant.is_empty() {
            continue;
        }

        let cache_key = hash_cad_doc_sync_key(doc, &relevant);
        let cached = cad_doc_sync_cache().lock().unwrap_or_else(|e| e.into_inner()).get(cache_key);
        let ev = match cached {
            Some(hit) => hit,
            None => {
                let built = super::solidcraft_bridge::evaluate_cad_document_for_case(doc, &relevant)?;
                cad_doc_sync_cache().lock().unwrap_or_else(|e| e.into_inner()).insert(cache_key, built.clone());
                built
            }
        };
        if ev.params_applied == 0 {
            continue;
        }

        report.assemblies_synced += 1;

        // 1. Surgically update all GeometryAssets linked to this CadDocument via `cad_source`.
        let mut asset_body_props: HashMap<u32, (f64, [f64; 3], [f64; 6], Option<String>)> = HashMap::new();
        for asset in &mut project.geometries {
            let Some(ref cs) = asset.cad_source else {
                continue;
            };
            if cs.doc_id != doc.id {
                continue;
            }
            let name = match &cs.target {
                super::CadSourceTarget::Body { name, .. } => name.clone(),
                super::CadSourceTarget::SketchProfile { .. } => continue, // updated below
                super::CadSourceTarget::SketchWire { .. } => continue,
            };
            let Some(body) = ev.bodies.iter().find(|b| b.name == name) else {
                if !project.components.iter().any(|c| c.geom.as_ref().is_some_and(|g| g.asset_id == asset.id)) {
                    continue;
                }
                return Err(format!(
                    "Geometry '{}' shows the CAD body '{name}', which does not exist in '{}' with the parameter values of this case",
                    asset.name, doc.name
                ));
            };
            if !body.verts_m.is_empty() && !body.tris.is_empty() {
                let pm = super::solidcraft_bridge::body_to_preview_mesh(body);
                let obj = format_preview_mesh_obj_with_face_groups(&pm);
                let hint = format!("{}.obj", sanitize_ident(&body.name));
                if update_asset_surface_obj(asset, &hint, &obj) {
                    report.geometries_updated += 1;
                }
            }
            super::solidcraft_bridge::follow_face_names(asset, body, &all_interfaces);
            let mat = doc.body_material(&body.name).map(str::to_string);
            asset_body_props.insert(asset.id, (body.volume_m3, body.centroid_m, body.inertia_unit_m5, mat));
        }
        report.geometries_updated +=
            super::solidcraft_bridge::sync_cad_document_sketches(project, &doc.id, &ev.sketches).len();

        let mut placed = omp_cad::AssemblyAsset::new(&doc.name);
        placed.joints = ev.joints.clone();
        let mappings = omp_cad::migrate_joints(&placed).mappings;

        // 2. Surgically update bound rigid/thermal components and linked joint frames.
        for comp in &mut project.components {
            let sync_mass = match &comp.cad_link {
                Some(link) => link.sync_mass,
                None => !comp.has_given_mass(),
            };
            if sync_mass
                && let Some(ref gr) = comp.geom
                && let Some(&(vol, com, inertia_unit, ref occ_mat)) = asset_body_props.get(&gr.asset_id)
                && vol.is_finite()
                && vol > 0.0
            {
                let rho = match comp.params.get("density") {
                    Some(Value::Num(d)) if d.is_finite() && *d > 0.0 => *d,
                    _ => resolve_density(
                        &materials_snapshot,
                        comp.material.as_deref().or(occ_mat.as_deref()),
                        &ref_state,
                    ),
                };
                match comp.kind.as_str() {
                    "body" => {
                        comp.params.insert("mass".into(), Value::Num(rho * vol));
                        comp.params.insert("com".into(), Value::Vec3(com));
                        comp.params.insert(
                            "inertia".into(),
                            Value::Vec3([
                                (rho * inertia_unit[0]).max(1e-12),
                                (rho * inertia_unit[1]).max(1e-12),
                                (rho * inertia_unit[2]).max(1e-12),
                            ]),
                        );
                        comp.params.insert(
                            "inertia_xy".into(),
                            Value::Vec3([rho * inertia_unit[3], rho * inertia_unit[4], rho * inertia_unit[5]]),
                        );
                        report.components_updated += 1;
                    }
                    "th_mass" => {
                        comp.params.insert("m".into(), Value::Num((rho * vol).max(1e-6)));
                        report.components_updated += 1;
                    }
                    _ => {}
                }
            }

            if let Some(ref cl) = comp.cad_link
                && (cl.assembly_id == doc.id || cl.assembly_id == doc.name)
                && cl.sync_frames
                && let Some(ref jid) = cl.joint_id
                && let Some(m) = mappings.iter().find(|m| m.joint_id == *jid)
            {
                // a motor sits on the frame of its joint
                let keys: &[&str] = if comp.kind.starts_with("motor_") { &["pos", "axis"] } else { JOINT_FRAME_KEYS };
                let frame = m.params.iter().filter(|(k, _)| keys.contains(&k.as_str()));
                let frame = frame.map(|(k, v)| (k.clone(), v.clone())).collect();
                let kind = comp.kind.clone();
                apply_json_params(&kind, &frame, &mut comp.params);
                report.components_updated += 1;
            }
        }
    }

    Ok(())
}

// =========================================================================
// Internal Helpers
// =========================================================================

fn sanitize_ident(raw: &str) -> String {
    let mut s: String =
        raw.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect();
    while s.contains("__") {
        s = s.replace("__", "_");
    }
    let trimmed = s.trim_matches('_').to_string();
    if trimmed.is_empty() { "entity".into() } else { trimmed }
}

fn unique_iface_name(used: &mut HashSet<String>, base: &str) -> String {
    if used.insert(base.to_string()) {
        return base.to_string();
    }
    let mut k = 2usize;
    loop {
        let cand = format!("{base}_{k}");
        if used.insert(cand.clone()) {
            return cand;
        }
        k += 1;
    }
}

fn unique_component_name(project: &Project, base: &str) -> String {
    let stem = base.trim();
    let stem = if stem.is_empty() { "Part" } else { stem };
    if !project.components.iter().any(|c| c.name == stem) {
        return stem.to_string();
    }
    let mut k = 2usize;
    loop {
        let cand = format!("{stem}-{k}");
        if !project.components.iter().any(|c| c.name == cand) {
            return cand;
        }
        k += 1;
    }
}

/// Formats an [`omp_cad::EvaluatedSolid`] as Wavefront OBJ text with `g` groups ordered identically
/// to `solid.faces` so `patch_of` indices match `GeomSelector::CadFace { face }`.
fn format_solid_obj_with_face_groups(solid: &omp_cad::EvaluatedSolid) -> String {
    use std::fmt::Write;
    let mut obj = String::with_capacity(solid.verts.len() * 44 + solid.tris.len() * 28);
    let (verts, map) = weld(&solid.verts);
    for v in &verts {
        let _ = writeln!(&mut obj, "v {:.15e} {:.15e} {:.15e}", v[0], v[1], v[2]);
    }
    if solid.faces.is_empty() {
        let _ = writeln!(&mut obj, "g cad_face_0_surface");
        for &[a, b, c] in &solid.tris {
            write_face(&mut obj, [a, b, c], &map);
        }
        return obj;
    }
    let mut emitted = vec![false; solid.tris.len()];
    for (fi, face) in solid.faces.iter().enumerate() {
        if face.tris.is_empty() {
            continue;
        }
        let _ = writeln!(&mut obj, "g cad_face_{}_{}_{}", face.id.feature_id, sanitize_ident(&face.id.tag), fi);
        for &ti in &face.tris {
            if let Some(&[a, b, c]) = solid.tris.get(ti) {
                emitted[ti] = true;
                write_face(&mut obj, [a, b, c], &map);
            }
        }
    }
    if emitted.iter().any(|&e| !e) {
        let _ = writeln!(&mut obj, "g cad_face_untagged");
        for (ti, &[a, b, c]) in solid.tris.iter().enumerate() {
            if !emitted[ti] {
                write_face(&mut obj, [a, b, c], &map);
            }
        }
    }
    obj
}

fn format_mesh_obj(verts: &[[f64; 3]], tris: &[[u32; 3]], group: &str) -> String {
    use std::fmt::Write;
    let mut obj = String::with_capacity(verts.len() * 44 + tris.len() * 28);
    for v in verts {
        let _ = writeln!(&mut obj, "v {:.15e} {:.15e} {:.15e}", v[0], v[1], v[2]);
    }
    let _ = writeln!(&mut obj, "g {group}");
    for &[a, b, c] in tris {
        let _ = writeln!(&mut obj, "f {} {} {}", a + 1, b + 1, c + 1);
    }
    obj
}

fn compute_verts_bbox(verts: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    if verts.is_empty() {
        return ([0.0; 3], [0.0; 3]);
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for v in verts {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    (lo, hi)
}

fn mesh_spec_for_bbox(dim: GeomDim, bbox: ([f64; 3], [f64; 3]), shape: ElemShape) -> MeshSpec {
    let dx = (bbox.1[0] - bbox.0[0]).abs();
    let dy = (bbox.1[1] - bbox.0[1]).abs();
    let dz = (bbox.1[2] - bbox.0[2]).abs();
    let diag = (dx * dx + dy * dy + dz * dz).sqrt();
    let size = if diag.is_finite() && diag > 1e-6 { (diag / 10.0).clamp(1e-4, 0.2) } else { 0.05 };
    let min_size = (size * 0.4).max(1e-5).min(size);
    MeshSpec { shape, size, min_size, ..MeshSpec::default_for(dim) }
}

fn resolve_case_param<F>(lk: &F, name: &str, target_unit: &str) -> Option<f64>
where
    F: Fn(&str) -> Option<(f64, String)>,
{
    let (v, u) = lk(name)?;
    let tu = target_unit.trim();
    let su = u.trim();
    if !tu.is_empty() && !su.is_empty() && tu != su {
        Some(crate::units::convert(v, su, tu).unwrap_or(v))
    } else {
        Some(v)
    }
}

fn resolve_density(materials: &[MaterialDef], mat_id: Option<&str>, state: &MaterialState) -> f64 {
    if let Some(mid) = mat_id
        && let Some(mat) = materials::find_material(materials, mid)
    {
        let rho = mat.rho.eval(state, &[]);
        if rho.is_finite() && rho > 0.0 {
            return rho;
        }
    }
    DEFAULT_CAD_DENSITY
}

/// Converts unit quaternion `[w, x, y, z]` to a 3x3 proper rotation matrix $\mathbf{R}$.
fn quat_to_mat3(q: [f64; 4]) -> [[f64; 3]; 3] {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let [w, x, y, z] =
        if len > 1e-15 { [q[0] / len, q[1] / len, q[2] / len, q[3] / len] } else { [1.0, 0.0, 0.0, 0.0] };
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

/// Unpacks a symmetric inertia vector `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` into a 3x3 matrix.
fn inertia_sym6_to_mat3(i: [f64; 6]) -> [[f64; 3]; 3] {
    [[i[0], i[3], i[4]], [i[3], i[1], i[5]], [i[4], i[5], i[2]]]
}

/// Packs a symmetric 3x3 inertia matrix into `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`.
fn inertia_mat3_to_sym6(m: [[f64; 3]; 3]) -> [f64; 6] {
    [m[0][0], m[1][1], m[2][2], m[0][1], m[0][2], m[1][2]]
}

/// Computes $\mathbf{R}\,\mathbf{I}\,\mathbf{R}^T$ for a 3x3 inertia tensor.
fn rotate_inertia_tensor(r: [[f64; 3]; 3], inertia: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    // tmp = R * I
    let mut tmp = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            tmp[i][j] = r[i][0] * inertia[0][j] + r[i][1] * inertia[1][j] + r[i][2] * inertia[2][j];
        }
    }
    // out = tmp * R^T
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = tmp[i][0] * r[j][0] + tmp[i][1] * r[j][1] + tmp[i][2] * r[j][2];
        }
    }
    out
}

/// Applies a rigid 3D transform to an [`omp_cad::EvaluatedSolid`] (used for world-space FE / CFD assets).
fn transform_evaluated_solid(solid: &omp_cad::EvaluatedSolid, tf: &omp_cad::Transform3D) -> omp_cad::EvaluatedSolid {
    let verts: Vec<[f64; 3]> = solid.verts.iter().map(|&v| tf.transform_point(v)).collect();
    let bbox = compute_verts_bbox(&verts);

    let faces = solid
        .faces
        .iter()
        .map(|f| omp_cad::CadFace {
            id: f.id.clone(),
            tris: f.tris.clone(),
            centroid: tf.transform_point(f.centroid),
            normal: tf.rotate_dir(f.normal),
            area: f.area,
        })
        .collect();

    let edges = solid
        .edges
        .iter()
        .map(|e| omp_cad::CadEdge {
            id: e.id.clone(),
            verts: e.verts.clone(),
            length: e.length,
            start: tf.transform_point(e.start),
            end: tf.transform_point(e.end),
            faces: e.faces,
        })
        .collect();

    let vertices = solid
        .vertices
        .iter()
        .map(|v| omp_cad::CadVertex { id: v.id.clone(), pos: tf.transform_point(v.pos) })
        .collect();

    omp_cad::EvaluatedSolid { verts, tris: solid.tris.clone(), faces, edges, vertices, bbox }
}

fn replace_component_geometry(project: &mut Project, comp_id: u32, asset: GeometryAsset) {
    let old_aid = project.comp(comp_id).and_then(|c| c.geom.as_ref().map(|g| g.asset_id));
    let new_aid = project.add_geometry(asset);
    project.bind_geometry(comp_id, new_aid, None, None);
    if let Some(old_id) = old_aid
        && old_id != new_aid
    {
        let still_used = project.components.iter().any(|c| c.geom.as_ref().is_some_and(|g| g.asset_id == old_id));
        if !still_used {
            project.geometries.retain(|g| g.id != old_id);
        }
    }
}

fn format_cad_note(part_id: &str, instance_id: &str, mat_id: Option<&str>) -> String {
    match mat_id {
        Some(m) => format!("[cad:part={part_id},instance={instance_id},material={m}]"),
        None => format!("[cad:part={part_id},instance={instance_id}]"),
    }
}

fn parse_cad_note_field(note: &str, key: &str) -> Option<String> {
    let start = note.find("[cad:")? + 5;
    let rest = &note[start..];
    let end = rest.find(']')?;
    let body = &rest[..end];
    for entry in body.split(',') {
        if let Some((k, v)) = entry.split_once('=')
            && k.trim() == key
        {
            let val = v.trim();
            if !val.is_empty() {
                return Some(val.to_string());
            }
        }
    }
    None
}

/// Orders `asm.instances` indices along kinematic chains (fixed/ground-connected roots first)
/// to minimize wire crossings on the 2D schematic map.
fn kinematic_instance_order(asm: &omp_cad::AssemblyAsset) -> Vec<usize> {
    let id_to_idx: HashMap<&str, usize> =
        asm.instances.iter().enumerate().map(|(i, inst)| (inst.id.as_str(), i)).collect();
    let mut adj: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut ground_children: Vec<usize> = Vec::new();
    for j in &asm.joints {
        let Some(&ib) = id_to_idx.get(j.part_b.as_str()) else {
            continue;
        };
        match &j.part_a {
            Some(pa) => {
                if let Some(&ia) = id_to_idx.get(pa.as_str()) {
                    adj.entry(ia).or_default().push(ib);
                    adj.entry(ib).or_default().push(ia);
                }
            }
            None => ground_children.push(ib),
        }
    }

    let mut visited = vec![false; asm.instances.len()];
    let mut order = Vec::with_capacity(asm.instances.len());
    let mut q = VecDeque::new();

    // Seed fixed bases first, then ground-attached moving parts, then any remaining instances.
    for (i, inst) in asm.instances.iter().enumerate() {
        if inst.fixed && !visited[i] {
            visited[i] = true;
            q.push_back(i);
        }
    }
    for i in ground_children {
        if !visited[i] {
            visited[i] = true;
            q.push_back(i);
        }
    }
    while let Some(u) = q.pop_front() {
        order.push(u);
        if let Some(nbrs) = adj.get(&u) {
            for &v in nbrs {
                if !visited[v] {
                    visited[v] = true;
                    q.push_back(v);
                }
            }
        }
    }
    for i in 0..asm.instances.len() {
        if !visited[i] {
            visited[i] = true;
            order.push(i);
        }
    }
    order
}

fn deconflict_x(ideal_x: f32, occupied: &[f32], min_gap: f32) -> f32 {
    if occupied.iter().all(|&x| (x - ideal_x).abs() >= min_gap) {
        return ideal_x;
    }
    for step in 1..64 {
        let d = (step as f32) * min_gap;
        for cand in [ideal_x + d, ideal_x - d] {
            if occupied.iter().all(|&x| (x - cand).abs() >= min_gap) {
                return cand;
            }
        }
    }
    ideal_x
}

/// Interfaces for `part_a` and `part_b` of a joint. The part on `A` moves relative to the one on `B`: limits and
/// coordinates count its motion, and a point of it rides on the line, plane or slot of the other.
fn joint_interface_names(omp_kind: &str, flipped: bool) -> (&'static str, &'static str) {
    match omp_kind {
        "rack_pinion" => ("pinion", "rack"),
        "gear_3d" | "universal" => ("A", "B"),
        // the axis is on `A` and `axis_b` on `B`
        "orthogonal" if !flipped => ("A", "B"),
        "orthogonal" => ("B", "A"),
        _ if flipped => ("A", "B"),
        _ => ("B", "A"),
    }
}

fn motor_interface_names(motor_kind: &str, flipped: bool) -> (&'static str, &'static str) {
    match (motor_kind, flipped) {
        ("motor_lin", false) => ("guide", "slider"),
        ("motor_lin", true) => ("slider", "guide"),
        (_, false) => ("stator", "rotor"),
        (_, true) => ("rotor", "stator"),
    }
}

/// Converts JSON parameter values from `omp_cad::OmpJointMapping` into typed OMP [`Value`]s
/// matching the library definition of `kind` (skipping unknown keys).
fn apply_json_params(kind: &str, src: &BTreeMap<String, serde_json::Value>, dst: &mut BTreeMap<String, Value>) {
    let Some(def) = library::def(kind) else {
        return;
    };
    for (k, v) in src {
        let Some(pdef) = def.param(k) else {
            continue;
        };
        if let Some(val) = json_to_omp_value(&pdef.kind, v) {
            dst.insert(k.clone(), val);
        }
    }
}

fn json_to_omp_value(kind: &ParamKind, v: &serde_json::Value) -> Option<Value> {
    match kind {
        ParamKind::Num(_) => v.as_f64().map(Value::Num),
        ParamKind::Int => v.as_i64().or_else(|| v.as_f64().map(|x| x.round() as i64)).map(Value::Int),
        ParamKind::Bool => v.as_bool().map(Value::Bool),
        ParamKind::Vec3(_) => {
            let arr = v.as_array()?;
            if arr.len() != 3 {
                return None;
            }
            Some(Value::Vec3([arr[0].as_f64()?, arr[1].as_f64()?, arr[2].as_f64()?]))
        }
        ParamKind::Choice(_) | ParamKind::DynChoice(_) => v.as_str().map(|s| Value::Choice(s.to_string())),
        ParamKind::Text | ParamKind::File(..) => v.as_str().map(|s| Value::Text(s.to_string())),
        ParamKind::Func(..) => {
            if let Ok(spec) = serde_json::from_value::<FnSpec>(v.clone()) {
                Some(Value::Func(spec))
            } else {
                v.as_f64().map(|c| Value::Func(FnSpec::Const { v: c }))
            }
        }
    }
}

// =========================================================================
// Unit Tests
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use omp_cad::{
        AssemblyAsset, AssemblyJoint, CadParam, CadPart, ExposedCadParam, JointKind, JointMotorKind, JointMotorSpec,
        PartInstance, PhysicsRole, Transform3D, mesh_box,
    };

    /// Builds a parametric 2-link robotic arm assembly:
    /// - `base`: fixed S355 steel pedestal (`0.2 x 0.2 x 0.1 m`)
    /// - `link1`: moving 6061-T6 aluminum upper arm (`L1 x 0.05 x 0.05 m`, `L1 = 0.4 m`)
    /// - `link2`: moving 6061-T6 aluminum forearm (`L2 x 0.04 x 0.04 m`, `L2 = 0.3 m`)
    /// - `shoulder`: motorized revolute joint (`base -> link1`)
    /// - `elbow`: revolute joint with limits (`link1 -> link2`)
    fn build_two_link_robot_arm() -> AssemblyAsset {
        #[cfg(feature = "cad-solidcraft")]
        let (base_solid, link1_solid, link2_solid, solidcraft_json) = {
            use serde_json::json;
            let mut host = solidcraft_embed::SolidCraftHost::new("TwoLinkRobotArm");
            let _ = host.add_parameter("L1", "400 mm", "mm", "Upper arm length");
            let _ = host.add_parameter("L2", "300 mm", "mm", "Forearm length");
            let _ = host.execute(
                "solid.box",
                json!({
                    "length": 200.0,
                    "width": 200.0,
                    "height": 100.0,
                    "center": [0.0, 0.0, 50.0],
                    "operation": "new",
                    "body_name": "base_part"
                }),
            );
            let _ = host.execute(
                "solid.box",
                json!({
                    "length": "L1",
                    "width": 50.0,
                    "height": 50.0,
                    "center": [200.0, 0.0, 0.0],
                    "operation": "new",
                    "body_name": "link1_part"
                }),
            );
            let _ = host.execute(
                "solid.box",
                json!({
                    "length": "L2",
                    "width": 40.0,
                    "height": 40.0,
                    "center": [150.0, 0.0, 0.0],
                    "operation": "new",
                    "body_name": "link2_part"
                }),
            );
            let bodies = host.bodies_si();
            let find_solid = |name: &str, fallback_size: [f64; 3], fallback_center: [f64; 3]| {
                bodies
                    .iter()
                    .find(|b| b.name == name)
                    .map(crate::geom::solidcraft_bridge::body_to_evaluated_solid)
                    .unwrap_or_else(|| mesh_box(fallback_size, fallback_center))
            };
            (
                find_solid("base_part", [0.20, 0.20, 0.10], [0.0, 0.0, 0.05]),
                find_solid("link1_part", [0.40, 0.05, 0.05], [0.20, 0.0, 0.0]),
                find_solid("link2_part", [0.30, 0.04, 0.04], [0.15, 0.0, 0.0]),
                host.to_design_json().ok(),
            )
        };
        #[cfg(not(feature = "cad-solidcraft"))]
        let (base_solid, link1_solid, link2_solid, solidcraft_json): (
            omp_cad::EvaluatedSolid,
            omp_cad::EvaluatedSolid,
            omp_cad::EvaluatedSolid,
            Option<String>,
        ) = (
            mesh_box([0.20, 0.20, 0.10], [0.0, 0.0, 0.05]),
            mesh_box([0.40, 0.05, 0.05], [0.20, 0.0, 0.0]),
            mesh_box([0.30, 0.04, 0.04], [0.15, 0.0, 0.0]),
            None,
        );

        let mut base = CadPart::from_solid("base_part", "Base Pedestal", &base_solid, "PedestalBox");
        base.material_id = Some("steel_s355".into());

        let mut link1 = CadPart::from_solid("link1_part", "Upper Arm", &link1_solid, "UpperArmBox");
        link1.material_id = Some("al_6061_t6".into());
        link1.add_param(CadParam::new("L1", 0.40, "m"));

        let mut link2 = CadPart::from_solid("link2_part", "Forearm", &link2_solid, "ForearmBox");
        link2.material_id = Some("al_6061_t6".into());
        link2.add_param(CadParam::new("L2", 0.30, "m"));

        let mut asm = AssemblyAsset::new("TwoLinkRobotArm");
        asm.solidcraft_json = solidcraft_json;
        asm.parts = vec![base, link1, link2];
        asm.instances = vec![
            PartInstance {
                id: "base".into(),
                name: "Base".into(),
                part_id: "base_part".into(),
                transform: Transform3D::identity(),
                fixed: true,
                material_override: None,
                physics_role: PhysicsRole::RigidBody,
            },
            PartInstance {
                id: "link1".into(),
                name: "Link1".into(),
                part_id: "link1_part".into(),
                transform: Transform3D::from_translation([0.0, 0.0, 0.125]),
                fixed: false,
                material_override: None,
                physics_role: PhysicsRole::RigidBody,
            },
            PartInstance {
                id: "link2".into(),
                name: "Link2".into(),
                part_id: "link2_part".into(),
                transform: Transform3D::from_translation([0.40, 0.0, 0.125]),
                fixed: false,
                material_override: None,
                physics_role: PhysicsRole::RigidBody,
            },
        ];

        asm.joints = vec![
            AssemblyJoint {
                id: "j_shoulder".into(),
                name: "Shoulder".into(),
                kind: JointKind::Revolute,
                part_a: Some("base".into()),
                part_b: "link1".into(),
                frame_origin: [0.0, 0.0, 0.125],
                axis: [0.0, 0.0, 1.0],
                axis_b: None,
                shaft_b: None,
                flipped: false,
                limits: None,
                motor: Some(JointMotorSpec { kind: JointMotorKind::Rotational, mode: "Speed".into(), value: 1.5 }),
                offset_param: None,
                source_mate: "cad:revolute".into(),
            },
            AssemblyJoint {
                id: "j_elbow".into(),
                name: "Elbow".into(),
                kind: JointKind::Revolute,
                part_a: Some("link1".into()),
                part_b: "link2".into(),
                frame_origin: [0.40, 0.0, 0.125],
                axis: [0.0, 0.0, 1.0],
                axis_b: None,
                shaft_b: None,
                flipped: false,
                limits: Some([-2.0, 2.0]),
                motor: None,
                offset_param: None,
                source_mate: "cad:revolute".into(),
            },
        ];

        asm.exposed_params = vec![
            ExposedCadParam {
                name: "arm_L1".into(),
                part_id: "link1_part".into(),
                param_name: "L1".into(),
                value: 0.40,
                unit: "m".into(),
                min: Some(0.15),
                max: Some(0.80),
            },
            ExposedCadParam {
                name: "arm_L2".into(),
                part_id: "link2_part".into(),
                param_name: "L2".into(),
                value: 0.30,
                unit: "m".into(),
                min: Some(0.10),
                max: Some(0.60),
            },
        ];

        asm
    }

    #[test]
    fn convert_two_link_robot_arm_validates_with_exact_masses_and_exposed_params() {
        let asm = build_two_link_robot_arm();
        let opts = ConvertOptions::default();
        let report = convert_assembly_to_project(&asm, &[], &opts).expect("convert_assembly_to_project failed");

        assert_eq!(report.bodies_created, 3);
        assert_eq!(report.joints_created, 2);
        assert_eq!(report.motors_created, 1);
        assert_eq!(report.migration.grubler_dof, 2);
        assert!(!report.migration.over_constrained);

        // Model validation must pass with zero errors.
        let issues = crate::validate::validate(&report.project);
        let errors: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(&report.project)).collect();
        assert!(errors.is_empty(), "converted project had validation errors: {errors:?}");

        // Verify exact analytical masses: m = rho * V.
        let find_mass = |name: &str| -> f64 {
            let comp = report
                .project
                .components
                .iter()
                .find(|c| c.name == name)
                .unwrap_or_else(|| panic!("missing component '{name}'"));
            match comp.params.get("mass") {
                Some(Value::Num(m)) => *m,
                other => panic!("unexpected mass param on '{name}': {other:?}"),
            }
        };
        let expected_base = 7850.0 * (0.20 * 0.20 * 0.10); // 31.4 kg
        let expected_link1 = 2700.0 * (0.40 * 0.05 * 0.05); // 2.70 kg
        let expected_link2 = 2700.0 * (0.30 * 0.04 * 0.04); // 1.296 kg
        assert!((find_mass("Base") - expected_base).abs() < 1e-6);
        assert!((find_mass("Link1") - expected_link1).abs() < 1e-6);
        assert!((find_mass("Link2") - expected_link2).abs() < 1e-6);

        // Verify persistent CAD face interfaces were projected onto bound GeometryAssets.
        let link1_comp = report.project.components.iter().find(|c| c.name == "Link1").unwrap();
        let geom_ref = link1_comp.geom.as_ref().expect("Link1 should have GeomRef");
        let asset = report.project.geometry(geom_ref.asset_id).expect("Link1 GeometryAsset missing");
        let face_ifaces = asset
            .interfaces
            .iter()
            .filter(|i| i.selectors.iter().any(|s| matches!(s, GeomSelector::CadFace { .. })))
            .count();
        assert_eq!(face_ifaces, 6, "box link should expose 6 persistent CadFace interfaces");

        // Verify joints & motor are wired cleanly (2 wires per joint + 2 wires for motor = 6).
        assert_eq!(report.project.connections.len(), 6);

        // Verify exposed CAD parameters landed in CaseSetup.
        assert!(report.project.cases.has_param("arm_L1"));
        assert!(report.project.cases.has_param("arm_L2"));
        assert!((report.project.cases.value("arm_L1", 0).unwrap() - 0.40).abs() < 1e-12);
        assert!((report.project.cases.value("arm_L2", 0).unwrap() - 0.30).abs() < 1e-12);

        // Verify assembly and both E1 materials were stored on Project.
        assert_eq!(report.project.assemblies.len(), 1);
        assert!(report.project.materials.iter().any(|m| m.id == "steel_s355"));
        assert!(report.project.materials.iter().any(|m| m.id == "al_6061_t6"));
    }

    #[test]
    fn parameter_hash_cache_and_material_assignment_sync() {
        let asm = build_two_link_robot_arm();
        let mut cases = CaseSetup::default();
        cases.add_case();
        cases.params.push(CaseParam {
            name: "arm_L1".into(),
            unit: "m".into(),
            description: String::new(),
            values: vec![0.40, 0.60],
        });

        let mut cache = omp_cad::PartEvalCache::new();
        let ev0 = evaluate_assembly_for_case(&asm, &cases, 0, &[], &mut cache).unwrap();
        assert_eq!(cache.len(), 3);
        let m1_0 = ev0.instance("link1").unwrap().local_mass_props.mass;
        assert!((m1_0 - 2700.0 * 0.40 * 0.05 * 0.05).abs() < 1e-6);

        // Re-evaluating case 0 hits cache for all 3 parts.
        let _ev0_again = evaluate_assembly_for_case(&asm, &cases, 0, &[], &mut cache).unwrap();
        assert_eq!(cache.len(), 3);

        // Case 1 changes only `arm_L1`:
        // - Under `cad-solidcraft`, SolidCraft B-rep rebuild updates `link1` mass to L1 = 0.60 m.
        // - For pure mesh-backed assemblies, `PartEvalCache` keys on `(part_id, param_hash)` (+1 entry).
        let ev1 = evaluate_assembly_for_case(&asm, &cases, 1, &[], &mut cache).unwrap();
        #[cfg(feature = "cad-solidcraft")]
        {
            let m1_1 = ev1.instance("link1").unwrap().local_mass_props.mass;
            assert!((m1_1 - 2700.0 * 0.60 * 0.05 * 0.05).abs() < 1e-6);

            // Also verify PartEvalCache invalidates only the modified part when solidcraft_json is absent.
            let mut mesh_asm = asm.clone();
            mesh_asm.solidcraft_json = None;
            let mut mesh_cache = omp_cad::PartEvalCache::new();
            let _ = evaluate_assembly_for_case(&mesh_asm, &cases, 0, &[], &mut mesh_cache).unwrap();
            assert_eq!(mesh_cache.len(), 3);
            let _ = evaluate_assembly_for_case(&mesh_asm, &cases, 0, &[], &mut mesh_cache).unwrap();
            assert_eq!(mesh_cache.len(), 3);
            let _ = evaluate_assembly_for_case(&mesh_asm, &cases, 1, &[], &mut mesh_cache).unwrap();
            assert_eq!(mesh_cache.len(), 4);
        }
        #[cfg(not(feature = "cad-solidcraft"))]
        {
            let _ = ev1;
            assert_eq!(cache.len(), 4);
        }

        // Convert to Project and reassign Link2 from aluminum to titanium (`ti_6al_4v`).
        let mut report = convert_assembly_to_project(&asm, &[], &ConvertOptions::default()).unwrap();
        let assign = assign_material_to_assembly_part(&mut report.project, 0, "link2", "ti_6al_4v").unwrap();
        assert_eq!(assign.material_id, "ti_6al_4v");
        assert!(assign.imported_to_project);
        assert_eq!(assign.instances_updated, 1);
        assert_eq!(assign.components_updated.len(), 1);

        let link2_comp = report.project.components.iter().find(|c| c.name == "Link2").unwrap();
        let expected_ti_mass = 4430.0 * (0.30 * 0.04 * 0.04);
        match link2_comp.params.get("mass") {
            Some(Value::Num(m)) => assert!((m - expected_ti_mass).abs() < 1e-6),
            other => panic!("expected numeric mass after material sync, got {other:?}"),
        }
    }
}

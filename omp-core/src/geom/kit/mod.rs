//! Clean-Room Parametric "OMP Industrial & Mechanisms Kit".
//!
//! Six domain modules providing multi-part, genuinely parametric [`omp_cad::AssemblyAsset`]
//! builders with [`omp_cad::SimReadyMetadata`], oriented [`omp_cad::ConnectionPort`]s,
//! IEC 61131-3 [`omp_cad::PlcIoProfile`] signal maps, explicit kinematic [`omp_cad::AssemblyJoint`]s
//! with travel limits, and `Small` / `Default` / `Large` sizing presets plus parameter overrides:
//!
//! - [`machine_tools`]: 3-axis vertical machining center, slant-bed CNC lathe, fiber laser shuttle cell.
//! - [`additive`]: WAAM robotic cell, LPBF metal powder-bed printer, large-format pellet extruder.
//! - [`welding`]: Robotic arc-welding cell, 2-axis weld positioner, modular welding table, T-joint and butt-plate weldments.
//! - [`automation`]: 6-axis collaborative robot, MDR zero-pressure accumulation conveyor, powered belt conveyor, vision inspection tunnel, bridge CMM, LiDAR AMR platform.
//! - [`battery`]: Battery module compression press station, overhead pack fastening gantry.
//! - [`components`]: DIN-rail control cabinet, HMI floor pedestal, safety fence cell, andon stack light, compact PLC rack, smart camera, inductive proximity sensor, bolted pipe flange.
//!
//! All dimensions, mass estimates, and kinematic ranges are derived from open mechanical
//! engineering textbooks and public international standards (SI units: `m`, `kg`, `rad`, `N`, `s`).

pub mod additive;
pub mod automation;
pub mod battery;
pub mod components;
pub mod machine_tools;
pub mod welding;

#[cfg(feature = "cad-solidcraft")]
use omp_cad::compute_mass_props;
use omp_cad::{
    AssemblyAsset, AssemblyJoint, CadParam, CadPart, CitedParamRange, ConnectionPort, EvaluatedSolid, ExposedCadParam,
    JointKind, JointMotorKind, JointMotorSpec, PartInstance, PhysicsRole, PlcIoDir, PlcIoProfile, PlcIoSignal,
    PlcIoType, PortKind, SimReadyMetadata, SizePreset, Transform3D, add3, build_evaluated_solid, cross3, merge_solids,
    mesh_box, mesh_cone, mesh_cylinder, mesh_extrude_polygon, mesh_loft_polygons, mesh_revolve_polygon, mesh_sphere,
    norm3, ortho_basis, polygon_signed_area, scale3, solid_face_ids, sub3,
};
#[cfg(feature = "cad-solidcraft")]
use serde_json::json;
#[cfg(feature = "cad-solidcraft")]
use solidcraft_embed::{M_TO_MM, SolidCraftHost};
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

/// Nominal mechanical assembly clearance (`2 mm`) between adjacent moving or mounted rigid parts
/// representing guideway, bearing race, gasket, or fastener-pad gaps so exact triangle-triangle
/// interference checks remain free of spurious overlap.
pub const GAP: f64 = 0.002;

/// Schema version tag emitted by all kit builders.
pub const KIT_SCHEMA_VERSION: &str = "1.0.0";

/// Standard industrial PBR material palette (linear-friendly RGBA `[r, g, b, a]`).
pub fn standard_pbr_palette() -> BTreeMap<String, [f32; 4]> {
    let mut m = BTreeMap::new();
    m.insert("cast_iron".into(), [0.22, 0.24, 0.27, 1.0]);
    m.insert("steel_s355".into(), [0.46, 0.49, 0.53, 1.0]);
    m.insert("steel_aisi304".into(), [0.74, 0.77, 0.80, 1.0]);
    m.insert("al_6061_t6".into(), [0.78, 0.81, 0.84, 1.0]);
    m.insert("al_extrusion".into(), [0.80, 0.82, 0.85, 1.0]);
    m.insert("sheet_metal_enclosure".into(), [0.87, 0.89, 0.91, 1.0]);
    m.insert("sheet_metal_guard".into(), [0.20, 0.34, 0.48, 1.0]);
    m.insert("safety_mesh".into(), [0.86, 0.68, 0.12, 0.85]);
    m.insert("motor_housing".into(), [0.18, 0.22, 0.28, 1.0]);
    m.insert("electronics_bay".into(), [0.28, 0.33, 0.38, 1.0]);
    m.insert("granite".into(), [0.16, 0.17, 0.19, 1.0]);
    m.insert("polycarbonate".into(), [0.68, 0.84, 0.94, 0.38]);
    m.insert("belt_pvc".into(), [0.15, 0.32, 0.26, 1.0]);
    m.insert("natural_rubber_mr".into(), [0.14, 0.14, 0.16, 1.0]);
    m.insert("cu_c11000".into(), [0.82, 0.48, 0.28, 1.0]);
    m.insert("brass_c360".into(), [0.84, 0.70, 0.32, 1.0]);
    m.insert("abs".into(), [0.24, 0.26, 0.29, 1.0]);
    m.insert("battery_cell_nmc".into(), [0.22, 0.48, 0.68, 1.0]);
    m.insert("safety_yellow".into(), [0.94, 0.76, 0.10, 1.0]);
    m.insert("safety_orange".into(), [0.92, 0.42, 0.12, 1.0]);
    m.insert("led_red".into(), [0.92, 0.14, 0.14, 1.0]);
    m.insert("led_amber".into(), [0.96, 0.68, 0.10, 1.0]);
    m.insert("led_green".into(), [0.14, 0.82, 0.28, 1.0]);
    m.insert("led_blue".into(), [0.16, 0.48, 0.94, 1.0]);
    m
}

/// Construct a [`CitedParamRange`] record.
pub fn param_range(
    name: &str,
    default: f64,
    min: f64,
    max: f64,
    unit: &str,
    description: &str,
    source: &str,
) -> CitedParamRange {
    CitedParamRange {
        name: name.into(),
        default,
        min,
        max,
        unit: unit.into(),
        description: description.into(),
        source: source.into(),
    }
}

/// Resolve a parameter by selecting `(small, default, large)` from `preset`, applying any
/// matching finite value from `overrides`, and clamping to `[min, max]` of the cited range.
pub fn resolve_preset_param(
    ranges: &[CitedParamRange],
    name: &str,
    preset: SizePreset,
    small: f64,
    default: f64,
    large: f64,
    overrides: &BTreeMap<String, f64>,
) -> f64 {
    let base = match preset {
        SizePreset::Small => small,
        SizePreset::Default => default,
        SizePreset::Large => large,
    };
    if let Some(r) = ranges.iter().find(|r| r.name == name) {
        r.resolve_with_base(base, overrides)
    } else {
        overrides.get(name).copied().filter(|v| v.is_finite()).unwrap_or(base)
    }
}

/// Local orthonormal sketch plane used by industrial kit profile extrusions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KitPlane {
    /// World XY plane at `z = 0` (`u = +X`, `v = +Y`, `normal = +Z`).
    XY,
    /// World XZ plane at `y = 0` (`u = +X`, `v = +Z`, `normal = -Y`).
    XZ,
    /// World YZ plane at `x = 0` (`u = +Y`, `v = +Z`, `normal = +X`).
    YZ,
    /// Arbitrary orthonormal plane defined by origin and in-plane basis vectors.
    Custom { origin: [f64; 3], x_axis: [f64; 3], y_axis: [f64; 3] },
}

impl KitPlane {
    /// Return `(origin, u_axis, v_axis, normal)` as a right-handed orthonormal frame (`u × v = n`).
    pub fn basis(self) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
        match self {
            KitPlane::XY => ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            KitPlane::XZ => ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]),
            KitPlane::YZ => ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            KitPlane::Custom { origin, x_axis, y_axis } => {
                let u = norm3(x_axis);
                let n = norm3(cross3(u, y_axis));
                let v = norm3(cross3(n, u));
                (origin, u, v, n)
            }
        }
    }
}

/// Extract a validated [`EvaluatedSolid`] from a [`SolidCraftHost`] (merging multiple bodies when
/// present), returning `None` if SolidCraft produced an empty or zero-volume body.
#[cfg(feature = "cad-solidcraft")]
fn solid_from_host(host: &mut SolidCraftHost, tag: &str) -> Option<EvaluatedSolid> {
    let bodies: Vec<EvaluatedSolid> = host
        .bodies_si()
        .iter()
        .filter(|b| !b.verts_m.is_empty() && !b.tris.is_empty())
        .map(crate::geom::solidcraft_bridge::body_to_evaluated_solid)
        .filter(|s| !s.verts.is_empty() && !s.tris.is_empty())
        .collect();
    let solid = match bodies.len() {
        0 => return None,
        1 => bodies.into_iter().next()?,
        _ => merge_solids(&bodies, tag),
    };
    let mp = compute_mass_props(&solid, 1.0);
    if !(mp.volume.is_finite() && mp.volume > 1e-12) {
        return None;
    }
    Some(solid)
}

/// Rotate a `+Z`-aligned [`EvaluatedSolid`] onto an arbitrary unit `axis` via a proper
/// right-handed orthogonal frame (`det = +1`), preserving outward winding and topological face IDs.
fn rotate_solid_z_to_axis(solid: EvaluatedSolid, axis: [f64; 3], tag: &str) -> EvaluatedSolid {
    if solid.verts.is_empty() || solid.tris.is_empty() {
        return solid;
    }
    let ax = norm3(axis);
    if (ax[2] - 1.0).abs() < 1e-12 && ax[0].abs() < 1e-12 && ax[1].abs() < 1e-12 {
        return solid;
    }
    let (u, v) = ortho_basis(ax);
    let verts: Vec<[f64; 3]> = solid
        .verts
        .iter()
        .map(|&p| add3(add3(scale3(u, p[0]), scale3(v, p[1])), scale3(ax, p[2])))
        .collect();
    let fids = solid_face_ids(&solid);
    build_evaluated_solid(verts, solid.tris, &fids, 1, tag)
}

#[cfg(feature = "cad-solidcraft")]
fn sc_build_box(id: &str, sx: f64, sy: f64, sz: f64) -> Option<EvaluatedSolid> {
    let mut host = SolidCraftHost::new(id);
    host.execute(
        "solid.box",
        json!({
            "length": sx * M_TO_MM,
            "width": sy * M_TO_MM,
            "height": sz * M_TO_MM,
            "center": [0.0, 0.0, 0.0],
            "operation": "new",
            "body_name": "body",
        }),
    )
    .ok()?;
    solid_from_host(&mut host, id)
}

#[cfg(feature = "cad-solidcraft")]
fn sc_build_multi_box(id: &str, boxes: &[(&str, [f64; 3], [f64; 3])]) -> Option<EvaluatedSolid> {
    if boxes.is_empty() {
        return None;
    }
    let mut host = SolidCraftHost::new(id);
    for (idx, (fname, center, size)) in boxes.iter().enumerate() {
        let sx = size[0].max(1e-3);
        let sy = size[1].max(1e-3);
        let sz = size[2].max(1e-3);
        let mut params = json!({
            "length": sx * M_TO_MM,
            "width": sy * M_TO_MM,
            "height": sz * M_TO_MM,
            "center": [center[0] * M_TO_MM, center[1] * M_TO_MM, center[2] * M_TO_MM],
            "operation": if idx == 0 { "new" } else { "join" },
            "name": fname,
        });
        if idx == 0 {
            params["body_name"] = json!("body");
        }
        if host.execute("solid.box", params).is_err() {
            // Disjoint boxes can fail `join`; retry as an independent body in the same host so
            // `solid_from_host` merges the exact B-rep tessellations.
            host.execute(
                "solid.box",
                json!({
                    "length": sx * M_TO_MM,
                    "width": sy * M_TO_MM,
                    "height": sz * M_TO_MM,
                    "center": [center[0] * M_TO_MM, center[1] * M_TO_MM, center[2] * M_TO_MM],
                    "operation": "new",
                    "body_name": format!("body_{idx}"),
                    "name": fname,
                }),
            )
            .ok()?;
        }
    }
    solid_from_host(&mut host, id)
}

#[cfg(feature = "cad-solidcraft")]
fn sc_build_cylinder(id: &str, axis: [f64; 3], r: f64, h: f64) -> Option<EvaluatedSolid> {
    let ax = norm3(axis);
    let base_mm = [-0.5 * h * ax[0] * M_TO_MM, -0.5 * h * ax[1] * M_TO_MM, -0.5 * h * ax[2] * M_TO_MM];
    let mut host = SolidCraftHost::new(id);
    host.execute(
        "solid.cylinder",
        json!({
            "radius": r * M_TO_MM,
            "height": h * M_TO_MM,
            "base": base_mm,
            "axis": ax,
            "operation": "new",
            "body_name": "cyl",
        }),
    )
    .ok()?;
    solid_from_host(&mut host, id)
}

#[cfg(feature = "cad-solidcraft")]
fn sc_build_cone(id: &str, axis: [f64; 3], rb: f64, rt: f64, h: f64) -> Option<EvaluatedSolid> {
    if (rb - rt).abs() < 1e-9 {
        return sc_build_cylinder(id, axis, rb, h);
    }
    let ax = norm3(axis);
    let base_mm = [-0.5 * h * ax[0] * M_TO_MM, -0.5 * h * ax[1] * M_TO_MM, -0.5 * h * ax[2] * M_TO_MM];
    let mut host = SolidCraftHost::new(id);
    host.execute(
        "solid.cone",
        json!({
            "radius": rb * M_TO_MM,
            "top_radius": rt * M_TO_MM,
            "height": h * M_TO_MM,
            "base": base_mm,
            "axis": ax,
            "operation": "new",
            "body_name": "cone",
        }),
    )
    .ok()?;
    solid_from_host(&mut host, id)
}

#[cfg(feature = "cad-solidcraft")]
fn sc_build_sphere(id: &str, r: f64) -> Option<EvaluatedSolid> {
    let mut host = SolidCraftHost::new(id);
    host.execute(
        "solid.sphere",
        json!({
            "radius": r * M_TO_MM,
            "center": [0.0, 0.0, 0.0],
            "operation": "new",
            "body_name": "sphere",
        }),
    )
    .ok()?;
    solid_from_host(&mut host, id)
}

/// Create a parametric box [`CadPart`] centered at the local origin `[0, 0, 0]`.
pub fn make_box_part(id: &str, name: &str, material: &str, sx: f64, sy: f64, sz: f64) -> CadPart {
    let sx = sx.max(1e-3);
    let sy = sy.max(1e-3);
    let sz = sz.max(1e-3);
    #[cfg(feature = "cad-solidcraft")]
    let solid = sc_build_box(id, sx, sy, sz).unwrap_or_else(|| mesh_box([sx, sy, sz], [0.0, 0.0, 0.0]));
    #[cfg(not(feature = "cad-solidcraft"))]
    let solid = mesh_box([sx, sy, sz], [0.0, 0.0, 0.0]);

    let mut p = CadPart::from_solid(id, name, &solid, format!("kit:{id}"));
    p.material_id = Some(material.into());
    register_box_params(&mut p, sx, sy, sz);
    p
}

/// Create a composite multi-box [`CadPart`] combining 2–4 overlapping or joined rectangular ribs/bosses.
pub fn make_multi_box_part(id: &str, name: &str, material: &str, boxes: &[(&str, [f64; 3], [f64; 3])]) -> CadPart {
    let fallback = || {
        let parts: Vec<EvaluatedSolid> = boxes
            .iter()
            .map(|(_, center, size)| mesh_box([size[0].max(1e-3), size[1].max(1e-3), size[2].max(1e-3)], *center))
            .collect();
        merge_solids(&parts, id)
    };
    #[cfg(feature = "cad-solidcraft")]
    let solid = sc_build_multi_box(id, boxes).unwrap_or_else(fallback);
    #[cfg(not(feature = "cad-solidcraft"))]
    let solid = fallback();

    let mut p = CadPart::from_solid(id, name, &solid, format!("kit:{id}"));
    p.material_id = Some(material.into());
    p
}

/// Create a parametric cylinder [`CadPart`] centered at `[0, 0, 0]` along `axis`.
pub fn make_cyl_part(
    id: &str,
    name: &str,
    material: &str,
    axis: [f64; 3],
    radius: f64,
    height: f64,
    segments: usize,
) -> CadPart {
    let r = radius.max(5e-4);
    let h = height.max(1e-3);
    let segs = segments.max(12);
    let fallback = || rotate_solid_z_to_axis(mesh_cylinder(r, h, [0.0, 0.0, 0.0], segs), axis, id);
    #[cfg(feature = "cad-solidcraft")]
    let solid = sc_build_cylinder(id, axis, r, h).unwrap_or_else(fallback);
    #[cfg(not(feature = "cad-solidcraft"))]
    let solid = fallback();

    let mut p = CadPart::from_solid(id, name, &solid, format!("kit:{id}"));
    p.material_id = Some(material.into());
    register_cyl_params(&mut p, r, h);
    p
}

/// Create a parametric tapered cone/frustum [`CadPart`] centered at `[0, 0, 0]` along `axis`.
pub fn make_cone_part(
    id: &str,
    name: &str,
    material: &str,
    axis: [f64; 3],
    radius_bottom: f64,
    radius_top: f64,
    height: f64,
    segments: usize,
) -> CadPart {
    let rb = radius_bottom.max(5e-4);
    let rt = radius_top.max(5e-4);
    let h = height.max(1e-3);
    let segs = segments.max(12);
    let fallback = || rotate_solid_z_to_axis(mesh_cone(rb, rt, h, [0.0, 0.0, 0.0], segs), axis, id);
    #[cfg(feature = "cad-solidcraft")]
    let solid = sc_build_cone(id, axis, rb, rt, h).unwrap_or_else(fallback);
    #[cfg(not(feature = "cad-solidcraft"))]
    let solid = fallback();

    let mut p = CadPart::from_solid(id, name, &solid, format!("kit:{id}"));
    p.material_id = Some(material.into());
    p
}

/// Create a parametric sphere [`CadPart`] centered at `[0, 0, 0]`.
pub fn make_sphere_part(id: &str, name: &str, material: &str, radius: f64, segments: usize) -> CadPart {
    let r = radius.max(5e-4);
    let segs = segments.max(12);
    #[cfg(feature = "cad-solidcraft")]
    let solid = sc_build_sphere(id, r).unwrap_or_else(|| mesh_sphere(r, [0.0, 0.0, 0.0], segs));
    #[cfg(not(feature = "cad-solidcraft"))]
    let solid = mesh_sphere(r, [0.0, 0.0, 0.0], segs);

    let mut p = CadPart::from_solid(id, name, &solid, format!("kit:{id}"));
    p.material_id = Some(material.into());
    p
}

/// Register a [`CadPart`] (deduplicated by `part.id`) and place one [`PartInstance`] in `asm`.
pub fn place_part(
    asm: &mut AssemblyAsset,
    inst_id: &str,
    inst_name: &str,
    part: CadPart,
    pos: [f64; 3],
    rpy: [f64; 3],
    fixed: bool,
    role: PhysicsRole,
) {
    let part_id = part.id.clone();
    if !asm.parts.iter().any(|p| p.id == part_id) {
        asm.parts.push(part);
    }
    asm.instances.push(PartInstance {
        id: inst_id.into(),
        name: inst_name.into(),
        part_id,
        transform: Transform3D::from_pos_rpy(pos, rpy),
        fixed,
        material_override: None,
        physics_role: role,
    });
}

/// Place an additional instance of an already-registered [`CadPart`] by `part_id`.
pub fn place_existing_part(
    asm: &mut AssemblyAsset,
    inst_id: &str,
    inst_name: &str,
    part_id: &str,
    pos: [f64; 3],
    rpy: [f64; 3],
    fixed: bool,
    role: PhysicsRole,
    material_override: Option<&str>,
) {
    asm.instances.push(PartInstance {
        id: inst_id.into(),
        name: inst_name.into(),
        part_id: part_id.into(),
        transform: Transform3D::from_pos_rpy(pos, rpy),
        fixed,
        material_override: material_override.map(str::to_string),
        physics_role: role,
    });
}

/// Expose a top-level assembly parameter for OMP `CaseSetup` sweeps and optimization.
pub fn expose_param(
    asm: &mut AssemblyAsset,
    name: &str,
    part_id: &str,
    param_name: &str,
    value: f64,
    unit: &str,
    min: f64,
    max: f64,
) {
    asm.exposed_params.push(ExposedCadParam {
        name: name.into(),
        part_id: part_id.into(),
        param_name: param_name.into(),
        value,
        unit: unit.into(),
        min: Some(min),
        max: Some(max),
    });
}

/// Add a kinematic [`AssemblyJoint`] with normalized axis and optional travel limits and motor.
pub fn add_joint(
    asm: &mut AssemblyAsset,
    id: &str,
    name: &str,
    kind: JointKind,
    part_a: Option<&str>,
    part_b: &str,
    frame_origin: [f64; 3],
    axis: [f64; 3],
    limits: Option<[f64; 2]>,
    motor: Option<JointMotorSpec>,
    source_mate: &str,
) {
    let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let unit_ax = if l > 1e-12 { [axis[0] / l, axis[1] / l, axis[2] / l] } else { [0.0, 0.0, 1.0] };
    asm.joints.push(AssemblyJoint {
        id: id.into(),
        name: name.into(),
        kind,
        part_a: part_a.map(str::to_string),
        part_b: part_b.into(),
        frame_origin,
        axis: unit_ax,
        axis_b: None,
        shaft_b: None,
        flipped: false,
        limits,
        motor,
        offset_param: None,
        source_mate: source_mate.into(),
    });
}

pub fn rot_motor(mode: &str, value: f64) -> Option<JointMotorSpec> {
    Some(JointMotorSpec { kind: JointMotorKind::Rotational, mode: mode.into(), value })
}

pub fn lin_motor(mode: &str, value: f64) -> Option<JointMotorSpec> {
    Some(JointMotorSpec { kind: JointMotorKind::Linear, mode: mode.into(), value })
}

/// Construct an oriented [`ConnectionPort`] with normalized normal and up vectors.
pub fn make_port(
    name: &str,
    kind: PortKind,
    pos_m: [f64; 3],
    normal: [f64; 3],
    up: [f64; 3],
    mating_diameter_m: Option<f64>,
) -> ConnectionPort {
    let norm = |v: [f64; 3]| {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if l > 1e-12 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 0.0, 1.0] }
    };
    ConnectionPort { name: name.into(), kind, pos_m, normal: norm(normal), up: norm(up), mating_diameter_m }
}

/// Construct a [`PlcIoSignal`] record.
pub fn make_signal(
    tag: &str,
    dir: PlcIoDir,
    data_type: PlcIoType,
    unit: &str,
    default_val: f64,
    description: &str,
    target_component: &str,
    target_channel: &str,
) -> PlcIoSignal {
    PlcIoSignal {
        tag: tag.into(),
        dir,
        data_type,
        unit: unit.into(),
        default_val,
        description: description.into(),
        target_component: target_component.into(),
        target_channel: target_channel.into(),
    }
}

/// Construct a [`SimReadyMetadata`] bundle with standard presets and PBR palette.
pub fn make_metadata(
    asset_id: &str,
    display_name: &str,
    category: &str,
    cited_params: Vec<CitedParamRange>,
    ports: Vec<ConnectionPort>,
    plc_io: PlcIoProfile,
    target_mass_kg: f64,
    mass_source: &str,
) -> SimReadyMetadata {
    SimReadyMetadata {
        asset_id: asset_id.into(),
        display_name: display_name.into(),
        category: category.into(),
        version: KIT_SCHEMA_VERSION.into(),
        presets: vec!["Small".into(), "Default".into(), "Large".into()],
        cited_params,
        ports,
        plc_io,
        target_mass_kg,
        mass_source: mass_source.into(),
        pbr_materials: standard_pbr_palette(),
    }
}

/// Compute the analytical box mass `sx * sy * sz * rho` (used for mass-budget cross-checks).
pub fn box_mass(sx: f64, sy: f64, sz: f64, mat: &str) -> f64 {
    sx * sy * sz * omp_cad::material_density_kg_m3(Some(mat))
}

/// Compute the analytical cylinder mass `pi * r^2 * h * rho`.
pub fn cyl_mass(r: f64, h: f64, mat: &str) -> f64 {
    PI * r * r * h * omp_cad::material_density_kg_m3(Some(mat))
}

/// Compute exact 2D polygon area (shoelace formula, `m^2`).
pub fn poly_area_2d(pts: &[[f64; 2]]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let j = (i + 1) % n;
        sum += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1];
    }
    0.5 * sum.abs()
}

/// Compute exact mass (`kg`) of a prismatic extrusion of closed 2D polygon `pts` (`m`) by `depth` (`m`).
///
/// Governing equation: $V = A_{\text{poly}} \, d$, $m = \rho V$.
pub fn poly_extrude_mass(pts: &[[f64; 2]], depth: f64, mat: &str) -> f64 {
    poly_area_2d(pts) * depth.abs() * omp_cad::material_density_kg_m3(Some(mat))
}

/// Compute exact mass (`kg`) of a 360-deg revolved solid defined by closed meridian polygon
/// `(r_i, h_i)` (`r_i >= 0`, `m`) using the exact Pappus/frustum sum:
///
/// $$V = \left|\sum_{i=0}^{n-1} \frac{\pi}{3} (h_{i+1} - h_i)\bigl(r_i^2 + r_i r_{i+1} + r_{i+1}^2\bigr)\right|,
/// \qquad m = \rho V.$$
pub fn revolve_mass(profile_rh: &[[f64; 2]], mat: &str) -> f64 {
    let n = profile_rh.len();
    if n < 3 {
        return 0.0;
    }
    let mut vol = 0.0;
    for i in 0..n {
        let j = (i + 1) % n;
        let (r0, h0) = (profile_rh[i][0].max(0.0), profile_rh[i][1]);
        let (r1, h1) = (profile_rh[j][0].max(0.0), profile_rh[j][1]);
        vol += (PI / 3.0) * (h1 - h0) * (r0 * r0 + r0 * r1 + r1 * r1);
    }
    vol.abs() * omp_cad::material_density_kg_m3(Some(mat))
}

/// Compute prismoidal mass (`kg`) of a lofted solid across stations `(z_k, area_k)` (`m`, `m^2`).
pub fn loft_mass(stations: &[(f64, f64)], mat: &str) -> f64 {
    if stations.len() < 2 {
        return 0.0;
    }
    let mut vol = 0.0;
    for w in stations.windows(2) {
        let dz = (w[1].0 - w[0].0).abs();
        let a0 = w[0].1.max(0.0);
        let a1 = w[1].1.max(0.0);
        vol += (dz / 3.0) * (a0 + (a0 * a1).sqrt() + a1);
    }
    vol * omp_cad::material_density_kg_m3(Some(mat))
}

// =========================================================================
// Watertight Parametric Multi-Feature Industrial Solid Builders
// =========================================================================

/// Filter out consecutive duplicate/near-coincident points (`< 3e-4 m`) so polygon loops stay
/// free of degenerate edges.
fn clean_closed_poly(pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    let min_d2 = 3e-4_f64 * 3e-4_f64;
    for &p in pts {
        if out.last().is_none_or(|&q| {
            let dx = p[0] - q[0];
            let dy = p[1] - q[1];
            dx * dx + dy * dy > min_d2
        }) {
            out.push(p);
        }
    }
    while out.len() >= 3 {
        let a = out[0];
        let b = *out.last().unwrap();
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        if dx * dx + dy * dy <= min_d2 {
            out.pop();
        } else {
            break;
        }
    }
    out
}

/// Bridge a CW inner hole polygon into a CCW outer polygon using the rightmost hole vertex
/// (Eberly visibility bridge) and return vertex-index triangles on `pts[0..(no + nh)]`.
fn triangulate_poly_with_hole(outer_ccw: &[[f64; 2]], hole_cw: &[[f64; 2]]) -> Vec<[usize; 3]> {
    let no = outer_ccw.len();
    let nh = hole_cw.len();
    if no < 3 || nh < 3 {
        return Vec::new();
    }
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(no + nh);
    pts.extend_from_slice(outer_ccw);
    pts.extend_from_slice(hole_cw);

    // 1. Pick rightmost vertex of hole (`h_local`).
    let mut h_local = 0usize;
    for i in 1..nh {
        if hole_cw[i][0] > hole_cw[h_local][0]
            || ((hole_cw[i][0] - hole_cw[h_local][0]).abs() < 1e-12 && hole_cw[i][1] > hole_cw[h_local][1])
        {
            h_local = i;
        }
    }
    let m = hole_cw[h_local];

    // 2. Cast horizontal ray `+u` from `m` against outer edges to find closest intersection `i_pt`.
    let mut best_x = f64::INFINITY;
    let mut best_edge = 0usize;
    for i in 0..no {
        let a = outer_ccw[i];
        let b = outer_ccw[(i + 1) % no];
        if (a[1] <= m[1] && b[1] > m[1]) || (b[1] <= m[1] && a[1] > m[1]) {
            let t = (m[1] - a[1]) / (b[1] - a[1]);
            let x_int = a[0] + t * (b[0] - a[0]);
            if x_int >= m[0] - 1e-12 && x_int < best_x {
                best_x = x_int;
                best_edge = i;
            }
        }
    }

    // 3. Choose visible outer vertex `b_idx` on `best_edge` (the endpoint with larger x),
    //    checking if any reflex outer vertex lies inside triangle `(m, [best_x, m[1]], p)`.
    let ea = best_edge;
    let eb = (best_edge + 1) % no;
    let mut b_idx = if outer_ccw[ea][0] >= outer_ccw[eb][0] { ea } else { eb };
    if best_x.is_finite() {
        let i_pt = [best_x, m[1]];
        let p_cand = outer_ccw[b_idx];
        let mut best_ang = f64::INFINITY;
        let mut best_dist2 = f64::INFINITY;
        for (vi, &v) in outer_ccw.iter().enumerate() {
            if vi == b_idx || v[0] < m[0] - 1e-12 {
                continue;
            }
            if point_in_tri_2d(v, m, i_pt, p_cand) {
                let dx = v[0] - m[0];
                let dy = (v[1] - m[1]).abs();
                let ang = dy.atan2(dx.max(1e-15));
                let d2 = dx * dx + dy * dy;
                if ang < best_ang - 1e-12 || ((ang - best_ang).abs() <= 1e-12 && d2 < best_dist2) {
                    best_ang = ang;
                    best_dist2 = d2;
                    b_idx = vi;
                }
            }
        }
    } else {
        // Fallback: pick nearest outer vertex with x >= m[0] (or closest overall).
        let mut min_d2 = f64::INFINITY;
        for (vi, &v) in outer_ccw.iter().enumerate() {
            let dx = v[0] - m[0];
            let dy = v[1] - m[1];
            let d2 = dx * dx + dy * dy;
            if d2 < min_d2 {
                min_d2 = d2;
                b_idx = vi;
            }
        }
    }

    // 4. Splice bridged index ring: outer[0..=b_idx] + hole[h..nh] + hole[0..=h] + outer[b_idx..no].
    let mut ring: Vec<usize> = Vec::with_capacity(no + nh + 2);
    for i in 0..=b_idx {
        ring.push(i);
    }
    for k in 0..=nh {
        ring.push(no + ((h_local + k) % nh));
    }
    for i in b_idx..no {
        ring.push(i);
    }

    ear_clip_indexed_2d(&pts, ring)
}

fn cross_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn point_in_tri_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let c1 = cross_2d(a, b, p);
    let c2 = cross_2d(b, c, p);
    let c3 = cross_2d(c, a, p);
    let has_neg = c1 < -1e-12 || c2 < -1e-12 || c3 < -1e-12;
    let has_pos = c1 > 1e-12 || c2 > 1e-12 || c3 > 1e-12;
    !(has_neg && has_pos)
}

fn ear_clip_indexed_2d(pts: &[[f64; 2]], mut ring: Vec<usize>) -> Vec<[usize; 3]> {
    let mut tris = Vec::with_capacity(ring.len());
    let mut guard = ring.len() * ring.len() + 16;
    while ring.len() > 3 && guard > 0 {
        guard -= 1;
        let m = ring.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = ring[(i + m - 1) % m];
            let curr = ring[i];
            let next = ring[(i + 1) % m];
            if prev == curr || curr == next || prev == next {
                ring.remove(i);
                clipped = true;
                break;
            }
            let a = pts[prev];
            let b = pts[curr];
            let c = pts[next];
            if cross_2d(a, b, c) <= 1e-13 {
                continue;
            }
            let contains_other = ring.iter().any(|&vi| {
                if vi == prev || vi == curr || vi == next {
                    return false;
                }
                let p = pts[vi];
                if (p[0] - a[0]).hypot(p[1] - a[1]) < 1e-12
                    || (p[0] - b[0]).hypot(p[1] - b[1]) < 1e-12
                    || (p[0] - c[0]).hypot(p[1] - c[1]) < 1e-12
                {
                    return false;
                }
                point_in_tri_2d(p, a, b, c)
            });
            if !contains_other {
                tris.push([prev, curr, next]);
                ring.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Relax collinearity threshold to finish nearly-collinear vertices cleanly.
            let mut best = None;
            let mut best_area = -f64::INFINITY;
            for i in 0..m {
                let prev = ring[(i + m - 1) % m];
                let curr = ring[i];
                let next = ring[(i + 1) % m];
                if prev == curr || curr == next || prev == next {
                    continue;
                }
                let area = cross_2d(pts[prev], pts[curr], pts[next]);
                if area > best_area {
                    best_area = area;
                    best = Some(i);
                }
            }
            let Some(i) = best else {
                break;
            };
            let prev = ring[(i + m - 1) % m];
            let curr = ring[i];
            let next = ring[(i + 1) % m];
            if best_area.abs() > 1e-14 {
                tris.push([prev, curr, next]);
            }
            ring.remove(i);
        }
    }
    if ring.len() == 3 && ring[0] != ring[1] && ring[1] != ring[2] && ring[2] != ring[0] {
        tris.push([ring[0], ring[1], ring[2]]);
    }
    tris
}

/// Watertight analytic extrusion of a 2D outer polygon with optional inner hole polygon,
/// centered symmetrically along the plane normal (`[-depth/2, +depth/2]`).
fn analytic_extrude_solid(
    plane: KitPlane,
    outer_clean: &[[f64; 2]],
    hole_clean: Option<&[[f64; 2]]>,
    depth: f64,
    tag: &str,
) -> EvaluatedSolid {
    let (origin, u, v, n) = plane.basis();
    let start_origin = sub3(origin, scale3(n, 0.5 * depth));
    let Some(hole_raw) = hole_clean else {
        return mesh_extrude_polygon(outer_clean, depth, start_origin, u, v);
    };

    let mut outer = outer_clean.to_vec();
    if polygon_signed_area(&outer) < 0.0 {
        outer.reverse();
    }
    let mut hole = hole_raw.to_vec();
    if polygon_signed_area(&hole) > 0.0 {
        hole.reverse();
    }

    let cap_tris = triangulate_poly_with_hole(&outer, &hole);
    if cap_tris.is_empty() {
        return mesh_extrude_polygon(&outer, depth, start_origin, u, v);
    }

    let no = outer.len();
    let nh = hole.len();
    let n_ring = no + nh;
    let mut verts = Vec::with_capacity(2 * n_ring);
    let end_origin = add3(origin, scale3(n, 0.5 * depth));

    for &[px, py] in outer.iter().chain(hole.iter()) {
        verts.push(add3(start_origin, add3(scale3(u, px), scale3(v, py))));
    }
    for &[px, py] in outer.iter().chain(hole.iter()) {
        verts.push(add3(end_origin, add3(scale3(u, px), scale3(v, py))));
    }

    let off = n_ring as u32;
    let mut tris = Vec::with_capacity(2 * cap_tris.len() + 2 * (no + nh));
    let mut face_ids = Vec::with_capacity(tris.capacity());

    // Bottom cap (face 0, CW -> normal -n) and top cap (face 1, CCW -> normal +n).
    for &[a, b, c] in &cap_tris {
        tris.push([a as u32, c as u32, b as u32]);
        face_ids.push(0u32);
        tris.push([off + a as u32, off + b as u32, off + c as u32]);
        face_ids.push(1u32);
    }

    // Outer side walls (face 2..2+no).
    let mut next_fid = 2u32;
    for i in 0..no {
        let j = (i + 1) % no;
        let b0 = i as u32;
        let b1 = j as u32;
        let t0 = off + b0;
        let t1 = off + b1;
        tris.push([b0, b1, t1]);
        face_ids.push(next_fid);
        tris.push([b0, t1, t0]);
        face_ids.push(next_fid);
        next_fid += 1;
    }

    // Inner hole side walls (CW hole -> outward normal points into the hole cavity).
    for k in 0..nh {
        let kn = (k + 1) % nh;
        let b0 = (no + k) as u32;
        let b1 = (no + kn) as u32;
        let t0 = off + b0;
        let t1 = off + b1;
        tris.push([b0, b1, t1]);
        face_ids.push(next_fid);
        tris.push([b0, t1, t0]);
        face_ids.push(next_fid);
        next_fid += 1;
    }

    build_evaluated_solid(verts, tris, &face_ids, 1, tag)
}

#[cfg(feature = "cad-solidcraft")]
fn sc_build_extrude(
    id: &str,
    plane: KitPlane,
    outer_clean: &[[f64; 2]],
    hole_clean: Option<&[[f64; 2]]>,
    depth: f64,
) -> Option<EvaluatedSolid> {
    let (origin, u, v, n) = plane.basis();
    let start_m = sub3(origin, scale3(n, 0.5 * depth));
    let plane_val = json!({
        "origin": [start_m[0] * M_TO_MM, start_m[1] * M_TO_MM, start_m[2] * M_TO_MM],
        "x_dir": u,
        "y_dir": v,
    });
    let outer_mm: Vec<[f64; 2]> = outer_clean.iter().map(|&[x, y]| [x * M_TO_MM, y * M_TO_MM]).collect();

    let mut host = SolidCraftHost::new(id);
    host.execute("sketch.create", json!({ "plane": plane_val, "name": "profile" })).ok()?;
    if host.execute("sketch.line", json!({ "points": outer_mm, "closed": true, "infer": false })).is_err() {
        let _ = host.execute("sketch.cancel", json!({}));
        return None;
    }
    if host.execute("sketch.finish", json!({})).is_err() {
        let _ = host.execute("sketch.cancel", json!({}));
        return None;
    }
    host.execute(
        "solid.extrude",
        json!({
            "sketch": "profile",
            "distance": depth * M_TO_MM,
            "direction": "positive",
            "operation": "new",
            "body_name": "body",
        }),
    )
    .ok()?;

    if let Some(hole) = hole_clean {
        let pad_m = 5e-4;
        let hole_start = sub3(origin, scale3(n, 0.5 * depth + pad_m));
        let hole_plane = json!({
            "origin": [hole_start[0] * M_TO_MM, hole_start[1] * M_TO_MM, hole_start[2] * M_TO_MM],
            "x_dir": u,
            "y_dir": v,
        });
        let hole_mm: Vec<[f64; 2]> = hole.iter().map(|&[x, y]| [x * M_TO_MM, y * M_TO_MM]).collect();
        host.execute("sketch.create", json!({ "plane": hole_plane, "name": "hole_profile" })).ok()?;
        if host.execute("sketch.line", json!({ "points": hole_mm, "closed": true, "infer": false })).is_err() {
            let _ = host.execute("sketch.cancel", json!({}));
            return None;
        }
        if host.execute("sketch.finish", json!({})).is_err() {
            let _ = host.execute("sketch.cancel", json!({}));
            return None;
        }
        host.execute(
            "solid.extrude",
            json!({
                "sketch": "hole_profile",
                "distance": (depth + 2.0 * pad_m) * M_TO_MM,
                "direction": "positive",
                "operation": "cut",
                "targets": ["body"],
            }),
        )
        .ok()?;
    }

    let solid = solid_from_host(&mut host, id)?;
    let expected_area = (poly_area_2d(outer_clean) - hole_clean.map(poly_area_2d).unwrap_or(0.0)).max(0.0);
    let expected_vol = expected_area * depth;
    let mp = compute_mass_props(&solid, 1.0);
    if expected_vol > 1e-12 && (mp.volume - expected_vol).abs() > 0.15 * expected_vol {
        return None;
    }
    Some(solid)
}

#[cfg(feature = "cad-solidcraft")]
fn sc_build_loft(
    id: &str,
    plane: KitPlane,
    stations: &[(f64, Vec<[f64; 2]>)],
    sx: f64,
    sy: f64,
    sz: f64,
) -> Option<EvaluatedSolid> {
    let (origin, u, v, n) = plane.basis();
    let mut host = SolidCraftHost::new(id);
    let mut sections_json = Vec::with_capacity(stations.len());
    for (idx, (z_off, pts)) in stations.iter().enumerate() {
        let st_orig = add3(origin, scale3(n, *z_off));
        let st_name = format!("station_{idx}");
        host.execute(
            "sketch.create",
            json!({
                "plane": {
                    "origin": [st_orig[0] * M_TO_MM, st_orig[1] * M_TO_MM, st_orig[2] * M_TO_MM],
                    "x_dir": u,
                    "y_dir": v,
                },
                "name": st_name,
            }),
        )
        .ok()?;
        let pts_mm: Vec<[f64; 2]> = pts.iter().map(|&[x, y]| [x * M_TO_MM, y * M_TO_MM]).collect();
        if host.execute("sketch.line", json!({ "points": pts_mm, "closed": true, "infer": false })).is_err() {
            let _ = host.execute("sketch.cancel", json!({}));
            return None;
        }
        if host.execute("sketch.finish", json!({})).is_err() {
            let _ = host.execute("sketch.cancel", json!({}));
            return None;
        }
        sections_json.push(json!({ "sketch": st_name }));
    }
    host.execute(
        "solid.loft",
        json!({
            "sections": sections_json,
            "operation": "new",
            "body_name": "loft_body",
        }),
    )
    .ok()?;
    let solid = solid_from_host(&mut host, id)?;
    // The smooth loft through widely differing section spacings can swell or pinch between stations: it must keep
    // the volume of the ruled loft of the stations (frustum rule per interval), as the extrude and revolve builders do.
    let mut expected_vol = 0.0;
    for w in stations.windows(2) {
        let (a0, a1) = (poly_area_2d(&w[0].1).abs(), poly_area_2d(&w[1].1).abs());
        expected_vol += (w[1].0 - w[0].0).abs() / 3.0 * (a0 + (a0 * a1).sqrt() + a1);
    }
    let mp = compute_mass_props(&solid, 1.0);
    if expected_vol > 1e-12 && (mp.volume - expected_vol).abs() > 0.12 * expected_vol {
        return None;
    }
    // Verify the NURBS loft stays strictly inside the part's nominal envelope (+0.5 mm tolerance,
    // well inside GAP = 2 mm) so stepped pedestals/links never bulge into adjacent parts.
    let (lo, hi) = solid.bbox;
    let tol = 5e-4;
    if lo[0] < -0.5 * sx - tol
        || hi[0] > 0.5 * sx + tol
        || lo[1] < -0.5 * sy - tol
        || hi[1] > 0.5 * sy + tol
        || lo[2] < -0.5 * sz - tol
        || hi[2] > 0.5 * sz + tol
    {
        return None;
    }
    Some(solid)
}

#[cfg(feature = "cad-solidcraft")]
fn sc_build_revolve(id: &str, axis: [f64; 3], clean_rh: &[[f64; 2]]) -> Option<EvaluatedSolid> {
    let (plane, ax) = revolve_plane_for_axis(axis);
    let (origin, u, v, _) = plane.basis();
    let pts_mm: Vec<[f64; 2]> = clean_rh.iter().map(|&[r, h]| [r * M_TO_MM, h * M_TO_MM]).collect();
    let mut host = SolidCraftHost::new(id);
    host.execute(
        "sketch.create",
        json!({
            "plane": {
                "origin": [origin[0] * M_TO_MM, origin[1] * M_TO_MM, origin[2] * M_TO_MM],
                "x_dir": u,
                "y_dir": v,
            },
            "name": "revolve_profile",
        }),
    )
    .ok()?;
    if host.execute("sketch.line", json!({ "points": pts_mm, "closed": true, "infer": false })).is_err() {
        let _ = host.execute("sketch.cancel", json!({}));
        return None;
    }
    if host.execute("sketch.finish", json!({})).is_err() {
        let _ = host.execute("sketch.cancel", json!({}));
        return None;
    }
    host.execute(
        "solid.revolve",
        json!({
            "sketch": "revolve_profile",
            "axis": {
                "origin": [0.0, 0.0, 0.0],
                "dir": ax,
            },
            "angle": "360 deg",
            "operation": "new",
            "body_name": "revolve_body",
        }),
    )
    .ok()?;
    let solid = solid_from_host(&mut host, id)?;
    // Verify revolved volume agrees with the exact Pappus meridian integral.
    let mut pappus_vol = 0.0;
    let n = clean_rh.len();
    for i in 0..n {
        let j = (i + 1) % n;
        let (r0, h0) = (clean_rh[i][0].max(0.0), clean_rh[i][1]);
        let (r1, h1) = (clean_rh[j][0].max(0.0), clean_rh[j][1]);
        pappus_vol += (PI / 3.0) * (h1 - h0) * (r0 * r0 + r0 * r1 + r1 * r1);
    }
    let expected_vol = pappus_vol.abs();
    let mp = compute_mass_props(&solid, 1.0);
    if expected_vol > 1e-12 && (mp.volume - expected_vol).abs() > 0.12 * expected_vol {
        return None;
    }
    Some(solid)
}

/// Construct a CCW chamfered-rectangle 2D loop centered at `(0, 0)` fitting strictly inside
/// `[-hx, +hx] x [-hy, +hy]`.
pub fn chamfered_rect_2d(hx: f64, hy: f64, chamfer: f64) -> Vec<[f64; 2]> {
    let c = chamfer.clamp(0.0, 0.35 * hx.min(hy));
    if c < 4e-4 {
        vec![[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]
    } else {
        vec![
            [hx - c, -hy],
            [hx, -hy + c],
            [hx, hy - c],
            [hx - c, hy],
            [-hx + c, hy],
            [-hx, hy - c],
            [-hx, -hy + c],
            [-hx + c, -hy],
        ]
    }
}

/// Register nominal box dimensions `(sx, sy, sz)` on `part` so `expose_param` lookups remain valid.
fn register_box_params(p: &mut CadPart, sx: f64, sy: f64, sz: f64) {
    p.add_param(CadParam::new("sx", sx.max(1e-3), "m"));
    p.add_param(CadParam::new("sy", sy.max(1e-3), "m"));
    p.add_param(CadParam::new("sz", sz.max(1e-3), "m"));
}

/// Register nominal cylindrical dimensions `(radius, height)` on `part` for `expose_param`.
fn register_cyl_params(p: &mut CadPart, radius: f64, height: f64) {
    p.add_param(CadParam::new("radius", radius.max(5e-4), "m"));
    p.add_param(CadParam::new("height", height.max(1e-3), "m"));
}

/// Compute an orthonormal basis `(u, ax)` for revolution around unit axis `ax`.
#[cfg(feature = "cad-solidcraft")]
fn revolve_plane_for_axis(axis: [f64; 3]) -> (KitPlane, [f64; 3]) {
    let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let ax = if l > 1e-12 { [axis[0] / l, axis[1] / l, axis[2] / l] } else { [0.0, 0.0, 1.0] };
    let ref_v = if ax[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let raw_u =
        [ref_v[1] * ax[2] - ref_v[2] * ax[1], ref_v[2] * ax[0] - ref_v[0] * ax[2], ref_v[0] * ax[1] - ref_v[1] * ax[0]];
    let ul = (raw_u[0] * raw_u[0] + raw_u[1] * raw_u[1] + raw_u[2] * raw_u[2]).sqrt();
    let u = [raw_u[0] / ul, raw_u[1] / ul, raw_u[2] / ul];
    let plane = KitPlane::Custom { origin: [0.0, 0.0, 0.0], x_axis: u, y_axis: ax };
    (plane, ax)
}

/// Create a 100%-watertight extruded 2D-profile [`CadPart`] centered at `[0, 0, 0]`.
///
/// The extruded depth is symmetric along the sketch plane normal; `depth_param` selects `"sx"`,
/// `"sy"`, or `"sz"` as the extrusion depth.
pub fn make_profile_extrude_part(
    id: &str,
    name: &str,
    material: &str,
    plane: KitPlane,
    outer_pts: &[[f64; 2]],
    hole_pts: Option<&[[f64; 2]]>,
    depth_param: &str,
    sx: f64,
    sy: f64,
    sz: f64,
) -> CadPart {
    let clean_outer = clean_closed_poly(outer_pts);
    if clean_outer.len() < 3 || poly_area_2d(&clean_outer) < 1e-10 {
        return make_box_part(id, name, material, sx, sy, sz);
    }
    let clean_hole: Option<Vec<[f64; 2]>> = hole_pts.and_then(|h| {
        let ch = clean_closed_poly(h);
        if ch.len() >= 3 && poly_area_2d(&ch) >= 1e-10 { Some(ch) } else { None }
    });
    let depth = match depth_param {
        "sx" => sx.max(1e-3),
        "sy" => sy.max(1e-3),
        _ => sz.max(1e-3),
    };

    let fallback = || analytic_extrude_solid(plane, &clean_outer, clean_hole.as_deref(), depth, id);
    #[cfg(feature = "cad-solidcraft")]
    let solid = sc_build_extrude(id, plane, &clean_outer, clean_hole.as_deref(), depth).unwrap_or_else(fallback);
    #[cfg(not(feature = "cad-solidcraft"))]
    let solid = fallback();

    let mut p = CadPart::from_solid(id, name, &solid, format!("kit:{id}"));
    p.material_id = Some(material.into());
    register_box_params(&mut p, sx, sy, sz);
    p
}

/// Create a vertically chamfered rectangular housing [`CadPart`] fitting strictly inside
/// `[-sx/2, sx/2] x [-sy/2, sy/2] x [-sz/2, sz/2]`.
pub fn make_chamfered_box_part(
    id: &str,
    name: &str,
    material: &str,
    sx: f64,
    sy: f64,
    sz: f64,
    chamfer: f64,
) -> CadPart {
    let hx = 0.5 * sx.max(1e-3);
    let hy = 0.5 * sy.max(1e-3);
    let pts = chamfered_rect_2d(hx, hy, chamfer);
    make_profile_extrude_part(id, name, material, KitPlane::XY, &pts, None, "sz", sx, sy, sz)
}

/// Create a 3D multi-station lofted solid [`CadPart`] along Z (or X / Y) with beveled top and
/// bottom faces, staying strictly inside `[-sx/2, sx/2] x [-sy/2, sy/2] x [-sz/2, sz/2]`.
///
/// `stations` contains `(z_offset_m, half_x_m, half_y_m, corner_chamfer_m)` ordered with strictly
/// increasing `z_offset_m` along the loft axis (`axis`: `'x'`, `'y'`, or `'z'`).
pub fn make_lofted_box_part(
    id: &str,
    name: &str,
    material: &str,
    axis: char,
    stations: &[(f64, f64, f64, f64)],
    sx: f64,
    sy: f64,
    sz: f64,
) -> CadPart {
    if stations.len() < 2 {
        return make_box_part(id, name, material, sx, sy, sz);
    }
    let sx = sx.max(1e-3);
    let sy = sy.max(1e-3);
    let sz = sz.max(1e-3);
    let plane = match axis {
        'x' | 'X' => KitPlane::YZ,
        'y' | 'Y' => KitPlane::Custom { origin: [0.0, 0.0, 0.0], x_axis: [0.0, 0.0, 1.0], y_axis: [1.0, 0.0, 0.0] },
        _ => KitPlane::XY,
    };

    let mut filtered_stations: Vec<(f64, Vec<[f64; 2]>)> = Vec::with_capacity(stations.len());
    let mut prev_z = f64::NEG_INFINITY;
    for &(z_off, ha, hb, ch) in stations {
        if z_off - prev_z < 4e-4 {
            continue;
        }
        prev_z = z_off;
        let pts = clean_closed_poly(&chamfered_rect_2d(ha.max(1e-3), hb.max(1e-3), ch));
        if pts.len() < 3 || poly_area_2d(&pts) < 1e-10 {
            return make_box_part(id, name, material, sx, sy, sz);
        }
        filtered_stations.push((z_off, pts));
    }
    if filtered_stations.len() < 2 {
        return make_box_part(id, name, material, sx, sy, sz);
    }

    let fallback = || {
        let (origin, u, v, n) = plane.basis();
        let sections_3d: Vec<Vec<[f64; 3]>> = filtered_stations
            .iter()
            .map(|(z_off, pts)| {
                let st_orig = add3(origin, scale3(n, *z_off));
                pts.iter().map(|&[px, py]| add3(st_orig, add3(scale3(u, px), scale3(v, py)))).collect()
            })
            .collect();
        mesh_loft_polygons(&sections_3d)
    };
    #[cfg(feature = "cad-solidcraft")]
    let solid = sc_build_loft(id, plane, &filtered_stations, sx, sy, sz).unwrap_or_else(fallback);
    #[cfg(not(feature = "cad-solidcraft"))]
    let solid = fallback();

    let mut p = CadPart::from_solid(id, name, &solid, format!("kit:{id}"));
    p.material_id = Some(material.into());
    register_box_params(&mut p, sx, sy, sz);
    p
}

/// Create a 3D beveled industrial housing (chamfered on vertical edges + top/bottom perimeter bevels),
/// fitting strictly inside `[-sx/2, sx/2] x [-sy/2, sy/2] x [-sz/2, sz/2]`.
pub fn make_beveled_housing_part(
    id: &str,
    name: &str,
    material: &str,
    sx: f64,
    sy: f64,
    sz: f64,
    bevel: f64,
) -> CadPart {
    let hx = 0.5 * sx.max(1e-3);
    let hy = 0.5 * sy.max(1e-3);
    let hz = 0.5 * sz.max(1e-3);
    let b = bevel.clamp(0.0, 0.22 * sx.min(sy).min(sz));
    if b < 1.5e-3 || hz - b < 1e-3 {
        return make_chamfered_box_part(id, name, material, sx, sy, sz, b);
    }
    let ch_mid = (1.3 * b).min(0.28 * hx.min(hy));
    let ch_end = (0.9 * b).min(0.28 * (hx - b).min(hy - b));
    let stations = [
        (-hz, hx - b, hy - b, ch_end),
        (-hz + b, hx, hy, ch_mid),
        (hz - b, hx, hy, ch_mid),
        (hz, hx - b, hy - b, ch_end),
    ];
    make_lofted_box_part(id, name, material, 'z', &stations, sx, sy, sz)
}

/// Create a stepped, flanged industrial floor pedestal (wide baseplate -> chamfered tapered
/// column -> top mounting flange), fitting strictly inside `[-sx/2, sx/2] x [-sy/2, sy/2] x [-sz/2, sz/2]`.
pub fn make_ribbed_pedestal_part(id: &str, name: &str, material: &str, sx: f64, sy: f64, sz: f64) -> CadPart {
    let hx = 0.5 * sx.max(1e-3);
    let hy = 0.5 * sy.max(1e-3);
    let hz = 0.5 * sz.max(1e-3);
    if sz < 0.08 || sx.min(sy) < 0.06 {
        return make_chamfered_box_part(id, name, material, sx, sy, sz, 0.08 * sx.min(sy));
    }
    let plate_t = (0.07 * sz).clamp(0.014, 0.045);
    let col_hx = hx * 0.72;
    let col_hy = hy * 0.72;
    let top_hx = hx * 0.90;
    let top_hy = hy * 0.90;
    let ch_base = 0.14 * hx.min(hy);
    let ch_col = 0.18 * col_hx.min(col_hy);
    let stations = [
        (-hz, hx, hy, ch_base),
        (-hz + plate_t, hx, hy, ch_base),
        (-hz + plate_t + 0.025 * sz, col_hx * 1.04, col_hy * 1.04, ch_col),
        (hz - plate_t - 0.025 * sz, col_hx * 0.94, col_hy * 0.94, ch_col),
        (hz - plate_t, top_hx, top_hy, ch_base * 0.9),
        (hz, top_hx, top_hy, ch_base * 0.9),
    ];
    make_lofted_box_part(id, name, material, 'z', &stations, sx, sy, sz)
}

/// Analytical mass estimate (`kg`) matching [`make_ribbed_pedestal_part`].
pub fn ribbed_pedestal_mass(sx: f64, sy: f64, sz: f64, mat: &str) -> f64 {
    if sz < 0.08 || sx.min(sy) < 0.06 {
        return box_mass(sx, sy, sz, mat) * 0.98;
    }
    let hx = 0.5 * sx;
    let hy = 0.5 * sy;
    let hz = 0.5 * sz;
    let plate_t = (0.07 * sz).clamp(0.014, 0.045);
    let col_hx = hx * 0.72;
    let col_hy = hy * 0.72;
    let top_hx = hx * 0.90;
    let top_hy = hy * 0.90;
    let ch_base = 0.14 * hx.min(hy);
    let ch_col = 0.18 * col_hx.min(col_hy);
    let area = |a: f64, b: f64, c: f64| 4.0 * a * b - 2.0 * c * c;
    let stations = [
        (-hz, area(hx, hy, ch_base)),
        (-hz + plate_t, area(hx, hy, ch_base)),
        (-hz + plate_t + 0.025 * sz, area(col_hx * 1.04, col_hy * 1.04, ch_col)),
        (hz - plate_t - 0.025 * sz, area(col_hx * 0.94, col_hy * 0.94, ch_col)),
        (hz - plate_t, area(top_hx, top_hy, ch_base * 0.9)),
        (hz, area(top_hx, top_hy, ch_base * 0.9)),
    ];
    loft_mass(&stations, mat)
}

/// Create an articulated robot arm link housing with flared end joint knuckles and tapered
/// chamfered midsection along `axis` (`'x'` or `'z'`), fitting strictly inside `[-sx/2, sx/2] x [-sy/2, sy/2] x [-sz/2, sz/2]`.
pub fn make_robot_arm_link_part(
    id: &str,
    name: &str,
    material: &str,
    axis: char,
    sx: f64,
    sy: f64,
    sz: f64,
) -> CadPart {
    let (len, ha, hb) = match axis {
        'x' | 'X' => (sx, 0.5 * sy, 0.5 * sz),
        'y' | 'Y' => (sy, 0.5 * sz, 0.5 * sx),
        _ => (sz, 0.5 * sx, 0.5 * sy),
    };
    let hl = 0.5 * len.max(1e-3);
    if len < 0.08 {
        return make_chamfered_box_part(id, name, material, sx, sy, sz, 0.18 * sx.min(sy));
    }
    let kn = (0.14 * len).clamp(0.016, 0.28 * len).min(0.085);
    let ch_k = 0.30 * ha.min(hb);
    let ch_m = 0.28 * (0.76 * ha).min(0.76 * hb);
    let stations = [
        (-hl, ha * 0.88, hb * 0.88, ch_k * 0.9),
        (-hl + 0.015 * len, ha, hb, ch_k),
        (-hl + kn, ha * 0.96, hb * 0.96, ch_k),
        (-hl + kn + 0.04 * len, ha * 0.80, hb * 0.80, ch_m),
        (hl - kn - 0.04 * len, ha * 0.72, hb * 0.72, ch_m * 0.9),
        (hl - kn, ha * 0.90, hb * 0.90, ch_k * 0.9),
        (hl - 0.015 * len, ha * 0.94, hb * 0.94, ch_k * 0.9),
        (hl, ha * 0.82, hb * 0.82, ch_k * 0.8),
    ];
    make_lofted_box_part(id, name, material, axis, &stations, sx, sy, sz)
}

/// Create a structural C-channel side rail extruded along X (`depth = Param("sx")`), with upper
/// and lower horizontal flanges and recessed web, fitting strictly inside `[-sx/2, sx/2] x [-sy/2, sy/2] x [-sz/2, sz/2]`.
pub fn make_c_channel_x_part(
    id: &str,
    name: &str,
    material: &str,
    sx: f64,
    sy: f64,
    sz: f64,
    open_pos_y: bool,
) -> CadPart {
    let hy = 0.5 * sy.max(1e-3);
    let hz = 0.5 * sz.max(1e-3);
    let web_t = (0.28 * sy).clamp(0.004, 0.40 * sy);
    let flg_t = (0.20 * sz).clamp(0.004, 0.32 * sz);
    if sy < 0.010 || sz < 0.015 {
        return make_box_part(id, name, material, sx, sy, sz);
    }
    // KitPlane::YZ maps sketch (u -> +Y, v -> +Z), normal +X.
    let pts = if open_pos_y {
        vec![
            [-hy, -hz],
            [hy, -hz],
            [hy, -hz + flg_t],
            [-hy + web_t, -hz + flg_t],
            [-hy + web_t, hz - flg_t],
            [hy, hz - flg_t],
            [hy, hz],
            [-hy, hz],
        ]
    } else {
        vec![
            [-hy, -hz],
            [hy, -hz],
            [hy, hz],
            [-hy, hz],
            [-hy, hz - flg_t],
            [hy - web_t, hz - flg_t],
            [hy - web_t, -hz + flg_t],
            [-hy, -hz + flg_t],
        ]
    };
    make_profile_extrude_part(id, name, material, KitPlane::YZ, &pts, None, "sx", sx, sy, sz)
}

/// Analytical mass (`kg`) of [`make_c_channel_x_part`].
pub fn c_channel_x_mass(sx: f64, sy: f64, sz: f64, mat: &str) -> f64 {
    if sy < 0.010 || sz < 0.015 {
        return box_mass(sx, sy, sz, mat);
    }
    let web_t = (0.28 * sy).clamp(0.004, 0.40 * sy);
    let flg_t = (0.20 * sz).clamp(0.004, 0.32 * sz);
    let area = sy * sz - (sy - web_t) * (sz - 2.0 * flg_t);
    area * sx * omp_cad::material_density_kg_m3(Some(mat))
}

/// Create a structural I-beam / H-column cross-section extruded along `axis` (`'x'`, `'y'`, or `'z'`),
/// fitting strictly inside `[-sx/2, sx/2] x [-sy/2, sy/2] x [-sz/2, sz/2]`.
pub fn make_ibeam_part(id: &str, name: &str, material: &str, axis: char, sx: f64, sy: f64, sz: f64) -> CadPart {
    let (plane, depth_param, w, h) = match axis {
        'x' | 'X' => (KitPlane::YZ, "sx", sy, sz),
        'y' | 'Y' => (KitPlane::XZ, "sy", sx, sz),
        _ => (KitPlane::XY, "sz", sx, sy),
    };
    if w < 0.025 || h < 0.025 {
        return make_chamfered_box_part(id, name, material, sx, sy, sz, 0.08 * sx.min(sy));
    }
    let hw = 0.5 * w;
    let hh = 0.5 * h;
    let tf = (0.22 * h).clamp(0.006, 0.32 * h);
    let tw = (0.30 * w).clamp(0.006, 0.42 * w);
    let htw = 0.5 * tw;
    let pts = [
        [-hw, -hh],
        [hw, -hh],
        [hw, -hh + tf],
        [htw, -hh + tf],
        [htw, hh - tf],
        [hw, hh - tf],
        [hw, hh],
        [-hw, hh],
        [-hw, hh - tf],
        [-htw, hh - tf],
        [-htw, -hh + tf],
        [-hw, -hh + tf],
    ];
    make_profile_extrude_part(id, name, material, plane, &pts, None, depth_param, sx, sy, sz)
}

/// Analytical mass (`kg`) of [`make_ibeam_part`].
pub fn ibeam_mass(axis: char, sx: f64, sy: f64, sz: f64, mat: &str) -> f64 {
    let (w, h, len) = match axis {
        'x' | 'X' => (sy, sz, sx),
        'y' | 'Y' => (sx, sz, sy),
        _ => (sx, sy, sz),
    };
    if w < 0.025 || h < 0.025 {
        return box_mass(sx, sy, sz, mat) * 0.98;
    }
    let tf = (0.22 * h).clamp(0.006, 0.32 * h);
    let tw = (0.30 * w).clamp(0.006, 0.42 * w);
    let area = w * h - (w - tw) * (h - 2.0 * tf);
    area * len * omp_cad::material_density_kg_m3(Some(mat))
}

/// Create a machined worktable with recessed longitudinal slots along X (`depth = Param("sx")`)
/// and beveled underside apron, fitting strictly inside `[-sx/2, sx/2] x [-sy/2, sy/2] x [-sz/2, sz/2]`.
pub fn make_tslot_table_part(
    id: &str,
    name: &str,
    material: &str,
    sx: f64,
    sy: f64,
    sz: f64,
    n_slots: usize,
) -> CadPart {
    let hy = 0.5 * sy.max(1e-3);
    let hz = 0.5 * sz.max(1e-3);
    let n = n_slots.clamp(2, 6);
    let slot_w = (sy / (n as f64 * 4.5)).clamp(0.008, 0.022);
    let slot_d = (0.24 * sz).clamp(0.006, 0.022);
    let apron = (0.14 * sz).clamp(0.004, 0.018);
    if sy < 0.12 || sz < 0.025 {
        return make_chamfered_box_part(id, name, material, sx, sy, sz, 0.05 * sx.min(sy));
    }
    // YZ profile (u = Y, v = Z): CCW starting bottom-left with beveled bottom corners and top grooves.
    let mut pts = Vec::with_capacity(6 + 4 * n);
    pts.push([-hy + apron, -hz]);
    pts.push([hy - apron, -hz]);
    pts.push([hy, -hz + apron]);
    pts.push([hy, hz]);
    // Traverse top face right-to-left carving rectangular slot recesses.
    for i in (0..n).rev() {
        let frac = ((i as f64) + 0.5) / (n as f64);
        let yc = -hy + 0.10 * sy + frac * (0.80 * sy);
        let y_hi = yc + 0.5 * slot_w;
        let y_lo = yc - 0.5 * slot_w;
        pts.push([y_hi, hz]);
        pts.push([y_hi, hz - slot_d]);
        pts.push([y_lo, hz - slot_d]);
        pts.push([y_lo, hz]);
    }
    pts.push([-hy, hz]);
    pts.push([-hy, -hz + apron]);
    make_profile_extrude_part(id, name, material, KitPlane::YZ, &pts, None, "sx", sx, sy, sz)
}

/// Create a stepped cast-iron machine column or C-frame headstock (`YZ` stepped profile extruded
/// along X, `depth = Param("sx")`), fitting strictly inside `[-sx/2, sx/2] x [-sy/2, sy/2] x [-sz/2, sz/2]`.
pub fn make_stepped_column_part(id: &str, name: &str, material: &str, sx: f64, sy: f64, sz: f64) -> CadPart {
    let hy = 0.5 * sy.max(1e-3);
    let hz = 0.5 * sz.max(1e-3);
    if sy < 0.10 || sz < 0.20 {
        return make_chamfered_box_part(id, name, material, sx, sy, sz, 0.08 * sx.min(sy));
    }
    let foot_h = (0.12 * sz).clamp(0.03, 0.14);
    let head_h = (0.14 * sz).clamp(0.04, 0.16);
    let back_step = 0.14 * sy;
    let pts = [
        [-hy, -hz],
        [hy, -hz],
        [hy, -hz + foot_h],
        [hy - back_step, -hz + foot_h + 0.05 * sz],
        [hy - back_step, hz - head_h],
        [hy - 0.04 * sy, hz - 0.04 * sz],
        [hy - 0.08 * sy, hz],
        [-hy, hz],
    ];
    make_profile_extrude_part(id, name, material, KitPlane::YZ, &pts, None, "sx", sx, sy, sz)
}

/// Create an L-shaped mounting bracket or fixture stop block extruded along `axis` (`'x'` or `'y'`).
pub fn make_l_bracket_part(id: &str, name: &str, material: &str, axis: char, sx: f64, sy: f64, sz: f64) -> CadPart {
    let (plane, depth_param, w, h) = match axis {
        'x' | 'X' => (KitPlane::YZ, "sx", sy, sz),
        _ => (KitPlane::XZ, "sy", sx, sz),
    };
    let hw = 0.5 * w.max(1e-3);
    let hh = 0.5 * h.max(1e-3);
    let leg_t = (0.34 * w.min(h)).clamp(0.004, 0.45 * w.min(h));
    let pts = [[-hw, -hh], [hw, -hh], [hw, -hh + leg_t], [-hw + leg_t, -hh + leg_t], [-hw + leg_t, hh], [-hw, hh]];
    make_profile_extrude_part(id, name, material, plane, &pts, None, depth_param, sx, sy, sz)
}

/// Create a framed rectangular guard/fence panel with a real recessed inner viewing opening
/// (using `Extrude` with an outer loop + single inner hole), fitting strictly inside `[-sx/2, sx/2] x [-sy/2, sy/2] x [-sz/2, sz/2]`.
///
/// `normal_axis` is `'x'` (panel in YZ plane, depth along X) or `'y'` (panel in XZ plane, depth along Y).
pub fn make_window_frame_part(
    id: &str,
    name: &str,
    material: &str,
    normal_axis: char,
    sx: f64,
    sy: f64,
    sz: f64,
    frame_w: f64,
) -> CadPart {
    let (plane, depth_param, w, h) = match normal_axis {
        'x' | 'X' => (KitPlane::YZ, "sx", sy, sz),
        _ => (KitPlane::XZ, "sy", sx, sz),
    };
    let hw = 0.5 * w.max(1e-3);
    let hh = 0.5 * h.max(1e-3);
    let fw = frame_w.clamp(0.025, 0.38 * w.min(h));
    if w - 2.0 * fw < 0.06 || h - 2.0 * fw < 0.06 {
        return make_box_part(id, name, material, sx, sy, sz);
    }
    let outer = [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]];
    let iw = hw - fw;
    let ih = hh - fw;
    let hole = [[-iw, -ih], [-iw, ih], [iw, ih], [iw, -ih]];
    make_profile_extrude_part(id, name, material, plane, &outer, Some(&hole), depth_param, sx, sy, sz)
}

/// Analytical mass (`kg`) of [`make_window_frame_part`].
pub fn window_frame_mass(normal_axis: char, sx: f64, sy: f64, sz: f64, frame_w: f64, mat: &str) -> f64 {
    let (w, h, t) = match normal_axis {
        'x' | 'X' => (sy, sz, sx),
        _ => (sx, sz, sy),
    };
    let fw = frame_w.clamp(0.025, 0.38 * w.min(h));
    if w - 2.0 * fw < 0.06 || h - 2.0 * fw < 0.06 {
        return box_mass(sx, sy, sz, mat);
    }
    let area = w * h - (w - 2.0 * fw) * (h - 2.0 * fw);
    area * t * omp_cad::material_density_kg_m3(Some(mat))
}

/// Create a triangular/convex fillet weld bead (`YZ` right-triangle extruded along X) for T-joint weldments.
pub fn make_fillet_weld_bead_part(
    id: &str,
    name: &str,
    material: &str,
    len: f64,
    leg: f64,
    pos_y_side: bool,
) -> CadPart {
    let hl = 0.5 * leg.max(2e-3);
    // In local YZ (u = Y, v = Z), hypotenuse faces away from the web-flange corner with slight weld crown.
    let pts = if pos_y_side {
        vec![[-hl, -hl], [hl, -hl], [0.08 * hl, 0.08 * hl], [-hl, hl]]
    } else {
        vec![[-hl, -hl], [hl, -hl], [hl, hl], [-0.08 * hl, 0.08 * hl]]
    };
    make_profile_extrude_part(id, name, material, KitPlane::YZ, &pts, None, "sx", len, leg, leg)
}

/// Create a crowned V-groove butt-weld fusion seam (`XZ` crowned profile extruded along Y).
pub fn make_butt_weld_seam_part(id: &str, name: &str, material: &str, bw: f64, len: f64, bead_h: f64) -> CadPart {
    let hx = 0.5 * bw.max(2e-3);
    let hz = 0.5 * bead_h.max(2e-3);
    let crown = (0.18 * bead_h).clamp(0.0008, 0.30 * bead_h);
    let root = hx * 0.62;
    let pts = [[-root, -hz], [root, -hz], [hx, hz - crown], [0.45 * hx, hz], [-0.45 * hx, hz], [-hx, hz - crown]];
    make_profile_extrude_part(id, name, material, KitPlane::XZ, &pts, None, "sy", bw, len, bead_h)
}

/// Create a 100%-watertight 360-deg revolved solid [`CadPart`] around `axis` from meridian
/// profile `profile_rh` (`[radius_m, axial_m]`, `radius_m >= 0`).
pub fn make_revolved_profile_part(
    id: &str,
    name: &str,
    material: &str,
    axis: [f64; 3],
    profile_rh: &[[f64; 2]],
    segments: usize,
    radius_param: f64,
    height_param: f64,
) -> CadPart {
    let clean = clean_closed_poly(profile_rh);
    if clean.len() < 3 || poly_area_2d(&clean) < 1e-10 {
        return make_cyl_part(id, name, material, axis, radius_param, height_param, segments);
    }
    let segs = segments.max(14);
    let fallback = || rotate_solid_z_to_axis(mesh_revolve_polygon(&clean, TAU, segs), axis, id);
    #[cfg(feature = "cad-solidcraft")]
    let solid = sc_build_revolve(id, axis, &clean).unwrap_or_else(fallback);
    #[cfg(not(feature = "cad-solidcraft"))]
    let solid = fallback();

    let mut p = CadPart::from_solid(id, name, &solid, format!("kit:{id}"));
    p.material_id = Some(material.into());
    register_cyl_params(&mut p, radius_param, height_param);
    p
}

/// Create a stepped motor / harmonic-drive joint drum with mounting flange, ribbed waist, and
/// chamfered end-cap collar, fitting strictly inside `(radius, ±height/2)`.
pub fn make_stepped_drum_part(
    id: &str,
    name: &str,
    material: &str,
    axis: [f64; 3],
    radius: f64,
    height: f64,
    segments: usize,
) -> CadPart {
    let r = radius.max(1e-3);
    let h = height.max(2e-3);
    let hh = 0.5 * h;
    if r < 0.008 || h < 0.016 {
        return make_cyl_part(id, name, material, axis, r, h, segments);
    }
    let ch = (0.08 * r.min(h)).clamp(0.001, 0.012);
    let flg_h = (0.16 * h).clamp(0.004, 0.032);
    let r_waist = r * 0.88;
    let r_cap = r * 0.94;
    let prof = [
        [0.0, -hh],
        [r - ch, -hh],
        [r, -hh + ch],
        [r, -hh + flg_h],
        [r_waist, -hh + flg_h + ch],
        [r_waist, hh - flg_h - ch],
        [r_cap, hh - flg_h],
        [r_cap, hh - ch],
        [r_cap - ch, hh],
        [0.0, hh],
    ];
    make_revolved_profile_part(id, name, material, axis, &prof, segments, r, h)
}

/// Create a conveyor roller or crowned drive pulley with recessed axle journals and chamfered
/// barrel shoulders, fitting strictly inside `(radius, ±height/2)`.
pub fn make_roller_part(
    id: &str,
    name: &str,
    material: &str,
    axis: [f64; 3],
    radius: f64,
    length: f64,
    segments: usize,
) -> CadPart {
    if radius < 0.008 || length < 0.04 {
        return make_cyl_part(id, name, material, axis, radius, length, segments);
    }
    let r = radius;
    let l = length;
    let hl = 0.5 * l;
    let stub = (0.045 * l).clamp(0.006, 0.024);
    let r_axle = (r * 0.38).max(0.004);
    let r_end = r * 0.94;
    let ch = (0.10 * r).clamp(0.0015, 0.006);
    let prof = [
        [0.0, -hl],
        [r_axle, -hl],
        [r_axle, -hl + stub],
        [r_end, -hl + stub],
        [r, -hl + stub + ch],
        [r, hl - stub - ch],
        [r_end, hl - stub],
        [r_axle, hl - stub],
        [r_axle, hl],
        [0.0, hl],
    ];
    make_revolved_profile_part(id, name, material, axis, &prof, segments, r, l)
}

/// Create a traction wheel with chamfered tire shoulder, recessed hub dish, and central axle boss,
/// fitting strictly inside `(radius, ±width/2)`.
pub fn make_wheel_hub_part(
    id: &str,
    name: &str,
    material: &str,
    axis: [f64; 3],
    radius: f64,
    width: f64,
    segments: usize,
) -> CadPart {
    if radius < 0.015 || width < 0.010 {
        return make_cyl_part(id, name, material, axis, radius, width, segments);
    }
    let r = radius;
    let w = width;
    let hw = 0.5 * w;
    let ch = (0.14 * w).clamp(0.002, 0.010);
    let dish = (0.20 * w).clamp(0.003, 0.012);
    let r_rim = r * 0.72;
    let r_hub = r * 0.30;
    let prof = [
        [0.0, -hw],
        [r_hub, -hw],
        [r_hub, -hw + dish],
        [r_rim, -hw + dish],
        [r_rim + ch, -hw],
        [r - ch, -hw],
        [r, -hw + ch],
        [r, hw - ch],
        [r - ch, hw],
        [r_rim + ch, hw],
        [r_rim, hw - dish],
        [r_hub, hw - dish],
        [r_hub, hw],
        [0.0, hw],
    ];
    make_revolved_profile_part(id, name, material, axis, &prof, segments, r, w)
}

/// Create a stepped machining spindle nose / chuck / nutrunner / extruder cartridge with bearing
/// collar, stepped body, and tapered tool nose, fitting strictly inside `(radius, ±height/2)`.
pub fn make_spindle_nose_part(
    id: &str,
    name: &str,
    material: &str,
    axis: [f64; 3],
    radius: f64,
    height: f64,
    segments: usize,
) -> CadPart {
    if radius < 0.006 || height < 0.020 {
        return make_cyl_part(id, name, material, axis, radius, height, segments);
    }
    let r = radius;
    let h = height;
    let hh = 0.5 * h;
    let r_tip = (r * 0.48).max(0.003);
    let r_mid = r * 0.80;
    let ch = (0.06 * r.min(h)).clamp(0.001, 0.008);
    let prof = [
        [0.0, -hh],
        [r_tip, -hh],
        [r_tip, -hh + 0.16 * h],
        [r_mid, -hh + 0.32 * h],
        [r_mid, hh - 0.32 * h],
        [r, hh - 0.28 * h],
        [r, hh - ch],
        [r - ch, hh],
        [0.0, hh],
    ];
    make_revolved_profile_part(id, name, material, axis, &prof, segments, r, h)
}

/// Create a stepped GMAW/WAAM welding torch or fiber laser cutting head with upper mounting
/// collar, stepped cooling jacket, tapered copper nozzle shroud, and tip orifice, fitting strictly
/// inside bottom radius `r_bot` and top radius `r_top` across `[-height/2, +height/2]`.
pub fn make_torch_nozzle_part(
    id: &str,
    name: &str,
    material: &str,
    axis: [f64; 3],
    r_bot: f64,
    r_top: f64,
    height: f64,
    segments: usize,
) -> CadPart {
    if r_bot < 0.004 || r_top < r_bot + 0.005 || height < 0.04 {
        return make_cone_part(id, name, material, axis, r_bot, r_top, height, segments);
    }
    let rb = r_bot;
    let rt = r_top;
    let h = height;
    let hh = 0.5 * h;
    let r_mid = 0.62 * rt + 0.38 * rb;
    let r_neck = (rt * 0.84).max(r_mid + 0.0015).min(rt * 0.96);
    let r_tip_collar = (rb * 1.15).min(r_mid);
    let prof = [
        [0.0, -hh],
        [rb, -hh],
        [r_tip_collar, -hh + 0.10 * h],
        [r_mid, -hh + 0.38 * h],
        [r_mid, -hh + 0.56 * h],
        [r_neck, -hh + 0.62 * h],
        [r_neck, hh - 0.18 * h],
        [rt, hh - 0.14 * h],
        [rt, hh],
        [0.0, hh],
    ];
    make_revolved_profile_part(id, name, material, axis, &prof, segments, rt, h)
}

/// Create a hollow ASME-style raised-face pipe flange (`r_bore > 0`) with raised sealing face,
/// beveled rim, and outer hub fillet, fitting strictly inside `(r_flange, ±thickness/2)`.
pub fn make_pipe_flange_part(
    id: &str,
    name: &str,
    material: &str,
    axis: [f64; 3],
    r_bore: f64,
    r_flange: f64,
    thickness: f64,
    raised_face_pos: bool,
    segments: usize,
) -> CadPart {
    let ri = r_bore.clamp(0.004, 0.72 * r_flange);
    let ro = r_flange.max(ri + 0.015);
    let t = thickness.max(0.010);
    let ht = 0.5 * t;
    let rf_h = (0.14 * t).clamp(0.0015, 0.004);
    let r_rf = ri + 0.45 * (ro - ri);
    let ch = (0.10 * t).clamp(0.001, 0.004);
    let prof = if raised_face_pos {
        vec![
            [ri, -ht],
            [ro - ch, -ht],
            [ro, -ht + ch],
            [ro, ht - rf_h - ch],
            [ro - ch, ht - rf_h],
            [r_rf, ht - rf_h],
            [r_rf, ht],
            [ri, ht],
        ]
    } else {
        vec![
            [ri, -ht],
            [r_rf, -ht],
            [r_rf, -ht + rf_h],
            [ro - ch, -ht + rf_h],
            [ro, -ht + rf_h + ch],
            [ro, ht - ch],
            [ro - ch, ht],
            [ri, ht],
        ]
    };
    make_revolved_profile_part(id, name, material, axis, &prof, segments, ro, t)
}

/// Create a hollow annular pipe stub / gasket ring / fume duct (`r_in` to `r_out`) with chamfered ends.
pub fn make_hollow_pipe_part(
    id: &str,
    name: &str,
    material: &str,
    axis: [f64; 3],
    r_in: f64,
    r_out: f64,
    length: f64,
    segments: usize,
) -> CadPart {
    let ro = r_out.max(0.005);
    let ri = r_in.clamp(0.002, ro - 0.0025);
    let hl = 0.5 * length.max(0.003);
    let ch = (0.12 * (ro - ri)).min(0.15 * length);
    let prof = if ch >= 6e-4 {
        vec![[ri, -hl], [ro - ch, -hl], [ro, -hl + ch], [ro, hl - ch], [ro - ch, hl], [ri, hl]]
    } else {
        vec![[ri, -hl], [ro, -hl], [ro, hl], [ri, hl]]
    };
    make_revolved_profile_part(id, name, material, axis, &prof, segments, ro, length)
}

/// Create a 360-deg optical LiDAR scanner turret with base collar, recessed optical window band,
/// and beveled top dome cap, fitting strictly inside `(radius, ±height/2)`.
pub fn make_lidar_head_part(
    id: &str,
    name: &str,
    material: &str,
    axis: [f64; 3],
    radius: f64,
    height: f64,
    segments: usize,
) -> CadPart {
    if radius < 0.015 || height < 0.025 {
        return make_cyl_part(id, name, material, axis, radius, height, segments);
    }
    let r = radius;
    let h = height;
    let hh = 0.5 * h;
    let r_win = r * 0.88;
    let r_cap = r * 0.96;
    let r_top = r * 0.72;
    let prof = [
        [0.0, -hh],
        [r * 0.95, -hh],
        [r, -hh + 0.08 * h],
        [r, -hh + 0.26 * h],
        [r_win, -hh + 0.30 * h],
        [r_win, hh - 0.28 * h],
        [r_cap, hh - 0.24 * h],
        [r_cap, hh - 0.12 * h],
        [r_top, hh],
        [0.0, hh],
    ];
    make_revolved_profile_part(id, name, material, axis, &prof, segments, r, h)
}

/// Create a stepped modular Andon LED stack-light lens tier with upper/lower bezel grooves,
/// fitting strictly inside `(radius, ±height/2)`.
pub fn make_andon_tier_part(
    id: &str,
    name: &str,
    material: &str,
    radius: f64,
    height: f64,
    segments: usize,
) -> CadPart {
    if radius < 0.012 || height < 0.015 {
        return make_cyl_part(id, name, material, [0.0, 0.0, 1.0], radius, height, segments);
    }
    let r = radius;
    let h = height;
    let hh = 0.5 * h;
    let r_neck = r * 0.90;
    let prof = [[0.0, -hh], [r_neck, -hh], [r, -hh + 0.14 * h], [r, hh - 0.14 * h], [r_neck, hh], [0.0, hh]];
    make_revolved_profile_part(id, name, material, [0.0, 0.0, 1.0], &prof, segments, r, h)
}

/// Create a domed top cap (piezo buzzer cap, protective dome, or E-stop mushroom pushbutton).
pub fn make_domed_cap_part(
    id: &str,
    name: &str,
    material: &str,
    axis: [f64; 3],
    radius: f64,
    height: f64,
    segments: usize,
) -> CadPart {
    if radius < 0.004 || height < 0.006 {
        return make_cyl_part(id, name, material, axis, radius, height, segments);
    }
    let r = radius;
    let h = height;
    let hh = 0.5 * h;
    let prof = [
        [0.0, -hh],
        [r * 0.72, -hh],
        [r * 0.72, -hh + 0.22 * h],
        [r, -hh + 0.34 * h],
        [r, -hh + 0.62 * h],
        [r * 0.84, -hh + 0.84 * h],
        [r * 0.48, hh - 0.04 * h],
        [0.0, hh],
    ];
    make_revolved_profile_part(id, name, material, axis, &prof, segments, r, h)
}

/// Create a stepped C-mount optical lens barrel with focus ring, knurled collar, and front bezel.
pub fn make_camera_lens_part(
    id: &str,
    name: &str,
    material: &str,
    axis: [f64; 3],
    radius: f64,
    length: f64,
    segments: usize,
) -> CadPart {
    if radius < 0.008 || length < 0.015 {
        return make_cyl_part(id, name, material, axis, radius, length, segments);
    }
    let r = radius;
    let l = length;
    let hl = 0.5 * l;
    let prof = [
        [0.0, -hl],
        [r * 0.78, -hl],
        [r * 0.78, -hl + 0.18 * l],
        [r, -hl + 0.24 * l],
        [r, -hl + 0.56 * l],
        [r * 0.88, -hl + 0.62 * l],
        [r * 0.94, hl - 0.16 * l],
        [r * 0.94, hl - 0.04 * l],
        [r * 0.82, hl],
        [0.0, hl],
    ];
    make_revolved_profile_part(id, name, material, axis, &prof, segments, r, l)
}

/// Create a cylindrical threaded proximity-sensor barrel with dual hex-nut mounting shoulders.
pub fn make_prox_barrel_part(
    id: &str,
    name: &str,
    material: &str,
    axis: [f64; 3],
    radius: f64,
    length: f64,
    segments: usize,
) -> CadPart {
    if radius < 0.004 || length < 0.020 {
        return make_cyl_part(id, name, material, axis, radius, length, segments);
    }
    let r = radius;
    let l = length;
    let hl = 0.5 * l;
    let r_body = r * 0.84;
    let prof = [
        [0.0, -hl],
        [r_body, -hl],
        [r_body, -hl + 0.22 * l],
        [r, -hl + 0.25 * l],
        [r, -hl + 0.36 * l],
        [r_body, -hl + 0.39 * l],
        [r_body, hl - 0.36 * l],
        [r, hl - 0.33 * l],
        [r, hl - 0.22 * l],
        [r_body, hl - 0.19 * l],
        [r_body, hl],
        [0.0, hl],
    ];
    make_revolved_profile_part(id, name, material, axis, &prof, segments, r, l)
}

/// Create a hexagonal fastener head / nut (`6`-sided prism extruded along `axis`).
pub fn make_hex_nut_part(id: &str, name: &str, material: &str, axis: [f64; 3], radius: f64, height: f64) -> CadPart {
    let r = radius.max(0.003);
    let h = height.max(0.003);
    let (plane, depth_param) = if axis[0].abs() > 0.5 {
        (KitPlane::YZ, "sx")
    } else if axis[1].abs() > 0.5 {
        (KitPlane::XZ, "sy")
    } else {
        (KitPlane::XY, "sz")
    };
    let mut pts = [[0.0_f64; 2]; 6];
    for (i, slot) in pts.iter_mut().enumerate() {
        let th = (i as f64) * PI / 3.0;
        *slot = [r * th.cos(), r * th.sin()];
    }
    let (sx, sy, sz) = if axis[0].abs() > 0.5 {
        (h, 2.0 * r, 2.0 * r)
    } else if axis[1].abs() > 0.5 {
        (2.0 * r, h, 2.0 * r)
    } else {
        (2.0 * r, 2.0 * r, h)
    };
    make_profile_extrude_part(id, name, material, plane, &pts, None, depth_param, sx, sy, sz)
}

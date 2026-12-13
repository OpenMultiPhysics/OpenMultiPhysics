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

use omp_cad::{
    AssemblyAsset, AssemblyJoint, CadFeatureKind, CadParam, CadPart, CitedParamRange,
    ConnectionPort, DimValue, ExposedCadParam, FeatureOp, JointKind, JointMotorKind,
    JointMotorSpec, PartInstance, PhysicsRole, PlcIoDir, PlcIoProfile, PlcIoSignal, PlcIoType,
    PortKind, SimReadyMetadata, SizePreset, Transform3D,
};
use std::collections::BTreeMap;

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

/// Create a parametric box [`CadPart`] centered at the local origin `[0, 0, 0]`.
pub fn make_box_part(
    id: &str,
    name: &str,
    material: &str,
    sx: f64,
    sy: f64,
    sz: f64,
) -> CadPart {
    let mut p = CadPart::new(id, name);
    p.material_id = Some(material.into());
    p.add_param(CadParam::new("sx", sx.max(1e-3), "m"));
    p.add_param(CadParam::new("sy", sy.max(1e-3), "m"));
    p.add_param(CadParam::new("sz", sz.max(1e-3), "m"));
    p.add_feature(
        "body",
        CadFeatureKind::PrimitiveBox {
            center: [0.0, 0.0, 0.0],
            size: [
                DimValue::Param("sx".into()),
                DimValue::Param("sy".into()),
                DimValue::Param("sz".into()),
            ],
            op: FeatureOp::NewBody,
        },
    );
    p
}

/// Create a composite multi-box [`CadPart`] combining 2–4 overlapping or joined rectangular ribs/bosses.
pub fn make_multi_box_part(
    id: &str,
    name: &str,
    material: &str,
    boxes: &[(&str, [f64; 3], [f64; 3])],
) -> CadPart {
    let mut p = CadPart::new(id, name);
    p.material_id = Some(material.into());
    for (idx, (fname, center, size)) in boxes.iter().enumerate() {
        let op = if idx == 0 {
            FeatureOp::NewBody
        } else {
            FeatureOp::Add
        };
        p.add_feature(
            *fname,
            CadFeatureKind::PrimitiveBox {
                center: *center,
                size: [
                    DimValue::Value(size[0].max(1e-3)),
                    DimValue::Value(size[1].max(1e-3)),
                    DimValue::Value(size[2].max(1e-3)),
                ],
                op,
            },
        );
    }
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
    let mut p = CadPart::new(id, name);
    p.material_id = Some(material.into());
    p.add_param(CadParam::new("radius", radius.max(5e-4), "m"));
    p.add_param(CadParam::new("height", height.max(1e-3), "m"));
    p.add_feature(
        "cyl",
        CadFeatureKind::PrimitiveCylinder {
            center: [0.0, 0.0, 0.0],
            axis,
            radius: DimValue::Param("radius".into()),
            height: DimValue::Param("height".into()),
            segments: segments.max(12),
            op: FeatureOp::NewBody,
        },
    );
    p
}

/// Create a parametric tapered cone/frustum [`CadPart`] centered at `[0, 0, 0]` along `axis`.
#[allow(clippy::too_many_arguments)]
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
    let mut p = CadPart::new(id, name);
    p.material_id = Some(material.into());
    p.add_feature(
        "cone",
        CadFeatureKind::PrimitiveCone {
            center: [0.0, 0.0, 0.0],
            axis,
            radius_bottom: DimValue::Value(radius_bottom.max(5e-4)),
            radius_top: DimValue::Value(radius_top.max(5e-4)),
            height: DimValue::Value(height.max(1e-3)),
            segments: segments.max(12),
            op: FeatureOp::NewBody,
        },
    );
    p
}

/// Create a parametric sphere [`CadPart`] centered at `[0, 0, 0]`.
pub fn make_sphere_part(
    id: &str,
    name: &str,
    material: &str,
    radius: f64,
    segments: usize,
) -> CadPart {
    let mut p = CadPart::new(id, name);
    p.material_id = Some(material.into());
    p.add_feature(
        "sphere",
        CadFeatureKind::PrimitiveSphere {
            center: [0.0, 0.0, 0.0],
            radius: DimValue::Value(radius.max(5e-4)),
            segments: segments.max(12),
            op: FeatureOp::NewBody,
        },
    );
    p
}

/// Register a [`CadPart`] (deduplicated by `part.id`) and place one [`PartInstance`] in `asm`.
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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
    let unit_ax = if l > 1e-12 {
        [axis[0] / l, axis[1] / l, axis[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    };
    asm.joints.push(AssemblyJoint {
        id: id.into(),
        name: name.into(),
        kind,
        part_a: part_a.map(str::to_string),
        part_b: part_b.into(),
        frame_origin,
        axis: unit_ax,
        axis_b: None,
        limits,
        motor,
        offset_param: None,
        source_mate: source_mate.into(),
    });
}

pub fn rot_motor(mode: &str, value: f64) -> Option<JointMotorSpec> {
    Some(JointMotorSpec {
        kind: JointMotorKind::Rotational,
        mode: mode.into(),
        value,
    })
}

pub fn lin_motor(mode: &str, value: f64) -> Option<JointMotorSpec> {
    Some(JointMotorSpec {
        kind: JointMotorKind::Linear,
        mode: mode.into(),
        value,
    })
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
        if l > 1e-12 {
            [v[0] / l, v[1] / l, v[2] / l]
        } else {
            [0.0, 0.0, 1.0]
        }
    };
    ConnectionPort {
        name: name.into(),
        kind,
        pos_m,
        normal: norm(normal),
        up: norm(up),
        mating_diameter_m,
    }
}

/// Construct a [`PlcIoSignal`] record.
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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
    std::f64::consts::PI * r * r * h * omp_cad::material_density_kg_m3(Some(mat))
}

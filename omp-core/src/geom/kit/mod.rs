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
    PortKind, SimReadyMetadata, SizePreset, Sketch2D, SketchPlane, Transform3D,
};
use std::collections::BTreeMap;
use std::f64::consts::PI;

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

/// Filter out consecutive duplicate/near-coincident points (`< 3e-4 m`) so `extract_closed_loops`
/// (snap tolerance `1e-4 m`) stitches every polygon edge cleanly into a watertight manifold.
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

/// Add a closed polygon loop of line segments to `sk`. Returns `false` if degenerate.
fn add_closed_polyline(sk: &mut Sketch2D, pts: &[[f64; 2]]) -> bool {
    let clean = clean_closed_poly(pts);
    if clean.len() < 3 || poly_area_2d(&clean) < 1e-10 {
        return false;
    }
    let n = clean.len();
    for i in 0..n {
        let a = clean[i];
        let b = clean[(i + 1) % n];
        sk.add_line(a[0], a[1], b[0], b[1], false);
    }
    true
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
fn revolve_plane_for_axis(axis: [f64; 3]) -> (SketchPlane, [f64; 3]) {
    let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let ax = if l > 1e-12 {
        [axis[0] / l, axis[1] / l, axis[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    };
    let ref_v = if ax[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let raw_u = [
        ref_v[1] * ax[2] - ref_v[2] * ax[1],
        ref_v[2] * ax[0] - ref_v[0] * ax[2],
        ref_v[0] * ax[1] - ref_v[1] * ax[0],
    ];
    let ul = (raw_u[0] * raw_u[0] + raw_u[1] * raw_u[1] + raw_u[2] * raw_u[2]).sqrt();
    let u = [raw_u[0] / ul, raw_u[1] / ul, raw_u[2] / ul];
    let plane = SketchPlane::Custom {
        origin: [0.0, 0.0, 0.0],
        x_axis: u,
        y_axis: ax,
    };
    (plane, ax)
}

/// Create a 100%-watertight extruded 2D-profile [`CadPart`] centered at `[0, 0, 0]`.
///
/// The extruded depth is symmetric along the sketch plane normal; `depth_param` binds the
/// extrusion depth to one of `"sx"`, `"sy"`, or `"sz"` when parametric sweeps vary that axis.
#[allow(clippy::too_many_arguments)]
pub fn make_profile_extrude_part(
    id: &str,
    name: &str,
    material: &str,
    plane: SketchPlane,
    outer_pts: &[[f64; 2]],
    hole_pts: Option<&[[f64; 2]]>,
    depth_param: &str,
    sx: f64,
    sy: f64,
    sz: f64,
) -> CadPart {
    let mut p = CadPart::new(id, name);
    p.material_id = Some(material.into());
    register_box_params(&mut p, sx, sy, sz);
    let mut sk = Sketch2D::new(1, "profile", plane);
    if !add_closed_polyline(&mut sk, outer_pts) {
        return make_box_part(id, name, material, sx, sy, sz);
    }
    if let Some(h) = hole_pts {
        let _ = add_closed_polyline(&mut sk, h);
    }
    p.add_sketch(sk);
    p.add_feature(
        "extrude_body",
        CadFeatureKind::Extrude {
            sketch_id: 1,
            depth: DimValue::Param(depth_param.into()),
            symmetric: true,
            draft_deg: 0.0,
            op: FeatureOp::NewBody,
        },
    );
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
    make_profile_extrude_part(
        id,
        name,
        material,
        SketchPlane::XY { z: 0.0 },
        &pts,
        None,
        "sz",
        sx,
        sy,
        sz,
    )
}

/// Create a 3D multi-station lofted solid [`CadPart`] along Z (or X / Y) with beveled top and
/// bottom faces, staying strictly inside `[-sx/2, sx/2] x [-sy/2, sy/2] x [-sz/2, sz/2]`.
///
/// `stations` contains `(z_offset_m, half_x_m, half_y_m, corner_chamfer_m)` ordered with strictly
/// increasing `z_offset_m` along the loft axis (`axis`: `'x'`, `'y'`, or `'z'`).
#[allow(clippy::too_many_arguments)]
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
    let plane = match axis {
        'x' | 'X' => SketchPlane::YZ { x: 0.0 },
        'y' | 'Y' => SketchPlane::Custom {
            origin: [0.0, 0.0, 0.0],
            x_axis: [0.0, 0.0, 1.0],
            y_axis: [1.0, 0.0, 0.0],
        },
        _ => SketchPlane::XY { z: 0.0 },
    };
    let mut p = CadPart::new(id, name);
    p.material_id = Some(material.into());
    register_box_params(&mut p, sx, sy, sz);

    let mut profiles: Vec<(f64, u32)> = Vec::with_capacity(stations.len());
    let mut prev_z = f64::NEG_INFINITY;
    for (idx, &(z_off, ha, hb, ch)) in stations.iter().enumerate() {
        if z_off - prev_z < 4e-4 {
            continue;
        }
        prev_z = z_off;
        let sk_id = (idx as u32) + 1;
        let mut sk = Sketch2D::new(sk_id, format!("station_{sk_id}"), plane.clone());
        let pts = chamfered_rect_2d(ha.max(1e-3), hb.max(1e-3), ch);
        if !add_closed_polyline(&mut sk, &pts) {
            return make_box_part(id, name, material, sx, sy, sz);
        }
        p.add_sketch(sk);
        profiles.push((z_off, sk_id));
    }
    if profiles.len() < 2 {
        return make_box_part(id, name, material, sx, sy, sz);
    }
    p.add_feature(
        "loft_body",
        CadFeatureKind::Loft {
            profiles,
            op: FeatureOp::NewBody,
        },
    );
    p
}

/// Create a 3D beveled industrial housing (chamfered on vertical edges + top/bottom perimeter bevels),
/// fitting strictly inside `[-sx/2, sx/2] x [-sy/2, sy/2] x [-sz/2, sz/2]`.
#[allow(clippy::too_many_arguments)]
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
pub fn make_ribbed_pedestal_part(
    id: &str,
    name: &str,
    material: &str,
    sx: f64,
    sy: f64,
    sz: f64,
) -> CadPart {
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
    // SketchPlane::YZ maps sketch (u -> +Y, v -> +Z), normal +X.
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
    make_profile_extrude_part(
        id,
        name,
        material,
        SketchPlane::YZ { x: 0.0 },
        &pts,
        None,
        "sx",
        sx,
        sy,
        sz,
    )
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
pub fn make_ibeam_part(
    id: &str,
    name: &str,
    material: &str,
    axis: char,
    sx: f64,
    sy: f64,
    sz: f64,
) -> CadPart {
    let (plane, depth_param, w, h) = match axis {
        'x' | 'X' => (SketchPlane::YZ { x: 0.0 }, "sx", sy, sz),
        'y' | 'Y' => (SketchPlane::XZ { y: 0.0 }, "sy", sx, sz),
        _ => (SketchPlane::XY { z: 0.0 }, "sz", sx, sy),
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
    make_profile_extrude_part(
        id,
        name,
        material,
        SketchPlane::YZ { x: 0.0 },
        &pts,
        None,
        "sx",
        sx,
        sy,
        sz,
    )
}

/// Create a stepped cast-iron machine column or C-frame headstock (`YZ` stepped profile extruded
/// along X, `depth = Param("sx")`), fitting strictly inside `[-sx/2, sx/2] x [-sy/2, sy/2] x [-sz/2, sz/2]`.
pub fn make_stepped_column_part(
    id: &str,
    name: &str,
    material: &str,
    sx: f64,
    sy: f64,
    sz: f64,
) -> CadPart {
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
    make_profile_extrude_part(
        id,
        name,
        material,
        SketchPlane::YZ { x: 0.0 },
        &pts,
        None,
        "sx",
        sx,
        sy,
        sz,
    )
}

/// Create an L-shaped mounting bracket or fixture stop block extruded along `axis` (`'x'` or `'y'`).
pub fn make_l_bracket_part(
    id: &str,
    name: &str,
    material: &str,
    axis: char,
    sx: f64,
    sy: f64,
    sz: f64,
) -> CadPart {
    let (plane, depth_param, w, h) = match axis {
        'x' | 'X' => (SketchPlane::YZ { x: 0.0 }, "sx", sy, sz),
        _ => (SketchPlane::XZ { y: 0.0 }, "sy", sx, sz),
    };
    let hw = 0.5 * w.max(1e-3);
    let hh = 0.5 * h.max(1e-3);
    let leg_t = (0.34 * w.min(h)).clamp(0.004, 0.45 * w.min(h));
    let pts = [
        [-hw, -hh],
        [hw, -hh],
        [hw, -hh + leg_t],
        [-hw + leg_t, -hh + leg_t],
        [-hw + leg_t, hh],
        [-hw, hh],
    ];
    make_profile_extrude_part(id, name, material, plane, &pts, None, depth_param, sx, sy, sz)
}

/// Create a framed rectangular guard/fence panel with a real recessed inner viewing opening
/// (using `Extrude` with an outer loop + single inner hole), fitting strictly inside `[-sx/2, sx/2] x [-sy/2, sy/2] x [-sz/2, sz/2]`.
///
/// `normal_axis` is `'x'` (panel in YZ plane, depth along X) or `'y'` (panel in XZ plane, depth along Y).
#[allow(clippy::too_many_arguments)]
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
        'x' | 'X' => (SketchPlane::YZ { x: 0.0 }, "sx", sy, sz),
        _ => (SketchPlane::XZ { y: 0.0 }, "sy", sx, sz),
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
    make_profile_extrude_part(
        id,
        name,
        material,
        plane,
        &outer,
        Some(&hole),
        depth_param,
        sx,
        sy,
        sz,
    )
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
        vec![
            [-hl, -hl],
            [hl, -hl],
            [0.08 * hl, 0.08 * hl],
            [-hl, hl],
        ]
    } else {
        vec![
            [-hl, -hl],
            [hl, -hl],
            [hl, hl],
            [-0.08 * hl, 0.08 * hl],
        ]
    };
    make_profile_extrude_part(
        id,
        name,
        material,
        SketchPlane::YZ { x: 0.0 },
        &pts,
        None,
        "sx",
        len,
        leg,
        leg,
    )
}

/// Create a crowned V-groove butt-weld fusion seam (`XZ` crowned profile extruded along Y).
pub fn make_butt_weld_seam_part(
    id: &str,
    name: &str,
    material: &str,
    bw: f64,
    len: f64,
    bead_h: f64,
) -> CadPart {
    let hx = 0.5 * bw.max(2e-3);
    let hz = 0.5 * bead_h.max(2e-3);
    let crown = (0.18 * bead_h).clamp(0.0008, 0.30 * bead_h);
    let root = hx * 0.62;
    let pts = [
        [-root, -hz],
        [root, -hz],
        [hx, hz - crown],
        [0.45 * hx, hz],
        [-0.45 * hx, hz],
        [-hx, hz - crown],
    ];
    make_profile_extrude_part(
        id,
        name,
        material,
        SketchPlane::XZ { y: 0.0 },
        &pts,
        None,
        "sy",
        bw,
        len,
        bead_h,
    )
}

/// Create a 100%-watertight 360-deg revolved solid [`CadPart`] around `axis` from meridian
/// profile `profile_rh` (`[radius_m, axial_m]`, `radius_m >= 0`).
#[allow(clippy::too_many_arguments)]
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
    let (plane, ax) = revolve_plane_for_axis(axis);
    let mut p = CadPart::new(id, name);
    p.material_id = Some(material.into());
    register_cyl_params(&mut p, radius_param, height_param);
    let mut sk = Sketch2D::new(1, "revolve_profile", plane);
    if !add_closed_polyline(&mut sk, profile_rh) {
        return make_cyl_part(id, name, material, ax, radius_param, height_param, segments);
    }
    p.add_sketch(sk);
    p.add_feature(
        "revolve_body",
        CadFeatureKind::Revolve {
            sketch_id: 1,
            axis_origin: [0.0, 0.0, 0.0],
            axis_dir: ax,
            angle_deg: DimValue::Value(360.0),
            segments: segments.max(14),
            op: FeatureOp::NewBody,
        },
    );
    p
}

/// Create a stepped motor / harmonic-drive joint drum with mounting flange, ribbed waist, and
/// chamfered end-cap collar, fitting strictly inside `(radius, ±height/2)`.
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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
        vec![
            [ri, -hl],
            [ro - ch, -hl],
            [ro, -hl + ch],
            [ro, hl - ch],
            [ro - ch, hl],
            [ri, hl],
        ]
    } else {
        vec![[ri, -hl], [ro, -hl], [ro, hl], [ri, hl]]
    };
    make_revolved_profile_part(id, name, material, axis, &prof, segments, ro, length)
}

/// Create a 360-deg optical LiDAR scanner turret with base collar, recessed optical window band,
/// and beveled top dome cap, fitting strictly inside `(radius, ±height/2)`.
#[allow(clippy::too_many_arguments)]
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
    let prof = [
        [0.0, -hh],
        [r_neck, -hh],
        [r, -hh + 0.14 * h],
        [r, hh - 0.14 * h],
        [r_neck, hh],
        [0.0, hh],
    ];
    make_revolved_profile_part(id, name, material, [0.0, 0.0, 1.0], &prof, segments, r, h)
}

/// Create a domed top cap (piezo buzzer cap, protective dome, or E-stop mushroom pushbutton).
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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
pub fn make_hex_nut_part(
    id: &str,
    name: &str,
    material: &str,
    axis: [f64; 3],
    radius: f64,
    height: f64,
) -> CadPart {
    let r = radius.max(0.003);
    let h = height.max(0.003);
    let (plane, depth_param) = if axis[0].abs() > 0.5 {
        (SketchPlane::YZ { x: 0.0 }, "sx")
    } else if axis[1].abs() > 0.5 {
        (SketchPlane::XZ { y: 0.0 }, "sy")
    } else {
        (SketchPlane::XY { z: 0.0 }, "sz")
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

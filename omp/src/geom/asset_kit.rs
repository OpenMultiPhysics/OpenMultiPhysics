//! Clean-Room Parametric "OMP Industrial & Mechanisms Kit" Registry, Builder Dispatch,
//! and Exact Rigid Port-to-Port Mating Engine.
//!
//! # Governing Equations (`connect_assembly_ports`)
//!
//! Given port $A = (\mathbf{p}_A, \hat{\mathbf{n}}_A, \hat{\mathbf{u}}_A)$ on assembly $A$ and
//! port $B = (\mathbf{p}_B, \hat{\mathbf{n}}_B, \hat{\mathbf{u}}_B)$ on assembly $B$ in world
//! coordinates, we construct right-handed orthonormal frames
//! $$\mathbf{R}_{\text{target}} = \bigl[\,-\hat{\mathbf{n}}_A,\; \hat{\mathbf{z}}_A \times (-\hat{\mathbf{n}}_A),\; \hat{\mathbf{z}}_A\,\bigr], \qquad
//!   \mathbf{R}_B = \bigl[\,\hat{\mathbf{n}}_B,\; \hat{\mathbf{z}}_B \times \hat{\mathbf{n}}_B,\; \hat{\mathbf{z}}_B\,\bigr],$$
//! where $\hat{\mathbf{z}}_A = \operatorname{unit}\!\bigl(\hat{\mathbf{u}}_A - (\hat{\mathbf{u}}_A \cdot \hat{\mathbf{n}}_A)\hat{\mathbf{n}}_A\bigr)$
//! and $\hat{\mathbf{z}}_B = \operatorname{unit}\!\bigl(\hat{\mathbf{u}}_B - (\hat{\mathbf{u}}_B \cdot \hat{\mathbf{n}}_B)\hat{\mathbf{n}}_B\bigr)$.
//! The unique rigid motion $\mathbf{T}_\Delta = (\mathbf{t}, \mathbf{R}) \in SE(3)$ that mates
//! port $B$ flush and anti-parallel against port $A$ with aligned reference up vectors is:
//! $$\mathbf{R} = \mathbf{R}_{\text{target}}\,\mathbf{R}_B^T, \qquad
//!   \mathbf{t} = \mathbf{p}_A - \mathbf{R}\,\mathbf{p}_B,$$
//! satisfying $\mathbf{R}\hat{\mathbf{n}}_B = -\hat{\mathbf{n}}_A$,
//! $\mathbf{R}\hat{\mathbf{z}}_B = \hat{\mathbf{z}}_A$, and $\mathbf{R}\mathbf{p}_B + \mathbf{t} = \mathbf{p}_A$.

use super::kit::{additive, automation, battery, components, machine_tools, welding};
use omp_cad::{AssemblyAsset, SimReadyMetadata, SizePreset, Transform3D};
use serde::Serialize;
use std::collections::BTreeMap;

/// Catalog descriptor for one parametric SimReady asset in the OMP Industrial & Mechanisms Kit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct KitEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub category: &'static str,
    pub plc_ready: bool,
    pub summary: &'static str,
}

/// Complete static catalog of all clean-room parametric kit assets (27 assets, 23 PLC-ready).
pub const KIT_CATALOG: &[KitEntry] = &[
    // Machine tools (3)
    KitEntry {
        id: "cnc_vmc_3axis",
        name: "3-Axis Vertical Machining Center (VMC)",
        category: "machine_tools",
        plc_ready: true,
        summary: "Cast-iron C-frame VMC with X/Y/Z linear axes, rotating spindle, ATC carousel, bi-parting doors, and pendant (8 joints).",
    },
    KitEntry {
        id: "cnc_slant_bed_lathe",
        name: "Slant-Bed CNC Turning Center",
        category: "machine_tools",
        plc_ready: true,
        summary: "Slant-bed CNC lathe with headstock, 3-jaw chuck, X/Z cross-slide, 12-station turret, tailstock, and guard door (6 joints).",
    },
    KitEntry {
        id: "fibre_laser_shuttle",
        name: "Fiber Laser Cutting Cell (Dual Shuttle)",
        category: "machine_tools",
        plc_ready: true,
        summary: "Class-1 enclosed fiber laser cutter with XYZ gantry, optical head, and dual shuttle pallet changer (5 joints).",
    },
    // Additive manufacturing (3)
    KitEntry {
        id: "waam_robot_cell",
        name: "WAAM 6-Axis Robotic Deposition Cell",
        category: "additive",
        plc_ready: true,
        summary: "6-axis welding robot + 2-axis tilt/rotate positioner + optional WAAM deposit + interlocked sliding gate (9+ joints).",
    },
    KitEntry {
        id: "lpbf_metal_printer",
        name: "LPBF Metal Powder-Bed Fusion Printer",
        category: "additive",
        plc_ready: true,
        summary: "Inert-gas metal LPBF printer with build plate Z-elevator, X-recoater carriage, galvo optics, and argon plenum.",
    },
    KitEntry {
        id: "pellet_extrusion_printer",
        name: "Large-Format Pellet Extrusion Printer",
        category: "additive",
        plc_ready: true,
        summary: "Extruded-aluminum XYZ gantry printer with heated build plate and single-screw polymer pellet extruder head.",
    },
    // Welding & weldments (5)
    KitEntry {
        id: "robotic_arc_welding_cell",
        name: "Robotic Arc Welding Cell (6/7-DOF)",
        category: "welding",
        plc_ready: true,
        summary: "6/7-DOF GMAW robot (optional linear floor track), rotary positioner, 3-sided fence, control cabinet, and fume arm.",
    },
    KitEntry {
        id: "weld_positioner_2axis",
        name: "2-Axis Tilt/Rotate Weld Positioner",
        category: "welding",
        plc_ready: true,
        summary: "Heavy steel pedestal with +/-135 deg tilting trunnion yoke and continuous T-slotted rotary faceplate.",
    },
    KitEntry {
        id: "welding_table_fixture",
        name: "Modular Welding Table & Clamp Fixture",
        category: "welding",
        plc_ready: false,
        summary: "Perforated nitrided-steel welding table on 4 tubular legs with locating stop block and toggle clamp.",
    },
    KitEntry {
        id: "weldment_tjoint",
        name: "Structural T-Joint Fillet Weldment",
        category: "welding",
        plc_ready: false,
        summary: "Parametric structural S355 T-joint specimen with flange, web, and symmetric dual fillet weld beads.",
    },
    KitEntry {
        id: "weldment_butt_plate",
        name: "V-Groove Butt-Weld Plate Pair",
        category: "welding",
        plc_ready: false,
        summary: "Parametric twin butt-welded steel plates with central fusion seam for thermal-distortion benchmarks.",
    },
    // Automation, robotics, conveying & metrology (6)
    KitEntry {
        id: "cobot_6axis",
        name: "6-Axis Collaborative Robot Arm",
        category: "automation",
        plc_ready: true,
        summary: "ISO/TS 15066 cobot in 5kg/850mm, 12kg/1300mm, and 16kg/900mm payload classes with optional pedestal and ISO 9409-1 flange.",
    },
    KitEntry {
        id: "mdr_accumulation_conveyor",
        name: "MDR Zero-Pressure Accumulation Conveyor",
        category: "automation",
        plc_ready: true,
        summary: "Parametric 3-10 zone motor-driven roller ZPA conveyor with conveyor_in/out ports and full per-zone PE + MDR PLC I/O.",
    },
    KitEntry {
        id: "powered_belt_conveyor",
        name: "Powered Flat-Belt Conveyor",
        category: "automation",
        plc_ready: true,
        summary: "Unit-handling flat PVC belt conveyor with crowned head/tail pulleys, gearmotor, and conveyor_in/out ports.",
    },
    KitEntry {
        id: "vision_inspection_tunnel",
        name: "PLC-Ready Vision Inspection Tunnel",
        category: "automation",
        plc_ready: true,
        summary: "Straddling light-tight optical inspection hood with diffused LED dome, smart camera, and pass/fail PLC I/O.",
    },
    KitEntry {
        id: "bridge_cmm",
        name: "Moving-Bridge Granite CMM",
        category: "automation",
        plc_ready: true,
        summary: "Diabase granite surface table on 3 isolators with moving Y-bridge, X-carriage, CFRP Z-quill, and touch probe.",
    },
    KitEntry {
        id: "amr_lidar_platform",
        name: "Diff-Drive AMR Platform (720-Ray LiDAR)",
        category: "automation",
        plc_ready: true,
        summary: "Differential-drive autonomous mobile robot with safety scanner, elevated 360-deg 720-ray LiDAR mast, and payload deck.",
    },
    // Battery manufacturing (2)
    KitEntry {
        id: "battery_module_compression_station",
        name: "Battery Module Compression Press Station",
        category: "battery",
        plc_ready: true,
        summary: "Welded H-frame servo compression press with guided upper platen, safety light curtains, and force/stroke PLC I/O.",
    },
    KitEntry {
        id: "battery_fastening_gantry",
        name: "EV Battery Pack Fastening Gantry",
        category: "battery",
        plc_ready: true,
        summary: "4-post overhead XYZ fastening gantry with DC electric torque-angle nutrunner spindle (4 joints).",
    },
    // Modular industrial sub-components (8)
    KitEntry {
        id: "control_cabinet_din",
        name: "DIN-Rail Industrial Control Cabinet",
        category: "components",
        plc_ready: true,
        summary: "Floor-standing steel cabinet with hinged door, dual 35 mm DIN rails, PLC rack, VFD drive, and main breaker.",
    },
    KitEntry {
        id: "hmi_pedestal",
        name: "Operator HMI Floor Pedestal",
        category: "components",
        plc_ready: true,
        summary: "Ergonomic floor pedestal with industrial touchscreen HMI console and hardwired E-stop mushroom pushbutton.",
    },
    KitEntry {
        id: "safety_fence_cell",
        name: "Modular Safety Fence Perimeter Cell",
        category: "components",
        plc_ready: true,
        summary: "ISO 13857 steel-post wire-mesh safety fence perimeter with hinged RFID/solenoid interlocked access gate.",
    },
    KitEntry {
        id: "andon_stack_light",
        name: "4-Tier Industrial Andon Stack Light",
        category: "components",
        plc_ready: true,
        summary: "IEC 60073 4-color LED status tower (blue/green/amber/red) with audible piezo buzzer cap.",
    },
    KitEntry {
        id: "plc_compact_rack",
        name: "Compact DIN-Rail PLC & I/O Rack",
        category: "components",
        plc_ready: true,
        summary: "IEC 60715 DIN-rail 24VDC power supply, IEC 61131-3 CPU module, and configurable DI/DO/AI/AO expansion slices.",
    },
    KitEntry {
        id: "smart_camera_unit",
        name: "Industrial Smart Vision Camera",
        category: "components",
        plc_ready: true,
        summary: "Compact C-mount area-scan smart camera with L-bracket mount and hardware trigger/pass/fail I/O.",
    },
    KitEntry {
        id: "inductive_prox_sensor",
        name: "Cylindrical Inductive Proximity Sensor",
        category: "components",
        plc_ready: true,
        summary: "IEC 60947-5-2 threaded stainless M12/M18/M30 inductive proximity switch with M12 rear connector.",
    },
    KitEntry {
        id: "bolted_pipe_flange",
        name: "Raised-Face Bolted Pipe Flange Pair",
        category: "components",
        plc_ready: false,
        summary: "ASME B16.5-inspired companion flanges, elastomeric gasket, weld-neck stubs, and circumferential bolt circle.",
    },
];

/// List available kit assets, optionally filtered by `category` (case-insensitive) and `plc_ready_only`.
pub fn list_kit_assets(category: Option<&str>, plc_ready_only: bool) -> Vec<KitEntry> {
    let cat_filter = category.map(str::trim).filter(|s| !s.is_empty());
    KIT_CATALOG
        .iter()
        .copied()
        .filter(|e| {
            let cat_ok = cat_filter.is_none_or(|c| e.category.eq_ignore_ascii_case(c));
            let plc_ok = !plc_ready_only || e.plc_ready;
            cat_ok && plc_ok
        })
        .collect()
}

/// Build a parametric [`AssemblyAsset`] and matching [`SimReadyMetadata`] for kit entry `id`,
/// evaluated at `preset` + parameter `overrides`, then rigidly placed at `pose`.
pub fn build_kit_asset(
    id: &str,
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
    pose: Transform3D,
) -> Result<(AssemblyAsset, SimReadyMetadata), String> {
    let key = id.trim().to_ascii_lowercase();
    let (mut asm, mut meta) = match key.as_str() {
        "cnc_vmc_3axis" => machine_tools::build_cnc_vmc_3axis(preset, overrides),
        "cnc_slant_bed_lathe" => machine_tools::build_cnc_slant_bed_lathe(preset, overrides),
        "fibre_laser_shuttle" => machine_tools::build_fibre_laser_shuttle(preset, overrides),
        "waam_robot_cell" => additive::build_waam_robot_cell(preset, overrides),
        "lpbf_metal_printer" => additive::build_lpbf_metal_printer(preset, overrides),
        "pellet_extrusion_printer" => additive::build_pellet_extrusion_printer(preset, overrides),
        "robotic_arc_welding_cell" => welding::build_robotic_arc_welding_cell(preset, overrides),
        "weld_positioner_2axis" => welding::build_weld_positioner_2axis(preset, overrides),
        "welding_table_fixture" => welding::build_welding_table_fixture(preset, overrides),
        "weldment_tjoint" => welding::build_weldment_tjoint(preset, overrides),
        "weldment_butt_plate" => welding::build_weldment_butt_plate(preset, overrides),
        "cobot_6axis" => automation::build_cobot_6axis(preset, overrides),
        "mdr_accumulation_conveyor" => automation::build_mdr_accumulation_conveyor(preset, overrides),
        "powered_belt_conveyor" => automation::build_powered_belt_conveyor(preset, overrides),
        "vision_inspection_tunnel" => automation::build_vision_inspection_tunnel(preset, overrides),
        "bridge_cmm" => automation::build_bridge_cmm(preset, overrides),
        "amr_lidar_platform" => automation::build_amr_lidar_platform(preset, overrides),
        "battery_module_compression_station" => {
            battery::build_battery_module_compression_station(preset, overrides)
        }
        "battery_fastening_gantry" => battery::build_battery_fastening_gantry(preset, overrides),
        "control_cabinet_din" => components::build_control_cabinet_din(preset, overrides),
        "hmi_pedestal" => components::build_hmi_pedestal(preset, overrides),
        "safety_fence_cell" => components::build_safety_fence_cell(preset, overrides),
        "andon_stack_light" => components::build_andon_stack_light(preset, overrides),
        "plc_compact_rack" => components::build_plc_compact_rack(preset, overrides),
        "smart_camera_unit" => components::build_smart_camera_unit(preset, overrides),
        "inductive_prox_sensor" => components::build_inductive_prox_sensor(preset, overrides),
        "bolted_pipe_flange" => components::build_bolted_pipe_flange(preset, overrides),
        _ => {
            let ids: Vec<&str> = KIT_CATALOG.iter().map(|e| e.id).collect();
            return Err(format!(
                "unknown kit asset '{id}'; available assets: {}",
                ids.join(", ")
            ));
        }
    };

    apply_assembly_transform(&mut asm, Some(&mut meta), &pose);
    Ok((asm, meta))
}

/// Apply rigid transform `xf` in-place to every part instance, kinematic joint frame/axis,
/// and optional [`SimReadyMetadata`] connection port list.
pub fn apply_assembly_transform(
    asm: &mut AssemblyAsset,
    meta: Option<&mut SimReadyMetadata>,
    xf: &Transform3D,
) {
    for inst in &mut asm.instances {
        inst.transform = xf.compose(&inst.transform);
    }
    for j in &mut asm.joints {
        j.frame_origin = xf.transform_point(j.frame_origin);
        j.axis = norm3(xf.rotate_dir(j.axis));
        if let Some(ax_b) = j.axis_b {
            j.axis_b = Some(norm3(xf.rotate_dir(ax_b)));
        }
    }
    if let Some(m) = meta {
        for p in &mut m.ports {
            *p = p.transformed(xf);
        }
    }
}

/// Compute the exact rigid alignment transform `delta` that transforms `asm_b` so that
/// `port_b` mates flush (`pos_b' == pos_a`) and anti-parallel (`normal_b' == -normal_a`)
/// against `port_a` with aligned reference up vectors, and apply `delta` to `asm_b` in place.
///
/// Returns the applied rigid transform `delta` (which callers may also apply to `meta_b` via
/// [`SimReadyMetadata::transformed`] to keep downstream port chains up to date).
pub fn connect_assembly_ports(
    asm_a: &AssemblyAsset,
    meta_a: &SimReadyMetadata,
    port_a: &str,
    asm_b: &mut AssemblyAsset,
    meta_b: &SimReadyMetadata,
    port_b: &str,
) -> Result<Transform3D, String> {
    if asm_a.instances.is_empty() {
        return Err(format!("source assembly '{}' has no part instances", asm_a.name));
    }
    if asm_b.instances.is_empty() {
        return Err(format!("target assembly '{}' has no part instances", asm_b.name));
    }
    let pa = meta_a.port(port_a).ok_or_else(|| {
        let avail: Vec<&str> = meta_a.ports.iter().map(|p| p.name.as_str()).collect();
        format!(
            "assembly '{}' ({}) has no port '{port_a}' (available: {})",
            asm_a.name,
            meta_a.asset_id,
            avail.join(", ")
        )
    })?;
    let pb = meta_b.port(port_b).ok_or_else(|| {
        let avail: Vec<&str> = meta_b.ports.iter().map(|p| p.name.as_str()).collect();
        format!(
            "assembly '{}' ({}) has no port '{port_b}' (available: {})",
            asm_b.name,
            meta_b.asset_id,
            avail.join(", ")
        )
    })?;

    // Target right-handed frame at port A with primary axis = -normal_A (anti-parallel mating).
    let neg_na = [-pa.normal[0], -pa.normal[1], -pa.normal[2]];
    let r_target = orthonormal_frame(neg_na, pa.up);
    // Current right-handed frame at port B with primary axis = +normal_B.
    let r_b = orthonormal_frame(pb.normal, pb.up);

    // R = R_target * R_B^T in SO(3).
    let r = mat3_mul_transpose_b(r_target, r_b);
    let quat = mat3_to_quat(r);
    let rot_only = Transform3D {
        pos: [0.0; 3],
        quat,
    };
    let r_pb = rot_only.rotate_dir(pb.pos_m);
    let pos = [
        pa.pos_m[0] - r_pb[0],
        pa.pos_m[1] - r_pb[1],
        pa.pos_m[2] - r_pb[2],
    ];
    let delta = Transform3D { pos, quat };

    apply_assembly_transform(asm_b, None, &delta);
    Ok(delta)
}

/// Build right-handed orthonormal 3x3 column matrix `[x, y, z]` where `x = unit(primary)`,
/// `z = unit(up - (up . x) x)`, and `y = z × x`.
fn orthonormal_frame(primary: [f64; 3], up: [f64; 3]) -> [[f64; 3]; 3] {
    let x = norm3(primary);
    let d = dot3(up, x);
    let z_raw = [up[0] - d * x[0], up[1] - d * x[1], up[2] - d * x[2]];
    let z = if len3(z_raw) > 1e-9 {
        norm3(z_raw)
    } else {
        // Deterministic orthogonal fallback when `up` is parallel to `primary`.
        let fallback = if x[2].abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let df = dot3(fallback, x);
        norm3([
            fallback[0] - df * x[0],
            fallback[1] - df * x[1],
            fallback[2] - df * x[2],
        ])
    };
    let y = norm3(cross3(z, x));
    // Columns are [x, y, z], stored row-major `m[row][col]`.
    [
        [x[0], y[0], z[0]],
        [x[1], y[1], z[1]],
        [x[2], y[2], z[2]],
    ]
}

fn mat3_mul_transpose_b(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[j][0] + a[i][1] * b[j][1] + a[i][2] * b[j][2];
        }
    }
    out
}

fn mat3_to_quat(r: [[f64; 3]; 3]) -> [f64; 4] {
    let tr = r[0][0] + r[1][1] + r[2][2];
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [
            0.25 * s,
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
        ]
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0;
        [
            (r[2][1] - r[1][2]) / s,
            0.25 * s,
            (r[0][1] + r[1][0]) / s,
            (r[0][2] + r[2][0]) / s,
        ]
    } else if r[1][1] > r[2][2] {
        let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0;
        [
            (r[0][2] - r[2][0]) / s,
            (r[0][1] + r[1][0]) / s,
            0.25 * s,
            (r[1][2] + r[2][1]) / s,
        ]
    } else {
        let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0;
        [
            (r[1][0] - r[0][1]) / s,
            (r[0][2] + r[2][0]) / s,
            (r[1][2] + r[2][1]) / s,
            0.25 * s,
        ]
    };
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 1e-15 {
        [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn len3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

fn norm3(v: [f64; 3]) -> [f64; 3] {
    let l = len3(v);
    if l > 1e-12 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

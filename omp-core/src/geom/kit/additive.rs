//! Additive-manufacturing parametric SimReady & PLC-Ready assemblies:
//! - `waam_robot_cell`: Wire-Arc Additive Manufacturing (WAAM) 6-axis robotic cell + 2-axis positioner + safety enclosure.
//! - `lpbf_metal_printer`: Laser Powder-Bed Fusion (LPBF) metal additive system.
//! - `pellet_extrusion_printer`: Large-format gantry pellet extrusion 3D printer.

use super::{
    GAP, add_joint, box_mass, cyl_mass, expose_param, ibeam_mass, lin_motor, make_beveled_housing_part,
    make_chamfered_box_part, make_ibeam_part, make_l_bracket_part, make_metadata, make_port, make_ribbed_pedestal_part,
    make_robot_arm_link_part, make_signal, make_spindle_nose_part, make_stepped_drum_part, make_torch_nozzle_part,
    make_tslot_table_part, make_wheel_hub_part, param_range, place_part, resolve_preset_param, ribbed_pedestal_mass,
    rot_motor,
};
use omp_cad::{
    AssemblyAsset, JointKind, PhysicsRole, PlcIoDir, PlcIoProfile, PlcIoType, PortKind, SimReadyMetadata, SizePreset,
};
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// Build a parametric Wire-Arc Additive Manufacturing Robotic Cell (`waam_robot_cell`) with
/// `robot_reach`, `positioner_diameter`, and `has_deposit` (`0.0`/`1.0`) parameters, 6-axis
/// articulated arm, 2-axis tilt/rotate positioner, wire-feed torch, and interlocked sliding gate.
pub fn build_waam_robot_cell(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "robot_reach",
            1.80,
            1.20,
            2.60,
            "m",
            "6-axis articulated welding robot horizontal reach",
            "ISO 10218-1 / Williams et al. (2016), Wire + Arc Additive Manufacturing, Mater. Sci. Technol.",
        ),
        param_range(
            "positioner_diameter",
            0.75,
            0.40,
            1.40,
            "m",
            "2-axis tilt-rotate workpiece positioner faceplate diameter",
            "Williams et al. (2016) WAAM cell architecture",
        ),
        param_range(
            "has_deposit",
            1.0,
            0.0,
            1.0,
            "bool",
            "Include parametric multi-layer WAAM deposited bead wall on positioner (0=empty, 1=present)",
            "Gibson, Rosen, Stucker & Khorasani, Additive Manufacturing Technologies (3rd ed.)",
        ),
    ];

    let reach = resolve_preset_param(&ranges, "robot_reach", preset, 1.40, 1.80, 2.25, overrides);
    let pos_dia = resolve_preset_param(&ranges, "positioner_diameter", preset, 0.55, 0.75, 1.05, overrides);
    let has_deposit = resolve_preset_param(&ranges, "has_deposit", preset, 1.0, 1.0, 1.0, overrides) >= 0.5;

    let mut asm = AssemblyAsset::new("waam_robot_cell");
    let mut mass_est = 0.0;

    // Robot riser & base positioned on -X side of cell.
    let x_rob = -0.48 * reach;
    let ped_w = 0.52;
    let ped_h = 0.48;
    place_part(
        &mut asm,
        "robot_pedestal",
        "Robot Floor Riser",
        make_ribbed_pedestal_part("waam_pedestal", "Robot Riser Pedestal", "steel_s355", ped_w, ped_w, ped_h),
        [x_rob, 0.0, 0.5 * ped_h],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    mass_est += ribbed_pedestal_mass(ped_w, ped_w, ped_h, "steel_s355");
    expose_param(&mut asm, "robot_reach", "waam_pedestal", "sx", reach, "m", 1.2, 2.6);

    // J1 Waist turret (revolute Z).
    let j1_r = 0.16;
    let j1_h = 0.24;
    let z_j1 = ped_h + GAP + 0.5 * j1_h;
    place_part(
        &mut asm,
        "robot_waist",
        "Robot J1 Waist Turret",
        make_stepped_drum_part("waam_j1", "Robot Waist", "cast_iron", [0.0, 0.0, 1.0], j1_r, j1_h, 18),
        [x_rob, 0.0, z_j1],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.84 * cyl_mass(j1_r, j1_h, "cast_iron");

    // J2 Upper arm (revolute Y, vertical link).
    let l2 = 0.42 * reach;
    let arm_w = 0.15;
    let z_j2_pivot = z_j1 + 0.5 * j1_h + GAP;
    let z_j2 = z_j2_pivot + 0.5 * l2;
    place_part(
        &mut asm,
        "robot_upper_arm",
        "Robot J2 Upper Arm",
        make_robot_arm_link_part("waam_j2", "Upper Arm Link", "al_6061_t6", 'z', arm_w, arm_w, l2),
        [x_rob, 0.0, z_j2],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.62 * box_mass(arm_w, arm_w, l2, "al_6061_t6");

    // J3 Forearm reaching along +X toward positioner (revolute Y).
    let l3 = 0.40 * reach;
    let f_sec = 0.12;
    let z_j3 = z_j2_pivot + l2 + GAP + 0.5 * f_sec;
    let x_j3_pivot = x_rob;
    let x_j3 = x_j3_pivot + 0.5 * l3 - 0.06;
    place_part(
        &mut asm,
        "robot_forearm",
        "Robot J3 Forearm + Wire Feeder",
        make_robot_arm_link_part("waam_j3", "Forearm Link", "al_6061_t6", 'x', l3, f_sec, f_sec),
        [x_j3, 0.0, z_j3],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.62 * box_mass(l3, f_sec, f_sec, "al_6061_t6");

    // Wire spool drum atop rear of forearm (flanged wire spool hub).
    let spool_r = 0.13;
    let spool_w = 0.09;
    let z_spool = z_j3 + 0.5 * f_sec + GAP + spool_r;
    place_part(
        &mut asm,
        "wire_feeder_spool",
        "Filler Wire Spool",
        make_wheel_hub_part("waam_spool", "Wire Spool", "steel_aisi304", [0.0, 1.0, 0.0], spool_r, spool_w, 18),
        [x_j3 - 0.18 * l3, 0.0, z_spool],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.78 * cyl_mass(spool_r, spool_w, "steel_aisi304");

    // J4 Wrist roll barrel (+X end of forearm).
    let w4_r = 0.055;
    let w4_l = 0.12;
    let x_w4 = x_j3 + 0.5 * l3 + GAP + 0.5 * w4_l;
    place_part(
        &mut asm,
        "robot_wrist_roll",
        "Robot J4 Wrist Roll",
        make_stepped_drum_part("waam_j4", "Wrist Roll", "steel_s355", [1.0, 0.0, 0.0], w4_r, w4_l, 18),
        [x_w4, 0.0, z_j3],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.84 * cyl_mass(w4_r, w4_l, "steel_s355");

    // J5 Wrist pitch housing (+X of J4).
    let w5_sz = 0.09;
    let x_w5 = x_w4 + 0.5 * w4_l + GAP + 0.5 * w5_sz;
    place_part(
        &mut asm,
        "robot_wrist_pitch",
        "Robot J5 Wrist Pitch",
        make_beveled_housing_part("waam_j5", "Wrist Pitch", "al_6061_t6", w5_sz, w5_sz, w5_sz, 0.012),
        [x_w5, 0.0, z_j3],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.90 * box_mass(w5_sz, w5_sz, w5_sz, "al_6061_t6");

    // J6 GMAW/WAAM torch pointing downward (-Z) below J5.
    let torch_rt = 0.032;
    let torch_rb = 0.011;
    let torch_h = 0.24;
    let z_torch = z_j3 - 0.5 * w5_sz - GAP - 0.5 * torch_h;
    place_part(
        &mut asm,
        "waam_torch",
        "WAAM Wire-Arc Torch",
        make_torch_nozzle_part(
            "waam_torch",
            "WAAM Torch",
            "cu_c11000",
            [0.0, 0.0, 1.0],
            torch_rb,
            torch_rt,
            torch_h,
            18,
        ),
        [x_w5, 0.0, z_torch],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    let torch_vol = (PI * torch_h / 3.0) * (torch_rb * torch_rb + torch_rb * torch_rt + torch_rt * torch_rt);
    mass_est += torch_vol * omp_cad::material_density_kg_m3(Some("cu_c11000"));

    // 2-axis tilt/rotate positioner placed on +X side directly beneath torch reach zone.
    let x_pos = (x_w5 + 0.04).max(0.32 * reach).max(x_rob + 0.5 * ped_w + 0.5 * pos_dia + 0.12);
    let pbase_w = (pos_dia * 0.72).max(0.42);
    let pbase_h = 0.46;
    place_part(
        &mut asm,
        "positioner_base",
        "Positioner Base Frame",
        make_ribbed_pedestal_part("waam_pos_base", "Positioner Base", "steel_s355", pbase_w, pbase_w, pbase_h),
        [x_pos, 0.0, 0.5 * pbase_h],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    mass_est += ribbed_pedestal_mass(pbase_w, pbase_w, pbase_h, "steel_s355");

    let yoke_w = pos_dia * 0.65;
    let yoke_h = 0.14;
    let z_yoke = pbase_h + GAP + 0.5 * yoke_h;
    place_part(
        &mut asm,
        "positioner_tilt_yoke",
        "Positioner Tilt Yoke",
        make_beveled_housing_part("waam_pos_yoke", "Positioner Tilt Yoke", "cast_iron", yoke_w, yoke_w, yoke_h, 0.020),
        [x_pos, 0.0, z_yoke],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.94 * box_mass(yoke_w, yoke_w, yoke_h, "cast_iron");

    let fp_r = 0.5 * pos_dia;
    let fp_h = 0.055;
    let z_fp = z_yoke + 0.5 * yoke_h + GAP + 0.5 * fp_h;
    let z_fp_top = z_fp + 0.5 * fp_h;
    place_part(
        &mut asm,
        "positioner_faceplate",
        "Rotary Slotted Faceplate",
        make_stepped_drum_part("waam_faceplate", "Positioner Faceplate", "steel_s355", [0.0, 0.0, 1.0], fp_r, fp_h, 22),
        [x_pos, 0.0, z_fp],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.86 * cyl_mass(fp_r, fp_h, "steel_s355");

    // Optional parametric WAAM deposited wall specimen on faceplate.
    if has_deposit {
        let dep_l = (pos_dia * 0.45).clamp(0.18, 0.50);
        let dep_t = 0.022;
        let dep_h = 0.14;
        let z_dep = z_fp_top + GAP + 0.5 * dep_h;
        place_part(
            &mut asm,
            "waam_deposit",
            "Deposited WAAM Thin-Wall Bead",
            make_chamfered_box_part(
                "waam_deposit_part",
                "WAAM Deposit Wall",
                "steel_aisi304",
                dep_l,
                dep_t,
                dep_h,
                0.004,
            ),
            [x_pos, 0.0, z_dep],
            [0.0; 3],
            false,
            PhysicsRole::ThermalSolid,
        );
        mass_est += 0.96 * box_mass(dep_l, dep_t, dep_h, "steel_aisi304");
        add_joint(
            &mut asm,
            "j_deposit_weld",
            "Substrate Fusion Bond",
            JointKind::Fixed,
            Some("positioner_faceplate"),
            "waam_deposit",
            [x_pos, 0.0, z_fp_top],
            [0.0, 0.0, 1.0],
            None,
            None,
            "kit:waam_substrate_bond",
        );
    }

    // Perimeter arc-flash safety enclosure with sliding front access gate.
    let cell_x = (x_pos + fp_r + 0.65).max(x_rob.abs() + 0.95);
    let cell_y = (fp_r + 0.85).max(1.25);
    let wall_h = 2.05;
    let wall_t = 0.04;
    let z_wall = 0.5 * wall_h;

    let rear_l = 2.0 * cell_x - 2.0 * wall_t - 2.0 * GAP;
    place_part(
        &mut asm,
        "enclosure_rear",
        "Arc-Flash Rear Enclosure Wall",
        make_beveled_housing_part(
            "waam_rear_wall",
            "Rear Enclosure Wall",
            "sheet_metal_guard",
            rear_l,
            wall_t,
            wall_h,
            0.008,
        ),
        [0.0, cell_y, z_wall],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    let side_l = 2.0 * cell_y - 2.0 * wall_t - 2.0 * GAP;
    let side_part = make_beveled_housing_part(
        "waam_side_wall",
        "Side Enclosure Wall",
        "sheet_metal_guard",
        wall_t,
        side_l,
        wall_h,
        0.008,
    );
    place_part(
        &mut asm,
        "enclosure_left",
        "Left Enclosure Wall",
        side_part.clone(),
        [-cell_x, 0.0, z_wall],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "enclosure_right",
        "Right Enclosure Wall",
        side_part,
        [cell_x, 0.0, z_wall],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    let gate_w = rear_l * 0.55;
    place_part(
        &mut asm,
        "sliding_gate",
        "Interlocked Front Sliding Gate",
        make_beveled_housing_part(
            "waam_gate",
            "Sliding Safety Gate",
            "polycarbonate",
            gate_w,
            wall_t,
            wall_h - 0.05,
            0.008,
        ),
        [0.0, -cell_y, 0.5 * (wall_h - 0.05)],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += box_mass(rear_l, wall_t, wall_h, "sheet_metal_guard")
        + 2.0 * box_mass(wall_t, side_l, wall_h, "sheet_metal_guard")
        + box_mass(gate_w, wall_t, wall_h - 0.05, "polycarbonate");

    // 9 Kinematic Joints (6 robot DOF + wire spool fixed + 2 positioner DOF + 1 gate slide).
    add_joint(
        &mut asm,
        "j1_waist",
        "Robot J1 Waist",
        JointKind::Revolute,
        Some("robot_pedestal"),
        "robot_waist",
        [x_rob, 0.0, ped_h],
        [0.0, 0.0, 1.0],
        Some([-2.97, 2.97]),
        rot_motor("Angle", 0.0),
        "kit:waam_j1",
    );
    add_joint(
        &mut asm,
        "j2_shoulder",
        "Robot J2 Shoulder",
        JointKind::Revolute,
        Some("robot_waist"),
        "robot_upper_arm",
        [x_rob, 0.0, z_j2_pivot],
        [0.0, 1.0, 0.0],
        Some([-1.57, 2.10]),
        rot_motor("Angle", 0.0),
        "kit:waam_j2",
    );
    add_joint(
        &mut asm,
        "j3_elbow",
        "Robot J3 Elbow",
        JointKind::Revolute,
        Some("robot_upper_arm"),
        "robot_forearm",
        [x_j3_pivot, 0.0, z_j3],
        [0.0, 1.0, 0.0],
        Some([-2.10, 1.75]),
        rot_motor("Angle", 0.0),
        "kit:waam_j3",
    );
    add_joint(
        &mut asm,
        "j_wire_spool",
        "Wire Feeder Mount",
        JointKind::Fixed,
        Some("robot_forearm"),
        "wire_feeder_spool",
        [x_j3 - 0.18 * l3, 0.0, z_j3 + 0.5 * f_sec],
        [0.0, 0.0, 1.0],
        None,
        None,
        "kit:waam_spool_mount",
    );
    add_joint(
        &mut asm,
        "j4_wrist_roll",
        "Robot J4 Wrist Roll",
        JointKind::Revolute,
        Some("robot_forearm"),
        "robot_wrist_roll",
        [x_w4, 0.0, z_j3],
        [1.0, 0.0, 0.0],
        Some([-3.14, 3.14]),
        rot_motor("Angle", 0.0),
        "kit:waam_j4",
    );
    add_joint(
        &mut asm,
        "j5_wrist_pitch",
        "Robot J5 Wrist Pitch",
        JointKind::Revolute,
        Some("robot_wrist_roll"),
        "robot_wrist_pitch",
        [x_w5, 0.0, z_j3],
        [0.0, 1.0, 0.0],
        Some([-2.09, 2.09]),
        rot_motor("Angle", 0.0),
        "kit:waam_j5",
    );
    add_joint(
        &mut asm,
        "j6_torch_spin",
        "Robot J6 Torch Flange",
        JointKind::Revolute,
        Some("robot_wrist_pitch"),
        "waam_torch",
        [x_w5, 0.0, z_j3 - 0.5 * w5_sz],
        [0.0, 0.0, 1.0],
        Some([-6.28, 6.28]),
        rot_motor("Angle", 0.0),
        "kit:waam_j6",
    );
    add_joint(
        &mut asm,
        "j_pos_tilt",
        "Positioner Tilt Axis",
        JointKind::Revolute,
        Some("positioner_base"),
        "positioner_tilt_yoke",
        [x_pos, 0.0, pbase_h],
        [0.0, 1.0, 0.0],
        Some([-2.35, 2.35]),
        rot_motor("Angle", 0.0),
        "kit:waam_pos_tilt",
    );
    add_joint(
        &mut asm,
        "j_pos_rot",
        "Positioner Rotary Table",
        JointKind::Revolute,
        Some("positioner_tilt_yoke"),
        "positioner_faceplate",
        [x_pos, 0.0, z_fp],
        [0.0, 0.0, 1.0],
        None,
        rot_motor("Angle", 0.0),
        "kit:waam_pos_rot",
    );
    add_joint(
        &mut asm,
        "j_gate_slide",
        "Safety Gate Slide",
        JointKind::Prismatic,
        Some("enclosure_left"),
        "sliding_gate",
        [0.0, -cell_y, z_wall],
        [1.0, 0.0, 0.0],
        Some([0.0, gate_w * 0.85]),
        lin_motor("Position", 0.0),
        "kit:waam_gate_track",
    );

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "workpiece_origin",
            PortKind::WorkpieceOrigin,
            [x_pos, 0.0, z_fp_top],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            Some(pos_dia),
        ),
        make_port(
            "tool_flange",
            PortKind::ToolFlange,
            [x_w5, 0.0, z_torch - 0.5 * torch_h],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            Some(0.022),
        ),
        make_port(
            "exhaust_port",
            PortKind::ExhaustPort,
            [0.0, cell_y, wall_h - 0.30],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.25),
        ),
        make_port(
            "power_inlet",
            PortKind::PowerInlet,
            [-cell_x, 0.5 * cell_y, 0.45],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.05),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 4.0,
        cycle_summary: "WAAM deposition cycle: lock front arc-flash gate -> open shielding gas pre-flow -> \
            synchronize 6-axis robot + 2-axis positioner toolpath -> strike arc and regulate wire feed speed / \
            current -> interpass cool-down check -> post-flow gas and unlock."
            .into(),
        signals: vec![
            make_signal(
                "WAAM_ESTOP_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Cell E-stop loop OK",
                "robot_pedestal",
                "estop_ok",
            ),
            make_signal(
                "WAAM_GATE_LOCKED",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Sliding arc-flash gate locked",
                "j_gate_slide",
                "locked",
            ),
            make_signal(
                "WAAM_ARC_ENABLE",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Weld power source arc enable",
                "waam_torch",
                "arc_en",
            ),
            make_signal(
                "WAAM_ARC_STABLE",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Arc-established current relay",
                "waam_torch",
                "arc_ok",
            ),
            make_signal(
                "WAAM_WFS_CMD",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "m/min",
                5.5,
                "Filler wire feed speed setpoint",
                "wire_feeder_spool",
                "wfs_cmd",
            ),
            make_signal(
                "WAAM_CURRENT_A",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "A",
                0.0,
                "Arc welding current feedback",
                "waam_torch",
                "current_a",
            ),
            make_signal(
                "WAAM_VOLTAGE_V",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "V",
                0.0,
                "Arc voltage feedback",
                "waam_torch",
                "voltage_v",
            ),
            make_signal(
                "WAAM_GAS_VALVE",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Shielding gas (Ar/CO2) solenoid",
                "waam_torch",
                "gas_en",
            ),
            make_signal(
                "WAAM_POS_TILT_CMD",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "rad",
                0.0,
                "Positioner tilt command",
                "j_pos_tilt",
                "angle_cmd",
            ),
            make_signal(
                "WAAM_POS_ROT_CMD",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "rad",
                0.0,
                "Positioner rotary command",
                "j_pos_rot",
                "angle_cmd",
            ),
        ],
    };

    let meta = make_metadata(
        "waam_robot_cell",
        "WAAM 6-Axis Robotic Deposition Cell",
        "additive",
        ranges,
        ports,
        plc_io,
        mass_est,
        "Robot + 2-axis positioner + arc-flash enclosure structural volume integral (ISO 10218-1)",
    );
    (asm, meta)
}

/// Build a parametric Laser Powder-Bed Fusion Metal Additive Printer (`lpbf_metal_printer`) with
/// process chamber, Z-elevator build plate, X-recoater blade carriage, optical scanner head,
/// inert-gas plenum, and chamber door.
pub fn build_lpbf_metal_printer(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "build_xy",
            0.28,
            0.15,
            0.50,
            "m",
            "Square powder-bed build plate side dimension",
            "ISO/ASTM 52900 / Gibson et al., Additive Manufacturing Technologies (3rd ed.)",
        ),
        param_range(
            "build_z",
            0.35,
            0.18,
            0.60,
            "m",
            "Maximum build cylinder vertical Z-stroke",
            "ISO/ASTM 52900 LPBF build volume envelope",
        ),
        param_range(
            "laser_power_w",
            400.0,
            200.0,
            1000.0,
            "W",
            "Nominal Yb-fiber laser optical power",
            "DebRoy et al. (2018), Additive manufacturing of metallic components, Prog. Mater. Sci.",
        ),
    ];

    let bxy = resolve_preset_param(&ranges, "build_xy", preset, 0.20, 0.28, 0.40, overrides);
    let bz = resolve_preset_param(&ranges, "build_z", preset, 0.22, 0.35, 0.50, overrides);
    let p_w = resolve_preset_param(&ranges, "laser_power_w", preset, 250.0, 400.0, 700.0, overrides);

    let mut asm = AssemblyAsset::new("lpbf_metal_printer");

    let base_w = (bxy * 3.8).max(1.05);
    let base_d = (bxy * 3.1).max(0.88);
    let base_h = bz + 0.52;

    // 1. Lower machine cabinet / powder handling base at z = 0..base_h.
    place_part(
        &mut asm,
        "machine_base",
        "Powder Handling & Elevator Base",
        make_beveled_housing_part(
            "lpbf_base",
            "LPBF Lower Base",
            "sheet_metal_enclosure",
            base_w,
            base_d,
            base_h,
            0.032,
        ),
        [0.0, 0.0, 0.5 * base_h],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    expose_param(&mut asm, "build_xy", "lpbf_base", "sx", bxy, "m", 0.15, 0.50);

    // 2. Process chamber rear + side walls above base.
    let ch_h = 0.62;
    let wall_t = 0.05;
    let z_ch = base_h + GAP + 0.5 * ch_h;
    place_part(
        &mut asm,
        "chamber_rear",
        "Inert Process Chamber Rear Wall",
        make_beveled_housing_part(
            "lpbf_rear",
            "Chamber Rear",
            "steel_aisi304",
            base_w - 2.0 * wall_t - 2.0 * GAP,
            wall_t,
            ch_h,
            0.008,
        ),
        [0.0, 0.5 * base_d - 0.5 * wall_t, z_ch],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    let side_p =
        make_beveled_housing_part("lpbf_side", "Chamber Side Wall", "steel_aisi304", wall_t, base_d, ch_h, 0.008);
    place_part(
        &mut asm,
        "chamber_left",
        "Chamber Left Wall",
        side_p.clone(),
        [-0.5 * base_w + 0.5 * wall_t, 0.0, z_ch],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "chamber_right",
        "Chamber Right Wall",
        side_p,
        [0.5 * base_w - 0.5 * wall_t, 0.0, z_ch],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    // 3. Build plate Z-elevator inside chamber.
    let bp_t = 0.035;
    let z_bp = base_h + GAP + 0.5 * bp_t;
    let z_bp_top = z_bp + 0.5 * bp_t;
    place_part(
        &mut asm,
        "build_plate",
        "Z-Elevator Build Plate",
        make_chamfered_box_part("lpbf_build_plate", "Metal Build Plate", "steel_s355", bxy, bxy, bp_t, 0.010),
        [0.0, 0.0, z_bp],
        [0.0; 3],
        false,
        PhysicsRole::ThermalSolid,
    );

    // 4. Recoater blade carriage traversing X over build plate.
    let rec_x = 0.055;
    let rec_y = bxy + 0.14;
    let rec_z = 0.09;
    let x_rec = -0.5 * bxy - 0.10;
    let z_rec = z_bp_top + 0.03 + 0.5 * rec_z;
    place_part(
        &mut asm,
        "recoater_carriage",
        "Powder Recoater Carriage",
        make_l_bracket_part("lpbf_recoater", "Recoater Carriage", "al_6061_t6", 'y', rec_x, rec_y, rec_z),
        [x_rec, 0.0, z_rec],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 5. Top optical galvanometer scanner housing & inert-gas plenum roof.
    let opt_h = 0.36;
    let z_opt = base_h + GAP + ch_h + GAP + 0.5 * opt_h;
    place_part(
        &mut asm,
        "optical_scanner_head",
        "Galvo Optical Scanner & Gas Plenum",
        make_beveled_housing_part("lpbf_optics", "Optical Scanner Bay", "al_6061_t6", base_w, base_d, opt_h, 0.030),
        [0.0, 0.0, z_opt],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    // 6. Side inert-gas recirculation filter tower (+X side).
    let ft_w = 0.38;
    let ft_d = base_d * 0.85;
    let ft_h = base_h + ch_h + 0.10;
    let x_ft = 0.5 * base_w + GAP + 0.5 * ft_w;
    place_part(
        &mut asm,
        "gas_filter_tower",
        "Argon Recirculation Filter Tower",
        make_beveled_housing_part(
            "lpbf_filter",
            "Gas Plenum & Filter Tower",
            "sheet_metal_enclosure",
            ft_w,
            ft_d,
            ft_h,
            0.025,
        ),
        [x_ft, 0.0, 0.5 * ft_h],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    // 7. Hinged front chamber access door.
    let door_w = base_w - 2.0 * wall_t - 0.02;
    let door_t = 0.035;
    let door_h = ch_h - 0.02;
    let y_door = -0.5 * base_d - GAP - 0.5 * door_t;
    place_part(
        &mut asm,
        "chamber_door",
        "Sealed Front Chamber Door",
        make_beveled_housing_part("lpbf_door", "Chamber Door", "polycarbonate", door_w, door_t, door_h, 0.006),
        [0.0, y_door, z_ch],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 3 Kinematic Joints.
    add_joint(
        &mut asm,
        "j_build_z",
        "Build Plate Z-Elevator",
        JointKind::Prismatic,
        Some("machine_base"),
        "build_plate",
        [0.0, 0.0, z_bp],
        [0.0, 0.0, 1.0],
        Some([-bz, 0.0]),
        lin_motor("Position", 0.0),
        "kit:lpbf_z_elevator",
    );
    add_joint(
        &mut asm,
        "j_recoater_x",
        "Recoater Blade X-Sweep",
        JointKind::Prismatic,
        Some("chamber_rear"),
        "recoater_carriage",
        [x_rec, 0.0, z_rec],
        [1.0, 0.0, 0.0],
        Some([-0.08, bxy + 0.24]),
        lin_motor("Position", 0.0),
        "kit:lpbf_recoater_rail",
    );
    add_joint(
        &mut asm,
        "j_chamber_door",
        "Chamber Door Hinge",
        JointKind::Revolute,
        Some("chamber_left"),
        "chamber_door",
        [-0.5 * door_w, y_door, z_ch],
        [0.0, 0.0, 1.0],
        Some([-1.75, 0.0]),
        None,
        "kit:lpbf_door_hinge",
    );

    let target_mass_kg = 0.94 * box_mass(base_w, base_d, base_h, "sheet_metal_enclosure")
        + box_mass(base_w - 2.0 * wall_t - 2.0 * GAP, wall_t, ch_h, "steel_aisi304")
        + 2.0 * box_mass(wall_t, base_d, ch_h, "steel_aisi304")
        + 0.98 * box_mass(bxy, bxy, bp_t, "steel_s355")
        + 0.56 * box_mass(rec_x, rec_y, rec_z, "al_6061_t6")
        + 0.94 * box_mass(base_w, base_d, opt_h, "al_6061_t6")
        + 0.94 * box_mass(ft_w, ft_d, ft_h, "sheet_metal_enclosure")
        + box_mass(door_w, door_t, door_h, "polycarbonate");

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "workpiece_origin",
            PortKind::WorkpieceOrigin,
            [0.0, 0.0, z_bp_top],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            None,
        ),
        make_port(
            "exhaust_port",
            PortKind::ExhaustPort,
            [x_ft, 0.5 * ft_d, ft_h - 0.20],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.10),
        ),
        make_port(
            "power_inlet",
            PortKind::PowerInlet,
            [-0.5 * base_w, 0.25 * base_d, 0.35],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.045),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 5.0,
        cycle_summary: format!(
            "LPBF layer cycle ({p_w:.0} W laser): seal chamber door -> purge argon until O2 < 1000 ppm -> \
             lower build plate by layer thickness -> sweep recoater blade -> scan cross-section -> repeat."
        ),
        signals: vec![
            make_signal(
                "LPBF_DOOR_SEALED",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Chamber door interlock sealed",
                "j_chamber_door",
                "closed",
            ),
            make_signal(
                "LPBF_O2_PPM",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "ppm",
                450.0,
                "Inert chamber oxygen sensor",
                "chamber_rear",
                "o2_ppm",
            ),
            make_signal(
                "LPBF_ARGON_PURGE",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Argon purge solenoid valve",
                "gas_filter_tower",
                "purge_en",
            ),
            make_signal(
                "LPBF_LASER_PWR_W",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "W",
                0.0,
                "Laser optical power command",
                "optical_scanner_head",
                "power_w",
            ),
            make_signal(
                "LPBF_RECOAT_CMD",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "m",
                0.0,
                "Recoater carriage X target",
                "j_recoater_x",
                "pos_cmd",
            ),
            make_signal(
                "LPBF_BUILD_Z_M",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "m",
                0.0,
                "Build plate Z elevator target",
                "j_build_z",
                "pos_cmd",
            ),
        ],
    };

    let meta = make_metadata(
        "lpbf_metal_printer",
        "LPBF Metal Powder-Bed Fusion Printer",
        "additive",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "Stainless process chamber + powder handling chassis volume integral (ISO/ASTM 52900)",
    );
    (asm, meta)
}

/// Build a parametric Large-Format Pellet Extrusion 3D Printer (`pellet_extrusion_printer`) with
/// extruded-aluminum gantry frame, heated print bed, XYZ gantry axes, and screw pellet extruder head.
pub fn build_pellet_extrusion_printer(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "bed_x",
            1.20,
            0.60,
            2.40,
            "m",
            "Heated build plate X dimension",
            "Gibson et al., Additive Manufacturing Technologies (3rd ed.), Ch. 6",
        ),
        param_range(
            "bed_y",
            1.00,
            0.60,
            1.80,
            "m",
            "Heated build plate Y dimension",
            "Gibson et al., Additive Manufacturing Technologies (3rd ed.), Ch. 6",
        ),
        param_range(
            "build_height",
            0.90,
            0.45,
            1.50,
            "m",
            "Vertical Z print envelope height",
            "Large-format polymer extrusion gantry design practice",
        ),
    ];

    let bx = resolve_preset_param(&ranges, "bed_x", preset, 0.80, 1.20, 1.80, overrides);
    let by = resolve_preset_param(&ranges, "bed_y", preset, 0.80, 1.00, 1.40, overrides);
    let bz = resolve_preset_param(&ranges, "build_height", preset, 0.60, 0.90, 1.25, overrides);

    let mut asm = AssemblyAsset::new("pellet_extrusion_printer");

    let frame_w = bx + 0.36;
    let frame_d = by + 0.36;
    let col_s = 0.08;
    let bed_z_base = 0.62;
    let bed_t = 0.05;
    let top_h = bed_z_base + bed_t + bz + 0.38;

    // Four vertical extruded aluminum H-section corner columns resting on z = 0..top_h.
    let col_part = make_ibeam_part("pel_col", "Aluminum Extrusion Column", "al_extrusion", 'z', col_s, col_s, top_h);
    let cx = 0.5 * frame_w - 0.5 * col_s;
    let cy = 0.5 * frame_d - 0.5 * col_s;
    for (id, sx, sy) in [("col_fl", -1.0, -1.0), ("col_fr", 1.0, -1.0), ("col_rl", -1.0, 1.0), ("col_rr", 1.0, 1.0)] {
        place_part(
            &mut asm,
            id,
            "Corner Frame Column",
            col_part.clone(),
            [sx * cx, sy * cy, 0.5 * top_h],
            [0.0; 3],
            true,
            PhysicsRole::RigidBody,
        );
    }

    // Lower heated print bed table inside columns.
    let z_bed = bed_z_base + 0.5 * bed_t;
    let z_bed_top = z_bed + 0.5 * bed_t;
    let bed_part = make_tslot_table_part("pel_bed", "Heated Print Bed", "al_6061_t6", bx, by, bed_t, 4);
    place_part(
        &mut asm,
        "heated_bed",
        "Heated Build Plate",
        bed_part,
        [0.0, 0.0, z_bed],
        [0.0; 3],
        true,
        PhysicsRole::ThermalSolid,
    );
    expose_param(&mut asm, "bed_x", "pel_bed", "sx", bx, "m", 0.6, 2.4);

    // Y-axis overhead gantry bridge spanning X between columns.
    let br_x = frame_w - 2.0 * col_s - 2.0 * GAP;
    let br_y = 0.12;
    let br_z = 0.12;
    let z_br = top_h - 0.14;
    place_part(
        &mut asm,
        "gantry_y_bridge",
        "Y-Axis Gantry Bridge",
        make_ibeam_part("pel_bridge", "Y Gantry Bridge", "al_extrusion", 'x', br_x, br_y, br_z),
        [0.0, 0.0, z_br],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // X-axis carriage mounted below Y-bridge.
    let xc_x = 0.18;
    let xc_y = 0.16;
    let xc_z = 0.12;
    let z_xc = z_br - 0.5 * br_z - GAP - 0.5 * xc_z;
    place_part(
        &mut asm,
        "carriage_x",
        "X-Axis Carriage",
        make_beveled_housing_part("pel_x_car", "X Carriage", "al_6061_t6", xc_x, xc_y, xc_z, 0.015),
        [0.0, 0.0, z_xc],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // Z-axis screw pellet extruder barrel + nozzle below X-carriage.
    let ext_r = 0.052;
    let ext_h = 0.34;
    let z_ext = z_xc - 0.5 * xc_z - GAP - 0.5 * ext_h;
    place_part(
        &mut asm,
        "pellet_extruder",
        "Single-Screw Pellet Extruder Head",
        make_spindle_nose_part(
            "pel_extruder",
            "Pellet Extruder Barrel",
            "steel_aisi304",
            [0.0, 0.0, 1.0],
            ext_r,
            ext_h,
            18,
        ),
        [0.0, 0.0, z_ext],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 3 Kinematic Joints.
    add_joint(
        &mut asm,
        "j_gantry_y",
        "Gantry Y-Axis",
        JointKind::Prismatic,
        Some("col_fl"),
        "gantry_y_bridge",
        [0.0, 0.0, z_br],
        [0.0, 1.0, 0.0],
        Some([-0.46 * by, 0.46 * by]),
        lin_motor("Position", 0.0),
        "kit:pellet_y_rail",
    );
    add_joint(
        &mut asm,
        "j_carriage_x",
        "Carriage X-Axis",
        JointKind::Prismatic,
        Some("gantry_y_bridge"),
        "carriage_x",
        [0.0, 0.0, z_xc],
        [1.0, 0.0, 0.0],
        Some([-0.46 * bx, 0.46 * bx]),
        lin_motor("Position", 0.0),
        "kit:pellet_x_rail",
    );
    add_joint(
        &mut asm,
        "j_extruder_z",
        "Extruder Z-Axis",
        JointKind::Prismatic,
        Some("carriage_x"),
        "pellet_extruder",
        [0.0, 0.0, z_ext],
        [0.0, 0.0, 1.0],
        Some([-0.5 * bz, 0.15]),
        lin_motor("Position", 0.0),
        "kit:pellet_z_rail",
    );

    let target_mass_kg = 4.0 * ibeam_mass('z', col_s, col_s, top_h, "al_extrusion")
        + 0.94 * box_mass(bx, by, bed_t, "al_6061_t6")
        + ibeam_mass('x', br_x, br_y, br_z, "al_extrusion")
        + 0.94 * box_mass(xc_x, xc_y, xc_z, "al_6061_t6")
        + 0.65 * cyl_mass(ext_r, ext_h, "steel_aisi304");

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "workpiece_origin",
            PortKind::WorkpieceOrigin,
            [0.0, 0.0, z_bed_top],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            None,
        ),
        make_port("power_inlet", PortKind::PowerInlet, [cx, cy, 0.35], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], Some(0.04)),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 10.0,
        cycle_summary: "Pellet extrusion cycle: heat bed and 3-zone screw barrel to melt temperature -> \
            verify hopper pellet level -> execute XYZ G-code toolpath with synchronized screw RPM -> \
            controlled cooldown."
            .into(),
        signals: vec![
            make_signal(
                "PEL_BED_TEMP_C",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "degC",
                25.0,
                "Heated bed thermocouple feedback",
                "heated_bed",
                "temp_c",
            ),
            make_signal(
                "PEL_BARREL_TEMP_C",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "degC",
                25.0,
                "Extruder nozzle zone temperature",
                "pellet_extruder",
                "temp_c",
            ),
            make_signal(
                "PEL_SCREW_RPM_CMD",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "rpm",
                0.0,
                "Extrusion screw speed command",
                "pellet_extruder",
                "screw_rpm",
            ),
            make_signal(
                "PEL_HOPPER_LOW",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Pellet hopper low-level switch",
                "pellet_extruder",
                "level_low",
            ),
            make_signal(
                "PEL_X_CMD_M",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "m",
                0.0,
                "X-carriage target position",
                "j_carriage_x",
                "pos_cmd",
            ),
            make_signal(
                "PEL_Y_CMD_M",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "m",
                0.0,
                "Y-bridge target position",
                "j_gantry_y",
                "pos_cmd",
            ),
            make_signal(
                "PEL_Z_CMD_M",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "m",
                0.0,
                "Z-extruder target position",
                "j_extruder_z",
                "pos_cmd",
            ),
        ],
    };

    let meta = make_metadata(
        "pellet_extrusion_printer",
        "Large-Format Pellet Extrusion Printer",
        "additive",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "Aluminum extrusion frame + heated aluminum plate + steel screw barrel volume integral",
    );
    (asm, meta)
}

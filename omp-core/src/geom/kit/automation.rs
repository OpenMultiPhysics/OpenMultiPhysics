//! Industrial automation, robotics, conveying, metrology, and mobile-platform SimReady & PLC-Ready assemblies:
//! - `cobot_6axis`: 6-axis collaborative robot (`5kg/850mm`, `12kg/1300mm`, `16kg/900mm` presets, ISO 9409-1 flange, PLC-ready).
//! - `mdr_accumulation_conveyor`: Motor-driven roller (MDR) zero-pressure accumulation conveyor (`zone_count` 3–10, full zone PLC I/O).
//! - `powered_belt_conveyor`: Powered flat-belt conveyor with head/tail pulleys and gearmotor (PLC-ready).
//! - `vision_inspection_tunnel`: Light-tight machine-vision inspection tunnel with LED lighting & camera (PLC-ready).
//! - `bridge_cmm`: Moving-bridge granite coordinate measuring machine (3 axes, PLC-ready).
//! - `amr_lidar_platform`: Differential-drive AMR with 720-ray 360° LiDAR mast and payload deck (PLC-ready).

use super::{
    GAP, add_joint, box_mass, c_channel_x_mass, cyl_mass, expose_param, ibeam_mass, lin_motor,
    make_beveled_housing_part, make_c_channel_x_part, make_chamfered_box_part, make_domed_cap_part, make_ibeam_part,
    make_lidar_head_part, make_metadata, make_port, make_ribbed_pedestal_part, make_roller_part, make_signal,
    make_spindle_nose_part, make_stepped_column_part, make_stepped_drum_part, make_wheel_hub_part, param_range,
    place_part, resolve_preset_param, ribbed_pedestal_mass, rot_motor,
};
use omp_cad::{
    AssemblyAsset, JointKind, PhysicsRole, PlcIoDir, PlcIoProfile, PlcIoType, PortKind, SimReadyMetadata, SizePreset,
};
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

/// Build a parametric 6-Axis Collaborative Robot Arm (`cobot_6axis`) with ISO/TS 15066
/// power-and-force-limiting payload classes (`Small`: 5 kg / 850 mm, `Default`: 12 kg / 1300 mm,
/// `Large`: 16 kg / 900 mm), optional floor pedestal (`pedestal_height`), ISO 9409-1-50-4-M6 tool
/// flange port, 6 revolute joints, and PLC-ready safety/motion I/O.
pub fn build_cobot_6axis(preset: SizePreset, overrides: &BTreeMap<String, f64>) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "payload_kg",
            12.0,
            3.0,
            25.0,
            "kg",
            "Rated end-effector payload capacity (Small=5kg, Default=12kg, Large=16kg)",
            "ISO/TS 15066 / ISO 10218-1 collaborative robot payload classes",
        ),
        param_range(
            "reach_m",
            1.30,
            0.50,
            1.80,
            "m",
            "Nominal spherical workspace reach (Small=0.85m, Default=1.30m, Large=0.90m)",
            "ISO 9283 industrial manipulator workspace specification",
        ),
        param_range(
            "pedestal_height",
            0.75,
            0.0,
            1.40,
            "m",
            "Optional bolted steel floor pedestal height (0.0 m = direct tabletop/AMR flange mount)",
            "ISO 14738 collaborative workstation ergonomics",
        ),
    ];

    let payload = resolve_preset_param(&ranges, "payload_kg", preset, 5.0, 12.0, 16.0, overrides);
    let reach = resolve_preset_param(&ranges, "reach_m", preset, 0.85, 1.30, 0.90, overrides);
    let ped_h = resolve_preset_param(&ranges, "pedestal_height", preset, 0.70, 0.75, 0.80, overrides);

    let mut asm = AssemblyAsset::new("cobot_6axis");
    let mut mass_est = 0.0;

    // Link diameter scales with torque/payload class (16 kg / 900 mm has stouter joints).
    let torque_factor = (payload / 10.0).powf(0.32).clamp(0.75, 1.38);
    let base_r = 0.075 * torque_factor;
    let base_h = 0.14 * torque_factor.sqrt();
    let tube_r = 0.044 * torque_factor;
    let wrist_r = 0.036 * torque_factor;

    let z_base_bot = if ped_h > 0.02 {
        let ped_w = (0.34 * torque_factor).clamp(0.28, 0.48);
        place_part(
            &mut asm,
            "pedestal",
            "Bolted Steel Robot Pedestal",
            make_ribbed_pedestal_part("cobot_pedestal", "Cobot Pedestal", "steel_s355", ped_w, ped_w, ped_h),
            [0.0, 0.0, 0.5 * ped_h],
            [0.0; 3],
            true,
            PhysicsRole::RigidBody,
        );
        mass_est += ribbed_pedestal_mass(ped_w, ped_w, ped_h, "steel_s355");
        ped_h + GAP
    } else {
        0.0
    };

    // Base housing (fixed).
    let z_base = z_base_bot + 0.5 * base_h;
    place_part(
        &mut asm,
        "base_link",
        "Cobot Base Mount",
        make_stepped_drum_part("cobot_base", "Cobot Base", "al_6061_t6", [0.0, 0.0, 1.0], base_r, base_h, 20),
        [0.0, 0.0, z_base],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.84 * cyl_mass(base_r, base_h, "al_6061_t6");
    expose_param(&mut asm, "reach_m", "cobot_upper_arm", "height", 0.47 * reach, "m", 0.25, 0.90);

    // J1 Shoulder turret (revolute Z).
    let sh_h = 0.13 * torque_factor.sqrt();
    let z_sh = z_base_bot + base_h + GAP + 0.5 * sh_h;
    place_part(
        &mut asm,
        "shoulder_link",
        "J1 Shoulder Turret",
        make_stepped_drum_part(
            "cobot_shoulder",
            "Shoulder Turret",
            "motor_housing",
            [0.0, 0.0, 1.0],
            base_r * 0.92,
            sh_h,
            18,
        ),
        [0.0, 0.0, z_sh],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.84 * cyl_mass(base_r * 0.92, sh_h, "motor_housing");

    // J2 Upper arm tube extending upward (+Z), offset cleanly in +Y by joint shoulder offset.
    let l_upper = 0.47 * reach;
    let y_sh_off = base_r + tube_r + GAP + 0.008;
    let z_j2_piv = z_sh;
    let z_upper = z_j2_piv + 0.5 * l_upper;
    place_part(
        &mut asm,
        "upper_arm_link",
        "J2 Upper Arm Tube",
        make_stepped_drum_part("cobot_upper_arm", "Upper Arm Tube", "al_6061_t6", [0.0, 0.0, 1.0], tube_r, l_upper, 18),
        [0.0, y_sh_off, z_upper],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.84 * cyl_mass(tube_r, l_upper, "al_6061_t6");

    // J3 Forearm tube extending horizontally (+X), offset cleanly back toward Y=0 (clear of upper arm).
    let l_fore = 0.43 * reach;
    let fore_r = tube_r * 0.86;
    let y_fore = y_sh_off - tube_r - fore_r - GAP - 0.006;
    let z_j3_piv = z_j2_piv + l_upper;
    let x_fore = 0.5 * l_fore;
    place_part(
        &mut asm,
        "forearm_link",
        "J3 Forearm Tube",
        make_stepped_drum_part("cobot_forearm", "Forearm Tube", "al_6061_t6", [1.0, 0.0, 0.0], fore_r, l_fore, 18),
        [x_fore, y_fore, z_j3_piv],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.84 * cyl_mass(fore_r, l_fore, "al_6061_t6");

    // J4 Wrist 1 module (+X end of forearm, offset in +Y).
    let w1_l = 0.095 * torque_factor.sqrt();
    let x_w1 = l_fore + GAP + 0.5 * w1_l;
    place_part(
        &mut asm,
        "wrist_1_link",
        "J4 Wrist 1 Actuator",
        make_stepped_drum_part("cobot_w1", "Wrist 1", "motor_housing", [0.0, 1.0, 0.0], wrist_r, w1_l, 18),
        [x_w1, y_fore, z_j3_piv],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.84 * cyl_mass(wrist_r, w1_l, "motor_housing");

    // J5 Wrist 2 module hanging below Wrist 1 (-Z).
    let w2_l = 0.090 * torque_factor.sqrt();
    let z_w2 = z_j3_piv - wrist_r - GAP - 0.5 * w2_l;
    place_part(
        &mut asm,
        "wrist_2_link",
        "J5 Wrist 2 Actuator",
        make_stepped_drum_part("cobot_w2", "Wrist 2", "motor_housing", [0.0, 0.0, 1.0], wrist_r * 0.92, w2_l, 18),
        [x_w1, y_fore, z_w2],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.84 * cyl_mass(wrist_r * 0.92, w2_l, "motor_housing");

    // J6 ISO 9409-1-50-4-M6 Tool Flange below Wrist 2.
    let fl_r = 0.0315; // 63 mm outer flange with 50 mm ISO 9409-1 bolt circle
    let fl_h = 0.028;
    let z_fl = z_w2 - 0.5 * w2_l - GAP - 0.5 * fl_h;
    let z_tcp = z_fl - 0.5 * fl_h;
    place_part(
        &mut asm,
        "tool_flange_link",
        "J6 ISO 9409-1-50 Tool Flange",
        make_spindle_nose_part("cobot_flange", "ISO Tool Flange", "steel_aisi304", [0.0, 0.0, 1.0], fl_r, fl_h, 18),
        [x_w1, y_fore, z_fl],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.65 * cyl_mass(fl_r, fl_h, "steel_aisi304");

    // 6 Revolute Joints.
    add_joint(
        &mut asm,
        "j1_base",
        "Base Pan J1",
        JointKind::Revolute,
        Some("base_link"),
        "shoulder_link",
        [0.0, 0.0, z_base_bot + base_h],
        [0.0, 0.0, 1.0],
        Some([-TAU, TAU]),
        rot_motor("Angle", 0.0),
        "kit:cobot_j1",
    );
    add_joint(
        &mut asm,
        "j2_shoulder",
        "Shoulder Lift J2",
        JointKind::Revolute,
        Some("shoulder_link"),
        "upper_arm_link",
        [0.0, y_sh_off, z_j2_piv],
        [0.0, 1.0, 0.0],
        Some([-TAU, TAU]),
        rot_motor("Angle", 0.0),
        "kit:cobot_j2",
    );
    add_joint(
        &mut asm,
        "j3_elbow",
        "Elbow Pitch J3",
        JointKind::Revolute,
        Some("upper_arm_link"),
        "forearm_link",
        [0.0, y_fore, z_j3_piv],
        [0.0, 1.0, 0.0],
        Some([-PI, PI]),
        rot_motor("Angle", 0.0),
        "kit:cobot_j3",
    );
    add_joint(
        &mut asm,
        "j4_wrist1",
        "Wrist 1 J4",
        JointKind::Revolute,
        Some("forearm_link"),
        "wrist_1_link",
        [x_w1, y_fore, z_j3_piv],
        [0.0, 1.0, 0.0],
        Some([-TAU, TAU]),
        rot_motor("Angle", 0.0),
        "kit:cobot_j4",
    );
    add_joint(
        &mut asm,
        "j5_wrist2",
        "Wrist 2 J5",
        JointKind::Revolute,
        Some("wrist_1_link"),
        "wrist_2_link",
        [x_w1, y_fore, z_w2],
        [0.0, 0.0, 1.0],
        Some([-TAU, TAU]),
        rot_motor("Angle", 0.0),
        "kit:cobot_j5",
    );
    add_joint(
        &mut asm,
        "j6_wrist3",
        "Wrist 3 Flange J6",
        JointKind::Revolute,
        Some("wrist_2_link"),
        "tool_flange_link",
        [x_w1, y_fore, z_fl],
        [0.0, 0.0, 1.0],
        Some([-TAU, TAU]),
        rot_motor("Angle", 0.0),
        "kit:cobot_j6",
    );

    let ports = vec![
        make_port(
            "base_mount",
            PortKind::BaseMount,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            Some(2.0 * base_r),
        ),
        make_port(
            "tool_flange",
            PortKind::ToolFlange,
            [x_w1, y_fore, z_tcp],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            Some(0.050),
        ),
        make_port(
            "power_inlet",
            PortKind::PowerInlet,
            [-base_r, 0.0, z_base],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.024),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 2.0,
        cycle_summary: format!(
            "6-axis collaborative robot ({payload:.0} kg payload, {:.0} mm reach): monitor ISO/TS 15066 \
             power/force limiting and E-stop -> receive PLC pick/place job ID -> command 6-axis joint \
             trajectory -> actuate ISO flange gripper DO -> report task done.",
            reach * 1000.0
        ),
        signals: vec![
            make_signal(
                "CBT_ESTOP_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Collaborative safety E-stop healthy",
                "base_link",
                "estop_ok",
            ),
            make_signal(
                "CBT_PFL_SAFE",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "ISO/TS 15066 force/torque limit normal",
                "base_link",
                "pfl_ok",
            ),
            make_signal(
                "CBT_PROG_RUN",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Start robot task program",
                "base_link",
                "run_cmd",
            ),
            make_signal(
                "CBT_BUSY",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Manipulator in motion",
                "base_link",
                "busy",
            ),
            make_signal(
                "CBT_GRIPPER_CMD",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Tool flange gripper close DO",
                "tool_flange_link",
                "grip_cmd",
            ),
            make_signal(
                "CBT_GRIPPER_CLOSED",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Tool flange part gripped DI",
                "tool_flange_link",
                "gripped",
            ),
            make_signal(
                "CBT_J1_CMD_RAD",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "rad",
                0.0,
                "Joint 1 target angle",
                "j1_base",
                "angle_cmd",
            ),
            make_signal(
                "CBT_J2_CMD_RAD",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "rad",
                0.0,
                "Joint 2 target angle",
                "j2_shoulder",
                "angle_cmd",
            ),
            make_signal(
                "CBT_J3_CMD_RAD",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "rad",
                0.0,
                "Joint 3 target angle",
                "j3_elbow",
                "angle_cmd",
            ),
            make_signal(
                "CBT_J4_CMD_RAD",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "rad",
                0.0,
                "Joint 4 target angle",
                "j4_wrist1",
                "angle_cmd",
            ),
            make_signal(
                "CBT_J5_CMD_RAD",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "rad",
                0.0,
                "Joint 5 target angle",
                "j5_wrist2",
                "angle_cmd",
            ),
            make_signal(
                "CBT_J6_CMD_RAD",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "rad",
                0.0,
                "Joint 6 target angle",
                "j6_wrist3",
                "angle_cmd",
            ),
        ],
    };

    let meta = make_metadata(
        "cobot_6axis",
        "6-Axis Collaborative Robot Arm",
        "automation",
        ranges,
        ports,
        plc_io,
        mass_est,
        "Aluminum link tubes + harmonic-drive motor housings + optional steel pedestal volume integral (ISO/TS 15066)",
    );
    (asm, meta)
}

/// Build a parametric Motor-Driven Roller (MDR) Zero-Pressure Accumulation Conveyor
/// (`mdr_accumulation_conveyor`) with `zone_count` (3–10), `lane_width`, `conveying_height`,
/// `conveyor_in`/`conveyor_out` ports, and a complete per-zone photoeye + MDR motor PLC I/O map.
pub fn build_mdr_accumulation_conveyor(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "zone_count",
            5.0,
            3.0,
            10.0,
            "zones",
            "Number of independent zero-pressure accumulation (ZPA) conveyor zones",
            "CEMA Belt & Unit Handling Conveyor Design Standards / MHI ZPA guidelines",
        ),
        param_range(
            "lane_width",
            0.60,
            0.30,
            1.20,
            "m",
            "Effective between-frame roller conveying width",
            "CEMA Standard 402 Unit Handling Rollers",
        ),
        param_range(
            "conveying_height",
            0.85,
            0.50,
            1.20,
            "m",
            "Top-of-roller (TOR) conveying elevation above floor",
            "ISO 14738 / CEMA ergonomic unit-handling elevation",
        ),
        param_range(
            "zone_length",
            0.60,
            0.45,
            0.90,
            "m",
            "Pitch length of each accumulation zone along flow axis (+X)",
            "MHI zero-pressure accumulation zone sizing",
        ),
    ];

    let zones =
        resolve_preset_param(&ranges, "zone_count", preset, 3.0, 5.0, 8.0, overrides).round().clamp(3.0, 10.0) as usize;
    let lane_w = resolve_preset_param(&ranges, "lane_width", preset, 0.45, 0.60, 0.85, overrides);
    let tor_h = resolve_preset_param(&ranges, "conveying_height", preset, 0.78, 0.85, 0.92, overrides);
    let zone_l = resolve_preset_param(&ranges, "zone_length", preset, 0.50, 0.60, 0.70, overrides);

    let total_l = (zones as f64) * zone_l;
    let mut asm = AssemblyAsset::new("mdr_accumulation_conveyor");
    let mut mass_est = 0.0;

    let roller_r = 0.025; // Standard 50 mm OD 24V BLDC MDR tube
    let rail_t = 0.045;
    let rail_h = 0.11;
    let z_roller = tor_h - roller_r;
    let z_rail = z_roller - 0.02;
    let rail_bot = z_rail - 0.5 * rail_h;

    // Left & right structural aluminum C-channel side rails (opening inward toward rollers).
    let y_rail = 0.5 * lane_w + GAP + 0.5 * rail_t;
    let rail_part = make_c_channel_x_part(
        "mdr_side_rail",
        "Conveyor Side Channel Rail",
        "al_extrusion",
        total_l,
        rail_t,
        rail_h,
        false,
    );
    place_part(
        &mut asm,
        "rail_left",
        "Left Side Channel",
        rail_part.clone(),
        [0.0, y_rail, z_rail],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "rail_right",
        "Right Side Channel",
        rail_part,
        [0.0, -y_rail, z_rail],
        [0.0, 0.0, PI],
        true,
        PhysicsRole::RigidBody,
    );
    mass_est += 2.0 * c_channel_x_mass(total_l, rail_t, rail_h, "al_extrusion");
    expose_param(&mut asm, "lane_width", "mdr_roller", "height", lane_w, "m", 0.30, 1.20);

    // Adjustable steel support legs beneath side rails (z = 0..rail_bot - GAP).
    let leg_s = 0.05;
    let leg_h = (rail_bot - GAP).max(0.25);
    let leg_part = make_ribbed_pedestal_part("mdr_leg", "Conveyor Support Leg", "steel_s355", leg_s, leg_s, leg_h);
    let n_stands = ((total_l / 1.5).ceil() as usize).max(2) + 1;
    for s in 0..n_stands {
        let frac = (s as f64) / ((n_stands - 1) as f64);
        let x_leg = -0.5 * total_l + 0.12 + frac * (total_l - 0.24);
        place_part(
            &mut asm,
            &format!("leg_{}_l", s + 1),
            &format!("Support Leg {} Left", s + 1),
            leg_part.clone(),
            [x_leg, y_rail, 0.5 * leg_h],
            [0.0; 3],
            true,
            PhysicsRole::RigidBody,
        );
        place_part(
            &mut asm,
            &format!("leg_{}_r", s + 1),
            &format!("Support Leg {} Right", s + 1),
            leg_part.clone(),
            [x_leg, -y_rail, 0.5 * leg_h],
            [0.0; 3],
            true,
            PhysicsRole::RigidBody,
        );
        mass_est += 2.0 * ribbed_pedestal_mass(leg_s, leg_s, leg_h, "steel_s355");
    }

    // Per-zone motorized drive roller (MDR) + retro-reflective photoeye sensor + PLC signals.
    let roller_part = make_roller_part(
        "mdr_roller",
        "24V Motor-Driven Roller (50 mm OD)",
        "steel_aisi304",
        [0.0, 1.0, 0.0],
        roller_r,
        lane_w,
        18,
    );
    let pe_s = 0.032;
    let pe_part = make_chamfered_box_part("mdr_pe", "Zone Photoeye Sensor", "abs", pe_s, pe_s, pe_s, 0.004);
    let y_pe = y_rail + 0.5 * rail_t + GAP + 0.5 * pe_s;

    let mut signals = vec![
        make_signal(
            "CONV_ESTOP_OK",
            PlcIoDir::Di,
            PlcIoType::Bool,
            "",
            1.0,
            "Conveyor line E-stop healthy",
            "rail_left",
            "estop_ok",
        ),
        make_signal(
            "CONV_SPEED_MPS",
            PlcIoDir::Ao,
            PlcIoType::Real,
            "m/s",
            0.50,
            "Global MDR nominal conveying speed",
            "rail_left",
            "speed_cmd",
        ),
        make_signal(
            "CONV_UPSTREAM_RDY",
            PlcIoDir::Di,
            PlcIoType::Bool,
            "",
            0.0,
            "Upstream transfer ready handshake",
            "conveyor_in",
            "upstream_rdy",
        ),
        make_signal(
            "CONV_DOWNSTREAM_CLR",
            PlcIoDir::Di,
            PlcIoType::Bool,
            "",
            1.0,
            "Downstream zone clear to discharge",
            "conveyor_out",
            "downstream_clr",
        ),
    ];

    for z in 0..zones {
        let zn = z + 1;
        let x_zone_c = -0.5 * total_l + (z as f64 + 0.5) * zone_l;
        let r_id = format!("mdr_zone_{zn}");
        place_part(
            &mut asm,
            &r_id,
            &format!("Zone {zn} Motor-Driven Roller"),
            roller_part.clone(),
            [x_zone_c, 0.0, z_roller],
            [0.0; 3],
            false,
            PhysicsRole::RigidBody,
        );
        add_joint(
            &mut asm,
            &format!("j_mdr_z{zn}"),
            &format!("Zone {zn} MDR Drive Shaft"),
            JointKind::Revolute,
            Some("rail_left"),
            &r_id,
            [x_zone_c, 0.0, z_roller],
            [0.0, 1.0, 0.0],
            None,
            rot_motor("Speed", 0.0),
            "kit:mdr_roller_bearing",
        );

        let x_pe = x_zone_c + 0.35 * zone_l;
        place_part(
            &mut asm,
            &format!("pe_zone_{zn}"),
            &format!("Zone {zn} Photoeye Sensor"),
            pe_part.clone(),
            [x_pe, y_pe, z_rail + 0.02],
            [0.0; 3],
            true,
            PhysicsRole::RigidBody,
        );
        mass_est += cyl_mass(roller_r, lane_w, "steel_aisi304") + box_mass(pe_s, pe_s, pe_s, "abs");

        signals.push(make_signal(
            &format!("PE_Z{zn}"),
            PlcIoDir::Di,
            PlcIoType::Bool,
            "",
            0.0,
            &format!("Zone {zn} photoeye tote/carrier presence"),
            &format!("pe_zone_{zn}"),
            "detected",
        ));
        signals.push(make_signal(
            &format!("MDR_Z{zn}_RUN"),
            PlcIoDir::Do,
            PlcIoType::Bool,
            "",
            0.0,
            &format!("Zone {zn} 24V MDR motor run command"),
            &format!("j_mdr_z{zn}"),
            "run_cmd",
        ));
        signals.push(make_signal(
            &format!("MDR_Z{zn}_FAULT"),
            PlcIoDir::Di,
            PlcIoType::Bool,
            "",
            0.0,
            &format!("Zone {zn} MDR overcurrent/jam diagnostic"),
            &format!("j_mdr_z{zn}"),
            "fault",
        ));
    }

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "conveyor_in",
            PortKind::ConveyorIn,
            [-0.5 * total_l, 0.0, tor_h],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            None,
        ),
        make_port(
            "conveyor_out",
            PortKind::ConveyorOut,
            [0.5 * total_l, 0.0, tor_h],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            None,
        ),
        make_port(
            "power_inlet",
            PortKind::PowerInlet,
            [0.0, -y_rail - 0.5 * rail_t, z_rail],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.025),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 5.0,
        cycle_summary: format!(
            "{zones}-zone zero-pressure accumulation (ZPA) logic: advance zone k whenever PE_Zk is \
             occupied and downstream zone k+1 is clear (or DOWNSTREAM_CLR=1 at zone {zones}); halt \
             zone k when downstream is blocked so carriers accumulate with zero contact pressure."
        ),
        signals,
    };

    let meta = make_metadata(
        "mdr_accumulation_conveyor",
        "MDR Zero-Pressure Accumulation Conveyor",
        "automation",
        ranges,
        ports,
        plc_io,
        mass_est,
        "Extruded aluminum side channels + steel H-legs + 50 mm stainless MDR rollers volume integral (CEMA 402)",
    );
    (asm, meta)
}

/// Build a parametric Powered Flat-Belt Conveyor (`powered_belt_conveyor`) with head drive pulley,
/// tail idler pulley, belt deck, gearmotor, and `conveyor_in` / `conveyor_out` mating ports.
pub fn build_powered_belt_conveyor(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "length",
            2.40,
            0.80,
            6.00,
            "m",
            "Pulley center-to-center conveyor length",
            "CEMA Belt Conveyors for Bulk & Unit Materials",
        ),
        param_range(
            "belt_width",
            0.50,
            0.25,
            1.20,
            "m",
            "Flat PVC/urethane conveying belt width",
            "CEMA unit-handling belt sizing",
        ),
        param_range(
            "conveying_height",
            0.85,
            0.50,
            1.20,
            "m",
            "Top-of-belt conveying elevation above floor",
            "ISO 14738 conveyor working elevation",
        ),
    ];

    let len = resolve_preset_param(&ranges, "length", preset, 1.60, 2.40, 3.60, overrides);
    let bw = resolve_preset_param(&ranges, "belt_width", preset, 0.35, 0.50, 0.75, overrides);
    let tob_h = resolve_preset_param(&ranges, "conveying_height", preset, 0.78, 0.85, 0.92, overrides);

    let mut asm = AssemblyAsset::new("powered_belt_conveyor");

    let pul_r = 0.045;
    let rail_t = 0.04;
    let rail_h = 0.11;
    let belt_t = 0.012;
    let z_pul = tob_h - pul_r;
    let z_belt = tob_h - 0.5 * belt_t;
    let z_rail = z_pul - 0.015;
    let rail_bot = z_rail - 0.5 * rail_h;
    let y_rail = 0.5 * bw + GAP + 0.5 * rail_t;

    // Side C-channel rails (opening inward toward belt & pulleys).
    let rail_p =
        make_c_channel_x_part("belt_rail", "Belt Conveyor Side Frame", "al_extrusion", len, rail_t, rail_h, false);
    place_part(
        &mut asm,
        "frame_left",
        "Left Side Frame",
        rail_p.clone(),
        [0.0, y_rail, z_rail],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "frame_right",
        "Right Side Frame",
        rail_p,
        [0.0, -y_rail, z_rail],
        [0.0, 0.0, PI],
        true,
        PhysicsRole::RigidBody,
    );

    // 4 flanged steel support legs.
    let leg_s = 0.05;
    let leg_h = (rail_bot - GAP).max(0.25);
    let leg_p = make_ribbed_pedestal_part("belt_leg", "Conveyor Leg", "steel_s355", leg_s, leg_s, leg_h);
    let lx = 0.5 * len - 0.18;
    for (id, sx, sy) in [("leg_fl", -1.0, 1.0), ("leg_fr", -1.0, -1.0), ("leg_rl", 1.0, 1.0), ("leg_rr", 1.0, -1.0)] {
        place_part(
            &mut asm,
            id,
            "Support Leg",
            leg_p.clone(),
            [sx * lx, sy * y_rail, 0.5 * leg_h],
            [0.0; 3],
            true,
            PhysicsRole::RigidBody,
        );
    }

    // Flat PVC belt deck strictly between head and tail pulleys (inner tangent planes at ±(len/2 - 2*pul_r)).
    let deck_l = (len - 4.0 * pul_r - 4.0 * GAP).max(0.20);
    place_part(
        &mut asm,
        "belt_deck",
        "Flat PVC Conveying Belt",
        make_chamfered_box_part("belt_pvc_deck", "PVC Belt Deck", "belt_pvc", deck_l, bw, belt_t, 0.008),
        [0.0, 0.0, z_belt],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    expose_param(&mut asm, "length", "belt_rail", "sx", len, "m", 0.80, 6.00);

    // Head drive pulley (+X) & tail idler pulley (-X).
    let pul_p = make_roller_part("belt_pulley", "Crowned Steel Pulley", "steel_s355", [0.0, 1.0, 0.0], pul_r, bw, 20);
    let x_pul = 0.5 * len - pul_r;
    place_part(
        &mut asm,
        "head_pulley",
        "Head Drive Pulley",
        pul_p.clone(),
        [x_pul, 0.0, z_pul],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "tail_pulley",
        "Tail Idler Pulley",
        pul_p,
        [-x_pul, 0.0, z_pul],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // Side-mounted AC gearmotor at head pulley.
    let mot_r = 0.065;
    let mot_l = 0.24;
    let y_mot = -(y_rail + 0.5 * rail_t + GAP + 0.5 * mot_l);
    place_part(
        &mut asm,
        "drive_gearmotor",
        "Head AC Gearmotor",
        make_stepped_drum_part("belt_motor", "Drive Gearmotor", "motor_housing", [0.0, 1.0, 0.0], mot_r, mot_l, 18),
        [x_pul, y_mot, z_pul],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    add_joint(
        &mut asm,
        "j_head_pulley",
        "Head Drive Pulley Bearing",
        JointKind::Revolute,
        Some("frame_left"),
        "head_pulley",
        [x_pul, 0.0, z_pul],
        [0.0, 1.0, 0.0],
        None,
        rot_motor("Speed", 0.0),
        "kit:belt_head_drive",
    );
    add_joint(
        &mut asm,
        "j_tail_pulley",
        "Tail Idler Pulley Bearing",
        JointKind::Revolute,
        Some("frame_left"),
        "tail_pulley",
        [-x_pul, 0.0, z_pul],
        [0.0, 1.0, 0.0],
        None,
        None,
        "kit:belt_tail_idler",
    );

    let target_mass_kg = 2.0 * c_channel_x_mass(len, rail_t, rail_h, "al_extrusion")
        + 4.0 * ribbed_pedestal_mass(leg_s, leg_s, leg_h, "steel_s355")
        + box_mass(deck_l, bw, belt_t, "belt_pvc")
        + 2.0 * 0.90 * cyl_mass(pul_r, bw, "steel_s355")
        + 0.84 * cyl_mass(mot_r, mot_l, "motor_housing");

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "conveyor_in",
            PortKind::ConveyorIn,
            [-0.5 * len, 0.0, tob_h],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            None,
        ),
        make_port(
            "conveyor_out",
            PortKind::ConveyorOut,
            [0.5 * len, 0.0, tob_h],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            None,
        ),
        make_port(
            "power_inlet",
            PortKind::PowerInlet,
            [x_pul, y_mot - 0.5 * mot_l, z_pul],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.025),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 5.0,
        cycle_summary: "Powered flat-belt conveyor cycle: check E-stop & VFD ready -> command belt run and \
            speed reference -> track infeed/outfeed photoeyes -> stop on downstream backpressure or fault."
            .into(),
        signals: vec![
            make_signal(
                "BELT_ESTOP_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Conveyor E-stop circuit healthy",
                "frame_left",
                "estop_ok",
            ),
            make_signal(
                "BELT_RUN_CMD",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "VFD motor run command",
                "drive_gearmotor",
                "run_cmd",
            ),
            make_signal(
                "BELT_SPEED_CMD",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "m/s",
                0.45,
                "VFD belt speed setpoint",
                "j_head_pulley",
                "speed_cmd",
            ),
            make_signal(
                "BELT_PE_IN",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Infeed photoeye presence",
                "conveyor_in",
                "pe_in",
            ),
            make_signal(
                "BELT_PE_OUT",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Outfeed photoeye presence",
                "conveyor_out",
                "pe_out",
            ),
            make_signal(
                "BELT_VFD_FAULT",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "VFD overload/trip diagnostic",
                "drive_gearmotor",
                "fault",
            ),
        ],
    };

    let meta = make_metadata(
        "powered_belt_conveyor",
        "Powered Flat-Belt Conveyor",
        "automation",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "Aluminum frame + steel legs/pulleys + gearmotor volume integral (CEMA)",
    );
    (asm, meta)
}

/// Build a parametric PLC-Ready Machine-Vision Inspection Tunnel (`vision_inspection_tunnel`)
/// straddling a conveyor line with light-tight hood, LED dome illuminator, industrial camera, and
/// pass/fail I/O handshake.
pub fn build_vision_inspection_tunnel(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "lane_width",
            0.60,
            0.30,
            1.20,
            "m",
            "Conveyor clearance passage width (Y)",
            "AIA / EMVA 1288 inline machine-vision cell sizing",
        ),
        param_range(
            "conveying_height",
            0.85,
            0.50,
            1.20,
            "m",
            "Nominal conveyor pass-line elevation (Z)",
            "ISO 14738 conveyor pass-line elevation",
        ),
        param_range(
            "tunnel_length",
            0.75,
            0.45,
            1.40,
            "m",
            "Light-tight inspection tunnel length along flow (X)",
            "Optical stray-light baffling geometry",
        ),
    ];

    let lane_w = resolve_preset_param(&ranges, "lane_width", preset, 0.45, 0.60, 0.90, overrides);
    let tor_h = resolve_preset_param(&ranges, "conveying_height", preset, 0.78, 0.85, 0.92, overrides);
    let t_len = resolve_preset_param(&ranges, "tunnel_length", preset, 0.55, 0.75, 1.05, overrides);

    let mut asm = AssemblyAsset::new("vision_inspection_tunnel");

    let arch_w = lane_w + 0.24;
    let col_s = 0.05;
    let hood_h = 0.58;
    let hood_bot = tor_h + 0.04;
    let hood_top = hood_bot + hood_h;

    // 4 aluminum H-extrusion floor posts straddling the conveyor line (z = 0..hood_top).
    let col_p = make_ibeam_part("vis_post", "Tunnel Support Post", "al_extrusion", 'z', col_s, col_s, hood_top);
    let px = 0.5 * t_len - 0.5 * col_s;
    let py = 0.5 * arch_w - 0.5 * col_s;
    for (id, sx, sy) in [("post_fl", -1.0, 1.0), ("post_fr", -1.0, -1.0), ("post_rl", 1.0, 1.0), ("post_rr", 1.0, -1.0)]
    {
        place_part(
            &mut asm,
            id,
            "Frame Support Post",
            col_p.clone(),
            [sx * px, sy * py, 0.5 * hood_top],
            [0.0; 3],
            true,
            PhysicsRole::RigidBody,
        );
    }

    // Tinted polycarbonate side shrouds + roof panel above pass-line so internal camera & box remain visible.
    let wall_t = 0.025;
    let wall_l = t_len - 2.0 * col_s - 2.0 * GAP;
    let z_hood = hood_bot + 0.5 * hood_h;
    let side_p = make_beveled_housing_part(
        "vis_side",
        "Tinted Inspection Side Shroud",
        "polycarbonate",
        wall_l,
        wall_t,
        hood_h,
        0.005,
    );
    place_part(
        &mut asm,
        "shroud_left",
        "Left Hood Shroud",
        side_p.clone(),
        [0.0, py, z_hood],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "shroud_right",
        "Right Hood Shroud",
        side_p,
        [0.0, -py, z_hood],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    let roof_t = 0.03;
    let z_roof = hood_top + GAP + 0.5 * roof_t;
    place_part(
        &mut asm,
        "tunnel_roof",
        "Optical Tunnel Roof Plate",
        make_beveled_housing_part("vis_roof", "Tunnel Roof", "sheet_metal_guard", t_len, arch_w, roof_t, 0.006),
        [0.0, 0.0, z_roof],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    expose_param(&mut asm, "tunnel_length", "vis_roof", "sx", t_len, "m", 0.45, 1.40);

    // Internal LED bar illuminator beneath roof.
    let led_l = wall_l * 0.72;
    let led_w = lane_w * 0.72;
    let led_h = 0.035;
    let z_led = hood_top - 0.04 - 0.5 * led_h;
    place_part(
        &mut asm,
        "led_illuminator",
        "Diffused LED Dome Illuminator",
        make_beveled_housing_part("vis_led", "LED Illuminator", "al_6061_t6", led_l, led_w, led_h, 0.006),
        [0.0, 0.0, z_led],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    // Top-mounted industrial area-scan camera housing above roof.
    let cam_s = 0.085;
    let cam_h = 0.13;
    let z_cam = z_roof + 0.5 * roof_t + GAP + 0.5 * cam_h;
    place_part(
        &mut asm,
        "vision_camera",
        "Area-Scan Industrial Camera",
        make_beveled_housing_part("vis_cam", "Industrial Smart Camera", "electronics_bay", cam_s, cam_s, cam_h, 0.010),
        [0.0, 0.0, z_cam],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    let target_mass_kg = 4.0 * ibeam_mass('z', col_s, col_s, hood_top, "al_extrusion")
        + 2.0 * box_mass(wall_l, wall_t, hood_h, "polycarbonate")
        + box_mass(t_len, arch_w, roof_t, "sheet_metal_guard")
        + box_mass(led_l, led_w, led_h, "al_6061_t6")
        + box_mass(cam_s, cam_s, cam_h, "electronics_bay");

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "conveyor_in",
            PortKind::ConveyorIn,
            [-0.5 * t_len, 0.0, tor_h],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            None,
        ),
        make_port(
            "conveyor_out",
            PortKind::ConveyorOut,
            [0.5 * t_len, 0.0, tor_h],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            None,
        ),
        make_port(
            "sensor_mount",
            PortKind::SensorMount,
            [0.0, 0.0, z_cam + 0.5 * cam_h],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            Some(0.042),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 2.0,
        cycle_summary: "Inline vision inspection cycle: detect part-present trigger DI -> strobe LED dome \
            and pulse VIS_ACQ_TRIG DO -> wait for VIS_BUSY falling edge -> read VIS_PASS / VIS_FAIL and \
            defect score AI to route downstream diverter."
            .into(),
        signals: vec![
            make_signal(
                "VIS_PART_TRIG",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "In-tunnel part arrival sensor",
                "conveyor_in",
                "part_present",
            ),
            make_signal(
                "VIS_ACQ_TRIG",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Camera exposure & strobe trigger",
                "vision_camera",
                "trigger",
            ),
            make_signal(
                "VIS_BUSY",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Image processing active",
                "vision_camera",
                "busy",
            ),
            make_signal(
                "VIS_PASS",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Inspection result meets tolerance",
                "vision_camera",
                "pass",
            ),
            make_signal(
                "VIS_FAIL",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Inspection defect flagged",
                "vision_camera",
                "fail",
            ),
            make_signal(
                "VIS_DEFECT_SCORE",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "",
                0.0,
                "Normalized anomaly score (0.0-1.0)",
                "vision_camera",
                "score",
            ),
            make_signal(
                "VIS_LED_PCT",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "%",
                80.0,
                "LED illuminator brightness setpoint",
                "led_illuminator",
                "intensity_pct",
            ),
        ],
    };

    let meta = make_metadata(
        "vision_inspection_tunnel",
        "PLC-Ready Vision Inspection Tunnel",
        "automation",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "Aluminum extrusion portal + sheet-metal optical shroud + LED/camera assembly volume integral",
    );
    (asm, meta)
}

/// Build a parametric Moving-Bridge Coordinate Measuring Machine (`bridge_cmm`) with metrology
/// granite table, 3 air-bearing linear axes (X, Y, Z), and touch-trigger probe head.
pub fn build_bridge_cmm(preset: SizePreset, overrides: &BTreeMap<String, f64>) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "x_range",
            0.70,
            0.40,
            1.50,
            "m",
            "CMM bridge X measuring range",
            "ISO 10360-2 coordinate metrology volume",
        ),
        param_range(
            "y_range",
            1.00,
            0.50,
            2.20,
            "m",
            "CMM granite table Y measuring range",
            "ISO 10360-2 coordinate metrology volume",
        ),
        param_range(
            "z_range",
            0.55,
            0.35,
            1.00,
            "m",
            "CMM vertical Z ram measuring range",
            "ISO 10360-2 coordinate metrology volume",
        ),
    ];

    let xr = resolve_preset_param(&ranges, "x_range", preset, 0.50, 0.70, 1.00, overrides);
    let yr = resolve_preset_param(&ranges, "y_range", preset, 0.70, 1.00, 1.50, overrides);
    let zr = resolve_preset_param(&ranges, "z_range", preset, 0.40, 0.55, 0.80, overrides);

    let mut asm = AssemblyAsset::new("bridge_cmm");

    let gran_w = xr + 0.38;
    let gran_l = yr + 0.44;
    let gran_t = 0.24;
    let leg_h = 0.58;
    let leg_r = 0.085;

    // 3 vibration-isolating kinematic support pillars at z = 0..leg_h.
    let leg_p =
        make_stepped_drum_part("cmm_leg", "Vibration Isolator Pillar", "steel_s355", [0.0, 0.0, 1.0], leg_r, leg_h, 18);
    for (id, x, y) in [
        ("iso_front", 0.0, -0.35 * gran_l),
        ("iso_rear_l", -0.34 * gran_w, 0.34 * gran_l),
        ("iso_rear_r", 0.34 * gran_w, 0.34 * gran_l),
    ] {
        place_part(
            &mut asm,
            id,
            "Isolator Pillar",
            leg_p.clone(),
            [x, y, 0.5 * leg_h],
            [0.0; 3],
            true,
            PhysicsRole::RigidBody,
        );
    }

    // Metrology black granite surface plate.
    let z_gran = leg_h + GAP + 0.5 * gran_t;
    let z_surf = z_gran + 0.5 * gran_t;
    place_part(
        &mut asm,
        "granite_table",
        "Metrology Granite Surface Table",
        make_beveled_housing_part("cmm_granite", "Granite Table", "granite", gran_w, gran_l, gran_t, 0.015),
        [0.0, 0.0, z_gran],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    expose_param(&mut asm, "y_range", "cmm_granite", "sy", yr, "m", 0.50, 2.20);

    // Moving Y-axis portal bridge (left & right legs + crossbeam represented as clean non-overlapping bridge beam + side uprights).
    let br_h = zr + 0.26;
    let col_w = 0.12;
    let col_d = 0.18;
    let z_beam_c = z_surf + GAP + br_h + 0.07;
    let beam_h = 0.14;
    let beam_w = gran_w + 0.04;
    place_part(
        &mut asm,
        "bridge_y",
        "Moving Y-Axis Portal Bridge",
        make_ibeam_part("cmm_bridge", "Bridge Crossbeam", "al_6061_t6", 'x', beam_w, col_d, beam_h),
        [0.0, 0.0, z_beam_c],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    let side_col_h = br_h - 0.02;
    let side_p = make_stepped_column_part("cmm_bridge_leg", "Bridge Upright", "al_6061_t6", col_w, col_d, side_col_h);
    let x_col = 0.5 * beam_w - 0.5 * col_w;
    let z_col = z_surf + GAP + 0.5 * side_col_h;
    place_part(
        &mut asm,
        "bridge_leg_l",
        "Bridge Left Leg",
        side_p.clone(),
        [-x_col, 0.0, z_col],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "bridge_leg_r",
        "Bridge Right Leg",
        side_p,
        [x_col, 0.0, z_col],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // X-carriage riding front (-Y) face of bridge crossbeam.
    let xc_w = 0.18;
    let xc_d = 0.14;
    let xc_h = 0.18;
    let y_xc = -0.5 * col_d - GAP - 0.5 * xc_d;
    place_part(
        &mut asm,
        "carriage_x",
        "Air-Bearing X-Carriage",
        make_beveled_housing_part("cmm_x_car", "X-Carriage", "al_6061_t6", xc_w, xc_d, xc_h, 0.014),
        [0.0, y_xc, z_beam_c],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // Z-axis measuring quill + ruby touch-probe head below X-carriage.
    let ram_s = 0.075;
    let ram_h = zr * 0.72;
    let z_ram = (z_beam_c - 0.5 * xc_h) - GAP - 0.5 * ram_h;
    place_part(
        &mut asm,
        "quill_z",
        "Z-Axis Measuring Ram & Touch Probe",
        make_chamfered_box_part("cmm_z_ram", "Z-Ram Quill", "cfrp_t300_epoxy", ram_s, ram_s, ram_h, 0.012),
        [0.0, y_xc, z_ram],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 3 Primary Linear Joints + 2 Fixed Bridge Leg Ties.
    add_joint(
        &mut asm,
        "j_bridge_y",
        "Bridge Y-Axis Air Bearing",
        JointKind::Prismatic,
        Some("granite_table"),
        "bridge_y",
        [0.0, 0.0, z_surf],
        [0.0, 1.0, 0.0],
        Some([-0.5 * yr, 0.5 * yr]),
        lin_motor("Position", 0.0),
        "kit:cmm_y_way",
    );
    add_joint(
        &mut asm,
        "j_leg_l",
        "Left Bridge Upright Tie",
        JointKind::Fixed,
        Some("bridge_y"),
        "bridge_leg_l",
        [-x_col, 0.0, z_beam_c - 0.5 * beam_h],
        [0.0, 0.0, 1.0],
        None,
        None,
        "kit:cmm_leg_l",
    );
    add_joint(
        &mut asm,
        "j_leg_r",
        "Right Bridge Upright Tie",
        JointKind::Fixed,
        Some("bridge_y"),
        "bridge_leg_r",
        [x_col, 0.0, z_beam_c - 0.5 * beam_h],
        [0.0, 0.0, 1.0],
        None,
        None,
        "kit:cmm_leg_r",
    );
    add_joint(
        &mut asm,
        "j_carriage_x",
        "Carriage X-Axis Air Bearing",
        JointKind::Prismatic,
        Some("bridge_y"),
        "carriage_x",
        [0.0, y_xc, z_beam_c],
        [1.0, 0.0, 0.0],
        Some([-0.5 * xr, 0.5 * xr]),
        lin_motor("Position", 0.0),
        "kit:cmm_x_way",
    );
    add_joint(
        &mut asm,
        "j_quill_z",
        "Quill Z-Axis Air Bearing",
        JointKind::Prismatic,
        Some("carriage_x"),
        "quill_z",
        [0.0, y_xc, z_ram],
        [0.0, 0.0, 1.0],
        Some([-0.5 * zr, 0.20 * zr]),
        lin_motor("Position", 0.0),
        "kit:cmm_z_way",
    );

    let target_mass_kg = 3.0 * 0.84 * cyl_mass(leg_r, leg_h, "steel_s355")
        + 0.96 * box_mass(gran_w, gran_l, gran_t, "granite")
        + ibeam_mass('x', beam_w, col_d, beam_h, "al_6061_t6")
        + 2.0 * 0.90 * box_mass(col_w, col_d, side_col_h, "al_6061_t6")
        + 0.94 * box_mass(xc_w, xc_d, xc_h, "al_6061_t6")
        + 0.94 * box_mass(ram_s, ram_s, ram_h, "cfrp_t300_epoxy");

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "workpiece_origin",
            PortKind::WorkpieceOrigin,
            [0.0, 0.0, z_surf],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            None,
        ),
        make_port(
            "sensor_mount",
            PortKind::SensorMount,
            [0.0, y_xc, z_ram - 0.5 * ram_h],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            Some(0.025),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 2.0,
        cycle_summary: "CMM metrology inspection cycle: verify air-bearing supply pressure -> run \
            part-alignment probing sequence -> record X/Y/Z scale readings on PROBE_TRIG rising edge -> \
            return part tolerance status to cell PLC."
            .into(),
        signals: vec![
            make_signal(
                "CMM_AIR_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Air-bearing pressure switch OK",
                "granite_table",
                "air_ok",
            ),
            make_signal(
                "CMM_CYCLE_START",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Start CMM inspection routine",
                "bridge_y",
                "start",
            ),
            make_signal(
                "CMM_PROBE_TRIG",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Touch-trigger probe contact pulse",
                "quill_z",
                "probe_trig",
            ),
            make_signal(
                "CMM_X_POS_M",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "m",
                0.0,
                "Optical scale X position",
                "j_carriage_x",
                "pos",
            ),
            make_signal(
                "CMM_Y_POS_M",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "m",
                0.0,
                "Optical scale Y position",
                "j_bridge_y",
                "pos",
            ),
            make_signal(
                "CMM_Z_POS_M",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "m",
                0.0,
                "Optical scale Z position",
                "j_quill_z",
                "pos",
            ),
        ],
    };

    let meta = make_metadata(
        "bridge_cmm",
        "Moving-Bridge Granite CMM",
        "automation",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "Diabase granite table (rho=2950 kg/m^3) + aluminum bridge + CFRP quill volume integral (ISO 10360-2)",
    );
    (asm, meta)
}

/// Build a parametric Differential-Drive Autonomous Mobile Robot (`amr_lidar_platform`) with
/// 720-ray 360° LiDAR mast, safety scanner, driven wheels, top payload deck (`payload_mount`),
/// and PLC/fleet I/O interface.
pub fn build_amr_lidar_platform(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "chassis_length",
            0.90,
            0.55,
            1.50,
            "m",
            "AMR mobile base overall length (X)",
            "ISO 3691-4 driverless industrial truck sizing",
        ),
        param_range(
            "chassis_width",
            0.65,
            0.42,
            1.05,
            "m",
            "AMR mobile base overall width (Y)",
            "ISO 3691-4 aisle clearance sizing",
        ),
        param_range(
            "payload_capacity_kg",
            250.0,
            60.0,
            1000.0,
            "kg",
            "Rated top-deck payload capacity",
            "ANSI/ITSDF B56.5 / ISO 3691-4",
        ),
        param_range(
            "lidar_mast_height",
            0.45,
            0.15,
            1.20,
            "m",
            "Elevated 720-ray 360° LiDAR mast height above payload deck",
            "Mobile robot SLAM & obstacle field-of-view geometry",
        ),
    ];

    let len = resolve_preset_param(&ranges, "chassis_length", preset, 0.68, 0.90, 1.25, overrides);
    let wid = resolve_preset_param(&ranges, "chassis_width", preset, 0.50, 0.65, 0.88, overrides);
    let payload_cap = resolve_preset_param(&ranges, "payload_capacity_kg", preset, 100.0, 250.0, 600.0, overrides);
    let mast_h = resolve_preset_param(&ranges, "lidar_mast_height", preset, 0.30, 0.45, 0.65, overrides);

    let mut asm = AssemblyAsset::new("amr_lidar_platform");

    let wheel_r = 0.085;
    let wheel_w = 0.045;
    let ch_h = 0.20;
    let ch_z_bot = 0.035;
    let ch_w = (wid - 2.0 * wheel_w - 4.0 * GAP).max(0.28);

    // Main beveled battery & drive-electronics chassis between left/right wheels.
    let z_ch = ch_z_bot + 0.5 * ch_h;
    place_part(
        &mut asm,
        "chassis",
        "Diff-Drive AMR Chassis & LiFePO4 Pack",
        make_beveled_housing_part("amr_chassis", "AMR Chassis", "sheet_metal_enclosure", len, ch_w, ch_h, 0.030),
        [0.0, 0.0, z_ch],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    expose_param(&mut asm, "chassis_length", "amr_chassis", "sx", len, "m", 0.55, 1.50);

    // Left & right driven rubber wheels with recessed hub & tread crown touching floor z = 0.0.
    let y_wheel = 0.5 * ch_w + GAP + 0.5 * wheel_w;
    let wheel_p = make_wheel_hub_part(
        "amr_wheel",
        "Diff-Drive Rubber Wheel",
        "natural_rubber_mr",
        [0.0, 1.0, 0.0],
        wheel_r,
        wheel_w,
        22,
    );
    place_part(
        &mut asm,
        "wheel_left",
        "Left Drive Wheel",
        wheel_p.clone(),
        [0.0, y_wheel, wheel_r],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "wheel_right",
        "Right Drive Wheel",
        wheel_p,
        [0.0, -y_wheel, wheel_r],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // Top bolted payload transfer deck spanning full width above chassis & wheels.
    let deck_t = 0.025;
    let z_deck = ch_z_bot + ch_h + GAP + 0.5 * deck_t;
    let z_deck_top = z_deck + 0.5 * deck_t;
    place_part(
        &mut asm,
        "payload_deck",
        "Top Payload Transfer Deck",
        make_beveled_housing_part("amr_deck", "Payload Deck", "al_6061_t6", len, wid, deck_t, 0.006),
        [0.0, 0.0, z_deck],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // Elevated 360° 720-ray LiDAR mast + rotating scanner head at rear-left or front edge of deck.
    let mast_r = 0.022;
    let x_mast = 0.5 * len - 0.08;
    let z_mast = z_deck_top + GAP + 0.5 * mast_h;
    place_part(
        &mut asm,
        "lidar_mast",
        "LiDAR Sensor Mast",
        make_stepped_drum_part("amr_mast", "LiDAR Mast", "al_6061_t6", [0.0, 0.0, 1.0], mast_r, mast_h, 16),
        [x_mast, 0.0, z_mast],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    let lid_r = 0.052;
    let lid_h = 0.075;
    let z_lid = z_deck_top + GAP + mast_h + GAP + 0.5 * lid_h;
    place_part(
        &mut asm,
        "lidar_720",
        "360-Deg 720-Ray LiDAR Scanner",
        make_lidar_head_part("amr_lidar", "720-Ray LiDAR Head", "electronics_bay", [0.0, 0.0, 1.0], lid_r, lid_h, 20),
        [x_mast, 0.0, z_lid],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // Front safety bumper 2D scanner puck (domed polycarbonate optical scanner).
    let scan_r = 0.042;
    place_part(
        &mut asm,
        "safety_scanner_front",
        "Front ISO 3691-4 Safety Scanner",
        make_domed_cap_part(
            "amr_safety_scan",
            "Safety Scanner Dome",
            "polycarbonate",
            [1.0, 0.0, 0.0],
            scan_r,
            2.0 * scan_r,
            18,
        ),
        [0.5 * len + GAP + scan_r, 0.0, ch_z_bot + 0.09],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 2 Wheel Drive Revolute Joints + Rigid Frame Ties.
    add_joint(
        &mut asm,
        "j_wheel_left",
        "Left Traction Wheel Motor",
        JointKind::Revolute,
        Some("chassis"),
        "wheel_left",
        [0.0, y_wheel, wheel_r],
        [0.0, 1.0, 0.0],
        None,
        rot_motor("Speed", 0.0),
        "kit:amr_drive_l",
    );
    add_joint(
        &mut asm,
        "j_wheel_right",
        "Right Traction Wheel Motor",
        JointKind::Revolute,
        Some("chassis"),
        "wheel_right",
        [0.0, -y_wheel, wheel_r],
        [0.0, 1.0, 0.0],
        None,
        rot_motor("Speed", 0.0),
        "kit:amr_drive_r",
    );
    add_joint(
        &mut asm,
        "j_deck_mount",
        "Payload Deck Fastening",
        JointKind::Fixed,
        Some("chassis"),
        "payload_deck",
        [0.0, 0.0, z_deck],
        [0.0, 0.0, 1.0],
        None,
        None,
        "kit:amr_deck_tie",
    );
    add_joint(
        &mut asm,
        "j_mast_mount",
        "LiDAR Mast Base",
        JointKind::Fixed,
        Some("payload_deck"),
        "lidar_mast",
        [x_mast, 0.0, z_deck_top],
        [0.0, 0.0, 1.0],
        None,
        None,
        "kit:amr_mast_tie",
    );
    add_joint(
        &mut asm,
        "j_lidar_head",
        "LiDAR Head Mount",
        JointKind::Fixed,
        Some("lidar_mast"),
        "lidar_720",
        [x_mast, 0.0, z_lid - 0.5 * lid_h],
        [0.0, 0.0, 1.0],
        None,
        None,
        "kit:amr_lidar_tie",
    );
    add_joint(
        &mut asm,
        "j_safety_scan",
        "Front Safety Scanner Mount",
        JointKind::Fixed,
        Some("chassis"),
        "safety_scanner_front",
        [0.5 * len, 0.0, ch_z_bot + 0.09],
        [1.0, 0.0, 0.0],
        None,
        None,
        "kit:amr_scan_tie",
    );

    let target_mass_kg = 0.90 * box_mass(len, ch_w, ch_h, "sheet_metal_enclosure")
        + 2.0 * 0.78 * cyl_mass(wheel_r, wheel_w, "natural_rubber_mr")
        + 0.96 * box_mass(len, wid, deck_t, "al_6061_t6")
        + 0.84 * cyl_mass(mast_r, mast_h, "al_6061_t6")
        + 0.82 * cyl_mass(lid_r, lid_h, "electronics_bay")
        + 0.65 * cyl_mass(scan_r, 2.0 * scan_r, "polycarbonate");

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "payload_mount",
            PortKind::WorkpieceOrigin,
            [-0.06 * len, 0.0, z_deck_top],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            None,
        ),
        make_port(
            "lidar_mount",
            PortKind::SensorMount,
            [x_mast, 0.0, z_lid + 0.5 * lid_h],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            Some(2.0 * lid_r),
        ),
        make_port(
            "power_inlet",
            PortKind::PowerInlet,
            [-0.5 * len, 0.0, z_ch],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.05),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 10.0,
        cycle_summary: format!(
            "AMR mission cycle ({payload_cap:.0} kg rated payload, 720-ray 360-deg LiDAR): verify safety \
             field clear -> accept linear/angular velocity commands -> monitor LiFePO4 SOC -> confirm dock \
             alignment and payload presence handshake with station PLC."
        ),
        signals: vec![
            make_signal(
                "AMR_ESTOP_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "AMR bumper/E-stop safety loop OK",
                "chassis",
                "estop_ok",
            ),
            make_signal(
                "AMR_SAFETY_CLEAR",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "ISO 3691-4 protective field clear",
                "safety_scanner_front",
                "field_clear",
            ),
            make_signal(
                "AMR_VX_CMD_MPS",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "m/s",
                0.0,
                "Linear forward velocity command",
                "chassis",
                "vx_cmd",
            ),
            make_signal(
                "AMR_WZ_CMD_RADS",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "rad/s",
                0.0,
                "Yaw angular velocity command",
                "chassis",
                "wz_cmd",
            ),
            make_signal(
                "AMR_SOC_PCT",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "%",
                85.0,
                "Traction battery state of charge",
                "chassis",
                "soc_pct",
            ),
            make_signal(
                "AMR_PAYLOAD_DET",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Payload deck occupancy switch",
                "payload_deck",
                "payload_ok",
            ),
            make_signal(
                "AMR_DOCKED",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Station dock alignment confirmed",
                "chassis",
                "docked",
            ),
        ],
    };

    let meta = make_metadata(
        "amr_lidar_platform",
        "Diff-Drive AMR Platform (720-Ray LiDAR)",
        "automation",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "Sheet-metal chassis + traction wheels + aluminum payload deck + LiDAR mast volume integral (ISO 3691-4)",
    );
    (asm, meta)
}

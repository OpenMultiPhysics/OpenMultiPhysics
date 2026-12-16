//! Machine-tool parametric SimReady & PLC-Ready assemblies:
//! - `cnc_vmc_3axis`: 3-axis vertical machining center (8 kinematic joints, PLC-ready).
//! - `cnc_slant_bed_lathe`: slant-bed CNC turning center (6 kinematic joints, PLC-ready).
//! - `fibre_laser_shuttle`: enclosed fiber laser cutter with dual shuttle pallet (5 joints, PLC-ready).

use super::{
    GAP, add_joint, box_mass, cyl_mass, expose_param, ibeam_mass, lin_motor, make_beveled_housing_part,
    make_ibeam_part, make_metadata, make_port, make_signal, make_spindle_nose_part, make_stepped_column_part,
    make_stepped_drum_part, make_torch_nozzle_part, make_tslot_table_part, param_range, place_part,
    resolve_preset_param, rot_motor,
};
use omp_cad::{
    AssemblyAsset, JointKind, PhysicsRole, PlcIoDir, PlcIoProfile, PlcIoType, PortKind, SimReadyMetadata, SizePreset,
};
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// Build a parametric 3-axis Vertical Machining Center (`cnc_vmc_3axis`) with 8 kinematic joints
/// (X table, Y saddle, Z spindle head, rotating spindle nose, ATC carousel, bi-parting doors,
/// articulated operator pendant) and a full IEC 61131-3 PLC I/O profile.
pub fn build_cnc_vmc_3axis(preset: SizePreset, overrides: &BTreeMap<String, f64>) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "x_travel",
            0.80,
            0.45,
            1.60,
            "m",
            "Table longitudinal X-axis travel",
            "ISO 230-1 / Altintas, Manufacturing Automation (2nd ed.)",
        ),
        param_range(
            "y_travel",
            0.50,
            0.35,
            0.90,
            "m",
            "Saddle cross Y-axis travel",
            "ISO 230-1 / Altintas, Manufacturing Automation (2nd ed.)",
        ),
        param_range(
            "z_travel",
            0.55,
            0.35,
            0.85,
            "m",
            "Spindle head vertical Z-axis travel",
            "ISO 230-1 / Slocum, Precision Machine Design",
        ),
        param_range(
            "spindle_max_rpm",
            12000.0,
            6000.0,
            24000.0,
            "rpm",
            "Maximum spindle rotational speed",
            "Groover, Fundamentals of Modern Manufacturing (7th ed.)",
        ),
    ];

    let x_travel = resolve_preset_param(&ranges, "x_travel", preset, 0.55, 0.80, 1.25, overrides);
    let y_travel = resolve_preset_param(&ranges, "y_travel", preset, 0.40, 0.50, 0.70, overrides);
    let z_travel = resolve_preset_param(&ranges, "z_travel", preset, 0.42, 0.55, 0.72, overrides);
    let max_rpm = resolve_preset_param(&ranges, "spindle_max_rpm", preset, 15000.0, 12000.0, 10000.0, overrides);

    let mut asm = AssemblyAsset::new("cnc_vmc_3axis");

    // Structural proportions grounded in C-frame cast-iron VMC stiffness scaling.
    let base_w = (x_travel * 1.45).max(1.05);
    let base_d = (y_travel * 2.55).max(1.25);
    let base_h = 0.62;

    let col_w = (base_w * 0.42).max(0.46);
    let col_d = (base_d * 0.30).max(0.38);
    let col_h = z_travel + 1.15;

    let sad_w = x_travel * 0.78;
    let sad_d = y_travel * 0.72;
    let sad_h = 0.12;

    let tab_w = x_travel * 1.12;
    let tab_d = y_travel * 0.84;
    let tab_h = 0.09;

    // 1. Fixed cast-iron machine base sitting at z = 0..base_h.
    let base_part = make_beveled_housing_part("vmc_base", "Cast-Iron Base", "cast_iron", base_w, base_d, base_h, 0.045);
    place_part(
        &mut asm,
        "base",
        "Machine Base",
        base_part,
        [0.0, 0.0, 0.5 * base_h],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    expose_param(&mut asm, "x_travel", "vmc_base", "sx", x_travel, "m", 0.45, 1.60);

    // 2. Vertical cast-iron column at rear of base.
    let y_col = 0.5 * base_d - 0.5 * col_d;
    let z_col = base_h + GAP + 0.5 * col_h;
    let col_part = make_stepped_column_part("vmc_column", "Vertical Column", "cast_iron", col_w, col_d, col_h);
    place_part(
        &mut asm,
        "column",
        "Vertical Column",
        col_part,
        [0.0, y_col, z_col],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    // 3. Y-axis saddle on front half of base (clear of column front face).
    let y_col_front = y_col - 0.5 * col_d;
    let y_sad = -0.18 * base_d;
    let z_sad = base_h + GAP + 0.5 * sad_h;
    let sad_part = make_beveled_housing_part("vmc_saddle", "Y-Axis Saddle", "cast_iron", sad_w, sad_d, sad_h, 0.016);
    place_part(
        &mut asm,
        "saddle_y",
        "Y-Axis Saddle",
        sad_part,
        [0.0, y_sad, z_sad],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 4. X-axis T-slot worktable atop Y-saddle.
    let z_tab = base_h + GAP + sad_h + GAP + 0.5 * tab_h;
    let z_tab_top = z_tab + 0.5 * tab_h;
    let tab_part = make_tslot_table_part("vmc_table", "X-Axis T-Slot Worktable", "steel_s355", tab_w, tab_d, tab_h, 4);
    place_part(
        &mut asm,
        "table_x",
        "X-Axis Worktable",
        tab_part,
        [0.0, y_sad, z_tab],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 5. Z-axis spindle headstock riding front ways of column above worktable.
    let head_w = (col_w * 0.72).max(0.32);
    let head_d = (y_col_front - GAP - (y_sad - 0.10)).clamp(0.36, 0.68);
    let head_h = 0.44;
    let y_head = y_col_front - GAP - 0.5 * head_d;
    let z_head_bot = z_tab_top + 0.36;
    let z_head = z_head_bot + 0.5 * head_h;
    let head_part = make_beveled_housing_part(
        "vmc_spindle_head",
        "Z-Axis Spindle Headstock",
        "cast_iron",
        head_w,
        head_d,
        head_h,
        0.028,
    );
    place_part(
        &mut asm,
        "spindle_head_z",
        "Z-Axis Spindle Head",
        head_part,
        [0.0, y_head, z_head],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 6. Rotating spindle nose & toolholder cartridge beneath headstock.
    let sp_r = 0.055;
    let sp_h = 0.16;
    let z_sp = z_head_bot - GAP - 0.5 * sp_h;
    let sp_part = make_spindle_nose_part(
        "vmc_spindle",
        "Spindle Nose & Toolholder",
        "steel_aisi304",
        [0.0, 0.0, 1.0],
        sp_r,
        sp_h,
        20,
    );
    place_part(
        &mut asm,
        "spindle_nose",
        "Spindle Nose",
        sp_part,
        [0.0, y_sad, z_sp],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 7. Side-mount ATC tool carousel left of column.
    let car_r = 0.22;
    let car_h = 0.10;
    let x_car = -0.5 * col_w - GAP - car_r - 0.04;
    let y_car = y_col - 0.04;
    let z_car = z_head + 0.06;
    let car_part = make_stepped_drum_part(
        "vmc_atc_carousel",
        "ATC Tool Carousel",
        "al_6061_t6",
        [0.0, 0.0, 1.0],
        car_r,
        car_h,
        20,
    );
    place_part(
        &mut asm,
        "tool_carousel",
        "ATC Tool Carousel",
        car_part,
        [x_car, y_car, z_car],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 8 & 9. Bi-parting front safety enclosure doors (polycarbonate + beveled rim).
    let enc_w = (base_w + 0.36).max(tab_w + 0.44);
    let door_h = (col_h - 0.12).max(1.25);
    let door_w = 0.5 * enc_w - 0.015;
    let door_t = 0.035;
    let y_door = -0.5 * base_d - GAP - 0.5 * door_t;
    let z_door = base_h + 0.02 + 0.5 * door_h;
    let door_l_part = make_beveled_housing_part(
        "vmc_door_left",
        "Left Bi-Parting Door",
        "polycarbonate",
        door_w,
        door_t,
        door_h,
        0.006,
    );
    let door_r_part = make_beveled_housing_part(
        "vmc_door_right",
        "Right Bi-Parting Door",
        "polycarbonate",
        door_w,
        door_t,
        door_h,
        0.006,
    );
    place_part(
        &mut asm,
        "door_left",
        "Left Enclosure Door",
        door_l_part,
        [-0.5 * door_w - 0.008, y_door, z_door],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "door_right",
        "Right Enclosure Door",
        door_r_part,
        [0.5 * door_w + 0.008, y_door, z_door],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 10. Articulated CNC operator control pendant arm on right front side.
    let pend_w = 0.36;
    let pend_d = 0.14;
    let pend_h = 0.52;
    let x_pend = 0.5 * enc_w + GAP + 0.5 * pend_w + 0.04;
    let y_pend = y_door + 0.16;
    let z_pend = 1.48;
    let pend_part = make_beveled_housing_part(
        "vmc_pendant",
        "CNC Operator Pendant",
        "electronics_bay",
        pend_w,
        pend_d,
        pend_h,
        0.018,
    );
    place_part(
        &mut asm,
        "pendant_arm",
        "Operator Control Pendant",
        pend_part,
        [x_pend, y_pend, z_pend],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 8 Explicit Kinematic Joints with travel limits.
    add_joint(
        &mut asm,
        "j_y_saddle",
        "Y-Axis Saddle Slide",
        JointKind::Prismatic,
        Some("base"),
        "saddle_y",
        [0.0, y_sad, base_h],
        [0.0, 1.0, 0.0],
        Some([-0.5 * y_travel, 0.5 * y_travel]),
        lin_motor("Position", 0.0),
        "kit:vmc_y_linear_guide",
    );
    add_joint(
        &mut asm,
        "j_x_table",
        "X-Axis Worktable Slide",
        JointKind::Prismatic,
        Some("saddle_y"),
        "table_x",
        [0.0, y_sad, z_sad + 0.5 * sad_h],
        [1.0, 0.0, 0.0],
        Some([-0.5 * x_travel, 0.5 * x_travel]),
        lin_motor("Position", 0.0),
        "kit:vmc_x_linear_guide",
    );
    add_joint(
        &mut asm,
        "j_z_head",
        "Z-Axis Spindle Head Slide",
        JointKind::Prismatic,
        Some("column"),
        "spindle_head_z",
        [0.0, y_col_front, z_head],
        [0.0, 0.0, 1.0],
        Some([-0.5 * z_travel, 0.5 * z_travel]),
        lin_motor("Position", 0.0),
        "kit:vmc_z_linear_guide",
    );
    add_joint(
        &mut asm,
        "j_spindle",
        "Main Spindle Rotation",
        JointKind::Revolute,
        Some("spindle_head_z"),
        "spindle_nose",
        [0.0, y_sad, z_head_bot],
        [0.0, 0.0, 1.0],
        None,
        rot_motor("Speed", 0.0),
        "kit:vmc_spindle_bearing",
    );
    add_joint(
        &mut asm,
        "j_atc_carousel",
        "ATC Tool Carousel Index",
        JointKind::Revolute,
        Some("column"),
        "tool_carousel",
        [x_car, y_car, z_car],
        [0.0, 0.0, 1.0],
        None,
        rot_motor("Angle", 0.0),
        "kit:vmc_atc_index",
    );
    add_joint(
        &mut asm,
        "j_door_left",
        "Left Door Slide",
        JointKind::Prismatic,
        Some("base"),
        "door_left",
        [-0.5 * door_w, y_door, z_door],
        [1.0, 0.0, 0.0],
        Some([-door_w * 0.85, 0.0]),
        lin_motor("Position", 0.0),
        "kit:vmc_door_track_l",
    );
    add_joint(
        &mut asm,
        "j_door_right",
        "Right Door Slide",
        JointKind::Prismatic,
        Some("base"),
        "door_right",
        [0.5 * door_w, y_door, z_door],
        [1.0, 0.0, 0.0],
        Some([0.0, door_w * 0.85]),
        lin_motor("Position", 0.0),
        "kit:vmc_door_track_r",
    );
    add_joint(
        &mut asm,
        "j_pendant",
        "Operator Pendant Swing",
        JointKind::Revolute,
        Some("base"),
        "pendant_arm",
        [0.5 * enc_w + 0.02, y_pend, z_pend],
        [0.0, 0.0, 1.0],
        Some([-1.05, 1.05]),
        None,
        "kit:vmc_pendant_pivot",
    );

    // Engineering mass budget from structural sub-assemblies.
    let target_mass_kg = 0.94 * box_mass(base_w, base_d, base_h, "cast_iron")
        + 0.88 * box_mass(col_w, col_d, col_h, "cast_iron")
        + 0.94 * box_mass(sad_w, sad_d, sad_h, "cast_iron")
        + 0.94 * box_mass(tab_w, tab_d, tab_h, "steel_s355")
        + 0.94 * box_mass(head_w, head_d, head_h, "cast_iron")
        + 0.65 * cyl_mass(sp_r, sp_h, "steel_aisi304")
        + 0.84 * cyl_mass(car_r, car_h, "al_6061_t6")
        + 2.0 * box_mass(door_w, door_t, door_h, "polycarbonate")
        + 0.94 * box_mass(pend_w, pend_d, pend_h, "electronics_bay");

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "workpiece_origin",
            PortKind::WorkpieceOrigin,
            [0.0, y_sad, z_tab_top],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            None,
        ),
        make_port(
            "spindle_flange",
            PortKind::ToolFlange,
            [0.0, y_sad, z_sp - 0.5 * sp_h],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            Some(0.063),
        ),
        make_port(
            "power_inlet",
            PortKind::PowerInlet,
            [0.5 * base_w, 0.5 * base_d - 0.15, 0.35],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.045),
        ),
        make_port(
            "coolant_in",
            PortKind::CoolantIn,
            [-0.5 * base_w, 0.25 * base_d, 0.28],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.025),
        ),
        make_port(
            "coolant_out",
            PortKind::CoolantOut,
            [-0.5 * base_w, -0.20 * base_d, 0.18],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.040),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 4.0,
        cycle_summary: format!(
            "3-axis VMC PLC cycle (max {max_rpm:.0} rpm): verify E-stop and door interlock closed -> \
             index ATC tool -> command X/Y/Z axis targets and spindle speed -> engage flood coolant -> \
             signal cycle complete and unlock doors at zero spindle speed."
        ),
        signals: vec![
            make_signal(
                "VMC_ESTOP_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Safety E-stop loop healthy (1=OK)",
                "base",
                "estop_ok",
            ),
            make_signal(
                "VMC_DOOR_CLOSED",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Bi-parting guard doors closed interlock",
                "j_door_left",
                "closed",
            ),
            make_signal(
                "VMC_CYCLE_START",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Start machining cycle",
                "controller",
                "cycle_start",
            ),
            make_signal(
                "VMC_CYCLE_DONE",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Machining cycle complete status",
                "controller",
                "cycle_done",
            ),
            make_signal(
                "VMC_X_CMD_M",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "m",
                0.0,
                "X-axis worktable position setpoint",
                "j_x_table",
                "pos_cmd",
            ),
            make_signal(
                "VMC_Y_CMD_M",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "m",
                0.0,
                "Y-axis saddle position setpoint",
                "j_y_saddle",
                "pos_cmd",
            ),
            make_signal(
                "VMC_Z_CMD_M",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "m",
                0.0,
                "Z-axis spindle head position setpoint",
                "j_z_head",
                "pos_cmd",
            ),
            make_signal(
                "VMC_X_POS_M",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "m",
                0.0,
                "X-axis linear encoder feedback",
                "j_x_table",
                "pos",
            ),
            make_signal(
                "VMC_Y_POS_M",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "m",
                0.0,
                "Y-axis linear encoder feedback",
                "j_y_saddle",
                "pos",
            ),
            make_signal(
                "VMC_Z_POS_M",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "m",
                0.0,
                "Z-axis linear encoder feedback",
                "j_z_head",
                "pos",
            ),
            make_signal(
                "VMC_SPINDLE_RPM_CMD",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "rpm",
                0.0,
                "Spindle speed command",
                "j_spindle",
                "omega_cmd",
            ),
            make_signal(
                "VMC_SPINDLE_RPM_FB",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "rpm",
                0.0,
                "Spindle tachometer feedback",
                "j_spindle",
                "omega",
            ),
            make_signal(
                "VMC_ATC_POCKET",
                PlcIoDir::Ao,
                PlcIoType::Int,
                "",
                1.0,
                "Target ATC tool carousel pocket index",
                "j_atc_carousel",
                "pocket_cmd",
            ),
            make_signal(
                "VMC_COOLANT_ON",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Flood coolant pump contactor",
                "coolant_in",
                "pump_en",
            ),
        ],
    };

    let meta = make_metadata(
        "cnc_vmc_3axis",
        "3-Axis Vertical Machining Center (VMC)",
        "machine_tools",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "Cast-iron C-frame structural volume integral (rho=7200 kg/m^3; Slocum, Precision Machine Design)",
    );
    (asm, meta)
}

/// Build a parametric Slant-Bed CNC Turning Center (`cnc_slant_bed_lathe`) with 6 kinematic joints
/// and PLC-ready spindle, chuck, turret, tailstock, and safety-door I/O.
pub fn build_cnc_slant_bed_lathe(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "max_turning_length",
            0.65,
            0.35,
            1.40,
            "m",
            "Maximum Z-axis turning length between chuck and tailstock",
            "ISO 230-1 / Kalpakjian & Schmid, Manufacturing Engineering & Technology",
        ),
        param_range(
            "chuck_diameter",
            0.25,
            0.16,
            0.40,
            "m",
            "3-jaw power chuck outer diameter",
            "ISO 3442-1 self-centering chuck sizing",
        ),
        param_range(
            "x_stroke",
            0.24,
            0.15,
            0.38,
            "m",
            "Cross-slide radial X-axis travel",
            "Altintas, Manufacturing Automation (2nd ed.)",
        ),
    ];

    let turn_len = resolve_preset_param(&ranges, "max_turning_length", preset, 0.45, 0.65, 1.05, overrides);
    let chuck_d = resolve_preset_param(&ranges, "chuck_diameter", preset, 0.20, 0.25, 0.32, overrides);
    let x_stroke = resolve_preset_param(&ranges, "x_stroke", preset, 0.18, 0.24, 0.32, overrides);

    let mut asm = AssemblyAsset::new("cnc_slant_bed_lathe");

    let bed_l = turn_len + 1.25;
    let bed_d = 0.98;
    let bed_h = 0.72;

    let hs_w = 0.52;
    let hs_d = 0.54;
    let hs_h = 0.52;

    let chuck_r = 0.5 * chuck_d;
    let chuck_w = 0.13;

    let car_w = 0.34;
    let car_d = 0.42;
    let car_h = 0.14;

    let xs_w = 0.24;
    let xs_d = 0.32;
    let xs_h = 0.11;

    let tur_r = 0.15;
    let tur_w = 0.11;

    let ts_w = 0.34;
    let ts_d = 0.30;
    let ts_h = 0.36;

    // 1. Cast-iron slant bed base sitting at z = 0..bed_h.
    let bed_part = make_beveled_housing_part("lathe_bed", "Slant-Bed Base", "cast_iron", bed_l, bed_d, bed_h, 0.045);
    place_part(&mut asm, "bed", "Slant Bed", bed_part, [0.0, 0.0, 0.5 * bed_h], [0.0; 3], true, PhysicsRole::RigidBody);
    expose_param(&mut asm, "max_turning_length", "lathe_bed", "sx", turn_len, "m", 0.35, 1.40);

    // 2. Left headstock casting.
    let x_hs = -0.5 * bed_l + 0.5 * hs_w + 0.04;
    let z_hs = bed_h + GAP + 0.5 * hs_h;
    let z_spindle = z_hs + 0.04;
    let hs_part =
        make_beveled_housing_part("lathe_headstock", "Spindle Headstock", "cast_iron", hs_w, hs_d, hs_h, 0.032);
    place_part(&mut asm, "headstock", "Headstock", hs_part, [x_hs, 0.06, z_hs], [0.0; 3], true, PhysicsRole::RigidBody);

    // 3. Rotating 3-jaw chuck on +X face of headstock.
    let x_chuck = x_hs + 0.5 * hs_w + GAP + 0.5 * chuck_w;
    let chuck_part =
        make_stepped_drum_part("lathe_chuck", "3-Jaw Power Chuck", "steel_s355", [1.0, 0.0, 0.0], chuck_r, chuck_w, 22);
    place_part(
        &mut asm,
        "chuck",
        "3-Jaw Chuck",
        chuck_part,
        [x_chuck, 0.06, z_spindle],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 4. Longitudinal Z-carriage on bed ways.
    let x_car = x_chuck + 0.5 * chuck_w + 0.30 * turn_len + 0.5 * car_w;
    let y_car = 0.22;
    let z_car = bed_h + GAP + 0.5 * car_h;
    let car_part =
        make_beveled_housing_part("lathe_z_carriage", "Z-Axis Carriage", "cast_iron", car_w, car_d, car_h, 0.016);
    place_part(
        &mut asm,
        "z_carriage",
        "Z-Axis Carriage",
        car_part,
        [x_car, y_car, z_car],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 5. Cross-slide X-axis carriage.
    let z_xs = z_car + 0.5 * car_h + GAP + 0.5 * xs_h;
    let xs_part =
        make_beveled_housing_part("lathe_x_slide", "X-Axis Cross Slide", "steel_s355", xs_w, xs_d, xs_h, 0.014);
    place_part(
        &mut asm,
        "x_cross_slide",
        "X-Axis Cross Slide",
        xs_part,
        [x_car, y_car, z_xs],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 6. 12-station rotary tool turret atop cross-slide.
    let z_tur = z_xs + 0.5 * xs_h + GAP + tur_r;
    let tur_part = make_stepped_drum_part(
        "lathe_turret",
        "12-Station Tool Turret",
        "steel_aisi304",
        [1.0, 0.0, 0.0],
        tur_r,
        tur_w,
        18,
    );
    place_part(
        &mut asm,
        "tool_turret",
        "Tool Turret",
        tur_part,
        [x_car, y_car, z_tur],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 7. Tailstock on right end of bed (clear of carriage).
    let x_ts = (0.5 * bed_l - 0.5 * ts_w - 0.04).max(x_car + 0.5 * car_w + 0.5 * ts_w + 0.08);
    let z_ts = bed_h + GAP + 0.5 * ts_h;
    let ts_part = make_stepped_column_part("lathe_tailstock", "Tailstock Assembly", "cast_iron", ts_w, ts_d, ts_h);
    place_part(
        &mut asm,
        "tailstock",
        "Tailstock",
        ts_part,
        [x_ts, 0.06, z_ts],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 8. Front sliding chip-guard door.
    let door_w = (bed_l * 0.56).max(0.85);
    let door_t = 0.03;
    let door_h = 0.92;
    let y_door = -0.5 * bed_d - GAP - 0.5 * door_t;
    let z_door = bed_h + 0.02 + 0.5 * door_h;
    let door_part = make_beveled_housing_part(
        "lathe_door",
        "Sliding Chip-Guard Door",
        "polycarbonate",
        door_w,
        door_t,
        door_h,
        0.006,
    );
    place_part(
        &mut asm,
        "sliding_door",
        "Sliding Guard Door",
        door_part,
        [0.05, y_door, z_door],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 6 Kinematic Joints.
    add_joint(
        &mut asm,
        "j_spindle_chuck",
        "Main Spindle Chuck",
        JointKind::Revolute,
        Some("headstock"),
        "chuck",
        [x_chuck, 0.06, z_spindle],
        [1.0, 0.0, 0.0],
        None,
        rot_motor("Speed", 0.0),
        "kit:lathe_spindle",
    );
    add_joint(
        &mut asm,
        "j_z_carriage",
        "Longitudinal Z-Carriage",
        JointKind::Prismatic,
        Some("bed"),
        "z_carriage",
        [x_car, y_car, bed_h],
        [1.0, 0.0, 0.0],
        Some([-0.30 * turn_len, 0.50 * turn_len]),
        lin_motor("Position", 0.0),
        "kit:lathe_z_ways",
    );
    add_joint(
        &mut asm,
        "j_x_cross_slide",
        "Radial X Cross-Slide",
        JointKind::Prismatic,
        Some("z_carriage"),
        "x_cross_slide",
        [x_car, y_car, z_car + 0.5 * car_h],
        [0.0, 1.0, 0.0],
        Some([-0.5 * x_stroke, 0.5 * x_stroke]),
        lin_motor("Position", 0.0),
        "kit:lathe_x_ways",
    );
    add_joint(
        &mut asm,
        "j_tool_turret",
        "Tool Turret Index",
        JointKind::Revolute,
        Some("x_cross_slide"),
        "tool_turret",
        [x_car, y_car, z_tur],
        [1.0, 0.0, 0.0],
        None,
        rot_motor("Angle", 0.0),
        "kit:lathe_turret_index",
    );
    add_joint(
        &mut asm,
        "j_tailstock",
        "Tailstock Positioning Slide",
        JointKind::Prismatic,
        Some("bed"),
        "tailstock",
        [x_ts, 0.06, bed_h],
        [1.0, 0.0, 0.0],
        Some([-0.40 * turn_len, 0.0]),
        lin_motor("Position", 0.0),
        "kit:lathe_tailstock_ways",
    );
    add_joint(
        &mut asm,
        "j_door",
        "Guard Door Slide",
        JointKind::Prismatic,
        Some("bed"),
        "sliding_door",
        [0.05, y_door, z_door],
        [1.0, 0.0, 0.0],
        Some([0.0, door_w * 0.75]),
        lin_motor("Position", 0.0),
        "kit:lathe_door_rail",
    );

    let target_mass_kg = 0.94 * box_mass(bed_l, bed_d, bed_h, "cast_iron")
        + 0.94 * box_mass(hs_w, hs_d, hs_h, "cast_iron")
        + 0.84 * cyl_mass(chuck_r, chuck_w, "steel_s355")
        + 0.94 * box_mass(car_w, car_d, car_h, "cast_iron")
        + 0.94 * box_mass(xs_w, xs_d, xs_h, "steel_s355")
        + 0.84 * cyl_mass(tur_r, tur_w, "steel_aisi304")
        + 0.88 * box_mass(ts_w, ts_d, ts_h, "cast_iron")
        + box_mass(door_w, door_t, door_h, "polycarbonate");

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "workpiece_origin",
            PortKind::WorkpieceOrigin,
            [x_chuck + 0.5 * chuck_w, 0.06, z_spindle],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(chuck_d),
        ),
        make_port(
            "power_inlet",
            PortKind::PowerInlet,
            [-0.5 * bed_l, 0.20, 0.40],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.045),
        ),
        make_port(
            "coolant_in",
            PortKind::CoolantIn,
            [0.5 * bed_l, 0.20, 0.26],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.025),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 4.0,
        cycle_summary: "CNC turning cycle: verify guard closed & chuck clamped -> advance tailstock if active -> \
            index turret station -> spin up main chuck -> interpolate X/Z turning passes -> retract and stop."
            .into(),
        signals: vec![
            make_signal(
                "LATHE_ESTOP_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "E-stop circuit healthy",
                "bed",
                "estop_ok",
            ),
            make_signal(
                "LATHE_DOOR_CLOSED",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Sliding chip guard closed",
                "j_door",
                "closed",
            ),
            make_signal(
                "LATHE_CHUCK_CLAMP",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                1.0,
                "Hydraulic chuck clamp command",
                "chuck",
                "clamp_cmd",
            ),
            make_signal(
                "LATHE_CHUCK_CLAMPED",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Chuck jaw pressure switch",
                "chuck",
                "clamped",
            ),
            make_signal(
                "LATHE_SPINDLE_RPM_CMD",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "rpm",
                0.0,
                "Spindle speed setpoint",
                "j_spindle_chuck",
                "omega_cmd",
            ),
            make_signal(
                "LATHE_SPINDLE_RPM_FB",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "rpm",
                0.0,
                "Spindle speed feedback",
                "j_spindle_chuck",
                "omega",
            ),
            make_signal(
                "LATHE_TURRET_STN",
                PlcIoDir::Ao,
                PlcIoType::Int,
                "",
                1.0,
                "Tool turret station command (1-12)",
                "j_tool_turret",
                "station_cmd",
            ),
            make_signal(
                "LATHE_Z_CMD_M",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "m",
                0.0,
                "Longitudinal Z carriage target",
                "j_z_carriage",
                "pos_cmd",
            ),
            make_signal(
                "LATHE_X_CMD_M",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "m",
                0.0,
                "Cross-slide X target",
                "j_x_cross_slide",
                "pos_cmd",
            ),
            make_signal(
                "LATHE_TAILSTOCK_EXT",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Tailstock quill advance",
                "j_tailstock",
                "extend_cmd",
            ),
        ],
    };

    let meta = make_metadata(
        "cnc_slant_bed_lathe",
        "Slant-Bed CNC Turning Center",
        "machine_tools",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "Cast-iron slant-bed + headstock volume integral (rho=7200 kg/m^3; Slocum, Precision Machine Design)",
    );
    (asm, meta)
}

/// Build a parametric enclosed Fiber Laser Cutting Machine with Dual Shuttle Pallet (`fibre_laser_shuttle`),
/// 5 kinematic joints, and PLC-ready laser/gas/shuttle safety interlocks.
pub fn build_fibre_laser_shuttle(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "sheet_length",
            3.00,
            1.50,
            4.50,
            "m",
            "Nominal sheet cutting bed length (X)",
            "ISO 11553-1 laser processing machine envelope sizing",
        ),
        param_range(
            "sheet_width",
            1.50,
            1.00,
            2.20,
            "m",
            "Nominal sheet cutting bed width (Y)",
            "ISO 11553-1 / standard sheet-metal format (1500x3000 mm)",
        ),
        param_range(
            "laser_power_kw",
            6.0,
            1.5,
            20.0,
            "kW",
            "Continuous-wave fiber laser rated optical power",
            "Steen & Mazumder, Laser Material Processing (4th ed.)",
        ),
    ];

    let sheet_l = resolve_preset_param(&ranges, "sheet_length", preset, 2.00, 3.00, 4.00, overrides);
    let sheet_w = resolve_preset_param(&ranges, "sheet_width", preset, 1.25, 1.50, 2.00, overrides);
    let power_kw = resolve_preset_param(&ranges, "laser_power_kw", preset, 3.0, 6.0, 12.0, overrides);

    let mut asm = AssemblyAsset::new("fibre_laser_shuttle");

    let base_l = sheet_l * 2.15;
    let base_w = sheet_w + 0.56;
    let base_h = 0.52;

    let pal_l = sheet_l * 0.96;
    let pal_w = sheet_w * 0.96;
    let pal_h = 0.08;

    let wall_t = 0.06;
    let enc_l = sheet_l + 0.30;
    let enc_h = 1.48;
    let x_enc = -0.5 * base_l + 0.5 * enc_l;

    // 1. Welded steel main bed + shuttle rail base at z = 0..base_h.
    let base_part = make_beveled_housing_part(
        "laser_base",
        "Laser Machine Base & Shuttle Frame",
        "sheet_metal_enclosure",
        base_l,
        base_w,
        base_h,
        0.040,
    );
    place_part(
        &mut asm,
        "base",
        "Machine & Shuttle Frame",
        base_part,
        [0.0, 0.0, 0.5 * base_h],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    expose_param(&mut asm, "sheet_length", "laser_base", "sx", sheet_l, "m", 1.5, 4.5);

    // 2. Class-1 laser safety viewing enclosure side walls + roof around cutting zone (x < 0).
    let z_wall = base_h + GAP + 0.5 * enc_h;
    let side_part = make_beveled_housing_part(
        "laser_side_wall",
        "Laser Safety Viewing Side Panel",
        "polycarbonate",
        enc_l,
        wall_t,
        enc_h,
        0.008,
    );
    place_part(
        &mut asm,
        "enclosure_front",
        "Front Enclosure Wall",
        side_part.clone(),
        [x_enc, -0.5 * base_w + 0.5 * wall_t, z_wall],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "enclosure_rear",
        "Rear Enclosure Wall",
        side_part,
        [x_enc, 0.5 * base_w - 0.5 * wall_t, z_wall],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    let roof_t = 0.05;
    let z_roof = base_h + GAP + enc_h + GAP + 0.5 * roof_t;
    let roof_part = make_beveled_housing_part(
        "laser_roof",
        "Laser Enclosure Roof",
        "sheet_metal_guard",
        enc_l,
        base_w,
        roof_t,
        0.010,
    );
    place_part(
        &mut asm,
        "enclosure_roof",
        "Enclosure Roof",
        roof_part,
        [x_enc, 0.0, z_roof],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    // 3 & 4. Dual shuttle pallets (A in cutting zone, B in external load/unload zone).
    let z_pal = base_h + GAP + 0.5 * pal_h;
    let x_pal_a = x_enc;
    let x_pal_b = 0.5 * base_l - 0.5 * pal_l - 0.08;
    let pal_part =
        make_tslot_table_part("laser_pallet", "Slatted Shuttle Pallet", "steel_s355", pal_l, pal_w, pal_h, 5);
    place_part(
        &mut asm,
        "shuttle_pallet_a",
        "Shuttle Pallet A (Cut Zone)",
        pal_part.clone(),
        [x_pal_a, 0.0, z_pal],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "shuttle_pallet_b",
        "Shuttle Pallet B (Load Zone)",
        pal_part,
        [x_pal_b, 0.0, z_pal],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 5. Overhead extruded aluminum X-gantry beam inside cutting zone.
    let beam_x = 0.24;
    let beam_y = base_w - 2.0 * wall_t - 0.06;
    let beam_z = 0.22;
    let z_beam = base_h + 0.85 + 0.5 * beam_z;
    let beam_part =
        make_ibeam_part("laser_gantry", "Aluminum X-Gantry Bridge", "al_6061_t6", 'y', beam_x, beam_y, beam_z);
    place_part(
        &mut asm,
        "gantry_bridge",
        "X-Gantry Bridge",
        beam_part,
        [x_enc, 0.0, z_beam],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 6. Y-carriage mounted to front (+X) face of gantry bridge.
    let ycar_x = 0.16;
    let ycar_y = 0.24;
    let ycar_z = 0.26;
    let x_ycar = x_enc + 0.5 * beam_x + GAP + 0.5 * ycar_x;
    let ycar_part = make_beveled_housing_part(
        "laser_y_carriage",
        "Y-Axis Head Carriage",
        "al_6061_t6",
        ycar_x,
        ycar_y,
        ycar_z,
        0.018,
    );
    place_part(
        &mut asm,
        "y_carriage",
        "Y-Axis Carriage",
        ycar_part,
        [x_ycar, 0.0, z_beam - 0.04],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 7. Optical Z-axis laser cutting head & copper nozzle below carriage.
    let head_r_top = 0.055;
    let head_r_bot = 0.016;
    let head_h = 0.28;
    let z_head = (z_beam - 0.04 - 0.5 * ycar_z) - GAP - 0.5 * head_h;
    let head_part = make_torch_nozzle_part(
        "laser_head",
        "Fiber Laser Cutting Head",
        "cu_c11000",
        [0.0, 0.0, 1.0],
        head_r_bot,
        head_r_top,
        head_h,
        18,
    );
    place_part(
        &mut asm,
        "laser_head",
        "Laser Cutting Head",
        head_part,
        [x_ycar, 0.0, z_head],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 5 Kinematic Joints.
    add_joint(
        &mut asm,
        "j_gantry_x",
        "Gantry X-Axis",
        JointKind::Prismatic,
        Some("base"),
        "gantry_bridge",
        [x_enc, 0.0, z_beam],
        [1.0, 0.0, 0.0],
        Some([-0.46 * sheet_l, 0.46 * sheet_l]),
        lin_motor("Position", 0.0),
        "kit:laser_gantry_x",
    );
    add_joint(
        &mut asm,
        "j_carriage_y",
        "Carriage Y-Axis",
        JointKind::Prismatic,
        Some("gantry_bridge"),
        "y_carriage",
        [x_ycar, 0.0, z_beam - 0.04],
        [0.0, 1.0, 0.0],
        Some([-0.46 * sheet_w, 0.46 * sheet_w]),
        lin_motor("Position", 0.0),
        "kit:laser_carriage_y",
    );
    add_joint(
        &mut asm,
        "j_head_z",
        "Cutting Head Z-Axis",
        JointKind::Prismatic,
        Some("y_carriage"),
        "laser_head",
        [x_ycar, 0.0, z_head],
        [0.0, 0.0, 1.0],
        Some([-0.15, 0.15]),
        lin_motor("Position", 0.0),
        "kit:laser_head_z",
    );
    let shuttle_stroke = (x_pal_b - x_pal_a).abs();
    add_joint(
        &mut asm,
        "j_pallet_a",
        "Shuttle Pallet A Transfer",
        JointKind::Prismatic,
        Some("base"),
        "shuttle_pallet_a",
        [x_pal_a, 0.0, z_pal],
        [1.0, 0.0, 0.0],
        Some([0.0, shuttle_stroke]),
        lin_motor("Position", 0.0),
        "kit:laser_shuttle_a",
    );
    add_joint(
        &mut asm,
        "j_pallet_b",
        "Shuttle Pallet B Transfer",
        JointKind::Prismatic,
        Some("base"),
        "shuttle_pallet_b",
        [x_pal_b, 0.0, z_pal],
        [1.0, 0.0, 0.0],
        Some([-shuttle_stroke, 0.0]),
        lin_motor("Position", 0.0),
        "kit:laser_shuttle_b",
    );

    let head_vol = (PI * head_h / 3.0) * (head_r_bot * head_r_bot + head_r_bot * head_r_top + head_r_top * head_r_top);
    let target_mass_kg = 0.94 * box_mass(base_l, base_w, base_h, "sheet_metal_enclosure")
        + 2.0 * box_mass(enc_l, wall_t, enc_h, "polycarbonate")
        + 0.96 * box_mass(enc_l, base_w, roof_t, "sheet_metal_guard")
        + 2.0 * 0.94 * box_mass(pal_l, pal_w, pal_h, "steel_s355")
        + ibeam_mass('y', beam_x, beam_y, beam_z, "al_6061_t6")
        + 0.94 * box_mass(ycar_x, ycar_y, ycar_z, "al_6061_t6")
        + head_vol * omp_cad::material_density_kg_m3(Some("cu_c11000"));

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "workpiece_origin",
            PortKind::WorkpieceOrigin,
            [x_pal_a, 0.0, z_pal + 0.5 * pal_h],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            None,
        ),
        make_port(
            "exhaust_port",
            PortKind::ExhaustPort,
            [x_enc, 0.5 * base_w, z_wall],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.25),
        ),
        make_port(
            "power_inlet",
            PortKind::PowerInlet,
            [-0.5 * base_l, 0.0, 0.30],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.055),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 2.0,
        cycle_summary: format!(
            "Fiber laser cutting cycle ({power_kw:.1} kW rated): confirm Class-1 enclosure interlocks -> \
             start fume extraction -> enable assist gas -> fire modulated beam along X/Y/Z contour -> \
             disable emission -> swap dual shuttle pallets."
        ),
        signals: vec![
            make_signal(
                "LSR_ESTOP_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Safety E-stop loop OK",
                "base",
                "estop_ok",
            ),
            make_signal(
                "LSR_ENCLOSURE_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Class-1 laser enclosure interlock closed",
                "enclosure_front",
                "interlock",
            ),
            make_signal(
                "LSR_EMISSION_EN",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Laser emission enable",
                "laser_head",
                "emission_en",
            ),
            make_signal(
                "LSR_POWER_PCT",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "%",
                0.0,
                "Optical power command (0-100%)",
                "laser_head",
                "power_pct",
            ),
            make_signal(
                "LSR_ASSIST_GAS_ON",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Assist gas solenoid valve (N2/O2)",
                "laser_head",
                "gas_valve",
            ),
            make_signal(
                "LSR_FUME_RUN",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Fume extractor blower command",
                "exhaust_port",
                "fan_run",
            ),
            make_signal(
                "LSR_SHUTTLE_SWAP",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Swap shuttle pallets A/B",
                "j_pallet_a",
                "swap_cmd",
            ),
            make_signal(
                "LSR_SHUTTLE_DONE",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Shuttle pallet locked in position",
                "j_pallet_a",
                "in_pos",
            ),
        ],
    };

    let meta = make_metadata(
        "fibre_laser_shuttle",
        "Fiber Laser Cutting Cell (Dual Shuttle)",
        "machine_tools",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "Welded steel frame + Class-1 sheet-metal guard + aluminum gantry volume integral (ISO 11553-1)",
    );
    (asm, meta)
}

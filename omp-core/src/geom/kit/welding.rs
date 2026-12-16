//! Welding cell, positioner, fixture, and structural weldment SimReady assemblies:
//! - `robotic_arc_welding_cell`: 6/7-DOF robotic GMAW cell with positioner, safety fence, control cabinet, and fume arm (PLC-ready).
//! - `weld_positioner_2axis`: 2-axis tilt/rotate weld positioner (PLC-ready).
//! - `welding_table_fixture`: Modular perforated welding table with locating stop and toggle clamp.
//! - `weldment_tjoint`: Parametric structural T-joint fillet weldment specimen.
//! - `weldment_butt_plate`: Parametric butt-welded plate pair specimen.

use super::{
    GAP, add_joint, box_mass, cyl_mass, expose_param, lin_motor, make_beveled_housing_part, make_box_part,
    make_butt_weld_seam_part, make_fillet_weld_bead_part, make_hollow_pipe_part, make_l_bracket_part, make_metadata,
    make_port, make_ribbed_pedestal_part, make_robot_arm_link_part, make_signal, make_stepped_drum_part,
    make_torch_nozzle_part, make_tslot_table_part, make_window_frame_part, param_range, place_part,
    resolve_preset_param, ribbed_pedestal_mass, rot_motor, window_frame_mass,
};
use omp_cad::{
    AssemblyAsset, JointKind, PhysicsRole, PlcIoDir, PlcIoProfile, PlcIoType, PortKind, SimReadyMetadata, SizePreset,
};
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// Build a parametric 6/7-DOF Robotic Arc Welding Cell (`robotic_arc_welding_cell`) with
/// optional 7th-axis linear track (`track_length > 0`), rotary weld positioner, 3-sided safety
/// fence, floor-standing control cabinet, and overhead articulated fume extraction arm.
pub fn build_robotic_arc_welding_cell(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "robot_reach",
            1.65,
            1.15,
            2.40,
            "m",
            "6-axis welding manipulator horizontal reach",
            "ISO 10218-1 / Siciliano et al., Robotics: Modelling, Planning and Control",
        ),
        param_range(
            "track_length",
            1.20,
            0.0,
            4.00,
            "m",
            "Optional 7th-axis linear floor track stroke (0 = stationary riser)",
            "ISO 10218-2 robotic welding cell integration practice",
        ),
        param_range(
            "table_diameter",
            0.70,
            0.40,
            1.25,
            "m",
            "Rotary weld positioner faceplate diameter",
            "AWS D1.1 / mechanized welding fixture sizing",
        ),
    ];

    let reach = resolve_preset_param(&ranges, "robot_reach", preset, 1.35, 1.65, 2.10, overrides);
    let track_l = resolve_preset_param(&ranges, "track_length", preset, 0.0, 1.20, 2.40, overrides);
    let tab_d = resolve_preset_param(&ranges, "table_diameter", preset, 0.50, 0.70, 0.95, overrides);

    let mut asm = AssemblyAsset::new("robotic_arc_welding_cell");
    let mut mass_est = 0.0;

    // 7th-axis linear track bed (if track_length > 0) or fixed floor base.
    let x_rob = -0.45 * reach;
    let base_h = 0.28;
    let base_w = 0.56;
    let base_l = (track_l + 0.64).max(0.60);
    place_part(
        &mut asm,
        "robot_track_bed",
        if track_l > 0.05 { "7th-Axis Linear Track Bed" } else { "Robot Floor Base" },
        make_beveled_housing_part(
            "weld_track_bed",
            "Robot Base / Track Bed",
            "steel_s355",
            base_w,
            base_l,
            base_h,
            0.025,
        ),
        [x_rob, 0.0, 0.5 * base_h],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.94 * box_mass(base_w, base_l, base_h, "steel_s355");
    expose_param(&mut asm, "robot_reach", "weld_track_bed", "sx", reach, "m", 1.15, 2.40);

    // Carriage riding on track (or riser).
    let car_h = 0.14;
    let z_car = base_h + GAP + 0.5 * car_h;
    place_part(
        &mut asm,
        "robot_carriage",
        "Robot Track Carriage",
        make_beveled_housing_part("weld_carriage", "Track Carriage", "cast_iron", 0.48, 0.52, car_h, 0.018),
        [x_rob, 0.0, z_car],
        [0.0; 3],
        track_l <= 0.05,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.94 * box_mass(0.48, 0.52, car_h, "cast_iron");

    if track_l > 0.05 {
        add_joint(
            &mut asm,
            "j7_linear_track",
            "7th-Axis Linear Track",
            JointKind::Prismatic,
            Some("robot_track_bed"),
            "robot_carriage",
            [x_rob, 0.0, base_h],
            [0.0, 1.0, 0.0],
            Some([-0.5 * track_l, 0.5 * track_l]),
            lin_motor("Position", 0.0),
            "kit:weld_linear_track",
        );
    }

    // 6-DOF Welding Arm.
    let j1_r = 0.14;
    let j1_h = 0.22;
    let z_j1 = z_car + 0.5 * car_h + GAP + 0.5 * j1_h;
    place_part(
        &mut asm,
        "arm_j1_base",
        "Welding Robot J1 Turret",
        make_stepped_drum_part("weld_j1", "J1 Turret", "cast_iron", [0.0, 0.0, 1.0], j1_r, j1_h, 18),
        [x_rob, 0.0, z_j1],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.84 * cyl_mass(j1_r, j1_h, "cast_iron");

    let l2 = 0.42 * reach;
    let z_j2_piv = z_j1 + 0.5 * j1_h + GAP;
    let z_j2 = z_j2_piv + 0.5 * l2;
    place_part(
        &mut asm,
        "arm_j2_upper",
        "Welding Robot J2 Upper Arm",
        make_robot_arm_link_part("weld_j2", "Upper Arm", "al_6061_t6", 'z', 0.13, 0.13, l2),
        [x_rob, 0.0, z_j2],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.62 * box_mass(0.13, 0.13, l2, "al_6061_t6");

    let l3 = 0.38 * reach;
    let f_s = 0.105;
    let z_j3 = z_j2_piv + l2 + GAP + 0.5 * f_s;
    let x_j3 = x_rob + 0.5 * l3 - 0.05;
    place_part(
        &mut asm,
        "arm_j3_forearm",
        "Welding Robot J3 Forearm",
        make_robot_arm_link_part("weld_j3", "Forearm", "al_6061_t6", 'x', l3, f_s, f_s),
        [x_j3, 0.0, z_j3],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.62 * box_mass(l3, f_s, f_s, "al_6061_t6");

    let w4_l = 0.11;
    let x_w4 = x_j3 + 0.5 * l3 + GAP + 0.5 * w4_l;
    place_part(
        &mut asm,
        "arm_j4_roll",
        "Welding Robot J4 Wrist Roll",
        make_stepped_drum_part("weld_j4", "Wrist Roll", "steel_s355", [1.0, 0.0, 0.0], 0.048, w4_l, 18),
        [x_w4, 0.0, z_j3],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.84 * cyl_mass(0.048, w4_l, "steel_s355");

    let w5_s = 0.085;
    let x_w5 = x_w4 + 0.5 * w4_l + GAP + 0.5 * w5_s;
    place_part(
        &mut asm,
        "arm_j5_pitch",
        "Welding Robot J5 Wrist Pitch",
        make_beveled_housing_part("weld_j5", "Wrist Pitch", "al_6061_t6", w5_s, w5_s, w5_s, 0.012),
        [x_w5, 0.0, z_j3],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.90 * box_mass(w5_s, w5_s, w5_s, "al_6061_t6");

    let t_rt = 0.028;
    let t_rb = 0.010;
    let t_h = 0.22;
    let z_t = z_j3 - 0.5 * w5_s - GAP - 0.5 * t_h;
    place_part(
        &mut asm,
        "gmaw_torch",
        "GMAW Swan-Neck Torch",
        make_torch_nozzle_part("weld_torch", "GMAW Torch", "cu_c11000", [0.0, 0.0, 1.0], t_rb, t_rt, t_h, 18),
        [x_w5, 0.0, z_t],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += (PI * t_h / 3.0)
        * (t_rb * t_rb + t_rb * t_rt + t_rt * t_rt)
        * omp_cad::material_density_kg_m3(Some("cu_c11000"));

    // Rotary weld positioner on +X side.
    let x_pos = (x_w5 + 0.05).max(0.32 * reach).max(x_rob + 0.5 * base_w + 0.5 * tab_d + 0.12);
    let pos_base_h = 0.62;
    let pos_base_w = (tab_d * 0.68).max(0.38);
    place_part(
        &mut asm,
        "rotary_pos_base",
        "Rotary Positioner Pedestal",
        make_ribbed_pedestal_part(
            "weld_pos_base",
            "Positioner Pedestal",
            "steel_s355",
            pos_base_w,
            pos_base_w,
            pos_base_h,
        ),
        [x_pos, 0.0, 0.5 * pos_base_h],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    mass_est += ribbed_pedestal_mass(pos_base_w, pos_base_w, pos_base_h, "steel_s355");

    let fp_r = 0.5 * tab_d;
    let fp_h = 0.05;
    let z_fp = pos_base_h + GAP + 0.5 * fp_h;
    place_part(
        &mut asm,
        "rotary_pos_table",
        "Rotary Weld Table",
        make_stepped_drum_part("weld_pos_table", "Rotary Weld Table", "steel_s355", [0.0, 0.0, 1.0], fp_r, fp_h, 22),
        [x_pos, 0.0, z_fp],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.86 * cyl_mass(fp_r, fp_h, "steel_s355");

    // 3-sided framed perimeter safety fence.
    let fx = (x_pos + fp_r + 0.65).max(x_rob.abs() + 0.85);
    let fy = (0.5 * base_l + 0.70).max(1.25);
    let fh = 2.00;
    let ft = 0.04;
    let frame_w = 0.09;
    let rear_len = 2.0 * fx - 2.0 * ft - 2.0 * GAP;
    let side_len = 2.0 * fy - 2.0 * ft - 2.0 * GAP;
    place_part(
        &mut asm,
        "fence_rear",
        "Rear Safety Fence Panel",
        make_window_frame_part("weld_fence_rear", "Rear Safety Fence", "safety_mesh", 'y', rear_len, ft, fh, frame_w),
        [0.0, fy, 0.5 * fh],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    let fside =
        make_window_frame_part("weld_fence_side", "Side Safety Fence", "safety_mesh", 'x', ft, side_len, fh, frame_w);
    place_part(
        &mut asm,
        "fence_left",
        "Left Safety Fence Panel",
        fside.clone(),
        [-fx, 0.0, 0.5 * fh],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "fence_right",
        "Right Safety Fence Panel",
        fside,
        [fx, 0.0, 0.5 * fh],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    mass_est += window_frame_mass('y', rear_len, ft, fh, frame_w, "safety_mesh")
        + 2.0 * window_frame_mass('x', ft, side_len, fh, frame_w, "safety_mesh");

    // Floor-standing robot & weld power-source control cabinet outside left fence.
    let cab_w = 0.65;
    let cab_d = 0.72;
    let cab_h = 1.65;
    let x_cab = -fx - 0.5 * ft - GAP - 0.5 * cab_w - 0.08;
    place_part(
        &mut asm,
        "control_cabinet",
        "Robot & Weld Power Control Cabinet",
        make_beveled_housing_part(
            "weld_cabinet",
            "Weld Cell Control Cabinet",
            "sheet_metal_enclosure",
            cab_w,
            cab_d,
            cab_h,
            0.030,
        ),
        [x_cab, 0.40, 0.5 * cab_h],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.94 * box_mass(cab_w, cab_d, cab_h, "sheet_metal_enclosure");

    // Overhead articulated hollow fume extraction duct cantilevered from rear fence top.
    let fume_l = 0.95;
    let fume_r = 0.10;
    let z_fume = fh + GAP + fume_r + 0.04;
    place_part(
        &mut asm,
        "fume_arm",
        "Overhead Fume Extraction Duct Arm",
        make_hollow_pipe_part(
            "weld_fume_arm",
            "Fume Extraction Arm",
            "al_6061_t6",
            [0.0, 1.0, 0.0],
            0.80 * fume_r,
            fume_r,
            fume_l,
            18,
        ),
        [x_pos, fy - 0.5 * fume_l, z_fume],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.36 * cyl_mass(fume_r, fume_l, "al_6061_t6");

    // Joints (6 arm + 1 positioner + 1 fume arm swivel + optional 7th linear track).
    add_joint(
        &mut asm,
        "j1_turret",
        "Robot J1 Waist",
        JointKind::Revolute,
        Some("robot_carriage"),
        "arm_j1_base",
        [x_rob, 0.0, z_car + 0.5 * car_h],
        [0.0, 0.0, 1.0],
        Some([-2.97, 2.97]),
        rot_motor("Angle", 0.0),
        "kit:weld_j1",
    );
    add_joint(
        &mut asm,
        "j2_shoulder",
        "Robot J2 Shoulder",
        JointKind::Revolute,
        Some("arm_j1_base"),
        "arm_j2_upper",
        [x_rob, 0.0, z_j2_piv],
        [0.0, 1.0, 0.0],
        Some([-1.57, 2.00]),
        rot_motor("Angle", 0.0),
        "kit:weld_j2",
    );
    add_joint(
        &mut asm,
        "j3_elbow",
        "Robot J3 Elbow",
        JointKind::Revolute,
        Some("arm_j2_upper"),
        "arm_j3_forearm",
        [x_rob, 0.0, z_j3],
        [0.0, 1.0, 0.0],
        Some([-2.09, 1.75]),
        rot_motor("Angle", 0.0),
        "kit:weld_j3",
    );
    add_joint(
        &mut asm,
        "j4_roll",
        "Robot J4 Wrist Roll",
        JointKind::Revolute,
        Some("arm_j3_forearm"),
        "arm_j4_roll",
        [x_w4, 0.0, z_j3],
        [1.0, 0.0, 0.0],
        Some([-3.14, 3.14]),
        rot_motor("Angle", 0.0),
        "kit:weld_j4",
    );
    add_joint(
        &mut asm,
        "j5_pitch",
        "Robot J5 Wrist Pitch",
        JointKind::Revolute,
        Some("arm_j4_roll"),
        "arm_j5_pitch",
        [x_w5, 0.0, z_j3],
        [0.0, 1.0, 0.0],
        Some([-2.09, 2.09]),
        rot_motor("Angle", 0.0),
        "kit:weld_j5",
    );
    add_joint(
        &mut asm,
        "j6_torch",
        "Robot J6 Torch Spin",
        JointKind::Revolute,
        Some("arm_j5_pitch"),
        "gmaw_torch",
        [x_w5, 0.0, z_j3 - 0.5 * w5_s],
        [0.0, 0.0, 1.0],
        Some([-6.28, 6.28]),
        rot_motor("Angle", 0.0),
        "kit:weld_j6",
    );
    add_joint(
        &mut asm,
        "j_pos_rot",
        "Rotary Positioner Axis",
        JointKind::Revolute,
        Some("rotary_pos_base"),
        "rotary_pos_table",
        [x_pos, 0.0, pos_base_h],
        [0.0, 0.0, 1.0],
        None,
        rot_motor("Angle", 0.0),
        "kit:weld_pos_rot",
    );
    add_joint(
        &mut asm,
        "j_fume_swivel",
        "Fume Arm Swivel",
        JointKind::Revolute,
        Some("fence_rear"),
        "fume_arm",
        [x_pos, fy, z_fume],
        [0.0, 0.0, 1.0],
        Some([-1.20, 1.20]),
        None,
        "kit:weld_fume_swivel",
    );

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "workpiece_origin",
            PortKind::WorkpieceOrigin,
            [x_pos, 0.0, z_fp + 0.5 * fp_h],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            Some(tab_d),
        ),
        make_port(
            "exhaust_port",
            PortKind::ExhaustPort,
            [x_pos, fy, z_fume],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(2.0 * fume_r),
        ),
        make_port(
            "power_inlet",
            PortKind::PowerInlet,
            [x_cab - 0.5 * cab_w, 0.40, 0.40],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.05),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 4.0,
        cycle_summary: "Robotic GMAW cell cycle: verify front light-curtain clear & E-stop OK -> \
            start overhead fume blower -> index rotary positioner -> execute robot seam weld with \
            arc current/voltage monitoring -> index out and release part."
            .into(),
        signals: vec![
            make_signal(
                "WLD_ESTOP_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Cell safety E-stop OK",
                "control_cabinet",
                "estop_ok",
            ),
            make_signal(
                "WLD_LIGHT_CURTAIN_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Load-zone optical safety curtain clear",
                "fence_left",
                "curtain_ok",
            ),
            make_signal(
                "WLD_ARC_CMD",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "GMAW arc start command",
                "gmaw_torch",
                "arc_cmd",
            ),
            make_signal(
                "WLD_WFS_CMD",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "m/min",
                6.0,
                "Filler wire feed speed setpoint",
                "gmaw_torch",
                "wfs_cmd",
            ),
            make_signal(
                "WLD_CURRENT_A",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "A",
                0.0,
                "Measured arc current",
                "gmaw_torch",
                "current_a",
            ),
            make_signal(
                "WLD_VOLTAGE_V",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "V",
                0.0,
                "Measured arc voltage",
                "gmaw_torch",
                "voltage_v",
            ),
            make_signal(
                "WLD_POS_ANGLE_CMD",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "rad",
                0.0,
                "Rotary positioner angle setpoint",
                "j_pos_rot",
                "angle_cmd",
            ),
            make_signal(
                "WLD_FUME_RUN",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Fume extractor blower contactor",
                "fume_arm",
                "fan_en",
            ),
        ],
    };

    let meta = make_metadata(
        "robotic_arc_welding_cell",
        "Robotic Arc Welding Cell (6/7-DOF)",
        "welding",
        ranges,
        ports,
        plc_io,
        mass_est,
        "Welding manipulator + rotary positioner + safety fence + cabinet volume integral (ISO 10218-2)",
    );
    (asm, meta)
}

/// Build a parametric 2-Axis Headstock/Tilt Weld Positioner (`weld_positioner_2axis`) with
/// 2 revolute joints (`tilt`, `rotate`) and PLC-ready servo I/O.
pub fn build_weld_positioner_2axis(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "table_diameter",
            0.75,
            0.35,
            1.50,
            "m",
            "Slotted rotary faceplate outer diameter",
            "AWS D1.1 / mechanical weldment handling guidelines",
        ),
        param_range(
            "table_height",
            0.85,
            0.55,
            1.25,
            "m",
            "Nominal horizontal faceplate working height above floor",
            "ISO 14738 industrial workstation ergonomics",
        ),
    ];

    let dia = resolve_preset_param(&ranges, "table_diameter", preset, 0.50, 0.75, 1.10, overrides);
    let h_tot = resolve_preset_param(&ranges, "table_height", preset, 0.72, 0.85, 1.02, overrides);

    let mut asm = AssemblyAsset::new("weld_positioner_2axis");

    let fp_t = 0.055;
    let yoke_h = 0.16;
    let base_h = (h_tot - fp_t - yoke_h - 2.0 * GAP).max(0.32);
    let base_w = (dia * 0.72).max(0.40);

    place_part(
        &mut asm,
        "base_pedestal",
        "Welded Steel Pedestal Base",
        make_ribbed_pedestal_part("wpos_base", "Positioner Pedestal", "steel_s355", base_w, base_w, base_h),
        [0.0, 0.0, 0.5 * base_h],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    expose_param(&mut asm, "table_diameter", "wpos_faceplate", "radius", 0.5 * dia, "m", 0.175, 0.75);

    let yoke_w = dia * 0.62;
    let z_yoke = base_h + GAP + 0.5 * yoke_h;
    place_part(
        &mut asm,
        "tilt_yoke",
        "Tilting Trunnion Yoke",
        make_beveled_housing_part("wpos_yoke", "Tilt Yoke", "cast_iron", yoke_w, yoke_w, yoke_h, 0.022),
        [0.0, 0.0, z_yoke],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    let fp_r = 0.5 * dia;
    let z_fp = z_yoke + 0.5 * yoke_h + GAP + 0.5 * fp_t;
    let z_top = z_fp + 0.5 * fp_t;
    place_part(
        &mut asm,
        "rotary_faceplate",
        "T-Slotted Rotary Faceplate",
        make_stepped_drum_part("wpos_faceplate", "Rotary Faceplate", "steel_s355", [0.0, 0.0, 1.0], fp_r, fp_t, 24),
        [0.0, 0.0, z_fp],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    add_joint(
        &mut asm,
        "j_tilt",
        "Trunnion Tilt Axis",
        JointKind::Revolute,
        Some("base_pedestal"),
        "tilt_yoke",
        [0.0, 0.0, base_h],
        [0.0, 1.0, 0.0],
        Some([-2.35, 2.35]),
        rot_motor("Angle", 0.0),
        "kit:wpos_tilt",
    );
    add_joint(
        &mut asm,
        "j_rotate",
        "Faceplate Rotation Axis",
        JointKind::Revolute,
        Some("tilt_yoke"),
        "rotary_faceplate",
        [0.0, 0.0, z_fp],
        [0.0, 0.0, 1.0],
        None,
        rot_motor("Angle", 0.0),
        "kit:wpos_rotate",
    );

    let target_mass_kg = ribbed_pedestal_mass(base_w, base_w, base_h, "steel_s355")
        + 0.94 * box_mass(yoke_w, yoke_w, yoke_h, "cast_iron")
        + 0.86 * cyl_mass(fp_r, fp_t, "steel_s355");

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "workpiece_origin",
            PortKind::WorkpieceOrigin,
            [0.0, 0.0, z_top],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            Some(dia),
        ),
        make_port(
            "power_inlet",
            PortKind::PowerInlet,
            [-0.5 * base_w, 0.0, 0.25],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.032),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 4.0,
        cycle_summary: "2-axis positioner cycle: release holding brakes -> command tilt and rotary angles -> \
            hold at flat (1G/1F) weld orientation -> confirm at-position DI."
            .into(),
        signals: vec![
            make_signal(
                "POS_BRAKE_REL",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Servo holding brake release",
                "base_pedestal",
                "brake_rel",
            ),
            make_signal(
                "POS_TILT_CMD_RAD",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "rad",
                0.0,
                "Tilt axis target angle",
                "j_tilt",
                "angle_cmd",
            ),
            make_signal(
                "POS_TILT_FB_RAD",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "rad",
                0.0,
                "Tilt encoder feedback",
                "j_tilt",
                "angle",
            ),
            make_signal(
                "POS_ROT_CMD_RAD",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "rad",
                0.0,
                "Rotary faceplate target angle",
                "j_rotate",
                "angle_cmd",
            ),
            make_signal(
                "POS_ROT_FB_RAD",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "rad",
                0.0,
                "Rotary encoder feedback",
                "j_rotate",
                "angle",
            ),
            make_signal(
                "POS_HOME_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Both axes homed status",
                "base_pedestal",
                "homed",
            ),
        ],
    };

    let meta = make_metadata(
        "weld_positioner_2axis",
        "2-Axis Tilt/Rotate Weld Positioner",
        "welding",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "Welded steel pedestal + cast-iron trunnion + steel faceplate volume integral",
    );
    (asm, meta)
}

/// Build a parametric Modular Perforated Welding Table & Clamp Fixture (`welding_table_fixture`).
pub fn build_welding_table_fixture(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "table_length",
            1.50,
            0.90,
            3.00,
            "m",
            "Nitrided steel welding tabletop length (X)",
            "ISO 14738 industrial workbench sizing",
        ),
        param_range(
            "table_width",
            1.00,
            0.60,
            1.50,
            "m",
            "Nitrided steel welding tabletop width (Y)",
            "ISO 14738 industrial workbench sizing",
        ),
        param_range(
            "table_height",
            0.85,
            0.65,
            1.05,
            "m",
            "Work surface height above floor (Z)",
            "ISO 14738 standing ergonomic working height",
        ),
    ];

    let tl = resolve_preset_param(&ranges, "table_length", preset, 1.20, 1.50, 2.40, overrides);
    let tw = resolve_preset_param(&ranges, "table_width", preset, 0.80, 1.00, 1.20, overrides);
    let th = resolve_preset_param(&ranges, "table_height", preset, 0.80, 0.85, 0.90, overrides);

    let mut asm = AssemblyAsset::new("welding_table_fixture");

    let top_t = 0.045;
    let leg_s = 0.075;
    let leg_h = (th - top_t - GAP).max(0.40);

    // 4 flanged tubular steel legs sitting on z = 0..leg_h.
    let leg_p = make_ribbed_pedestal_part("wtab_leg", "Tubular Table Leg", "steel_s355", leg_s, leg_s, leg_h);
    let lx = 0.5 * tl - 0.12;
    let ly = 0.5 * tw - 0.12;
    for (id, sx, sy) in [("leg_fl", -1.0, -1.0), ("leg_fr", 1.0, -1.0), ("leg_rl", -1.0, 1.0), ("leg_rr", 1.0, 1.0)] {
        place_part(
            &mut asm,
            id,
            "Table Leg",
            leg_p.clone(),
            [sx * lx, sy * ly, 0.5 * leg_h],
            [0.0; 3],
            true,
            PhysicsRole::RigidBody,
        );
    }

    // Thick slotted nitrided steel tabletop.
    let z_top_c = leg_h + GAP + 0.5 * top_t;
    let z_surf = z_top_c + 0.5 * top_t;
    place_part(
        &mut asm,
        "tabletop",
        "Perforated Welding Tabletop",
        make_tslot_table_part("wtab_top", "Welding Tabletop", "steel_s355", tl, tw, top_t, 5),
        [0.0, 0.0, z_top_c],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    expose_param(&mut asm, "table_length", "wtab_top", "sx", tl, "m", 0.9, 3.0);

    // Fixed L-bracket locating angle stop block + pivoting toggle clamp arm.
    let stop_l = 0.24;
    let stop_w = 0.04;
    let stop_h = 0.10;
    place_part(
        &mut asm,
        "locating_stop",
        "Fixture Locating Stop Block",
        make_l_bracket_part("wtab_stop", "Locating Stop", "steel_aisi304", 'x', stop_l, stop_w, stop_h),
        [-0.25 * tl, 0.22 * tw, z_surf + GAP + 0.5 * stop_h],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    let clamp_l = 0.18;
    let clamp_w = 0.035;
    let clamp_h = 0.035;
    let x_cl = 0.22 * tl;
    let y_cl = -0.18 * tw;
    let z_cl = z_surf + 0.08;
    place_part(
        &mut asm,
        "toggle_clamp",
        "Hold-Down Toggle Clamp Arm",
        make_beveled_housing_part("wtab_clamp", "Toggle Clamp Arm", "steel_aisi304", clamp_l, clamp_w, clamp_h, 0.005),
        [x_cl, y_cl, z_cl],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    add_joint(
        &mut asm,
        "j_toggle_clamp",
        "Toggle Clamp Pivot",
        JointKind::Revolute,
        Some("tabletop"),
        "toggle_clamp",
        [x_cl + 0.5 * clamp_l, y_cl, z_cl],
        [0.0, 1.0, 0.0],
        Some([-1.25, 0.15]),
        None,
        "kit:wtab_clamp_pivot",
    );

    let target_mass_kg = 4.0 * ribbed_pedestal_mass(leg_s, leg_s, leg_h, "steel_s355")
        + 0.92 * box_mass(tl, tw, top_t, "steel_s355")
        + 0.56 * box_mass(stop_l, stop_w, stop_h, "steel_aisi304")
        + 0.92 * box_mass(clamp_l, clamp_w, clamp_h, "steel_aisi304");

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
    ];

    let plc_io = PlcIoProfile {
        plc_ready: false,
        scan_ms: 0.0,
        signals: Vec::new(),
        cycle_summary: "Passive mechanical modular welding table and manual toggle clamp fixture.".into(),
    };

    let meta = make_metadata(
        "welding_table_fixture",
        "Modular Welding Table & Clamp Fixture",
        "welding",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "Structural steel tabletop + four tubular legs volume integral (rho=7850 kg/m^3)",
    );
    (asm, meta)
}

/// Build a parametric Structural T-Joint Fillet Weldment (`weldment_tjoint`) specimen for
/// thermal-mechanical welding distortion and stress benchmarks.
pub fn build_weldment_tjoint(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "length",
            0.30,
            0.10,
            1.00,
            "m",
            "Weldment longitudinal length (X)",
            "AWS D1.1 structural T-joint test coupon",
        ),
        param_range(
            "flange_width",
            0.20,
            0.08,
            0.50,
            "m",
            "Base flange plate width (Y)",
            "AWS D1.1 structural T-joint test coupon",
        ),
        param_range(
            "web_height",
            0.12,
            0.05,
            0.35,
            "m",
            "Vertical web stiffener height (Z)",
            "AWS D1.1 structural T-joint test coupon",
        ),
        param_range(
            "plate_thickness",
            0.012,
            0.004,
            0.035,
            "m",
            "Flange and web plate thickness",
            "AWS D1.1 Table 5.8 minimum fillet sizing",
        ),
        param_range("fillet_leg", 0.008, 0.003, 0.020, "m", "Symmetric fillet weld leg size", "AWS D1.1 Table 5.8"),
    ];

    let len = resolve_preset_param(&ranges, "length", preset, 0.20, 0.30, 0.50, overrides);
    let fw = resolve_preset_param(&ranges, "flange_width", preset, 0.14, 0.20, 0.32, overrides);
    let wh = resolve_preset_param(&ranges, "web_height", preset, 0.08, 0.12, 0.20, overrides);
    let pt = resolve_preset_param(&ranges, "plate_thickness", preset, 0.008, 0.012, 0.020, overrides);
    let leg = resolve_preset_param(&ranges, "fillet_leg", preset, 0.006, 0.008, 0.012, overrides);

    let mut asm = AssemblyAsset::new("weldment_tjoint");

    // Flange plate at z = 0..pt.
    place_part(
        &mut asm,
        "flange_plate",
        "Base Flange Plate",
        make_box_part("tj_flange", "T-Joint Flange", "steel_s355", len, fw, pt),
        [0.0, 0.0, 0.5 * pt],
        [0.0; 3],
        true,
        PhysicsRole::FeSolid,
    );
    expose_param(&mut asm, "length", "tj_flange", "sx", len, "m", 0.10, 1.00);

    // Web plate above flange.
    let z_web = pt + GAP + 0.5 * wh;
    place_part(
        &mut asm,
        "web_plate",
        "Vertical Web Plate",
        make_box_part("tj_web", "T-Joint Web", "steel_s355", len, pt, wh),
        [0.0, 0.0, z_web],
        [0.0; 3],
        false,
        PhysicsRole::FeSolid,
    );

    // Dual triangular convex fillet weld beads flanking the web-flange root.
    let y_bead = 0.5 * pt + GAP + 0.5 * leg;
    let z_bead = pt + GAP + 0.5 * leg;
    place_part(
        &mut asm,
        "fillet_bead_pos",
        "Fillet Weld Bead (+Y)",
        make_fillet_weld_bead_part("tj_bead_pos", "Fillet Weld Bead (+Y)", "steel_aisi304", len, leg, true),
        [0.0, y_bead, z_bead],
        [0.0; 3],
        false,
        PhysicsRole::ThermalSolid,
    );
    place_part(
        &mut asm,
        "fillet_bead_neg",
        "Fillet Weld Bead (-Y)",
        make_fillet_weld_bead_part("tj_bead_neg", "Fillet Weld Bead (-Y)", "steel_aisi304", len, leg, false),
        [0.0, -y_bead, z_bead],
        [0.0; 3],
        false,
        PhysicsRole::ThermalSolid,
    );

    add_joint(
        &mut asm,
        "j_web_weld",
        "Web-Flange Weld Fusion",
        JointKind::Fixed,
        Some("flange_plate"),
        "web_plate",
        [0.0, 0.0, pt],
        [0.0, 0.0, 1.0],
        None,
        None,
        "kit:tjoint_fusion",
    );
    add_joint(
        &mut asm,
        "j_bead_pos",
        "Fillet Bead (+Y) Bond",
        JointKind::Fixed,
        Some("flange_plate"),
        "fillet_bead_pos",
        [0.0, y_bead, pt],
        [0.0, 0.0, 1.0],
        None,
        None,
        "kit:tjoint_bead_p",
    );
    add_joint(
        &mut asm,
        "j_bead_neg",
        "Fillet Bead (-Y) Bond",
        JointKind::Fixed,
        Some("flange_plate"),
        "fillet_bead_neg",
        [0.0, -y_bead, pt],
        [0.0, 0.0, 1.0],
        None,
        None,
        "kit:tjoint_bead_n",
    );

    let target_mass_kg = box_mass(len, fw, pt, "steel_s355")
        + box_mass(len, pt, wh, "steel_s355")
        + 2.0 * 0.54 * box_mass(len, leg, leg, "steel_aisi304");

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "workpiece_origin",
            PortKind::WorkpieceOrigin,
            [-0.5 * len, 0.0, pt],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            None,
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: false,
        scan_ms: 0.0,
        signals: Vec::new(),
        cycle_summary: "Passive structural T-joint weldment specimen for FEA and thermo-mechanical welding benchmarks."
            .into(),
    };

    let meta = make_metadata(
        "weldment_tjoint",
        "Structural T-Joint Fillet Weldment",
        "welding",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "S355 steel plates + austenitic filler bead exact volume integral (rho=7850/7930 kg/m^3)",
    );
    (asm, meta)
}

/// Build a parametric Butt-Weld Plate Pair (`weldment_butt_plate`) specimen for thermo-mechanical
/// residual-stress and distortion studies.
pub fn build_weldment_butt_plate(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "length",
            0.30,
            0.10,
            1.00,
            "m",
            "Weld seam longitudinal length (Y)",
            "Goldak et al. (1984) weld thermal benchmark coupon",
        ),
        param_range(
            "plate_width",
            0.12,
            0.05,
            0.35,
            "m",
            "Single-side plate width (X)",
            "Goldak et al. (1984) butt-weld specimen",
        ),
        param_range("plate_thickness", 0.010, 0.003, 0.030, "m", "Plate thickness (Z)", "AWS D1.1 groove weld coupon"),
        param_range(
            "bead_width",
            0.012,
            0.005,
            0.030,
            "m",
            "Weld seam fusion zone width",
            "AWS D1.1 V-groove cap width",
        ),
    ];

    let len = resolve_preset_param(&ranges, "length", preset, 0.20, 0.30, 0.50, overrides);
    let pw = resolve_preset_param(&ranges, "plate_width", preset, 0.08, 0.12, 0.20, overrides);
    let pt = resolve_preset_param(&ranges, "plate_thickness", preset, 0.006, 0.010, 0.018, overrides);
    let bw = resolve_preset_param(&ranges, "bead_width", preset, 0.008, 0.012, 0.018, overrides);

    let mut asm = AssemblyAsset::new("weldment_butt_plate");

    let x_plate = 0.5 * bw + GAP + 0.5 * pw;
    let plate_p = make_box_part("butt_plate", "Butt-Weld Steel Plate", "steel_s355", pw, len, pt);
    place_part(
        &mut asm,
        "plate_left",
        "Left Parent Plate",
        plate_p.clone(),
        [-x_plate, 0.0, 0.5 * pt],
        [0.0; 3],
        true,
        PhysicsRole::FeSolid,
    );
    place_part(
        &mut asm,
        "plate_right",
        "Right Parent Plate",
        plate_p,
        [x_plate, 0.0, 0.5 * pt],
        [0.0; 3],
        false,
        PhysicsRole::FeSolid,
    );
    expose_param(&mut asm, "length", "butt_plate", "sy", len, "m", 0.10, 1.00);

    let bead_h = pt + 0.002;
    place_part(
        &mut asm,
        "weld_seam",
        "Butt-Weld Fusion Seam",
        make_butt_weld_seam_part("butt_seam", "Weld Fusion Seam", "steel_aisi304", bw, len, bead_h),
        [0.0, 0.0, 0.5 * bead_h],
        [0.0; 3],
        false,
        PhysicsRole::ThermalSolid,
    );

    add_joint(
        &mut asm,
        "j_seam_left",
        "Left Fusion Boundary",
        JointKind::Fixed,
        Some("plate_left"),
        "weld_seam",
        [-0.5 * bw, 0.0, 0.5 * pt],
        [1.0, 0.0, 0.0],
        None,
        None,
        "kit:butt_fusion_l",
    );
    add_joint(
        &mut asm,
        "j_seam_right",
        "Right Fusion Boundary",
        JointKind::Fixed,
        Some("weld_seam"),
        "plate_right",
        [0.5 * bw, 0.0, 0.5 * pt],
        [1.0, 0.0, 0.0],
        None,
        None,
        "kit:butt_fusion_r",
    );

    let target_mass_kg = 2.0 * box_mass(pw, len, pt, "steel_s355") + 0.80 * box_mass(bw, len, bead_h, "steel_aisi304");

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "workpiece_origin",
            PortKind::WorkpieceOrigin,
            [0.0, -0.5 * len, pt],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            None,
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: false,
        scan_ms: 0.0,
        signals: Vec::new(),
        cycle_summary: "Passive butt-welded steel plate pair for thermo-mechanical weld distortion validation.".into(),
    };

    let meta = make_metadata(
        "weldment_butt_plate",
        "V-Groove Butt-Weld Plate Pair",
        "welding",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "Twin S355 steel plates + central weld fusion seam exact volume integral",
    );
    (asm, meta)
}

//! EV battery manufacturing station SimReady & PLC-Ready assemblies:
//! - `battery_module_compression_station`: Servo/hydraulic prismatic cell-stack compression press station (PLC-ready).
//! - `battery_fastening_gantry`: Overhead 4-axis XYZ + nutrunner battery pack fastening gantry (PLC-ready).

use super::{
    GAP, add_joint, box_mass, cyl_mass, expose_param, ibeam_mass, lin_motor, make_beveled_housing_part,
    make_chamfered_box_part, make_ibeam_part, make_metadata, make_port, make_signal, make_spindle_nose_part,
    make_stepped_drum_part, make_tslot_table_part, param_range, place_part, resolve_preset_param, rot_motor,
};
use omp_cad::{
    AssemblyAsset, JointKind, PhysicsRole, PlcIoDir, PlcIoProfile, PlcIoType, PortKind, SimReadyMetadata, SizePreset,
};
use std::collections::BTreeMap;

/// Build a parametric Battery Module Stack Compression Station (`battery_module_compression_station`)
/// with welded H-frame press stand, guided upper compression platen (prismatic Z), servo press
/// actuator, prismatic cell-stack nest, safety light-curtain posts, and force/displacement PLC I/O.
pub fn build_battery_module_compression_station(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "platen_width",
            0.55,
            0.30,
            1.00,
            "m",
            "Compression bolster platen width (X)",
            "Kampker et al. (2018) EV battery module assembly engineering",
        ),
        param_range(
            "platen_depth",
            0.40,
            0.22,
            0.75,
            "m",
            "Compression bolster platen depth (Y)",
            "Prismatic Li-ion cell stack compression fixture sizing",
        ),
        param_range(
            "max_force_kn",
            30.0,
            5.0,
            120.0,
            "kN",
            "Rated servo press stack-compression preload force",
            "Cannarella & Arnold (2014), J. Power Sources, Li-ion stack preload 0.05-0.5 MPa",
        ),
        param_range(
            "press_stroke",
            0.28,
            0.12,
            0.55,
            "m",
            "Guided upper platen vertical stroke (Z)",
            "Servo press kinematic stroke sizing",
        ),
    ];

    let pw = resolve_preset_param(&ranges, "platen_width", preset, 0.40, 0.55, 0.80, overrides);
    let pd = resolve_preset_param(&ranges, "platen_depth", preset, 0.30, 0.40, 0.55, overrides);
    let f_kn = resolve_preset_param(&ranges, "max_force_kn", preset, 15.0, 30.0, 65.0, overrides);
    let stroke = resolve_preset_param(&ranges, "press_stroke", preset, 0.20, 0.28, 0.40, overrides);

    let mut asm = AssemblyAsset::new("battery_module_compression_station");

    let base_w = pw + 0.44;
    let base_d = pd + 0.38;
    let base_h = 0.78;

    // 1. Welded heavy steel base stand at z = 0..base_h.
    place_part(
        &mut asm,
        "press_base",
        "H-Frame Press Base Stand",
        make_beveled_housing_part("bcomp_base", "Press Base", "steel_s355", base_w, base_d, base_h, 0.036),
        [0.0, 0.0, 0.5 * base_h],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    expose_param(&mut asm, "platen_width", "bcomp_lower_platen", "sx", pw, "m", 0.30, 1.00);

    // 2. Lower fixed T-slotted bolster plate atop base.
    let bol_h = 0.06;
    let z_bol = base_h + GAP + 0.5 * bol_h;
    let z_bol_top = z_bol + 0.5 * bol_h;
    place_part(
        &mut asm,
        "lower_bolster",
        "Lower Compression Bolster Platen",
        make_tslot_table_part("bcomp_lower_platen", "Lower Platen", "steel_s355", pw, pd, bol_h, 3),
        [0.0, 0.0, z_bol],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    // 3. Left & right H-frame structural I-beam columns flanking bolster.
    let col_w = 0.14;
    let col_d = base_d * 0.78;
    let daylight = stroke + 0.36;
    let col_h = daylight + 0.24;
    let x_col = 0.5 * base_w - 0.5 * col_w;
    let z_col = base_h + GAP + 0.5 * col_h;
    let col_p = make_ibeam_part("bcomp_col", "H-Frame Upright Column", "steel_s355", 'z', col_w, col_d, col_h);
    place_part(
        &mut asm,
        "column_left",
        "Left H-Frame Column",
        col_p.clone(),
        [-x_col, 0.0, z_col],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "column_right",
        "Right H-Frame Column",
        col_p,
        [x_col, 0.0, z_col],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    // 4. Overhead I-beam crown tying columns.
    let crown_h = 0.18;
    let z_crown = base_h + GAP + col_h + GAP + 0.5 * crown_h;
    place_part(
        &mut asm,
        "crown_beam",
        "H-Frame Crown Beam",
        make_ibeam_part("bcomp_crown", "Crown Beam", "steel_s355", 'x', base_w, col_d, crown_h),
        [0.0, 0.0, z_crown],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    // 5. Overhead servo press cylinder mounted atop crown beam.
    let cyl_r = (0.065 * (f_kn / 30.0).powf(0.25)).clamp(0.055, 0.11);
    let cyl_h = stroke + 0.24;
    let z_cyl = z_crown + 0.5 * crown_h + GAP + 0.5 * cyl_h;
    place_part(
        &mut asm,
        "servo_actuator",
        "Ball-Screw Servo Press Actuator",
        make_stepped_drum_part(
            "bcomp_actuator",
            "Servo Press Actuator",
            "motor_housing",
            [0.0, 0.0, 1.0],
            cyl_r,
            cyl_h,
            20,
        ),
        [0.0, 0.0, z_cyl],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    // 6. Guided moving upper compression platen (prismatic Z).
    let up_h = 0.065;
    let z_up = z_bol_top + stroke + 0.12 + 0.5 * up_h;
    place_part(
        &mut asm,
        "upper_platen",
        "Guided Upper Compression Platen",
        make_beveled_housing_part(
            "bcomp_upper_platen",
            "Upper Compression Platen",
            "steel_aisi304",
            pw,
            pd,
            up_h,
            0.010,
        ),
        [0.0, 0.0, z_up],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 7. Front dual light-curtain safety emitter/receiver posts.
    let lc_s = 0.045;
    let lc_h = daylight + 0.10;
    let y_lc = -0.5 * base_d - GAP - 0.5 * lc_s - 0.02;
    let z_lc = base_h + 0.5 * lc_h;
    let lc_p =
        make_chamfered_box_part("bcomp_lc", "Safety Light-Curtain Bar", "safety_yellow", lc_s, lc_s, lc_h, 0.008);
    place_part(
        &mut asm,
        "light_curtain_l",
        "Left Safety Light Curtain",
        lc_p.clone(),
        [-x_col, y_lc, z_lc],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "light_curtain_r",
        "Right Safety Light Curtain",
        lc_p,
        [x_col, y_lc, z_lc],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    // 1 Prismatic Press Joint.
    add_joint(
        &mut asm,
        "j_press_ram",
        "Servo Press Platen Z-Axis",
        JointKind::Prismatic,
        Some("crown_beam"),
        "upper_platen",
        [0.0, 0.0, z_up],
        [0.0, 0.0, 1.0],
        Some([-stroke, 0.0]),
        lin_motor("Force", 0.0),
        "kit:bcomp_press_guide",
    );

    let target_mass_kg = 0.94 * box_mass(base_w, base_d, base_h, "steel_s355")
        + 0.94 * box_mass(pw, pd, bol_h, "steel_s355")
        + 2.0 * ibeam_mass('z', col_w, col_d, col_h, "steel_s355")
        + ibeam_mass('x', base_w, col_d, crown_h, "steel_s355")
        + 0.84 * cyl_mass(cyl_r, cyl_h, "motor_housing")
        + 0.94 * box_mass(pw, pd, up_h, "steel_aisi304")
        + 2.0 * 0.94 * box_mass(lc_s, lc_s, lc_h, "safety_yellow");

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "workpiece_origin",
            PortKind::WorkpieceOrigin,
            [0.0, 0.0, z_bol_top],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            None,
        ),
        make_port(
            "power_inlet",
            PortKind::PowerInlet,
            [0.5 * base_w, 0.25 * base_d, 0.40],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.04),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 2.0,
        cycle_summary: format!(
            "Battery module stack compression cycle (rated {f_kn:.0} kN): verify light-curtain clear -> \
             rapid-approach upper platen -> ramp force to target preload -> hold for end-plate welding/strapping \
             -> verify force/displacement envelope -> retract to home."
        ),
        signals: vec![
            make_signal(
                "BCMP_LC_SAFE",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Front optical safety light curtain clear",
                "light_curtain_l",
                "safe",
            ),
            make_signal(
                "BCMP_CLAMP_CMD",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Start stack compression cycle",
                "j_press_ram",
                "clamp_cmd",
            ),
            make_signal(
                "BCMP_FORCE_CMD_N",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "N",
                f_kn * 500.0,
                "Target compression preload force",
                "j_press_ram",
                "force_cmd",
            ),
            make_signal(
                "BCMP_FORCE_FB_N",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "N",
                0.0,
                "Load-cell measured stack force",
                "j_press_ram",
                "force",
            ),
            make_signal(
                "BCMP_POS_FB_M",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "m",
                0.0,
                "Upper platen linear encoder position",
                "j_press_ram",
                "pos",
            ),
            make_signal(
                "BCMP_AT_FORCE",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Stack force within tolerance band",
                "j_press_ram",
                "at_force",
            ),
            make_signal(
                "BCMP_CYCLE_DONE",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Compression & strapping cycle complete",
                "press_base",
                "done",
            ),
        ],
    };

    let meta = make_metadata(
        "battery_module_compression_station",
        "Battery Module Compression Press Station",
        "battery",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "Welded S355 steel H-frame + servo press actuator + bolster platens volume integral",
    );
    (asm, meta)
}

/// Build a parametric Overhead XYZ Battery Pack Fastening Gantry (`battery_fastening_gantry`)
/// with 4-post gantry frame, X-bridge, Y-carriage, Z-spindle slide, DC electric nutrunner
/// (4 kinematic joints), and torque-angle rundown PLC I/O.
pub fn build_battery_fastening_gantry(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "span_x",
            2.40,
            1.40,
            3.80,
            "m",
            "Gantry longitudinal X fastening span (EV pack length)",
            "EV traction battery pack assembly line envelope",
        ),
        param_range(
            "span_y",
            1.65,
            1.00,
            2.40,
            "m",
            "Gantry transverse Y fastening span (EV pack width)",
            "EV traction battery pack assembly line envelope",
        ),
        param_range(
            "clearance_z",
            1.85,
            1.35,
            2.50,
            "m",
            "Under-bridge clear height above floor",
            "ISO 14738 / overhead assembly gantry clearance",
        ),
        param_range(
            "max_torque_nm",
            45.0,
            5.0,
            150.0,
            "N*m",
            "DC electric nutrunner rated tightening torque",
            "VDI/VDE 2862 Class-A safety-critical fastener rundown",
        ),
    ];

    let sx = resolve_preset_param(&ranges, "span_x", preset, 1.80, 2.40, 3.20, overrides);
    let sy = resolve_preset_param(&ranges, "span_y", preset, 1.30, 1.65, 2.10, overrides);
    let cz = resolve_preset_param(&ranges, "clearance_z", preset, 1.60, 1.85, 2.15, overrides);
    let max_tq = resolve_preset_param(&ranges, "max_torque_nm", preset, 25.0, 45.0, 90.0, overrides);

    let mut asm = AssemblyAsset::new("battery_fastening_gantry");

    let col_s = 0.14;
    let rail_h = 0.16;
    let col_h = cz + 0.25;
    let fw = sx + 0.40;
    let fd = sy + 0.40;
    let px = 0.5 * fw - 0.5 * col_s;
    let py = 0.5 * fd - 0.5 * col_s;

    // 4 vertical steel H-section gantry columns at z = 0..col_h.
    let col_p = make_ibeam_part("bfast_col", "Gantry Steel Column", "steel_s355", 'z', col_s, col_s, col_h);
    for (id, x_s, y_s) in [("col_fl", -1.0, -1.0), ("col_fr", 1.0, -1.0), ("col_rl", -1.0, 1.0), ("col_rr", 1.0, 1.0)] {
        place_part(
            &mut asm,
            id,
            "Gantry Column",
            col_p.clone(),
            [x_s * px, y_s * py, 0.5 * col_h],
            [0.0; 3],
            true,
            PhysicsRole::RigidBody,
        );
    }

    // Left & right longitudinal I-beam X-runway rails atop columns.
    let z_rail = col_h + GAP + 0.5 * rail_h;
    let rail_p = make_ibeam_part("bfast_runway", "X-Axis Runway Beam", "steel_s355", 'x', fw, col_s, rail_h);
    place_part(
        &mut asm,
        "runway_front",
        "Front X Runway Beam",
        rail_p.clone(),
        [0.0, -py, z_rail],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "runway_rear",
        "Rear X Runway Beam",
        rail_p,
        [0.0, py, z_rail],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    expose_param(&mut asm, "span_x", "bfast_runway", "sx", sx, "m", 1.4, 3.8);

    // Moving X-bridge spanning Y atop runways.
    let br_w = 0.18;
    let br_l = fd;
    let br_h = 0.16;
    let z_br = z_rail + 0.5 * rail_h + GAP + 0.5 * br_h;
    place_part(
        &mut asm,
        "bridge_x",
        "Moving X-Axis Gantry Bridge",
        make_ibeam_part("bfast_bridge", "X-Axis Bridge", "al_6061_t6", 'y', br_w, br_l, br_h),
        [0.0, 0.0, z_br],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // Moving Y-carriage riding beneath bridge.
    let yc_w = 0.24;
    let yc_d = 0.24;
    let yc_h = 0.14;
    let z_yc = z_br - 0.5 * br_h - GAP - 0.5 * yc_h;
    place_part(
        &mut asm,
        "carriage_y",
        "Y-Axis Trolley Carriage",
        make_beveled_housing_part("bfast_y_car", "Y Carriage", "al_6061_t6", yc_w, yc_d, yc_h, 0.018),
        [0.0, 0.0, z_yc],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // Z-axis vertical slide mast below Y-carriage.
    let zm_w = 0.10;
    let zm_h = 0.52;
    let z_zm = z_yc - 0.5 * yc_h - GAP - 0.5 * zm_h;
    place_part(
        &mut asm,
        "slide_z",
        "Z-Axis Vertical Quill Slide",
        make_chamfered_box_part("bfast_z_slide", "Z-Axis Slide", "steel_aisi304", zm_w, zm_w, zm_h, 0.014),
        [0.0, 0.0, z_zm],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // DC Electric Nutrunner Spindle below Z-slide.
    let sp_r = 0.036;
    let sp_h = 0.28;
    let z_sp = z_zm - 0.5 * zm_h - GAP - 0.5 * sp_h;
    place_part(
        &mut asm,
        "nutrunner_spindle",
        "DC Torque-Angle Nutrunner Spindle",
        make_spindle_nose_part(
            "bfast_nutrunner",
            "DC Nutrunner Spindle",
            "motor_housing",
            [0.0, 0.0, 1.0],
            sp_r,
            sp_h,
            18,
        ),
        [0.0, 0.0, z_sp],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 4 Kinematic Joints (X, Y, Z prismatic + nutrunner revolute).
    add_joint(
        &mut asm,
        "j_bridge_x",
        "Gantry Bridge X-Axis",
        JointKind::Prismatic,
        Some("runway_front"),
        "bridge_x",
        [0.0, 0.0, z_br],
        [1.0, 0.0, 0.0],
        Some([-0.46 * sx, 0.46 * sx]),
        lin_motor("Position", 0.0),
        "kit:bfast_x",
    );
    add_joint(
        &mut asm,
        "j_carriage_y",
        "Trolley Carriage Y-Axis",
        JointKind::Prismatic,
        Some("bridge_x"),
        "carriage_y",
        [0.0, 0.0, z_yc],
        [0.0, 1.0, 0.0],
        Some([-0.45 * sy, 0.45 * sy]),
        lin_motor("Position", 0.0),
        "kit:bfast_y",
    );
    add_joint(
        &mut asm,
        "j_slide_z",
        "Fastening Quill Z-Axis",
        JointKind::Prismatic,
        Some("carriage_y"),
        "slide_z",
        [0.0, 0.0, z_zm],
        [0.0, 0.0, 1.0],
        Some([-0.45, 0.10]),
        lin_motor("Position", 0.0),
        "kit:bfast_z",
    );
    add_joint(
        &mut asm,
        "j_nutrunner",
        "Nutrunner Spindle Rotation",
        JointKind::Revolute,
        Some("slide_z"),
        "nutrunner_spindle",
        [0.0, 0.0, z_sp],
        [0.0, 0.0, 1.0],
        None,
        rot_motor("Torque", 0.0),
        "kit:bfast_spindle",
    );

    let target_mass_kg = 4.0 * ibeam_mass('z', col_s, col_s, col_h, "steel_s355")
        + 2.0 * ibeam_mass('x', fw, col_s, rail_h, "steel_s355")
        + ibeam_mass('y', br_w, br_l, br_h, "al_6061_t6")
        + 0.94 * box_mass(yc_w, yc_d, yc_h, "al_6061_t6")
        + 0.94 * box_mass(zm_w, zm_w, zm_h, "steel_aisi304")
        + 0.65 * cyl_mass(sp_r, sp_h, "motor_housing");

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "tool_flange",
            PortKind::ToolFlange,
            [0.0, 0.0, z_sp - 0.5 * sp_h],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            Some(0.024),
        ),
        make_port(
            "workpiece_origin",
            PortKind::WorkpieceOrigin,
            [0.0, 0.0, 0.85],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            None,
        ),
        make_port("power_inlet", PortKind::PowerInlet, [-px, py, 0.50], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], Some(0.04)),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 2.0,
        cycle_summary: format!(
            "Battery pack fastening cycle (VDI/VDE 2862 Class-A, rated {max_tq:.0} N*m): position X/Y \
             over bolt coordinate -> feed Z quill -> run DC nutrunner torque-angle rundown -> verify \
             RUNDOWN_OK and log torque/angle to MES -> index to next bolt."
        ),
        signals: vec![
            make_signal(
                "BFST_ESTOP_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Gantry safety E-stop healthy",
                "col_fl",
                "estop_ok",
            ),
            make_signal(
                "BFST_X_CMD_M",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "m",
                0.0,
                "Bridge X coordinate target",
                "j_bridge_x",
                "pos_cmd",
            ),
            make_signal(
                "BFST_Y_CMD_M",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "m",
                0.0,
                "Carriage Y coordinate target",
                "j_carriage_y",
                "pos_cmd",
            ),
            make_signal(
                "BFST_Z_CMD_M",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "m",
                0.0,
                "Quill Z coordinate target",
                "j_slide_z",
                "pos_cmd",
            ),
            make_signal(
                "BFST_RUN_START",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Start DC nutrunner rundown",
                "j_nutrunner",
                "start",
            ),
            make_signal(
                "BFST_TORQUE_NM",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "N*m",
                0.0,
                "Measured rundown torque",
                "j_nutrunner",
                "torque",
            ),
            make_signal(
                "BFST_ANGLE_DEG",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "deg",
                0.0,
                "Measured rundown angle",
                "j_nutrunner",
                "angle_deg",
            ),
            make_signal(
                "BFST_RUNDOWN_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Torque-angle window verified OK",
                "nutrunner_spindle",
                "ok",
            ),
            make_signal(
                "BFST_RUNDOWN_NOK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Fastener cross-thread/strip NOK",
                "nutrunner_spindle",
                "nok",
            ),
        ],
    };

    let meta = make_metadata(
        "battery_fastening_gantry",
        "EV Battery Pack Fastening Gantry",
        "battery",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "4-post steel gantry frame + aluminum bridge + DC nutrunner volume integral",
    );
    (asm, meta)
}

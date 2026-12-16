//! Modular industrial sub-components and automation hardware SimReady assets:
//! - `control_cabinet_din`: Floor-standing DIN-rail control cabinet with hinged door, PLC/VFD/breaker bay (PLC-ready).
//! - `hmi_pedestal`: Ergonomic operator HMI touchscreen floor pedestal with E-stop pod (PLC-ready).
//! - `safety_fence_cell`: Modular perimeter safety fence cell with interlocked access gate (PLC-ready).
//! - `andon_stack_light`: 4-tier LED andon stack light with audible buzzer cap (PLC-ready).
//! - `plc_compact_rack`: IEC 60715 DIN-rail compact PLC CPU & I/O expansion rack (PLC-ready).
//! - `smart_camera_unit`: Industrial smart machine-vision camera with C-mount lens and LED ring (PLC-ready).
//! - `inductive_prox_sensor`: Cylindrical M12/M18/M30 inductive proximity sensor (PLC-ready).
//! - `bolted_pipe_flange`: Parametric raised-face bolted pipe flange pair (`coolant_in`/`coolant_out`).

use super::{
    GAP, add_joint, box_mass, c_channel_x_mass, cyl_mass, expose_param, make_andon_tier_part,
    make_beveled_housing_part, make_c_channel_x_part, make_camera_lens_part, make_domed_cap_part, make_hex_nut_part,
    make_hollow_pipe_part, make_l_bracket_part, make_metadata, make_pipe_flange_part, make_port, make_prox_barrel_part,
    make_ribbed_pedestal_part, make_signal, make_stepped_drum_part, make_window_frame_part, param_range, place_part,
    resolve_preset_param, ribbed_pedestal_mass, window_frame_mass,
};
use omp_cad::{
    AssemblyAsset, JointKind, PhysicsRole, PlcIoDir, PlcIoProfile, PlcIoType, PortKind, SimReadyMetadata, SizePreset,
};
use std::collections::BTreeMap;
use std::f64::consts::TAU;

/// Build a parametric Industrial DIN-Rail Control Cabinet (`control_cabinet_din`) with floor
/// plinth, hollow enclosure walls, hinged front door (revolute Z), IEC 60715 35 mm DIN rails,
/// PLC rack, VFD drive, and main circuit breaker.
pub fn build_control_cabinet_din(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "width",
            0.80,
            0.45,
            1.40,
            "m",
            "Control cabinet width (X)",
            "IEC 62208 / NEMA 12 industrial enclosure dimensions",
        ),
        param_range(
            "depth",
            0.50,
            0.30,
            0.80,
            "m",
            "Control cabinet depth (Y)",
            "IEC 62208 industrial enclosure dimensions",
        ),
        param_range(
            "height",
            1.80,
            0.80,
            2.20,
            "m",
            "Control cabinet total height including plinth (Z)",
            "IEC 62208 / NFPA 79 ergonomics",
        ),
    ];

    let w = resolve_preset_param(&ranges, "width", preset, 0.60, 0.80, 1.20, overrides);
    let d = resolve_preset_param(&ranges, "depth", preset, 0.40, 0.50, 0.60, overrides);
    let h = resolve_preset_param(&ranges, "height", preset, 1.20, 1.80, 2.00, overrides);

    let mut asm = AssemblyAsset::new("control_cabinet_din");

    let wall_t = 0.024;
    let plinth_h = 0.12;
    let body_h = (h - plinth_h - GAP).max(0.55);

    // 1. Floor plinth at z = 0..plinth_h.
    place_part(
        &mut asm,
        "plinth",
        "Cabinet Floor Plinth",
        make_beveled_housing_part("cab_plinth", "Cabinet Plinth", "steel_s355", w, d, plinth_h, 0.015),
        [0.0, 0.0, 0.5 * plinth_h],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    expose_param(&mut asm, "width", "cab_plinth", "sx", w, "m", 0.45, 1.40);

    // 2. Hollow 4-wall cabinet shell (rear backplane, left, right, roof) above plinth.
    let z_body = plinth_h + GAP + 0.5 * body_h;
    let inner_w = w - 2.0 * wall_t - 2.0 * GAP;
    let rear_y = 0.5 * d - 0.5 * wall_t;
    place_part(
        &mut asm,
        "backplane",
        "Rear Wall & Galvanized Backplane",
        make_beveled_housing_part("cab_rear", "Cabinet Backplane", "steel_s355", inner_w, wall_t, body_h, 0.005),
        [0.0, rear_y, z_body],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    let side_p =
        make_beveled_housing_part("cab_side", "Cabinet Side Panel", "sheet_metal_enclosure", wall_t, d, body_h, 0.005);
    place_part(
        &mut asm,
        "wall_left",
        "Left Side Panel",
        side_p.clone(),
        [-0.5 * w + 0.5 * wall_t, 0.0, z_body],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "wall_right",
        "Right Side Panel",
        side_p,
        [0.5 * w - 0.5 * wall_t, 0.0, z_body],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    let roof_t = 0.025;
    let z_roof = plinth_h + GAP + body_h + GAP + 0.5 * roof_t;
    place_part(
        &mut asm,
        "roof_panel",
        "Cabinet Roof Panel",
        make_beveled_housing_part("cab_roof", "Cabinet Roof", "sheet_metal_enclosure", w, d, roof_t, 0.006),
        [0.0, 0.0, z_roof],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    // 3. Hinged front enclosure door (revolute Z along left edge).
    let door_t = 0.024;
    let door_w = w - 0.01;
    let door_h = body_h - 0.01;
    let y_door = -0.5 * d - GAP - 0.5 * door_t;
    place_part(
        &mut asm,
        "front_door",
        "Hinged Viewing Cabinet Door",
        make_beveled_housing_part("cab_door", "Front Door", "polycarbonate", door_w, door_t, door_h, 0.005),
        [0.0, y_door, z_body],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );

    // 4. Upper & lower IEC 60715 35 mm C-channel DIN rails mounted inside backplane.
    let din_w = inner_w * 0.86;
    let din_d = 0.015;
    let din_h = 0.035;
    let y_din = rear_y - 0.5 * wall_t - GAP - 0.5 * din_d;
    let z_din_u = plinth_h + 0.70 * body_h;
    let z_din_l = plinth_h + 0.35 * body_h;
    let din_p =
        make_c_channel_x_part("cab_din", "IEC 60715 35mm DIN Rail", "steel_aisi304", din_w, din_d, din_h, false);
    place_part(
        &mut asm,
        "din_rail_upper",
        "Upper DIN Rail",
        din_p.clone(),
        [0.0, y_din, z_din_u],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "din_rail_lower",
        "Lower DIN Rail",
        din_p,
        [0.0, y_din, z_din_l],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    // 5. Internal PLC rack, VFD inverter, and main circuit breaker mounted on front of DIN rails.
    let mod_d = (0.36 * d).min(0.16);
    let y_mod = y_din - 0.5 * din_d - GAP - 0.5 * mod_d;
    let plc_w = (0.42 * din_w).min(0.32);
    let plc_h = 0.14;
    place_part(
        &mut asm,
        "plc_rack",
        "PLC CPU & I/O Rack",
        make_beveled_housing_part("cab_plc", "PLC Rack", "electronics_bay", plc_w, mod_d, plc_h, 0.010),
        [-0.22 * din_w, y_mod, z_din_u],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    let brk_w = (0.26 * din_w).min(0.18);
    let brk_h = 0.16;
    place_part(
        &mut asm,
        "main_breaker",
        "Main Molded-Case Breaker",
        make_beveled_housing_part("cab_breaker", "Circuit Breaker", "abs", brk_w, mod_d, brk_h, 0.010),
        [0.26 * din_w, y_mod, z_din_u],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    let vfd_w = (0.34 * din_w).min(0.24);
    let vfd_h = 0.24;
    place_part(
        &mut asm,
        "vfd_drive",
        "Variable Frequency Drive (VFD)",
        make_beveled_housing_part("cab_vfd", "VFD Inverter", "electronics_bay", vfd_w, mod_d, vfd_h, 0.012),
        [0.0, y_mod, z_din_l],
        [0.0; 3],
        true,
        PhysicsRole::ThermalSolid,
    );

    add_joint(
        &mut asm,
        "j_door_hinge",
        "Front Door Hinge",
        JointKind::Revolute,
        Some("wall_left"),
        "front_door",
        [-0.5 * door_w, y_door, z_body],
        [0.0, 0.0, 1.0],
        Some([-2.09, 0.0]),
        None,
        "kit:cab_door_hinge",
    );

    let target_mass_kg = 0.94 * box_mass(w, d, plinth_h, "steel_s355")
        + box_mass(inner_w, wall_t, body_h, "steel_s355")
        + 2.0 * box_mass(wall_t, d, body_h, "sheet_metal_enclosure")
        + box_mass(w, d, roof_t, "sheet_metal_enclosure")
        + box_mass(door_w, door_t, door_h, "polycarbonate")
        + 2.0 * c_channel_x_mass(din_w, din_d, din_h, "steel_aisi304")
        + 0.94 * box_mass(plc_w, mod_d, plc_h, "electronics_bay")
        + 0.94 * box_mass(brk_w, mod_d, brk_h, "abs")
        + 0.94 * box_mass(vfd_w, mod_d, vfd_h, "electronics_bay");

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "power_inlet",
            PortKind::PowerInlet,
            [0.0, 0.5 * d, 0.25],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.05),
        ),
        make_port(
            "cable_entry",
            PortKind::CableEntry,
            [0.0, 0.0, z_roof + 0.5 * roof_t],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            Some(0.08),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 10.0,
        cycle_summary: "Control cabinet supervisory monitor: track main power, E-stop safety relay, door \
            interlock switch, and internal VFD thermal rise to control cooling fan."
            .into(),
        signals: vec![
            make_signal(
                "CAB_PWR_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "3-phase main breaker & 24VDC supply OK",
                "main_breaker",
                "pwr_ok",
            ),
            make_signal(
                "CAB_ESTOP_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Master safety relay healthy",
                "plc_rack",
                "estop_ok",
            ),
            make_signal(
                "CAB_DOOR_OPEN",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Enclosure door limit switch",
                "j_door_hinge",
                "open",
            ),
            make_signal(
                "CAB_TEMP_C",
                PlcIoDir::Ai,
                PlcIoType::Real,
                "degC",
                32.0,
                "Cabinet internal air temperature",
                "vfd_drive",
                "temp_c",
            ),
            make_signal(
                "CAB_OVERTEMP",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Thermostat > 50 degC alarm",
                "vfd_drive",
                "overtemp",
            ),
            make_signal(
                "CAB_FAN_RUN",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                1.0,
                "Enclosure ventilation fan command",
                "roof_panel",
                "fan_en",
            ),
        ],
    };

    let meta = make_metadata(
        "control_cabinet_din",
        "DIN-Rail Industrial Control Cabinet",
        "components",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "IEC 62208 steel cabinet walls + galvanized backplane + PLC/VFD hardware volume integral",
    );
    (asm, meta)
}

/// Build a parametric Operator HMI Floor Pedestal (`hmi_pedestal`) with base plate, tubular
/// column, tilted touchscreen bezel, and E-stop pushbutton pod.
pub fn build_hmi_pedestal(preset: SizePreset, overrides: &BTreeMap<String, f64>) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "pedestal_height",
            1.25,
            0.90,
            1.60,
            "m",
            "HMI screen center elevation above floor",
            "ISO 14738 / MIL-STD-1472 standing operator console height",
        ),
        param_range(
            "screen_width",
            0.38,
            0.24,
            0.58,
            "m",
            "Industrial HMI touchscreen enclosure width",
            "Standard 10-21 inch industrial panel bezel sizing",
        ),
    ];

    let ph = resolve_preset_param(&ranges, "pedestal_height", preset, 1.12, 1.25, 1.38, overrides);
    let sw = resolve_preset_param(&ranges, "screen_width", preset, 0.30, 0.38, 0.50, overrides);
    let sh = sw * 0.72;

    let mut asm = AssemblyAsset::new("hmi_pedestal");

    let base_w = 0.44;
    let base_t = 0.022;
    place_part(
        &mut asm,
        "floor_base",
        "Weighted Steel Base Plate",
        make_beveled_housing_part("hmi_base", "HMI Base Plate", "steel_s355", base_w, base_w, base_t, 0.005),
        [0.0, 0.0, 0.5 * base_t],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    let col_r = 0.042;
    let col_h = (ph - 0.5 * sh - base_t - 2.0 * GAP).max(0.50);
    let z_col = base_t + GAP + 0.5 * col_h;
    place_part(
        &mut asm,
        "column_tube",
        "Pedestal Support Column",
        make_stepped_drum_part("hmi_col", "Pedestal Column", "steel_s355", [0.0, 0.0, 1.0], col_r, col_h, 18),
        [0.0, 0.0, z_col],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    let hmi_d = 0.09;
    let z_hmi = base_t + GAP + col_h + GAP + 0.5 * sh;
    place_part(
        &mut asm,
        "hmi_panel",
        "Touchscreen HMI Console Enclosure",
        make_beveled_housing_part("hmi_panel", "HMI Touchscreen Panel", "electronics_bay", sw, hmi_d, sh, 0.015),
        [0.0, 0.0, z_hmi],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    expose_param(&mut asm, "screen_width", "hmi_panel", "sx", sw, "m", 0.24, 0.58);

    // E-stop mushroom pushbutton pod below HMI panel on right side.
    let pod_r = 0.028;
    let pod_l = 0.05;
    place_part(
        &mut asm,
        "estop_button",
        "E-Stop Mushroom Pushbutton",
        make_domed_cap_part("hmi_estop", "E-Stop Button", "led_red", [0.0, -1.0, 0.0], pod_r, pod_l, 18),
        [0.32 * sw, -0.5 * hmi_d - GAP - 0.5 * pod_l, z_hmi - 0.30 * sh],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    let target_mass_kg = 0.96 * box_mass(base_w, base_w, base_t, "steel_s355")
        + 0.84 * cyl_mass(col_r, col_h, "steel_s355")
        + 0.92 * box_mass(sw, hmi_d, sh, "electronics_bay")
        + 0.65 * cyl_mass(pod_r, pod_l, "led_red");

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "cable_entry",
            PortKind::CableEntry,
            [0.0, 0.5 * base_w, base_t],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.032),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 20.0,
        cycle_summary: "Operator HMI interface: relay cycle start/stop/reset, auto/manual mode selector, \
            hardwired E-stop pushbutton, and active alarm banner."
            .into(),
        signals: vec![
            make_signal(
                "HMI_START_PB",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Operator cycle start pushbutton",
                "hmi_panel",
                "start_pb",
            ),
            make_signal(
                "HMI_STOP_PB",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Operator cycle stop pushbutton",
                "hmi_panel",
                "stop_pb",
            ),
            make_signal(
                "HMI_RESET_PB",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Fault acknowledge / reset",
                "hmi_panel",
                "reset_pb",
            ),
            make_signal(
                "HMI_AUTO_MODE",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Auto (1) vs Manual (0) keyswitch",
                "hmi_panel",
                "auto_mode",
            ),
            make_signal(
                "HMI_ESTOP_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Hardwired E-stop mushroom NC contact",
                "estop_button",
                "estop_ok",
            ),
            make_signal(
                "HMI_ALARM_ACT",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Active alarm indicator to HMI",
                "hmi_panel",
                "alarm",
            ),
        ],
    };

    let meta = make_metadata(
        "hmi_pedestal",
        "Operator HMI Floor Pedestal",
        "components",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "Steel base plate + column + panel enclosure volume integral (ISO 14738)",
    );
    (asm, meta)
}

/// Build a parametric Modular Perimeter Safety Fence Cell (`safety_fence_cell`) with corner posts,
/// welded wire-mesh guard panels, and hinged interlocked access gate (ISO 13857 / ISO 14120).
pub fn build_safety_fence_cell(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "cell_width",
            3.00,
            1.50,
            6.00,
            "m",
            "Perimeter cell width (X)",
            "ISO 13857 machinery safety perimeter layout",
        ),
        param_range(
            "cell_depth",
            2.50,
            1.50,
            5.00,
            "m",
            "Perimeter cell depth (Y)",
            "ISO 13857 machinery safety perimeter layout",
        ),
        param_range(
            "fence_height",
            2.00,
            1.40,
            2.50,
            "m",
            "Protective guard panel height (Z)",
            "ISO 13857 Table 2 reach-over barrier height",
        ),
    ];

    let cw = resolve_preset_param(&ranges, "cell_width", preset, 2.20, 3.00, 4.20, overrides);
    let cd = resolve_preset_param(&ranges, "cell_depth", preset, 1.80, 2.50, 3.50, overrides);
    let fh = resolve_preset_param(&ranges, "fence_height", preset, 1.80, 2.00, 2.20, overrides);

    let mut asm = AssemblyAsset::new("safety_fence_cell");

    let post_s = 0.06;
    let pan_t = 0.03;
    let px = 0.5 * cw - 0.5 * post_s;
    let py = 0.5 * cd - 0.5 * post_s;

    // 4 flanged steel corner posts at z = 0..fh.
    let post_p = make_ribbed_pedestal_part("sf_post", "Safety Fence Post", "steel_s355", post_s, post_s, fh);
    for (id, sx, sy) in [("post_fl", -1.0, -1.0), ("post_fr", 1.0, -1.0), ("post_rl", -1.0, 1.0), ("post_rr", 1.0, 1.0)]
    {
        place_part(
            &mut asm,
            id,
            "Corner Steel Post",
            post_p.clone(),
            [sx * px, sy * py, 0.5 * fh],
            [0.0; 3],
            true,
            PhysicsRole::RigidBody,
        );
    }

    // Rear, left, right framed wire-mesh panels cleanly seated between posts.
    let rear_l = (cw - 2.0 * post_s - 2.0 * GAP).max(0.5);
    let side_l = (cd - 2.0 * post_s - 2.0 * GAP).max(0.5);
    let pan_h = fh - 0.14; // Standard 140 mm floor sweep clearance per ISO 13857
    let z_pan = 0.14 + 0.5 * pan_h;
    let frame_w = 0.08;

    place_part(
        &mut asm,
        "panel_rear",
        "Rear Wire-Mesh Guard Panel",
        make_window_frame_part("sf_rear", "Rear Guard Panel", "safety_mesh", 'y', rear_l, pan_t, pan_h, frame_w),
        [0.0, py, z_pan],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    let side_p =
        make_window_frame_part("sf_side", "Side Guard Panel", "safety_mesh", 'x', pan_t, side_l, pan_h, frame_w);
    place_part(
        &mut asm,
        "panel_left",
        "Left Guard Panel",
        side_p.clone(),
        [-px, 0.0, z_pan],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "panel_right",
        "Right Guard Panel",
        side_p,
        [px, 0.0, z_pan],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    // Front fixed left panel + hinged interlocked access gate on right.
    let gate_w = (rear_l * 0.42).clamp(0.75, 1.15);
    let fixed_w = (rear_l - gate_w - 2.0 * GAP).max(0.30);
    let x_fixed = -0.5 * rear_l + 0.5 * fixed_w;
    let x_gate = 0.5 * rear_l - 0.5 * gate_w;
    place_part(
        &mut asm,
        "panel_front_fixed",
        "Front Fixed Guard Panel",
        make_window_frame_part("sf_front_fix", "Front Fixed Panel", "safety_mesh", 'y', fixed_w, pan_t, pan_h, frame_w),
        [x_fixed, -py, z_pan],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    place_part(
        &mut asm,
        "access_gate",
        "Interlocked Safety Access Gate",
        make_window_frame_part("sf_gate", "Safety Access Gate", "safety_yellow", 'y', gate_w, pan_t, pan_h, frame_w),
        [x_gate, -py, z_pan],
        [0.0; 3],
        false,
        PhysicsRole::RigidBody,
    );
    expose_param(&mut asm, "cell_width", "sf_rear", "sx", rear_l, "m", 1.3, 5.8);

    add_joint(
        &mut asm,
        "j_gate_hinge",
        "Access Gate Hinge",
        JointKind::Revolute,
        Some("post_fr"),
        "access_gate",
        [0.5 * rear_l, -py, z_pan],
        [0.0, 0.0, 1.0],
        Some([0.0, 1.92]),
        None,
        "kit:sf_gate_hinge",
    );

    let target_mass_kg = 4.0 * ribbed_pedestal_mass(post_s, post_s, fh, "steel_s355")
        + window_frame_mass('y', rear_l, pan_t, pan_h, frame_w, "safety_mesh")
        + 2.0 * window_frame_mass('x', pan_t, side_l, pan_h, frame_w, "safety_mesh")
        + window_frame_mass('y', fixed_w, pan_t, pan_h, frame_w, "safety_mesh")
        + window_frame_mass('y', gate_w, pan_t, pan_h, frame_w, "safety_yellow");

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "workpiece_origin",
            PortKind::WorkpieceOrigin,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            None,
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 10.0,
        cycle_summary: "Safety guard interlocking (ISO 14119): keep solenoid guard-locking bolt energized \
            until cell motion reaches safe standstill, then allow gate unlock request."
            .into(),
        signals: vec![
            make_signal(
                "FNC_GATE_CLOSED",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "RFID safety gate closed sensor",
                "j_gate_hinge",
                "closed",
            ),
            make_signal(
                "FNC_GATE_LOCKED",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Solenoid guard lock engaged",
                "j_gate_hinge",
                "locked",
            ),
            make_signal(
                "FNC_UNLOCK_CMD",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Gate solenoid unlock command",
                "j_gate_hinge",
                "unlock_cmd",
            ),
            make_signal(
                "FNC_SAFETY_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Dual-channel OSSD safety relay OK",
                "post_fr",
                "safety_ok",
            ),
        ],
    };

    let meta = make_metadata(
        "safety_fence_cell",
        "Modular Safety Fence Perimeter Cell",
        "components",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "Steel fence posts + wire-mesh perimeter panels + gate volume integral (ISO 13857/14120)",
    );
    (asm, meta)
}

/// Build a parametric 4-Tier Industrial Andon Stack Light (`andon_stack_light`) with mounting
/// base flange, pole, 4 color LED tiers (blue, green, amber, red), and buzzer cap.
pub fn build_andon_stack_light(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "pole_height",
            0.30,
            0.10,
            1.00,
            "m",
            "Tubular aluminum mounting pole height",
            "IEC 60073 visual indicator visibility elevation",
        ),
        param_range(
            "lens_diameter",
            0.070,
            0.045,
            0.100,
            "m",
            "Stack light modular tier outer diameter",
            "IEC 60073 industrial beacon sizing",
        ),
    ];

    let pole_h = resolve_preset_param(&ranges, "pole_height", preset, 0.20, 0.30, 0.50, overrides);
    let dia = resolve_preset_param(&ranges, "lens_diameter", preset, 0.056, 0.070, 0.090, overrides);

    let mut asm = AssemblyAsset::new("andon_stack_light");
    let mut mass_est = 0.0;

    let base_r = 0.5 * dia * 1.15;
    let base_h = 0.025;
    place_part(
        &mut asm,
        "mount_flange",
        "Mounting Base Flange",
        make_stepped_drum_part("and_base", "Base Flange", "abs", [0.0, 0.0, 1.0], base_r, base_h, 18),
        [0.0, 0.0, 0.5 * base_h],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.84 * cyl_mass(base_r, base_h, "abs");

    let pole_r = 0.011;
    let z_pole = base_h + GAP + 0.5 * pole_h;
    place_part(
        &mut asm,
        "pole",
        "Aluminum Support Pole",
        make_stepped_drum_part("and_pole", "Support Pole", "al_6061_t6", [0.0, 0.0, 1.0], pole_r, pole_h, 16),
        [0.0, 0.0, z_pole],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.84 * cyl_mass(pole_r, pole_h, "al_6061_t6");
    expose_param(&mut asm, "pole_height", "and_pole", "height", pole_h, "m", 0.10, 1.00);

    let tier_r = 0.5 * dia;
    let tier_h = 0.052;
    let mut z_cur = base_h + GAP + pole_h + GAP;
    for (id, label, mat) in [
        ("tier_blue", "Blue Assist LED Tier", "led_blue"),
        ("tier_green", "Green Running LED Tier", "led_green"),
        ("tier_amber", "Amber Warning LED Tier", "led_amber"),
        ("tier_red", "Red Fault LED Tier", "led_red"),
    ] {
        place_part(
            &mut asm,
            id,
            label,
            make_andon_tier_part(id, label, mat, tier_r, tier_h, 18),
            [0.0, 0.0, z_cur + 0.5 * tier_h],
            [0.0; 3],
            true,
            PhysicsRole::RigidBody,
        );
        mass_est += 0.94 * cyl_mass(tier_r, tier_h, mat);
        z_cur += tier_h + GAP;
    }

    let cap_h = 0.032;
    place_part(
        &mut asm,
        "buzzer_cap",
        "Audible Piezo Buzzer Cap",
        make_domed_cap_part("and_cap", "Buzzer Cap", "abs", [0.0, 0.0, 1.0], tier_r, cap_h, 18),
        [0.0, 0.0, z_cur + 0.5 * cap_h],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.65 * cyl_mass(tier_r, cap_h, "abs");

    let ports = vec![make_port(
        "base_mount",
        PortKind::BaseMount,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        Some(2.0 * base_r),
    )];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 20.0,
        cycle_summary: "IEC 60073 visual/audible status tower: drive Green (normal run), Amber (warning/starved), \
            Red (fault/E-stop), Blue (operator assist), and piezo buzzer DOs."
            .into(),
        signals: vec![
            make_signal(
                "ANDON_RED",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Red fault indicator lamp",
                "tier_red",
                "on",
            ),
            make_signal(
                "ANDON_AMBER",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Amber warning/idle lamp",
                "tier_amber",
                "on",
            ),
            make_signal(
                "ANDON_GREEN",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                1.0,
                "Green normal cycle lamp",
                "tier_green",
                "on",
            ),
            make_signal(
                "ANDON_BLUE",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Blue operator call lamp",
                "tier_blue",
                "on",
            ),
            make_signal(
                "ANDON_BUZZER",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Audible alarm buzzer",
                "buzzer_cap",
                "on",
            ),
        ],
    };

    let meta = make_metadata(
        "andon_stack_light",
        "4-Tier Industrial Andon Stack Light",
        "components",
        ranges,
        ports,
        plc_io,
        mass_est,
        "Polycarbonate modular LED lens tiers + aluminum mounting pole volume integral (IEC 60073)",
    );
    (asm, meta)
}

/// Build a parametric IEC 60715 DIN-Rail Compact PLC & I/O Rack (`plc_compact_rack`).
pub fn build_plc_compact_rack(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![param_range(
        "io_slices",
        4.0,
        1.0,
        12.0,
        "slices",
        "Number of modular DI/DO/AI/AO expansion slices",
        "IEC 61131-2 programmable controller modular I/O rack",
    )];
    let n_slices =
        resolve_preset_param(&ranges, "io_slices", preset, 2.0, 4.0, 8.0, overrides).round().clamp(1.0, 12.0) as usize;

    let mut asm = AssemblyAsset::new("plc_compact_rack");
    let mut mass_est = 0.0;

    let mod_h = 0.11;
    let mod_d = 0.085;
    let psu_w = 0.055;
    let cpu_w = 0.070;
    let sl_w = 0.025;
    let total_w = psu_w + cpu_w + (n_slices as f64) * sl_w + ((n_slices + 1) as f64) * GAP;

    // Rear IEC 60715 C-channel DIN rail strip.
    let rail_d = 0.012;
    let rail_h = 0.035;
    let y_rail = 0.5 * mod_d + GAP + 0.5 * rail_d;
    place_part(
        &mut asm,
        "din_rail",
        "IEC 60715 35mm DIN Rail",
        make_c_channel_x_part("plc_din", "DIN Rail", "steel_aisi304", total_w + 0.04, rail_d, rail_h, false),
        [0.0, y_rail, 0.5 * mod_h],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    mass_est += c_channel_x_mass(total_w + 0.04, rail_d, rail_h, "steel_aisi304");

    let mut x_cur = -0.5 * total_w;
    place_part(
        &mut asm,
        "psu_24v",
        "24VDC Power Supply Module",
        make_beveled_housing_part("plc_psu", "24V PSU", "electronics_bay", psu_w, mod_d, mod_h, 0.005),
        [x_cur + 0.5 * psu_w, 0.0, 0.5 * mod_h],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.94 * box_mass(psu_w, mod_d, mod_h, "electronics_bay");
    x_cur += psu_w + GAP;

    place_part(
        &mut asm,
        "cpu_module",
        "IEC 61131-3 PLC CPU Module",
        make_beveled_housing_part("plc_cpu", "PLC CPU", "electronics_bay", cpu_w, mod_d, mod_h, 0.005),
        [x_cur + 0.5 * cpu_w, 0.0, 0.5 * mod_h],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    mass_est += 0.94 * box_mass(cpu_w, mod_d, mod_h, "electronics_bay");
    x_cur += cpu_w + GAP;

    let slice_p = make_beveled_housing_part("plc_slice", "I/O Expansion Slice", "abs", sl_w, mod_d, mod_h, 0.003);
    for i in 0..n_slices {
        place_part(
            &mut asm,
            &format!("io_slice_{}", i + 1),
            &format!("I/O Slice {}", i + 1),
            slice_p.clone(),
            [x_cur + 0.5 * sl_w, 0.0, 0.5 * mod_h],
            [0.0; 3],
            true,
            PhysicsRole::RigidBody,
        );
        mass_est += 0.94 * box_mass(sl_w, mod_d, mod_h, "abs");
        x_cur += sl_w + GAP;
    }

    let ports = vec![
        make_port(
            "base_mount",
            PortKind::BaseMount,
            [0.0, y_rail + 0.5 * rail_d, 0.5 * mod_h],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            None,
        ),
        make_port(
            "power_inlet",
            PortKind::PowerInlet,
            [-0.5 * total_w + 0.5 * psu_w, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            Some(0.015),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 2.0,
        cycle_summary: format!(
            "Compact PLC controller rack ({n_slices} I/O slices): executes IEC 61131-3 deterministic scan \
             and publishes CPU run, rack diagnostic, heartbeat, and fieldbus health signals."
        ),
        signals: vec![
            make_signal(
                "PLC_CPU_RUN",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "PLC CPU in RUN mode",
                "cpu_module",
                "run",
            ),
            make_signal(
                "PLC_RACK_FAULT",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Backplane I/O slice diagnostic fault",
                "cpu_module",
                "fault",
            ),
            make_signal(
                "PLC_HEARTBEAT",
                PlcIoDir::Ai,
                PlcIoType::Int,
                "",
                0.0,
                "Rolling 16-bit scan heartbeat counter",
                "cpu_module",
                "heartbeat",
            ),
            make_signal(
                "PLC_COMMS_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Industrial Ethernet fieldbus link OK",
                "cpu_module",
                "comms_ok",
            ),
        ],
    };

    let meta = make_metadata(
        "plc_compact_rack",
        "Compact DIN-Rail PLC & I/O Rack",
        "components",
        ranges,
        ports,
        plc_io,
        mass_est,
        "Modular DIN-rail PSU + CPU + I/O slice housing volume integral (IEC 61131-2)",
    );
    (asm, meta)
}

/// Build a parametric Industrial Smart Machine-Vision Camera Unit (`smart_camera_unit`).
pub fn build_smart_camera_unit(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "body_length",
            0.085,
            0.050,
            0.150,
            "m",
            "Camera housing length along optical axis (+X)",
            "EMVA 1288 / industrial C-mount smart camera form factor",
        ),
        param_range(
            "focal_length_mm",
            16.0,
            6.0,
            50.0,
            "mm",
            "C-mount lens nominal focal length",
            "Standard C-mount machine-vision optics",
        ),
    ];
    let bl = resolve_preset_param(&ranges, "body_length", preset, 0.068, 0.085, 0.115, overrides);
    let fl_mm = resolve_preset_param(&ranges, "focal_length_mm", preset, 12.0, 16.0, 25.0, overrides);

    let mut asm = AssemblyAsset::new("smart_camera_unit");
    let bw = 0.055;
    let bh = 0.055;
    let brk_t = 0.010;

    // Mounting L-bracket at z = 0..brk_t.
    place_part(
        &mut asm,
        "mount_bracket",
        "L-Bracket Camera Mount",
        make_l_bracket_part("cam_brk", "Mounting Bracket", "al_6061_t6", 'y', bl * 0.70, bw, brk_t),
        [0.0, 0.0, 0.5 * brk_t],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    // Anodized beveled camera housing above bracket.
    let z_cam = brk_t + GAP + 0.5 * bh;
    place_part(
        &mut asm,
        "camera_body",
        "Anodized Smart Camera Housing",
        make_beveled_housing_part("cam_body", "Camera Body", "electronics_bay", bl, bw, bh, 0.006),
        [0.0, 0.0, z_cam],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    expose_param(&mut asm, "body_length", "cam_body", "sx", bl, "m", 0.05, 0.15);

    // Stepped C-mount lens barrel extending along +X.
    let lens_r = 0.018;
    let lens_l = (0.025 + 0.0007 * fl_mm).clamp(0.028, 0.068);
    let x_lens = 0.5 * bl + GAP + 0.5 * lens_l;
    place_part(
        &mut asm,
        "c_mount_lens",
        "C-Mount Optical Lens Barrel",
        make_camera_lens_part("cam_lens", "C-Mount Lens", "nbk7", [1.0, 0.0, 0.0], lens_r, lens_l, 18),
        [x_lens, 0.0, z_cam],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    let target_mass_kg = 0.56 * box_mass(bl * 0.70, bw, brk_t, "al_6061_t6")
        + 0.92 * box_mass(bl, bw, bh, "electronics_bay")
        + 0.80 * cyl_mass(lens_r, lens_l, "nbk7");

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "sensor_mount",
            PortKind::SensorMount,
            [x_lens + 0.5 * lens_l, 0.0, z_cam],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(2.0 * lens_r),
        ),
        make_port(
            "cable_entry",
            PortKind::CableEntry,
            [-0.5 * bl, 0.0, z_cam],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.012),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 5.0,
        cycle_summary: format!(
            "Smart vision camera ({fl_mm:.0} mm lens): pulse CAM_TRIG -> evaluate feature inspection -> \
             output CAM_PASS / CAM_FAIL digital I/O."
        ),
        signals: vec![
            make_signal(
                "CAM_TRIG",
                PlcIoDir::Do,
                PlcIoType::Bool,
                "",
                0.0,
                "Hardware image capture trigger",
                "camera_body",
                "trigger",
            ),
            make_signal(
                "CAM_READY",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "Camera ready for trigger",
                "camera_body",
                "ready",
            ),
            make_signal(
                "CAM_PASS",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Inspection pass result",
                "camera_body",
                "pass",
            ),
            make_signal(
                "CAM_FAIL",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Inspection fail result",
                "camera_body",
                "fail",
            ),
            make_signal(
                "CAM_EXPOSURE_MS",
                PlcIoDir::Ao,
                PlcIoType::Real,
                "ms",
                2.0,
                "Shutter exposure time setpoint",
                "camera_body",
                "exposure_ms",
            ),
        ],
    };

    let meta = make_metadata(
        "smart_camera_unit",
        "Industrial Smart Vision Camera",
        "components",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "Aluminum bracket + camera housing + optical barrel volume integral",
    );
    (asm, meta)
}

/// Build a parametric Cylindrical Inductive Proximity Sensor (`inductive_prox_sensor`, M12/M18/M30).
pub fn build_inductive_prox_sensor(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "thread_diameter",
            0.018,
            0.008,
            0.036,
            "m",
            "Metric barrel nominal thread diameter (M12=0.012, M18=0.018, M30=0.030)",
            "IEC 60947-5-2 inductive proximity switch sizing",
        ),
        param_range(
            "barrel_length",
            0.065,
            0.035,
            0.110,
            "m",
            "Threaded stainless sensor barrel length",
            "IEC 60947-5-2 cylindrical body length",
        ),
    ];
    let dia = resolve_preset_param(&ranges, "thread_diameter", preset, 0.012, 0.018, 0.030, overrides);
    let len = resolve_preset_param(&ranges, "barrel_length", preset, 0.050, 0.065, 0.080, overrides);

    let mut asm = AssemblyAsset::new("inductive_prox_sensor");
    let r = 0.5 * dia;
    let cap_l = 0.008;
    let conn_l = 0.016;
    let conn_r = (0.006_f64).min(r * 0.85);
    let z_c = r; // Resting cleanly with lowest_z == 0.0

    place_part(
        &mut asm,
        "threaded_barrel",
        "Threaded Stainless Sensor Barrel",
        make_prox_barrel_part("prox_barrel", "Sensor Barrel", "steel_aisi304", [1.0, 0.0, 0.0], r, len, 18),
        [0.0, 0.0, z_c],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    expose_param(&mut asm, "barrel_length", "prox_barrel", "height", len, "m", 0.035, 0.110);

    let x_cap = 0.5 * len + GAP + 0.5 * cap_l;
    place_part(
        &mut asm,
        "sensing_face",
        "Polymer Ferrite-Core Sensing Face",
        make_domed_cap_part("prox_face", "Sensing Face", "led_blue", [1.0, 0.0, 0.0], r * 0.94, cap_l, 16),
        [x_cap, 0.0, z_c],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    let x_conn = -0.5 * len - GAP - 0.5 * conn_l;
    place_part(
        &mut asm,
        "m12_connector",
        "Rear M12 4-Pin Connector",
        make_stepped_drum_part("prox_conn", "M12 Connector", "abs", [1.0, 0.0, 0.0], conn_r, conn_l, 14),
        [x_conn, 0.0, z_c],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );

    let target_mass_kg = 0.78 * cyl_mass(r, len, "steel_aisi304")
        + 0.65 * cyl_mass(r * 0.94, cap_l, "led_blue")
        + 0.84 * cyl_mass(conn_r, conn_l, "abs");

    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], Some(dia)),
        make_port(
            "sensor_mount",
            PortKind::SensorMount,
            [x_cap + 0.5 * cap_l, 0.0, z_c],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(dia),
        ),
        make_port(
            "cable_entry",
            PortKind::CableEntry,
            [x_conn - 0.5 * conn_l, 0.0, z_c],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(0.012),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 2.0,
        cycle_summary: format!(
            "IEC 60947-5-2 M{:.0} inductive proximity switch: outputs PNP 24VDC TARGET_DETECTED DI when \
             ferrous target enters nominal sensing range.",
            dia * 1000.0
        ),
        signals: vec![
            make_signal(
                "PROX_DETECTED",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                0.0,
                "Ferrous target detected (PNP NO)",
                "sensing_face",
                "detected",
            ),
            make_signal(
                "PROX_HEALTH_OK",
                PlcIoDir::Di,
                PlcIoType::Bool,
                "",
                1.0,
                "IO-Link / wire-break sensor healthy",
                "threaded_barrel",
                "health",
            ),
        ],
    };

    let meta = make_metadata(
        "inductive_prox_sensor",
        "Cylindrical Inductive Proximity Sensor",
        "components",
        ranges,
        ports,
        plc_io,
        target_mass_kg,
        "IEC 60947-5-2 stainless barrel + polymer sensing cap volume integral",
    );
    (asm, meta)
}

/// Build a parametric Raised-Face Bolted Pipe Flange Pair (`bolted_pipe_flange`) with companion
/// flanges, elastomeric gasket, pipe stubs, circumferential hex bolt heads, and `coolant_in` /
/// `coolant_out` mating ports.
pub fn build_bolted_pipe_flange(
    preset: SizePreset,
    overrides: &BTreeMap<String, f64>,
) -> (AssemblyAsset, SimReadyMetadata) {
    let ranges = vec![
        param_range(
            "pipe_od",
            0.089,
            0.033,
            0.273,
            "m",
            "Nominal pipe outside diameter (DN50..DN250)",
            "ASME B16.5 / Shigley's Mechanical Engineering Design flange proportions",
        ),
        param_range(
            "bolt_count",
            8.0,
            4.0,
            12.0,
            "bolts",
            "Number of circumferential flange stud bolts",
            "ASME B16.5 Class 150/300 bolt circle geometry",
        ),
    ];

    let pipe_od = resolve_preset_param(&ranges, "pipe_od", preset, 0.060, 0.089, 0.168, overrides);
    let n_bolts =
        resolve_preset_param(&ranges, "bolt_count", preset, 4.0, 8.0, 8.0, overrides).round().clamp(4.0, 12.0) as usize;

    let mut asm = AssemblyAsset::new("bolted_pipe_flange");
    let mut mass_est = 0.0;

    let r_pipe = 0.5 * pipe_od;
    let r_flange = (r_pipe * 2.15).max(r_pipe + 0.042);
    let f_t = (0.016 + 0.09 * pipe_od).clamp(0.018, 0.036);
    let g_t = 0.004;
    let stub_l = (pipe_od * 1.15).clamp(0.06, 0.18);
    let z_c = r_flange; // Lowest edge of flange rests cleanly at z = 0.0

    // Central annular elastomeric gasket ring with pipe bore.
    let r_bore = (r_pipe * 0.80).max(0.010);
    let r_gasket = r_flange * 0.82;
    place_part(
        &mut asm,
        "gasket",
        "Elastomeric Ring Gasket",
        make_hollow_pipe_part(
            "flg_gasket",
            "Flange Gasket",
            "natural_rubber_mr",
            [1.0, 0.0, 0.0],
            r_bore,
            r_gasket,
            g_t,
            24,
        ),
        [0.0, 0.0, z_c],
        [0.0; 3],
        true,
        PhysicsRole::RigidBody,
    );
    mass_est += cyl_mass(r_gasket, g_t, "natural_rubber_mr") - cyl_mass(r_bore, g_t, "natural_rubber_mr");

    // Left & right raised-face hollow companion flanges (raised faces oriented toward gasket).
    let x_flg = 0.5 * g_t + GAP + 0.5 * f_t;
    let flg_l = make_pipe_flange_part(
        "flg_disk_l",
        "Left Raised-Face Flange",
        "steel_aisi304",
        [1.0, 0.0, 0.0],
        r_bore,
        r_flange,
        f_t,
        true,
        24,
    );
    let flg_r = make_pipe_flange_part(
        "flg_disk_r",
        "Right Raised-Face Flange",
        "steel_aisi304",
        [1.0, 0.0, 0.0],
        r_bore,
        r_flange,
        f_t,
        false,
        24,
    );
    place_part(
        &mut asm,
        "flange_left",
        "Left Companion Flange",
        flg_l,
        [-x_flg, 0.0, z_c],
        [0.0; 3],
        true,
        PhysicsRole::FeSolid,
    );
    place_part(
        &mut asm,
        "flange_right",
        "Right Companion Flange",
        flg_r,
        [x_flg, 0.0, z_c],
        [0.0; 3],
        false,
        PhysicsRole::FeSolid,
    );
    mass_est += 2.0 * 0.88 * (cyl_mass(r_flange, f_t, "steel_aisi304") - cyl_mass(r_bore, f_t, "steel_aisi304"));
    expose_param(&mut asm, "pipe_od", "flg_stub", "radius", r_pipe, "m", 0.0165, 0.1365);

    // Hollow pipe weld-neck stubs extending outward from each flange.
    let x_stub = x_flg + 0.5 * f_t + GAP + 0.5 * stub_l;
    let stub_p = make_hollow_pipe_part(
        "flg_stub",
        "Pipe Weld-Neck Stub",
        "steel_aisi304",
        [1.0, 0.0, 0.0],
        r_bore,
        r_pipe,
        stub_l,
        22,
    );
    place_part(
        &mut asm,
        "pipe_stub_in",
        "Inlet Pipe Stub",
        stub_p.clone(),
        [-x_stub, 0.0, z_c],
        [0.0; 3],
        true,
        PhysicsRole::FeSolid,
    );
    place_part(
        &mut asm,
        "pipe_stub_out",
        "Outlet Pipe Stub",
        stub_p,
        [x_stub, 0.0, z_c],
        [0.0; 3],
        false,
        PhysicsRole::FeSolid,
    );
    mass_est += 2.0 * (cyl_mass(r_pipe, stub_l, "steel_aisi304") - cyl_mass(r_bore, stub_l, "steel_aisi304"));

    // Circumferential hex bolt heads / nuts seated cleanly on outer flange faces along bolt circle.
    let r_bc = 0.5 * (r_pipe + r_flange) + 0.008;
    let bolt_r = (0.006 + 0.04 * pipe_od).clamp(0.007, 0.016);
    let nut_h = bolt_r * 1.4;
    let x_nut = x_flg + 0.5 * f_t + GAP + 0.5 * nut_h;
    let nut_p = make_hex_nut_part("flg_nut", "Flange Stud Hex Nut", "steel_s355", [1.0, 0.0, 0.0], bolt_r, nut_h);
    for i in 0..n_bolts {
        let th = (i as f64) * TAU / (n_bolts as f64);
        let yb = r_bc * th.cos();
        let zb = z_c + r_bc * th.sin();
        place_part(
            &mut asm,
            &format!("bolt_l_{}", i + 1),
            &format!("Bolt Head L{}", i + 1),
            nut_p.clone(),
            [-x_nut, yb, zb],
            [0.0; 3],
            true,
            PhysicsRole::RigidBody,
        );
        place_part(
            &mut asm,
            &format!("bolt_r_{}", i + 1),
            &format!("Bolt Nut R{}", i + 1),
            nut_p.clone(),
            [x_nut, yb, zb],
            [0.0; 3],
            false,
            PhysicsRole::RigidBody,
        );
        mass_est += 2.0 * 0.827 * cyl_mass(bolt_r, nut_h, "steel_s355");
    }

    add_joint(
        &mut asm,
        "j_flange_clamp",
        "Bolted Flange Clamping Joint",
        JointKind::Fixed,
        Some("flange_left"),
        "flange_right",
        [0.0, 0.0, z_c],
        [1.0, 0.0, 0.0],
        None,
        None,
        "kit:flange_bolted_joint",
    );
    add_joint(
        &mut asm,
        "j_stub_out",
        "Outlet Pipe Weld",
        JointKind::Fixed,
        Some("flange_right"),
        "pipe_stub_out",
        [x_flg + 0.5 * f_t, 0.0, z_c],
        [1.0, 0.0, 0.0],
        None,
        None,
        "kit:flange_weld_out",
    );

    let x_end = x_stub + 0.5 * stub_l;
    let ports = vec![
        make_port("base_mount", PortKind::BaseMount, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], None),
        make_port(
            "coolant_in",
            PortKind::CoolantIn,
            [-x_end, 0.0, z_c],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(pipe_od),
        ),
        make_port(
            "coolant_out",
            PortKind::CoolantOut,
            [x_end, 0.0, z_c],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some(pipe_od),
        ),
    ];

    let plc_io = PlcIoProfile {
        plc_ready: false,
        scan_ms: 0.0,
        signals: Vec::new(),
        cycle_summary: "Passive raised-face bolted companion pipe flange pair for fluid/coolant manifolds and FEA bolt-preload studies.".into(),
    };

    let meta = make_metadata(
        "bolted_pipe_flange",
        "Raised-Face Bolted Pipe Flange Pair",
        "components",
        ranges,
        ports,
        plc_io,
        mass_est,
        "Stainless companion flanges + pipe stubs + stud hardware volume integral (ASME B16.5 proportions)",
    );
    (asm, meta)
}

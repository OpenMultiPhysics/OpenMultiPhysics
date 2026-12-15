#![allow(unused_imports)]
use super::*;
use omp_core::geom::asset_kit::{build_kit_asset, connect_assembly_ports};
use omp_core::geom::fabkit::{FabKitMergeOpts, has_fabkit_assets, merge_fabkit_into_project};
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};
use omp_core::plc::{IoBinding, IoDir, PlcType, bind_plc_io_profile, parse_io_map_param};
use omp_cad::{SizePreset, Transform3D};
use std::collections::BTreeMap;

/// PLC-driven 6-zone motor-driven roller (MDR) zero-pressure accumulation conveyor mated flush to
/// an inline machine-vision inspection tunnel.
///
/// Loads the downloaded FabKit OpenUSD SimReady hierarchies (`mdr_accumulation_conveyor` +
/// `vision_inspection_tunnel`, CC BY 4.0) via `merge_fabkit_into_project` and wires `LinePLC`
/// directly to the real FabKit `ProductBox_01/02/03` (9.72 kg each), all 6 `ZoneCard_01..06_RollerDrive`
/// motors, and `Vis_RejectPusher` (1.24 kg, Pris Y `[0, 0.505]`), with an offline fallback to the
/// parametric CAD kit + synthetic rollers/pallet when the FabKit cache is absent.
///
/// Analytic checks (CEMA 402 / ISO 13849-1 / IEC 61131-3):
/// - 6-zone MDR conveyor (`zone_count = 6`, `zone_length = 0.60 m`, total length `3.60 m`,
///   roller radius `r = 0.025 m`) mated flush at outfeed (`x = 1.80 m`) to
///   `vision_inspection_tunnel` (`pos = [2.61, -0.177, 0.0]`, `X = [1.80, 3.42] m`, reject pusher
///   at `X = 3.22 m`). Static pre-baked boxes inside the tunnel are removed so the live MDR totes
///   convey cleanly through the vision hood without collision.
/// - Target product conveying speed `v = 0.60 m/s` requires MDR angular velocity
///   `omega = v / r = 0.60 / 0.025 = 24.0 rad/s` (229.18 rpm).
/// - PLC scan period `T_scan = 5 ms` (`scan_ms = 5.0`), `safety_gate = true`, with `TON` arrival
///   debounce (`PT = 50 ms`) and genuine per-zone photo-eye occupancy (`mdr_PE_Z1..Z6`) plus
///   zero-pressure downstream clearance gating (`x_lead - x_trail >= 0.58 m`).
/// - Case 0 (Normal good-part ZPA flow, `defect_en = 0, fault_en = 0`): `safety_ok = 1.0`
///   throughout `0..4.0 s`; lead tote `Mdr_ProductBox_01` conveys from `X = 1.225 m` into and
///   through `Vis_VisionInspectionTunnel` (`dx = 2.10 m -> X = 3.325 m`) while `Vis_RejectPusher`
///   remains retracted (`0.0 m`).
/// - Case 1 (Vision defect reject, `defect_en = 1, fault_en = 0`): vision tunnel flags the lead
///   tote at `X = 2.55 m`; when it arrives directly in front of the pusher (`X = 3.22 m`,
///   `pallet_x >= 1.98 m`), `LinePLC` halts `Mdr_ProductBox_01` and strokes `Vis_RejectPusher`
///   `+0.25 m` (`0.50 m/s` for `0.50 s`) while trailing totes accumulate upstream with zero pressure.
/// - Case 2 (Timed PE2 stuck-high & E-stop fault at `t = 1.50 s`, `fault_en = 1`): within 1 PLC
///   scan (`t <= 1.505 s`), `LinePLC | safety_ok` drops `1.0 -> 0.0`, `safety_gate` zeroes all MDR
///   zone rollers and product drives, arresting the totes safely at `dx_stop = 0.60 * 1.50 = 0.90 m`
///   and keeping `Vis_RejectPusher` retracted (`0.0 m`).
pub fn build() -> Project {
    let mut b = B::new(
        "PLC 6-zone MDR accumulation conveyor & vision tunnel (cases)",
        "Six-zone motor-driven roller (MDR) zero-pressure accumulation conveyor \
         (`mdr_accumulation_conveyor`, 6 zones × 0.60 m = 3.60 m, 50 mm OD rollers) mated flush \
         to an inline `vision_inspection_tunnel` (X = [1.80, 3.42] m, reject pusher at X = 3.22 m). \
         When the local FabKit OpenUSD SimReady cache is present, both articulated rigid-body \
         hierarchies are merged with static placeholder boxes cleared from the vision tunnel so \
         the live `ProductBox_01..03` totes (9.72 kg each) convey cleanly from the MDR zones \
         through the inspection hood under `LinePLC` (IEC 61131-3 ST, `scan_ms = 5 ms`, \
         `safety_gate = true`, `TON` 50 ms photoeye debounce, per-zone `PE_Z1..Z6` occupancy, and \
         downstream ZPA clearance gating). Three parametric cases compare Case 0 (nominal good-part \
         flow through the vision tunnel with pusher retracted), Case 1 (defective lead tote \
         detected in the vision hood and rejected at X = 3.22 m by `Vis_RejectPusher` +0.25 m \
         while upstream totes accumulate cleanly), and Case 2 (timed PE2 stuck-high + E-stop trip \
         at t = 1.50 s). Analytic checks: roller speed omega = v/r = 0.60/0.025 = 24.0 rad/s; \
         Case 0 passes X = 1.225 -> 3.325 m (`dx = 2.10 m`, pusher = 0.0 m); Case 1 stops the \
         defective tote at X = 3.22 m and strokes `Vis_RejectPusher` +0.25 m; Case 2 halts all \
         zones within 1 scan (<= 5 ms) at dx_stop = 0.90 m.",
    );

    b.note(
        40.0,
        -40.0,
        "Top: IEC 61131-3 LinePLC (ST + TON debounce + safety_gate) with Case 0 normal ZPA vs Case 1 t=1.5 s fault. Bottom: FabKit 6-zone MDR rollers, 3 ProductBox totes, and Vision Tunnel RejectPusher.",
    );

    // ------------------------------------------------------------------ 1. Extract Kit PLC I/O Profiles & Merge FabKit OpenUSD Hierarchies
    let mut mdr_ov = BTreeMap::new();
    mdr_ov.insert("zone_count".into(), 6.0);
    mdr_ov.insert("lane_width".into(), 0.60);
    mdr_ov.insert("conveying_height".into(), 0.85);
    mdr_ov.insert("zone_length".into(), 0.60);

    let mut vis_ov = BTreeMap::new();
    vis_ov.insert("lane_width".into(), 0.60);
    vis_ov.insert("conveying_height".into(), 0.85);
    vis_ov.insert("tunnel_length".into(), 0.75);

    let mdr_pair = build_kit_asset(
        "mdr_accumulation_conveyor",
        SizePreset::Default,
        &mdr_ov,
        Transform3D::from_translation([1.80, 0.0, 0.0]),
    );
    let vis_pair = build_kit_asset(
        "vision_inspection_tunnel",
        SizePreset::Default,
        &vis_ov,
        Transform3D::identity(),
    );

    let mut mdr_plc_profile = None;
    let mut vis_plc_profile = None;
    let mut fallback_asms = Vec::new();
    if let (Ok((mdr_asm, mdr_meta)), Ok((mut vis_asm, vis_meta))) = (mdr_pair, vis_pair) {
        let _ = connect_assembly_ports(
            &mdr_asm,
            &mdr_meta,
            "conveyor_out",
            &mut vis_asm,
            &vis_meta,
            "conveyor_in",
        );
        mdr_plc_profile = Some(mdr_meta.plc_io);
        vis_plc_profile = Some(vis_meta.plc_io);
        fallback_asms.push(mdr_asm);
        fallback_asms.push(vis_asm);
    }

    let (mdr_fk, vis_fk) = if has_fabkit_assets(&["mdr_accumulation_conveyor", "vision_inspection_tunnel"]) {
        (
            merge_fabkit_into_project(
                &mut b.p,
                "mdr_accumulation_conveyor",
                &FabKitMergeOpts {
                    prefix: "Mdr_".into(),
                    pos: [0.0, 0.0, 0.0],
                    rot_deg: [0.0; 3],
                    canvas_origin: [80.0, 280.0],
                    fix_root: Some(true),
                    collide_bodies: Vec::new(),
                    disable_unconnected_aux_bodies: true,
                },
            ),
            // Align vision tunnel belt centerline (local y = +0.1775) flush with MDR outfeed (x = +1.80, y = 0.0006).
            merge_fabkit_into_project(
                &mut b.p,
                "vision_inspection_tunnel",
                &FabKitMergeOpts {
                    prefix: "Vis_".into(),
                    pos: [2.61, -0.177, 0.0],
                    rot_deg: [0.0; 3],
                    canvas_origin: [80.0, 620.0],
                    fix_root: Some(true),
                    collide_bodies: Vec::new(),
                    disable_unconnected_aux_bodies: true,
                },
            ),
        )
    } else {
        (None, None)
    };

    // ------------------------------------------------------------------ 2. Chrono 3D Conveyor Zones, Product Totes & Reject Pusher
    let using_fabkit = if let (Some(mdr), Some(vis)) = (mdr_fk, vis_fk) {
        // Convert all 6 real FabKit zone roller drives to Speed mode and give clean Zone1..6Motor names.
        for zn in 1..=6 {
            let jname = format!("ZoneCard_0{zn}_RollerDrive");
            if let Some(jid) = mdr.set_motor(&mut b.p, &jname, "Speed", FnSpec::Const { v: 0.0 }) {
                b.p.rename(jid, &format!("Zone{zn}Motor"));
            }
        }

        // Wire real FabKit ProductBox_01/02/03 (9.72 kg each) as passive prismatic guides + PLC zone drives (guide="Free").
        // Stage all three totes -0.32 m so ProductBox_01 starts at X = 1.225 m (Zone 5/6) and conveys
        // cleanly into and through Vis_VisionInspectionTunnel (X = [1.80, 3.42] m) to the reject pusher
        // station at X = 3.22 m (dx = +2.00 m).
        let mdr_base = mdr.body("MdrAccumulationConveyor");
        let infeed_shift_x = -0.32;
        for (idx, (bname, drv_name, x_ui)) in [
            ("ProductBox_01", "PalletDrive", 760.0_f32),
            ("ProductBox_02", "Box2Drive", 940.0_f32),
            ("ProductBox_03", "Box3Drive", 1120.0_f32),
        ]
        .iter()
        .enumerate()
        {
            if let Some(box_id) = mdr.body(bname)
                && let Some(mut bp) = mdr.body_pos(&b.p, bname)
            {
                bp[0] += infeed_shift_x;
                b.p.set(box_id, "pos", Value::Vec3(bp));
            }
            if let Some(jid) = mdr.set_joint_passive(&mut b.p, bname)
                && let Some((mut jp, _)) = mdr.joint_pos_axis(&b.p, bname)
            {
                jp[0] += infeed_shift_x;
                b.p.set(jid, "pos", Value::Vec3(jp));
            }
            if let (Some(base_id), Some(box_id), Some((pos, axis))) =
                (mdr_base, mdr.body(bname), mdr.joint_pos_axis(&b.p, bname))
            {
                let drv = b.add(
                    "motor_lin",
                    drv_name,
                    *x_ui,
                    110.0,
                    &[
                        ("mode", ch("Speed")),
                        ("guide", ch("Free")),
                        ("loc_mode", ch("Absolute")),
                        ("pos", v3(pos[0], pos[1], pos[2])),
                        ("axis_mode", ch("Absolute")),
                        ("axis", v3(axis[0], axis[1], axis[2])),
                        ("fn", fc(0.0)),
                    ],
                );
                b.con(drv, "slider", box_id, "frame");
                b.con(drv, "guide", base_id, "frame");
                let _ = idx;
            }
        }

        // Remove the 4 frozen pre-baked placeholder boxes inside Vis_VisionInspectionTunnel so
        // Mdr_ProductBox_01..03 convey cleanly through the tunnel without overlapping static boxes.
        for static_box in ["DefectPack", "ProductBox_01", "ProductBox_02", "RejectPack"] {
            if let Some(jid) = vis.joint(static_box) {
                b.p.remove(jid);
            }
            if let Some(bid) = vis.body(static_box) {
                b.p.remove(bid);
            }
        }

        // Spin vision tunnel conveyor drums in sync with conveying flow.
        vis.set_motor(&mut b.p, "HeadDrum", "Speed", FnSpec::Const { v: 13.3 });
        vis.set_motor(&mut b.p, "TailDrum", "Speed", FnSpec::Const { v: 13.3 });

        // Wire real FabKit Vision Tunnel RejectPusher (1.24 kg, Pris Y [0, 0.505]) + lock unused tunnel joints.
        vis.set_joint_passive(&mut b.p, "RejectPusher");
        if let (Some(vis_base), Some(pusher), Some((pos, axis))) = (
            vis.body("VisionInspectionTunnel"),
            vis.body("RejectPusher"),
            vis.joint_pos_axis(&b.p, "RejectPusher"),
        ) {
            let pusher_act = b.add(
                "motor_lin",
                "RejectPusherDrive",
                1300.0,
                110.0,
                &[
                    ("mode", ch("Speed")),
                    ("guide", ch("Free")),
                    ("loc_mode", ch("Absolute")),
                    ("pos", v3(pos[0], pos[1], pos[2])),
                    ("axis_mode", ch("Absolute")),
                    ("axis", v3(axis[0], axis[1], axis[2])),
                    ("fn", fc(0.0)),
                ],
            );
            b.con(pusher_act, "slider", pusher, "frame");
            b.con(pusher_act, "guide", vis_base, "frame");
        }
        for j in ["Belt", "HoodAccessDoor"] {
            vis.lock_joint(&mut b.p, j);
        }
        true
    } else {
        // Offline fallback when the FabKit cache is absent.
        for asm in fallback_asms {
            b.p.assemblies.push(asm);
        }
        let frame = b.add("ground", "ConveyorFrame", 80.0, 360.0, &[]);

        let roller_r = 0.025;
        let roller_geom = b.add_geom(cyl_asset("MdrRoller", [0.0, -0.30, 0.0], [0.0, 0.30, 0.0], roller_r));
        let zone_x = [0.30, 0.90, 1.50];
        for (idx, &xz) in zone_x.iter().enumerate() {
            let zn = idx + 1;
            let x_ui = 300.0 + (idx as f32) * 260.0;
            let roller = b.add(
                "body",
                &format!("RollerZ{zn}"),
                x_ui + 120.0,
                260.0,
                &[("mass", n(1.5)), ("pos", v3(xz, 0.0, 0.825))],
            );
            b.bind_geom(roller, roller_geom);

            let mot = b.add(
                "motor_rot",
                &format!("Zone{zn}Motor"),
                x_ui,
                260.0,
                &[
                    ("mode", ch("Speed")),
                    ("guide", ch("Revolute")),
                    ("pos", v3(xz, 0.0, 0.825)),
                    ("axis", v3(0.0, 1.0, 0.0)),
                    ("fn", fc(0.0)),
                ],
            );
            b.con(mot, "rotor", roller, "frame");
            b.con(mot, "stator", frame, "frame");
        }

        let pallet = b.add(
            "body",
            "Pallet",
            560.0,
            460.0,
            &[("mass", n(5.0)), ("pos", v3(0.0, 0.0, 0.90))],
        );
        b.set_geom(pallet, box_asset("Pallet", [0.0; 3], [0.38, 0.42, 0.10], [0.0; 3]));

        let pallet_drive = b.add(
            "motor_lin",
            "PalletDrive",
            300.0,
            460.0,
            &[
                ("mode", ch("Speed")),
                ("guide", ch("Prismatic")),
                ("pos", v3(0.0, 0.0, 0.90)),
                ("axis", v3(1.0, 0.0, 0.0)),
                ("fn", fc(0.0)),
            ],
        );
        b.con(pallet_drive, "slider", pallet, "frame");
        b.con(pallet_drive, "guide", frame, "frame");
        false
    };

    // ------------------------------------------------------------------ 3. Case-Controlled Fault & Vision Defect Signals
    b.add(
        "ctl_math",
        "EstopCircuit",
        100.0,
        80.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt("if(ge(t, 1.5), 1.0 - fault_en, 1.0)")),
        ],
    );
    b.add(
        "ctl_math",
        "Pe2StuckFault",
        100.0,
        160.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt("if(ge(t, 1.5), fault_en, 0.0)")),
        ],
    );
    b.add(
        "ctl_math",
        "VisionDefectSignal",
        100.0,
        240.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt("defect_en")),
        ],
    );

    // ------------------------------------------------------------------ 4. IEC 61131-3 PLC Controller (`LinePLC`)
    let st_program = r#"
PROGRAM MdrZpaLine
VAR
    t_pe_deb : TON;
    t_jam_mon : TON;
    x1 : REAL;
    x2 : REAL;
    x3 : REAL;
    z1_occ : BOOL;
    z2_occ : BOOL;
    z3_occ : BOOL;
    z4_occ : BOOL;
    z5_occ : BOOL;
    z6_occ : BOOL;
    in_vision : BOOL;
    at_pusher : BOOL;
    defect_latched : BOOL;
END_VAR

(* World longitudinal centers of the 3 live totes (infeed_shift_x = -0.32 m) *)
x1 := 1.225 + pallet_x;
x2 := 0.625 + box2_x;
x3 := 0.025 + box3_x;

(* Genuine per-zone photo-eye occupancy across the 6 × 0.60 m MDR zones [-1.80, +1.80] m *)
z1_occ := (x3 >= -1.80) AND (x3 < -1.20);
z2_occ := (x3 >= -1.20) AND (x3 < -0.60);
z3_occ := ((x3 >= -0.60) AND (x3 < 0.00)) OR ((x2 >= -0.60) AND (x2 < 0.00));
z4_occ := ((x3 >= 0.00) AND (x3 < 0.60)) OR ((x2 >= 0.00) AND (x2 < 0.60));
z5_occ := ((x3 >= 0.60) AND (x3 < 1.20)) OR ((x2 >= 0.60) AND (x2 < 1.20)) OR ((x1 >= 0.60) AND (x1 < 1.20));
z6_occ := ((x3 >= 1.20) AND (x3 < 1.85)) OR ((x2 >= 1.20) AND (x2 < 1.85)) OR ((x1 >= 1.20) AND (x1 < 1.85));

mdr_PE_Z1 := z1_occ;
mdr_PE_Z3 := z3_occ;
mdr_PE_Z4 := z4_occ;
mdr_PE_Z5 := z5_occ;
mdr_PE_Z6 := z6_occ;

(* Vision camera inspection zone (X in [2.30, 2.80]) and reject pusher station (X >= 3.20) *)
in_vision := (x1 >= 2.30) AND (x1 <= 2.80);
at_pusher := x1 >= 3.20;
IF in_vision AND defect_flag THEN
    defect_latched := TRUE;
END_IF;

(* Debounce photoeye arrival and monitor PE2 stuck-high fault *)
t_pe_deb(IN := pallet_x >= 0.02, PT := T#50ms);
t_jam_mon(IN := mdr_PE_Z2, PT := T#100ms);

(* Immediate 1-scan safety interlock: trip on E-stop open OR PE2 stuck-high fault *)
safety_ok := mdr_CONV_ESTOP_OK AND NOT mdr_PE_Z2;

IF safety_ok THEN
    (* Zero-pressure accumulation: each zone runs while occupied and downstream clear *)
    mdr_MDR_Z1_RUN := z1_occ;
    mdr_MDR_Z2_RUN := z2_occ;
    mdr_MDR_Z3_RUN := z3_occ;
    mdr_MDR_Z4_RUN := z4_occ AND (NOT z5_occ OR (x2 - x3 >= 0.55));
    mdr_MDR_Z5_RUN := z5_occ AND (NOT z6_occ OR (x1 - x2 >= 0.55));
    mdr_MDR_Z6_RUN := z6_occ AND (x1 < 3.20 OR NOT defect_latched);

    (* Reject pusher fires ONLY in defect case when defective tote is directly at X = 3.22 m *)
    vis_VIS_ACQ_TRIG := defect_latched AND at_pusher AND (pusher_y < 0.25);

    (* Lead tote advances through vision tunnel; stops at X = 3.22 m if defective, else exits to X = 3.33 m *)
    IF defect_latched AND at_pusher THEN
        pallet_v_cmd := 0.0;
    ELSIF x1 < 3.33 THEN
        pallet_v_cmd := 0.60;
    ELSE
        pallet_v_cmd := 0.0;
    END_IF;

    (* Trailing totes obey zero-pressure accumulation spacing (hold >= 0.58 m gap behind upstream tote) *)
    IF ((x1 - x2) >= 0.58) AND (x2 < 2.65) THEN
        box2_v_cmd := 0.60;
    ELSE
        box2_v_cmd := 0.0;
    END_IF;

    IF ((x2 - x3) >= 0.58) AND (x3 < 2.05) THEN
        box3_v_cmd := 0.60;
    ELSE
        box3_v_cmd := 0.0;
    END_IF;
ELSE
    mdr_MDR_Z1_RUN := FALSE;
    mdr_MDR_Z2_RUN := FALSE;
    mdr_MDR_Z3_RUN := FALSE;
    mdr_MDR_Z4_RUN := FALSE;
    mdr_MDR_Z5_RUN := FALSE;
    mdr_MDR_Z6_RUN := FALSE;
    vis_VIS_ACQ_TRIG := FALSE;
    pallet_v_cmd := 0.0;
    box2_v_cmd := 0.0;
    box3_v_cmd := 0.0;
END_IF;
END_PROGRAM
"#;

    let plc_id = b.add(
        "ctl_plc",
        "LinePLC",
        420.0,
        110.0,
        &[
            ("lang", ch("Structured Text (ST)")),
            ("program", txt(st_program)),
            ("scan_ms", n(5.0)),
            ("watchdog_ms", n(25.0)),
            ("safety_gate", yes()),
            ("emit_io_channels", yes()),
        ],
    );

    // Auto-populate PLC I/O tags from SimReady kit profiles, then wire live model components.
    if let Some(plc_comp) = b.p.comp_mut(plc_id) {
        if let Some(ref prof) = mdr_plc_profile {
            bind_plc_io_profile(plc_comp, prof, "mdr");
        }
        if let Some(ref prof) = vis_plc_profile {
            bind_plc_io_profile(plc_comp, prof, "vis");
        }
        let mut bindings = parse_io_map_param(plc_comp).unwrap_or_default();
        for bind in &mut bindings {
            // Clear CAD-part placeholders so standalone kit tags validate cleanly, then bind live physics.
            bind.target_component.clear();
            bind.target_channel.clear();
            match bind.tag.as_str() {
                "mdr_CONV_ESTOP_OK" => {
                    bind.target_component = "EstopCircuit".into();
                    bind.target_channel = "out".into();
                    bind.default_val = 1.0;
                }
                "mdr_PE_Z2" => {
                    bind.target_component = "Pe2StuckFault".into();
                    bind.target_channel = "out".into();
                    bind.default_val = 0.0;
                }
                "mdr_PE_Z1" | "mdr_PE_Z3" | "mdr_PE_Z4" | "mdr_PE_Z5" | "mdr_PE_Z6" => {
                    // Computed live from tote world X positions in ST -> mark DO so scan does not overwrite.
                    bind.dir = IoDir::Do;
                    bind.default_val = 0.0;
                }
                "mdr_MDR_Z1_RUN" => {
                    bind.target_component = "Zone1Motor".into();
                    bind.target_channel = "fn".into();
                    bind.scale = 24.0; // 0.60 m/s / 0.025 m roller radius = 24.0 rad/s
                    bind.default_val = 0.0;
                }
                "mdr_MDR_Z2_RUN" => {
                    bind.target_component = "Zone2Motor".into();
                    bind.target_channel = "fn".into();
                    bind.scale = 24.0;
                    bind.default_val = 0.0;
                }
                "mdr_MDR_Z3_RUN" => {
                    bind.target_component = "Zone3Motor".into();
                    bind.target_channel = "fn".into();
                    bind.scale = 24.0;
                    bind.default_val = 0.0;
                }
                "mdr_MDR_Z4_RUN" if using_fabkit => {
                    bind.target_component = "Zone4Motor".into();
                    bind.target_channel = "fn".into();
                    bind.scale = 24.0;
                    bind.default_val = 0.0;
                }
                "mdr_MDR_Z5_RUN" if using_fabkit => {
                    bind.target_component = "Zone5Motor".into();
                    bind.target_channel = "fn".into();
                    bind.scale = 24.0;
                    bind.default_val = 0.0;
                }
                "mdr_MDR_Z6_RUN" if using_fabkit => {
                    bind.target_component = "Zone6Motor".into();
                    bind.target_channel = "fn".into();
                    bind.scale = 24.0;
                    bind.default_val = 0.0;
                }
                "vis_VIS_ACQ_TRIG" if using_fabkit => {
                    bind.target_component = "RejectPusherDrive".into();
                    bind.target_channel = "fn".into();
                    bind.scale = 0.50; // 0.50 m/s -> 0.25 m reject stroke into defective tote at X = 3.22 m
                    bind.default_val = 0.0;
                }
                _ => {}
            }
        }
        bindings.push(IoBinding {
            tag: "pallet_x".into(),
            dir: IoDir::Ai,
            data_type: PlcType::Real,
            unit: "m".into(),
            default_val: 0.0,
            description: "Lead carrier tote longitudinal displacement along conveyor".into(),
            target_component: if using_fabkit { "PalletDrive".into() } else { "Pallet".into() },
            target_channel: if using_fabkit { "position".into() } else { "position x".into() },
            scale: 1.0,
            offset: 0.0,
            threshold: 0.5,
        });
        for (tag, comp, ch_name, desc) in [
            ("box2_x", "Box2Drive", "position", "ProductBox_02 longitudinal displacement"),
            ("box3_x", "Box3Drive", "position", "ProductBox_03 longitudinal displacement"),
            ("pusher_y", "RejectPusherDrive", "position", "Vision tunnel reject pusher stroke"),
        ] {
            bindings.push(IoBinding {
                tag: tag.into(),
                dir: IoDir::Ai,
                data_type: PlcType::Real,
                unit: "m".into(),
                default_val: 0.0,
                description: desc.into(),
                target_component: if using_fabkit { comp.into() } else { String::new() },
                target_channel: if using_fabkit { ch_name.into() } else { String::new() },
                scale: 1.0,
                offset: 0.0,
                threshold: 0.5,
            });
        }
        bindings.push(IoBinding {
            tag: "defect_flag".into(),
            dir: IoDir::Di,
            data_type: PlcType::Bool,
            unit: String::new(),
            default_val: 0.0,
            description: "Vision camera defect detection flag for lead tote".into(),
            target_component: "VisionDefectSignal".into(),
            target_channel: "out".into(),
            scale: 1.0,
            offset: 0.0,
            threshold: 0.5,
        });
        bindings.push(IoBinding {
            tag: "pallet_v_cmd".into(),
            dir: IoDir::Ao,
            data_type: PlcType::Real,
            unit: "m/s".into(),
            default_val: 0.0,
            description: "Lead product tote longitudinal velocity command".into(),
            target_component: "PalletDrive".into(),
            target_channel: "fn".into(),
            scale: 1.0,
            offset: 0.0,
            threshold: 0.5,
        });
        for (tag, comp, desc) in [
            ("box2_v_cmd", "Box2Drive", "Zone 5 ProductBox_02 ZPA velocity command"),
            ("box3_v_cmd", "Box3Drive", "Zone 4 ProductBox_03 ZPA velocity command"),
        ] {
            bindings.push(IoBinding {
                tag: tag.into(),
                dir: IoDir::Ao,
                data_type: PlcType::Real,
                unit: "m/s".into(),
                default_val: 0.0,
                description: desc.into(),
                target_component: if using_fabkit { comp.into() } else { String::new() },
                target_channel: if using_fabkit { "fn".into() } else { String::new() },
                scale: 1.0,
                offset: 0.0,
                threshold: 0.5,
            });
        }
        if let Ok(json_str) = serde_json::to_string_pretty(&bindings) {
            plc_comp.params.insert("io_map".into(), Value::Text(json_str));
        }
        // Keep scan_ms at 5.0 ms (vis profile uses 2.0 ms minimum otherwise).
        plc_comp.params.insert("scan_ms".into(), Value::Num(5.0));
    }

    b.p.cases.cases = vec![
        Case { name: "Normal good-part ZPA flow through vision tunnel".into(), active: true },
        Case { name: "Vision defect reject at pusher station (X = 3.22 m)".into(), active: true },
        Case { name: "Timed PE2 stuck-high & E-stop fault (t=1.5 s)".into(), active: true },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "defect_en".into(),
            unit: "-".into(),
            description: "vision inspection defect flag on lead tote (0 = pass, 1 = reject at X = 3.22 m)".into(),
            values: vec![0.0, 1.0, 0.0],
        },
        CaseParam {
            name: "fault_en".into(),
            unit: "-".into(),
            description: "fault injection enable at t = 1.5 s (0 = normal, 1 = PE2 stuck-high + E-stop trip)".into(),
            values: vec![0.0, 0.0, 1.0],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 4.0;
    s.dt = 5e-3;
    s.out_dt = 2e-2;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}

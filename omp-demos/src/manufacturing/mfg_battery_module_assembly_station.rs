use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};
use omp_core::geom::asset_kit::build_kit_asset;
use omp_core::geom::fabkit::{FabKitMergeOpts, has_fabkit_assets, merge_fabkit_into_project};
use omp_core::plc::{IoBinding, IoDir, PlcType, bind_plc_io_profile, parse_io_map_param};
use omp_cad::{SizePreset, Transform3D};
use std::collections::BTreeMap;

/// Module end plate on the tie rod: a square plate with the rod's clearance hole and a domed cap nut on top.
/// Body frame at the rod end; the plate lies 6 mm below it.
fn end_plate_asset() -> GeometryAsset {
    let bx = |z0: f64, z1: f64, w: f64, turn: f64| GeomOp::Box {
        center: pv3([0.0, 0.0, 0.5 * (z0 + z1)]),
        size: pv3([w / 3f64.sqrt(), w, z1 - z0]),
        rot_deg: pv3([0.0, 0.0, turn]),
    };
    let square = |z0: f64, z1: f64, w: f64| GeomOp::Box {
        center: pv3([0.0, 0.0, 0.5 * (z0 + z1)]),
        size: pv3([w, w, z1 - z0]),
        rot_deg: pv3([0.0; 3]),
    };
    let mut ops = vec![
        ("End plate", Union, square(-0.006, 0.0, 0.048)),
        ("Rod hole", Subtract, square(-0.008, 0.0, 0.0102)),
    ];
    for turn in [0.0, 60.0, 120.0] {
        ops.push(("Cap nut", Union, bx(0.0, 0.008, 0.017, turn)));
    }
    let crown = GeomOp::Cylinder { a: pv3([0.0, 0.0, 0.008]), b: pv3([0.0, 0.0, 0.011]), radius: pnum(0.0065) };
    ops.push(("Crown", Union, crown));
    cad_csg("EndPlate", ops)
}

/// EV battery module compression & multi-spindle fastening station combining FabKit OpenUSD
/// SimReady hierarchies (`module_compression_end_plate_station` +
/// `battery_pack_multi_spindle_fastening_gantry`, CC BY 4.0) with a compression-then-fasten
/// IEC 61131-3 PLC interlock (`StationPLC`) and a 3D Hex8 FE tie-rod `bolt_pretension` clamping
/// stack verified against the VDI 2230 / Shigley bolted-joint diagram.
///
/// When the FabKit cache is present, `StationPLC` directly drives the real FabKit `Comp_PressPlate`
/// (6.05 kg, Pris X `[0, 0.11 m]`) against `CellStack` (`k = 1.50 MN/m`), plunges `HeadZDrive`
/// (`Gantry_HeadZ`, Pris Z `[-0.254, 0]`, PLC speed command stopped by the head position feedback at -0.24 m), and interlocks all 4 multi-spindle nutrunners (`Gantry_SpindleA_01/02`,
/// `Gantry_SpindleB_01/02`). Falls back cleanly to parametric CAD kits + synthetic press/spindle
/// when the FabKit cache is absent.
///
/// The sequence is time-compressed (an 80 ms dwell and about 0.5 s in all, where a station takes tens of seconds).
/// The bolted joint clamps the metal end frame of the module (the path `ModuleFrameStack`, `k_c = 4 k_b`), not the
/// soft cell stack (`CellStack`, 1.50 MN/m), which the press loads separately; the load factor 0.2 holds for such a
/// stiff clamped path only.
///
/// Analytic checks (Cannarella & Arnold 2014; VDI 2230 / VDI/VDE 2862):
/// 1. Cell-stack servo compression press (`PressActuator` driving `Comp_PressPlate` against
///    `CellStack`, `k_stack = 1.50 MN/m`, target preload `F_comp = 18.0 kN`):
///    - Equilibrium stack compression `delta_stack = F_comp / k_stack = 18000 / 1.5e6 = 12.0 mm`
///      (well within FabKit `PressPlate` `[0, 110 mm]` travel).
///    - `StationPLC` (`scan_ms = 5 ms`) verifies light curtain clear (`cmp_BCMP_LC_SAFE = 1`),
///      applies `18.0 kN`, holds `TON` dwell (`PT = 80 ms`) once `press_disp >= 10 mm`, plunges the head
///      (`fst_headz_plunge`, -2.0 m/s until `fst_headz_pos <= -0.24 m`), and then
///      enables `NutrunnerMotor` (`35.0 N*m` Class-A torque rundown on `Gantry_SpindleA_01`) and
///      companion gantry spindles (`SpindleA_02`, `SpindleB_01/02`).
/// 2. Bolted module end-plate tie-rod joint diagram (`TieBoltLower` + `TieBoltUpper` Hex8 FE,
///    `10 x 10 mm`, `A_b = 1.0e-4 m^2`, `L_b = 0.100 m`, `E = 210 GPa` -> `k_b = 210.0 MN/m`;
///    clamped frame stack `k_c = 4 * k_b = 840.0 MN/m` -> `Phi = k_b / (k_b + k_c) = 0.200`):
///    - Bolt pretension `F_0 = T / (K d) = 35 / (0.175 * 0.010) = 20.0 kN` (nutrunner torque `T = 35 N*m`,
///      nut factor `K = 0.175`, `d = 10 mm`; derived when the model is built, because `bolt_pretension`
///      is not a PLC-drivable target) ramps over `0.22..0.32 s` (after the compression permit and the
///      PLC-driven head plunge) and locks at `t_lock = 0.34 s`.
///    - EOL cell swelling tension `F_ext = 10.0 kN` (fixed external load, not derived from the stack) ramps over `0.38..0.48 s`:
///      * Final tie-rod tension: `F_b = F_0 + Phi * F_ext = 20.0 + 0.20 * 10.0 = 22.0 kN`.
///      * Residual module clamp force: `F_c = F_0 - (1 - Phi) * F_ext = 20.0 - 0.80 * 10.0 = 12.0 kN`.
///      * Joint separation load: `F_sep = F_0 / (1 - Phi) = 25.0 kN` (safety factor `2.50`).
pub fn build() -> Project {
    let mut b = B::new(
        "EV battery module compression & fastening station - PLC interlock & bolt joint",
        "Which load does an end-plate tie rod see once a module is pressed and its cells swell? A PLC \
         presses the cell stack, tightens the bolts and then adds the swelling force; the plots give the bolt \
         tension and the residual clamp force. The sequence is time-compressed (80 ms dwell, about 0.5 s in all). \
         The pretensioned joint clamps the metal end frame (stiffness k_c), not the soft cell stack. \
         EV battery module stack compression and multi-spindle fastening station \
         (`module_compression_end_plate_station` + `battery_pack_multi_spindle_fastening_gantry` \
         FabKit OpenUSD SimReady hierarchies; offline fallback: parametric kits) combining an \
         IEC 61131-3 compression-then-fasten PLC interlock (`StationPLC`, ST + `TON` dwell timer, \
         `scan_ms = 5 ms`, auto-populated via `bind_plc_io_profile`) with a 3D Hex8 FE tie-rod \
         `bolt_pretension` clamping stack. Top lane: `StationPLC` verifies safety light curtain \
         clear, commands `PressActuator` to drive `Comp_PressPlate` (6.05 kg) against `CellStack` \
         (`k_stack = 1.50 MN/m`) at F_comp = 18.0 kN (equilibrium deflection 12.0 mm), waits \
         80 ms at target compression, plunges `Gantry_HeadZ` (PLC speed command, -0.24 m, \
         closed on the measured head position), and once the head is down releases \
         `NutrunnerMotor` (35 N·m VDI/VDE 2862 Class-A tightening torque on `Gantry_SpindleA_01`) \
         along with `SpindleA_02`, `SpindleB_01`, and `SpindleB_02`. Bottom lane: M10 Grade 10.9 \
         module tie-rod (`TieBoltLower`/`TieBoltUpper`, A_b = 1.0e-4 m², L_b = 0.100 m, \
         E = 210 GPa, k_b = 210 MN/m) preloaded to F_0 = T/(K·d) = 35/(0.175·0.010) = 20.0 kN (`TieBoltPreload`, computed from the \
         nutrunner torque when the model is built, ramped 0.22–0.32 s, locked at \
         t = 0.34 s) clamping `ModuleFrameStack` (k_c = 4·k_b = 840 MN/m, Φ = 0.200) under \
         F_ext = 10.0 kN EOL cell-swelling load (fixed external input, 0.38–0.48 s). Analytic checks (VDI 2230 joint \
         diagram): bolt tension rises to F_b = F_0 + Φ·F_ext = 22.0 kN, residual clamp force \
         settles to F_c = F_0 − (1 − Φ)·F_ext = 12.0 kN (> 0, separation load 25.0 kN, SF = 2.50), \
         and stack compression equals 12.0 mm. The surrounding compression station frame and \
         multi-spindle fastening gantry operate as synchronized kinematic scenery alongside the \
         3D FE bolted joint.",
    );

    b.note(
        40.0,
        -40.0,
        "Top: StationPLC compression-then-fasten interlock (18 kN Comp_PressPlate -> 80 ms TON hold -> 35 N·m Gantry spindles). Middle: Hex8 FE tie-rod bolt_pretension joint diagram (F_b = 22 kN, F_c = 12 kN). Bottom: FabKit station hierarchies.",
    );

    // ------------------------------------------------------------------ 1. Extract Kit PLC Profiles & Merge FabKit OpenUSD Hierarchies
    let comp_pair = build_kit_asset(
        "battery_module_compression_station",
        SizePreset::Default,
        &BTreeMap::new(),
        Transform3D::from_translation([0.0, 0.80, 0.0]),
    );
    let gantry_pair = build_kit_asset(
        "battery_fastening_gantry",
        SizePreset::Default,
        &BTreeMap::new(),
        Transform3D::from_translation([1.85, 0.80, 0.0]),
    );

    let mut comp_plc_profile = None;
    let mut gantry_plc_profile = None;
    let mut fallback_asms = Vec::new();
    if let Ok((asm, meta)) = comp_pair {
        comp_plc_profile = Some(meta.plc_io);
        fallback_asms.push(asm);
    }
    if let Ok((asm, meta)) = gantry_pair {
        gantry_plc_profile = Some(meta.plc_io);
        fallback_asms.push(asm);
    }

    let (comp_fk, gantry_fk) = if has_fabkit_assets(&[
        "module_compression_end_plate_station",
        "battery_pack_multi_spindle_fastening_gantry",
    ]) {
        (
            merge_fabkit_into_project(
                &mut b.p,
                "module_compression_end_plate_station",
                &FabKitMergeOpts {
                    prefix: "Comp_".into(),
                    pos: [0.0, 0.85, 0.0],
                    rot_deg: [0.0; 3],
                    canvas_origin: [80.0, 720.0],
                    fix_root: Some(true),
                    collide_bodies: Vec::new(),
                    disable_unconnected_aux_bodies: true,
                },
            ),
            merge_fabkit_into_project(
                &mut b.p,
                "battery_pack_multi_spindle_fastening_gantry",
                &FabKitMergeOpts {
                    prefix: "Gantry_".into(),
                    pos: [3.10, 0.85, 0.0],
                    rot_deg: [0.0; 3],
                    canvas_origin: [80.0, 1060.0],
                    fix_root: Some(true),
                    collide_bodies: Vec::new(),
                    disable_unconnected_aux_bodies: true,
                },
            ),
        )
    } else {
        (None, None)
    };

    // ------------------------------------------------------------------ 2. Servo Compression Press & Multi-Spindle Fastening Head
    let using_fabkit = if let (Some(comp), Some(gantry)) = (comp_fk, gantry_fk) {
        // Compression station: lift LiftConveyor (+0.22 m) to bring ModuleCarrier (Z=[0.80,0.95] ->
        // [1.02, 1.17]) into the PressPlate compression window (Z=[1.059, 1.231]), and pre-position
        // PressPlate (+0.086 m along X) so its face starts flush against ModuleCarrier (X = -0.350).
        comp.set_motor(
            &mut b.p,
            "LiftConveyor",
            "Position",
            FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.05, y1: 0.22 },
        );
        if let Some(pp) = comp.body("PressPlate")
            && let Some(c) = b.p.comp_mut(pp)
            && let Some(Value::Vec3(p)) = c.params.get_mut("pos")
        {
            p[0] += 0.086;
        }
        if let Some(ppj) = comp.joint("PressPlate")
            && let Some(c) = b.p.comp_mut(ppj)
            && let Some(Value::Vec3(p)) = c.params.get_mut("pos")
        {
            p[0] += 0.086;
        }
        // Wire real FabKit PressPlate (6.05 kg, Pris X) to PLC Force press + CellStack spring.
        comp.set_joint_passive(&mut b.p, "PressPlate");
        for j in [
            "InfeedBelts",
            "OutfeedBelts",
            "ServiceDoor",
            "LiftBelts",
            "LocatePlate",
            "ModuleCarrier",
            "Stopper",
            "NutrunnerSlide",
            "NutrunnerSpindle_01",
            "NutrunnerSpindle_02",
            "ScaraArm1",
            "ScaraArm2",
            "ScaraQuill",
            "ScaraFlange",
            "GripperJaw",
        ] {
            comp.lock_joint(&mut b.p, j);
        }

        if let (Some(comp_base), Some(press_plate), Some((p_pos, p_axis))) = (
            comp.body("ModuleCompressionEndPlateStation"),
            comp.body("PressPlate"),
            comp.joint_pos_axis(&b.p, "PressPlate"),
        ) {
            let press_act = b.add(
                "motor_lin",
                "PressActuator",
                260.0,
                150.0,
                &[
                    ("mode", ch("Force")),
                    ("guide", ch("Free")),
                    ("loc_mode", ch("Absolute")),
                    ("pos", v3(p_pos[0], p_pos[1], p_pos[2])),
                    ("axis_mode", ch("Absolute")),
                    ("axis", v3(p_axis[0], p_axis[1], p_axis[2])),
                    ("fn", fc(0.0)),
                ],
            );
            b.con(press_act, "slider", press_plate, "frame");
            b.con(press_act, "guide", comp_base, "frame");

            // CellStack spring-damper along +PressPlate axis: equilibrium deflection = 18 kN / 1.50 MN/m = 12.0 mm.
            // Damping c = 1.2e4 N*s/m yields zeta = 2.0 for the 6.05 kg FabKit PressPlate (tau = 8 ms, zero overshoot).
            let pb = [
                p_pos[0] + 0.20 * p_axis[0],
                p_pos[1] + 0.20 * p_axis[1],
                p_pos[2] + 0.20 * p_axis[2],
            ];
            let cell_stack = b.add(
                "tsda",
                "CellStack",
                660.0,
                150.0,
                &[
                    ("pt_mode", ch("Absolute")),
                    ("pa", v3(p_pos[0], p_pos[1], p_pos[2])),
                    ("pb", v3(pb[0], pb[1], pb[2])),
                    ("k", n(1.50e6)),
                    ("c", n(1.20e4)),
                    ("l0", n(0.20)),
                ],
            );
            b.con(cell_stack, "A", press_plate, "frame");
            b.con(cell_stack, "B", comp_base, "frame");
        }

        // Fastening gantry: the PLC plunges HeadZ (speed command, stopped by the position feedback
        // at -0.24 m within [-0.254, 0]) once the compression permit is given, so all 4
        // nutrunner sockets (Z=[0.895,0.995] -> [0.645,0.745]) descend onto Gantry_PackCarrier
        // (Z_max=0.644) and the FE tie-rod bolt head under SpindleA_01. Drive SpindleA_01 with
        // 35 N*m Torque + ThreadResistance, and interlock companion spindles SpindleA_02,
        // SpindleB_01, SpindleB_02 on the head being down.
        if let Some(jid) = gantry.set_motor(&mut b.p, "HeadZ", "Speed", FnSpec::Const { v: 0.0 }) {
            b.p.rename(jid, "HeadZDrive");
        }
        gantry.set_joint_passive(&mut b.p, "SpindleA_01");
        for (sp, drv_name) in [
            ("SpindleA_02", "SpindleA2Drive"),
            ("SpindleB_01", "SpindleB1Drive"),
            ("SpindleB_02", "SpindleB2Drive"),
        ] {
            if let Some(jid) = gantry.set_motor(&mut b.p, sp, "Speed", FnSpec::Const { v: 0.0 }) {
                b.p.rename(jid, drv_name);
            }
        }
        for j in [
            "LeadRoller",
            "PackCarrier",
            "EChainXBend",
            "EChainXBendTop",
            "GantryX",
            "ServiceDoor",
            "LiftPlate",
            "Stopper",
            "EChainYBend",
            "EChainYBendTop",
            "GantryY",
            "EChainZBend",
            "EChainZBendTop",
            "PitchSlideA",
            "PitchSlideB",
        ] {
            gantry.lock_joint(&mut b.p, j);
        }

        if let (Some(pitch_a), Some(sp_a1), Some((s_pos, s_axis))) = (
            gantry.body("PitchSlideA"),
            gantry.body("SpindleA_01"),
            gantry.joint_pos_axis(&b.p, "SpindleA_01"),
        ) {
            let nutrunner = b.add(
                "motor_rot",
                "NutrunnerMotor",
                260.0,
                260.0,
                &[
                    ("mode", ch("Torque")),
                    ("guide", ch("Free")),
                    ("loc_mode", ch("Absolute")),
                    ("pos", v3(s_pos[0], s_pos[1], s_pos[2])),
                    ("axis_mode", ch("Absolute")),
                    ("axis", v3(s_axis[0], s_axis[1], s_axis[2])),
                    ("fn", fc(0.0)),
                ],
            );
            b.con(nutrunner, "rotor", sp_a1, "frame");
            b.con(nutrunner, "stator", pitch_a, "frame");

            let thread_drag = b.add(
                "rsda",
                "ThreadResistance",
                660.0,
                260.0,
                &[
                    ("loc_mode", ch("Absolute")),
                    ("pos", v3(s_pos[0], s_pos[1], s_pos[2])),
                    ("axis", v3(s_axis[0], s_axis[1], s_axis[2])),
                    ("k", n(20.0)),
                    ("c", n(8.0)),
                    ("angle0", n(0.0)),
                ],
            );
            b.con(thread_drag, "A", sp_a1, "frame");
            b.con(thread_drag, "B", pitch_a, "frame");
        }
        true
    } else {
        // Offline fallback when the FabKit cache is absent.
        for asm in fallback_asms {
            b.p.assemblies.push(asm);
        }

        let press_frame = b.add("ground", "PressFrame", 80.0, 200.0, &[]);

        let platen = b.add(
            "body",
            "PressPlaten",
            460.0,
            150.0,
            &[("mass", n(35.0)), ("pos", v3(0.0, 0.40, 0.20))],
        );
        b.set_geom(
            platen,
            GeometryAsset {
                name: "PressPlaten".into(),
                dim: GeomDim::D3,
                features: vec![
                    geom_union(GeomOp::Box {
                        center: pv3([0.0, 0.0, 0.0]),
                        size: pv3([0.35, 0.28, 0.05]),
                        rot_deg: pv3([0.0; 3]),
                    }),
                    geom_union(GeomOp::Cylinder {
                        a: pv3([0.0, 0.0, 0.025]),
                        b: pv3([0.0, 0.0, 0.11]),
                        radius: ParamNum::Num(0.048),
                    }),
                ],
                ..Default::default()
            },
        );
        if let Some(c) = b.p.comp_mut(platen) {
            c.material = Some("steel_aisi304".into());
        }

        let press_act = b.add(
            "motor_lin",
            "PressActuator",
            260.0,
            150.0,
            &[
                ("mode", ch("Force")),
                ("guide", ch("Prismatic")),
                ("pos", v3(0.0, 0.40, 0.20)),
                ("axis", v3(0.0, 0.0, -1.0)),
                ("fn", fc(0.0)),
            ],
        );
        b.con(press_act, "slider", platen, "frame");
        b.con(press_act, "guide", press_frame, "frame");

        let cell_stack = b.add(
            "tsda",
            "CellStack",
            660.0,
            150.0,
            &[
                ("pt_mode", ch("Absolute")),
                ("pa", v3(0.0, 0.40, 0.20)),
                ("pb", v3(0.0, 0.40, 0.0)),
                ("k", n(1.50e6)),
                ("c", n(1.50e4)),
                ("l0", n(0.20)),
            ],
        );
        b.con(cell_stack, "A", platen, "frame");
        b.con(cell_stack, "B", press_frame, "frame");

        let spindle = b.add(
            "body",
            "NutrunnerSpindle",
            460.0,
            260.0,
            &[("mass", n(2.0)), ("pos", v3(0.30, 0.40, 0.25))],
        );
        b.set_geom(
            spindle,
            GeometryAsset {
                name: "NutrunnerSpindle".into(),
                dim: GeomDim::D3,
                features: vec![
                    geom_union(GeomOp::Cylinder {
                        a: pv3([0.0, 0.0, -0.02]),
                        b: pv3([0.0, 0.0, 0.09]),
                        radius: ParamNum::Num(0.032),
                    }),
                    geom_union(GeomOp::Cone {
                        a: pv3([0.0, 0.0, -0.02]),
                        b: pv3([0.0, 0.0, -0.06]),
                        ra: ParamNum::Num(0.028),
                        rb: ParamNum::Num(0.016),
                    }),
                    geom_union(GeomOp::Cylinder {
                        a: pv3([0.0, 0.0, -0.06]),
                        b: pv3([0.0, 0.0, -0.09]),
                        radius: ParamNum::Num(0.014),
                    }),
                ],
                ..Default::default()
            },
        );
        if let Some(c) = b.p.comp_mut(spindle) {
            c.material = Some("motor_housing".into());
        }

        let nutrunner = b.add(
            "motor_rot",
            "NutrunnerMotor",
            260.0,
            260.0,
            &[
                ("mode", ch("Torque")),
                ("guide", ch("Revolute")),
                ("pos", v3(0.30, 0.40, 0.25)),
                ("axis", v3(0.0, 0.0, 1.0)),
                ("fn", fc(0.0)),
            ],
        );
        b.con(nutrunner, "rotor", spindle, "frame");
        b.con(nutrunner, "stator", press_frame, "frame");

        let thread_drag = b.add(
            "rsda",
            "ThreadResistance",
            660.0,
            260.0,
            &[
                ("loc_mode", ch("Absolute")),
                ("pos", v3(0.30, 0.40, 0.25)),
                ("axis", v3(0.0, 0.0, 1.0)),
                ("k", n(20.0)),
                ("c", n(8.0)),
                ("angle0", n(0.0)),
            ],
        );
        b.con(thread_drag, "A", spindle, "frame");
        b.con(thread_drag, "B", press_frame, "frame");
        false
    };

    // ------------------------------------------------------------------ 3. Compression-then-Fasten PLC (`StationPLC`)
    let st_program = r#"
PROGRAM BatteryModuleStation
VAR
    t_compress_hold : TON;
    at_compression : BOOL;
    fasten_permit : BOOL;
    head_down : BOOL;
END_VAR

safety_ok := cmp_BCMP_LC_SAFE AND fst_BFST_ESTOP_OK;

IF safety_ok THEN
    cmp_BCMP_CLAMP_CMD := TRUE;
    cmp_BCMP_FORCE_CMD_N := 18000.0;
    at_compression := cmp_BCMP_POS_FB_M >= 0.010;
    t_compress_hold(IN := at_compression, PT := T#80ms);
    cmp_BCMP_AT_FORCE := t_compress_hold.Q;
    fasten_permit := t_compress_hold.Q;
    head_down := fst_headz_pos <= -0.240;
    fst_headz_plunge := fasten_permit AND NOT head_down;
    fst_BFST_RUN_START := fasten_permit AND head_down;
    fst_spindle_a2 := fasten_permit AND head_down;
    fst_spindle_b1 := fasten_permit AND head_down;
    fst_spindle_b2 := fasten_permit AND head_down;
ELSE
    head_down := FALSE;
    fst_headz_plunge := FALSE;
    cmp_BCMP_CLAMP_CMD := FALSE;
    cmp_BCMP_FORCE_CMD_N := 0.0;
    cmp_BCMP_AT_FORCE := FALSE;
    t_compress_hold(IN := FALSE, PT := T#80ms);
    fasten_permit := FALSE;
    fst_BFST_RUN_START := FALSE;
    fst_spindle_a2 := FALSE;
    fst_spindle_b1 := FALSE;
    fst_spindle_b2 := FALSE;
END_IF;
END_PROGRAM
"#;

    let plc_id = b.add(
        "ctl_plc",
        "StationPLC",
        460.0,
        30.0,
        &[
            ("lang", ch("Structured Text (ST)")),
            ("program", txt(st_program)),
            ("scan_ms", n(5.0)),
            ("watchdog_ms", n(25.0)),
            ("safety_gate", yes()),
            ("emit_io_channels", yes()),
        ],
    );

    if let Some(plc_comp) = b.p.comp_mut(plc_id) {
        if let Some(ref prof) = comp_plc_profile {
            bind_plc_io_profile(plc_comp, prof, "cmp");
        }
        if let Some(ref prof) = gantry_plc_profile {
            bind_plc_io_profile(plc_comp, prof, "fst");
        }
        let mut bindings = parse_io_map_param(plc_comp).unwrap_or_default();
        for bind in &mut bindings {
            bind.target_component.clear();
            bind.target_channel.clear();
            match bind.tag.as_str() {
                "cmp_BCMP_FORCE_CMD_N" => {
                    bind.target_component = "PressActuator".into();
                    bind.target_channel = "fn".into();
                    bind.scale = 1.0;
                    bind.default_val = 0.0;
                }
                "cmp_BCMP_POS_FB_M" => {
                    bind.target_component = "PressActuator".into();
                    bind.target_channel = "position".into();
                    bind.default_val = 0.0;
                }
                "cmp_BCMP_AT_FORCE" => {
                    // Written by ST (`cmp_BCMP_AT_FORCE := t_compress_hold.Q;`), so mark as DO
                    // rather than DI to prevent scan-start input overwrite.
                    bind.dir = IoDir::Do;
                    bind.default_val = 0.0;
                }
                "fst_BFST_RUN_START" => {
                    bind.target_component = "NutrunnerMotor".into();
                    bind.target_channel = "fn".into();
                    bind.scale = 35.0; // 35 N*m Class-A tightening torque when permitted
                    bind.default_val = 0.0;
                }
                _ => {}
            }
        }
        for (tag, comp_name, desc) in [
            ("fst_spindle_a2", "SpindleA2Drive", "Gantry nutrunner SpindleA_02 enable"),
            ("fst_spindle_b1", "SpindleB1Drive", "Gantry nutrunner SpindleB_01 enable"),
            ("fst_spindle_b2", "SpindleB2Drive", "Gantry nutrunner SpindleB_02 enable"),
        ] {
            bindings.push(IoBinding {
                tag: tag.into(),
                dir: IoDir::Do,
                data_type: PlcType::Bool,
                unit: "rad/s".into(),
                default_val: 0.0,
                description: desc.into(),
                target_component: if using_fabkit { comp_name.into() } else { String::new() },
                target_channel: if using_fabkit { "fn".into() } else { String::new() },
                scale: 8.0,
                offset: 0.0,
                threshold: 0.5,
            });
        }
        // HeadZ plunge: the PLC commands -2.0 m/s while the compression permit is given and the head
        // is not yet down; the measured HeadZ position closes the loop.
        let head_comp = if using_fabkit { "HeadZDrive" } else { "" };
        bindings.push(IoBinding {
            tag: "fst_headz_pos".into(),
            dir: IoDir::Ai,
            data_type: PlcType::Real,
            unit: "m".into(),
            // offline fallback has no gantry head: report 'head down' so the nutrunner is released
            default_val: if using_fabkit { 0.0 } else { -0.25 },
            description: "Gantry head Z position feedback".into(),
            target_component: head_comp.into(),
            target_channel: if using_fabkit { "position".into() } else { String::new() },
            scale: 1.0,
            offset: 0.0,
            threshold: 0.5,
        });
        bindings.push(IoBinding {
            tag: "fst_headz_plunge".into(),
            dir: IoDir::Do,
            data_type: PlcType::Bool,
            unit: "m/s".into(),
            default_val: 0.0,
            description: "Gantry head Z plunge command (-2.0 m/s)".into(),
            target_component: head_comp.into(),
            target_channel: if using_fabkit { "fn".into() } else { String::new() },
            scale: -2.0,
            offset: 0.0,
            threshold: 0.5,
        });
        if let Ok(json_str) = serde_json::to_string_pretty(&bindings) {
            plc_comp.params.insert("io_map".into(), Value::Text(json_str));
        }
        plc_comp.params.insert("scan_ms".into(), Value::Num(5.0));
    }

    // ------------------------------------------------------------------ 4. FE Tie-Rod Bolt Pretension & Joint Diagram
    // When FabKit loads, place the FE tie-rod bolt directly inside Gantry_PackCarrier under
    // Gantry_SpindleA_01 (center X = 3.139, Y = 0.584, top deck Z = 0.644 m) instead of on the floor.
    let (bx0, by0, bz0) = if using_fabkit { (3.134, 0.579, 0.544) } else { (0.0, 0.0, 0.0) };
    let (bcx, bcy) = (bx0 + 0.005, by0 + 0.005);

    let e_mod = 2.1e11;
    let a_b = 0.010 * 0.010; // 1.0e-4 m^2
    let l_b = 0.100;
    let k_b = e_mod * a_b / l_b; // 210.0 MN/m
    let k_c = 4.0 * k_b; // 840.0 MN/m -> Phi = 0.200
    // Tie-rod preload from the nutrunner torque: F_0 = T / (K * d) = 35 / (0.175 * 0.010) = 20.0 kN
    // (K = 0.175 nut factor of lightly oiled steel threads, d = 10 mm nominal thread diameter).
    let f_preload = 35.0 / (0.175 * 0.010);

    let bolt_half = |b: &mut B, name: &str, x: f32| {
        b.add(
            "fe_solid",
            name,
            x,
            440.0,
            &[
                ("element", ch("Hexa 20 (corotational)")),
                ("E", n(e_mod)),
                ("nu", n(0.30)),
                ("rho", n(7850.0)),
                ("beta", n(1e-5)),
                ("gravity", no()),
            ],
        )
    };

    let lower = bolt_half(&mut b, "TieBoltLower", 240.0);
    let upper = bolt_half(&mut b, "TieBoltUpper", 600.0);

    b.set_geom_mesh(
        lower,
        solid_box_asset(
            [bx0, by0, bz0],
            [bx0 + 0.010, by0 + 0.010, bz0 + 0.050],
            vec![
                plane_iface("nut_face", [bx0, by0, bz0], [0.0, 0.0, 1.0]),
                plane_iface("cut", [bx0, by0, bz0 + 0.050], [0.0, 0.0, 1.0]),
            ],
            0.010,
        ),
        ElemShape::Hex20,
        0.010,
        0.010,
        1.3,
    );
    b.set_geom_mesh(
        upper,
        solid_box_asset(
            [bx0, by0, bz0 + 0.050],
            [bx0 + 0.010, by0 + 0.010, bz0 + 0.100],
            vec![
                plane_iface("cut", [bx0, by0, bz0 + 0.050], [0.0, 0.0, 1.0]),
                plane_iface("head_face", [bx0, by0, bz0 + 0.100], [0.0, 0.0, 1.0]),
            ],
            0.010,
        ),
        ElemShape::Hex20,
        0.010,
        0.010,
        1.3,
    );

    b.fix(lower, "nut_face", 80.0, 440.0);

    let preload = b.add(
        "bolt_pretension",
        "TieBoltPreload",
        420.0,
        440.0,
        &[
            ("force", n(f_preload)),
            ("fn", f(FnSpec::Step { t0: 0.22, y0: 0.0, t1: 0.32, y1: 1.0 })),
            ("t_lock", n(0.34)),
            ("axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    b.con(preload, "a", lower, "cut");
    b.con(preload, "b", upper, "cut");

    // mass 2.0 kg with the inertia of a 30 mm x 14 mm disc, centred 1 mm above the rod end
    let end_plate = b.add(
        "body",
        "EndPlate",
        780.0,
        440.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(2.0)),
            ("com", v3(0.0, 0.0, 0.001)),
            ("inertia", v3(1.452e-4, 1.452e-4, 2.25e-4)),
            ("pos", v3(bcx, bcy, bz0 + 0.100)),
        ],
    );
    b.set_geom(end_plate, end_plate_asset());
    if let Some(c) = b.p.comp_mut(end_plate) {
        c.material = Some("steel_aisi304".into());
    }
    b.con(upper, "head_face", end_plate, "frame");

    let guide = b.add(
        "prismatic",
        "EndPlateGuide",
        780.0,
        580.0,
        &[
            ("loc_mode", ch("Absolute")),
            ("pos", v3(bcx, bcy, bz0 + 0.100)),
            ("axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    b.con(guide, "A", end_plate, "frame");

    let frame_stack = b.add(
        "tsda",
        "ModuleFrameStack",
        960.0,
        580.0,
        &[
            ("pt_mode", ch("Absolute")),
            ("pa", v3(bcx, bcy, bz0 + 0.100)),
            ("pb", v3(bcx, bcy, bz0)),
            ("k", n(k_c)),
            ("c", n(2.5e4)),
            ("l0", n(-1.0)),
        ],
    );
    b.con(frame_stack, "A", end_plate, "frame");

    let swelling = b.add(
        "force",
        "CellSwellingLoad",
        960.0,
        440.0,
        &[
            ("dir", v3(0.0, 0.0, 1.0e4)),
            ("point", v3(bcx, bcy, bz0 + 0.100)),
            ("fn", f(FnSpec::Step { t0: 0.38, y0: 0.0, t1: 0.48, y1: 1.0 })),
        ],
    );
    b.con(swelling, "to", end_plate, "frame");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.55;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    s.integrator = Integrator::EulerImplicit;
    s.gravity = [0.0; 3];
    s.solver = Some(if LinearSolver::PardisoMkl.available() {
        LinearSolver::PardisoMkl
    } else {
        LinearSolver::SparseQR
    });
    b.p
}

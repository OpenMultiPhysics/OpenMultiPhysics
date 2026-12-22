use crate::prelude::*;
use omp_core::geom::asset_kit::build_kit_asset;
use omp_core::geom::fabkit::{FabKitMergeOpts, has_fabkit_assets, merge_fabkit_into_project};
use omp_core::plc::{IoBinding, IoDir, PlcType, bind_plc_io_profile, parse_io_map_param};
use omp_cad::{SizePreset, Transform3D};
use std::collections::BTreeMap;

/// PLC-orchestrated 6-axis collaborative robot (`cobot_6axis`) tending a 3-axis CNC vertical
/// machining center (`cnc_vertical_machining_centre`) via an IEC 61131-3 Sequential Function Chart (SFC).
///
/// Loads the downloaded FabKit OpenUSD SimReady rigid-body & joint hierarchies (`cobot_6axis` +
/// `cnc_vertical_machining_centre`, CC BY 4.0) via `merge_fabkit_into_project` and wires `CellPLC`
/// directly to the real FabKit `Shoulder`, `DoorLeft`, `Table`, and `Spindle` joints (with an
/// offline fallback to the parametric CAD kit + synthetic actuators when the FabKit cache is absent).
///
/// Analytic checks (IEC 61131-3 SFC; ISO 10218-2 / ISO 13849-1 door-interlock safety):
/// - 8-step tending sequence (`scan_ms = 10 ms`, `safety_gate = true`):
///   `0 Load (0.6 s)` -> `1 DoorClose (0.5 s)` -> `2 Clamp (0.4 s)` -> `3 MachineCycle (1.5 s)`
///   -> `4 Unclamp (0.4 s)` -> `5 DoorOpen (0.5 s)` -> `6 Unload (0.6 s)` -> `8 Complete (hold)`,
///   total cycle `4.7 s`.
/// - Case 0 (Normal tending cycle, `door_fault = 0`): `CellPLC | active_sfc_step` steps cleanly
///   `0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 8` with `CellPLC | safety_ok = 1.0`. `Vmc_DoorLeft`
///   starts open (`ΔX = -0.50 m`), slides `+0.48 m` closed in Step 1 (`+0.96 m/s`), and re-opens
///   `-0.48 m` in Step 5 (`-0.96 m/s`); `ViseJaw` clamps `WorkpieceBillet` on `Vmc_Table` by
///   `+30 mm` in Step 2 (`+0.075 m/s`) and unclamps `-30 mm` in Step 4; `SpindleMotor` holds exact
///   `2400 rpm` (`251.33 rad/s`) on `Vmc_Spindle` during `MachineCycle`; `CobotArm` sweeps
///   `+0.30 rad` during Load and returns cleanly to `0.00 rad` during Unload, staying clear of the
///   VMC enclosure and doors throughout.
/// - Door-closed decision: the PLC combines the measured door position (`door_pos_fb`, `DoorDrive |
///   position >= 0.45 m`) with the guard-lock contact (`DoorInterlock`, a fault injector that is 1
///   until `t = 2.2 s` and then `1 - door_fault`). The cobot has no gripper in this model: the
///   billet is fixed to the table (`BilletFixture`) and no part is transferred; `ArmSwing` only
///   moves the arm between the load and unload poses.
/// - Case 1 (guard-lock contact opened mid-cut at `t = 2.20 s`, `door_fault = 1`): highest-priority
///   SFC transition `3 -> 7 (SafeHalt)` fires within 1 PLC scan (`t <= 2.21 s`), dropping
///   `CellPLC | safety_ok` from `1.0 -> 0.0` and halting `SpindleMotor` (`omega = 0.0 rad/s`).
pub fn build() -> Project {
    let mut b = B::new(
        "PLC SFC cobot CNC tending cell & door interlock fault (cases)",
        "PLC-ready 6-axis collaborative robot (`cobot_6axis`) on a floor riser pedestal staged \
         outside a 3-axis CNC vertical machining center (`cnc_vertical_machining_centre`). When \
         the local FabKit OpenUSD SimReady cache is available, the articulated UsdPhysics \
         rigid-body & joint hierarchies (`Cobot6axis` + 6 arm links, `CncVerticalMachiningCentre` \
         + `DoorLeft`/`DoorRight`, `Table`/`Saddle`, `SpindleHead`/`Spindle`) are merged directly \
         with an aluminum `WorkpieceBillet` and pneumatic `ViseJaw` mounted on `Vmc_Table`, and \
         driven by the IEC 61131-3 Sequential Function Chart (`CellPLC`, `scan_ms = 10 ms`, \
         `safety_gate = true`, auto-populated via `bind_plc_io_profile`). The tending cycle \
         (Step 0 Load -> Step 1 DoorClose -> Step 2 Clamp -> Step 3 MachineCycle -> Step 4 Unclamp \
         -> Step 5 DoorOpen -> Step 6 Unload -> Step 8 Complete, plus Step 7 SafeHalt) drives \
         `ArmSwing`, `DoorDrive`, `ClampDrive`, and `SpindleMotor` (door-closed = measured door \
         position >= 0.45 m AND a healthy guard-lock contact; the cobot has no gripper in this \
         model, so the billet stays clamped on the table and no part is transferred). Parametric \
         cases compare Case 0 (normal 4.7 s tending cycle) against Case 1 (guard-lock contact \
         opened mid-cut at t = 2.20 s, injected by `DoorInterlock`). Analytic checks: Case 0 completes all steps with `safety_ok = 1`, \
         `Vmc_DoorLeft` starts open and closes +0.48 m in Step 1 before machining, `ViseJaw` \
         clamps `WorkpieceBillet` by +30 mm, `SpindleMotor` holds 2400 rpm (251.33 rad/s) across \
         MachineCycle, and `CobotArm` sweeps +/-0.30 rad back to 0.00 rad; Case 1 transitions \
         `3 -> 7 (SafeHalt)` within 1 scan (<= 10 ms) at t = 2.20 s, forcing `safety_ok = 0` and \
         fail-safe spindle halt (`SpindleMotor | speed = 0 rad/s`).",
    );

    b.note(
        40.0,
        -40.0,
        "Top: DoorInterlock + IEC 61131-3 SFC CellPLC (Load -> DoorClose -> Clamp -> MachineCycle -> Unclamp -> DoorOpen -> Unload; Case 1 door fault -> SafeHalt). Bottom: FabKit cobot & CNC VMC rigid-body actuators.",
    );

    // ------------------------------------------------------------------ 1. Extract Kit PLC I/O Profiles & Merge FabKit OpenUSD Hierarchies
    let cobot_pair = build_kit_asset(
        "cobot_6axis",
        SizePreset::Default,
        &BTreeMap::new(),
        Transform3D::from_translation([-1.15, -0.35, 0.0]),
    );
    let vmc_pair = build_kit_asset(
        "cnc_vmc_3axis",
        SizePreset::Default,
        &BTreeMap::new(),
        Transform3D::from_translation([0.35, 0.0, 0.0]),
    );

    let mut cobot_plc_profile = None;
    let mut vmc_plc_profile = None;
    let mut fallback_cobot_asm = None;
    let mut fallback_vmc_asm = None;
    if let Ok((asm, meta)) = cobot_pair {
        cobot_plc_profile = Some(meta.plc_io);
        fallback_cobot_asm = Some(asm);
    }
    if let Ok((asm, meta)) = vmc_pair {
        vmc_plc_profile = Some(meta.plc_io);
        fallback_vmc_asm = Some(asm);
    }

    // Position Cobot_Cobot6axis cleanly OUTSIDE the VMC front apron/doors (VMC Y_min = -1.507,
    // doors at Y = -1.11; cobot base Y = [-2.30, -1.87], ToolFlange at Y = -1.75 -> -1.56) atop a
    // 0.35 m steel pedestal stand so the arm clears the VMC enclosure and doors at all times.
    let (cobot_fk, vmc_fk) = if has_fabkit_assets(&["cobot_6axis", "cnc_vertical_machining_centre"]) {
        (
            merge_fabkit_into_project(
                &mut b.p,
                "cobot_6axis",
                &FabKitMergeOpts {
                    prefix: "Cobot_".into(),
                    pos: [-0.65, -2.02, 0.35],
                    rot_deg: [0.0; 3],
                    canvas_origin: [80.0, 260.0],
                    fix_root: Some(true),
                    collide_bodies: Vec::new(),
                    disable_unconnected_aux_bodies: true,
                },
            ),
            merge_fabkit_into_project(
                &mut b.p,
                "cnc_vertical_machining_centre",
                &FabKitMergeOpts {
                    prefix: "Vmc_".into(),
                    pos: [0.40, 0.0, 0.0],
                    rot_deg: [0.0; 3],
                    canvas_origin: [80.0, 580.0],
                    fix_root: Some(true),
                    collide_bodies: Vec::new(),
                    disable_unconnected_aux_bodies: true,
                },
            ),
        )
    } else {
        (None, None)
    };

    // ------------------------------------------------------------------ 2. Chrono 3D Tending Cell Actuators (FabKit or Offline Fallback)
    if let (Some(cobot), Some(vmc)) = (cobot_fk, vmc_fk) {
        // Steel floor pedestal supporting Cobot_Cobot6axis from z = 0 to z = 0.35 m.
        let cobot_stand = b.add(
            "body",
            "CobotPedestal",
            80.0,
            420.0,
            &[
                ("fixed", yes()),
                ("mass_mode", ch("Given mass and inertia")),
                ("mass", n(110.0)),
                ("inertia", v3(10.0, 10.0, 10.0)),
                ("pos", v3(-0.957, -2.082, 0.175)),
            ],
        );
        b.set_geom(cobot_stand, box_asset("CobotPedestal", [0.0; 3], [1.74, 0.46, 0.35], [0.0; 3]));
        if let Some(c) = b.p.comp_mut(cobot_stand) {
            c.material = Some("steel_s355".into());
        }

        // Keep the `CobotArm` component name on the swinging upper arm link (~5.2 kg) so
        // mass-perturbation checks target the real FabKit swinging cobot assembly.
        if let Some(upper_id) = cobot.body("UpperArm") {
            b.p.rename(upper_id, "CobotArm");
        }

        // Cobot Shoulder Z-axis swing: convert FabKit Shoulder joint to passive revolute + PLC-driven motor (guide="Free").
        cobot.set_joint_passive(&mut b.p, "Shoulder");
        for j in ["UpperArm", "Forearm", "Wrist1", "Wrist2", "ToolFlange"] {
            cobot.lock_joint(&mut b.p, j);
        }
        if let (Some(cobot_base), Some(shoulder), Some((pos, axis))) = (
            cobot.body("Cobot6axis"),
            cobot.body("Shoulder"),
            cobot.joint_pos_axis(&b.p, "Shoulder"),
        ) {
            let arm_swing = b.add(
                "motor_rot",
                "ArmSwing",
                760.0,
                90.0,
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
            b.con(arm_swing, "rotor", shoulder, "frame");
            b.con(arm_swing, "stator", cobot_base, "frame");
        }

        // Start Vmc_DoorLeft OPEN (shifted -0.50 m along X) so Step 1 DoorClose (+X) closes it
        // flush against DoorRight and Step 5 DoorOpen (-X) re-opens it. Also raise SpindleHead +
        // Spindle by +0.16 m so the spindle clears the aluminum WorkpieceBillet on Vmc_Table.
        let shift_xyz = |proj: &mut Project, cid: u32, d: [f64; 3]| {
            if let Some(c) = proj.comp_mut(cid)
                && let Some(Value::Vec3(p)) = c.params.get_mut("pos")
            {
                p[0] += d[0];
                p[1] += d[1];
                p[2] += d[2];
            }
        };
        if let Some(dl) = vmc.body("DoorLeft") {
            shift_xyz(&mut b.p, dl, [-0.50, 0.0, 0.0]);
        }
        if let Some(dlj) = vmc.joint("DoorLeft") {
            shift_xyz(&mut b.p, dlj, [-0.50, 0.0, 0.0]);
        }
        for name in ["SpindleHead", "Spindle"] {
            if let Some(bid) = vmc.body(name) {
                shift_xyz(&mut b.p, bid, [0.0, 0.0, 0.16]);
            }
            if let Some(jid) = vmc.joint(name) {
                shift_xyz(&mut b.p, jid, [0.0, 0.0, 0.16]);
            }
        }

        // VMC Guard Door (DoorLeft, 11.28 kg, Pris X): passive prismatic + PLC-driven DoorDrive (guide="Free").
        vmc.set_joint_passive(&mut b.p, "DoorLeft");
        vmc.set_joint_passive(&mut b.p, "Spindle");
        for j in ["Saddle", "Table", "SpindleHead", "DoorRight", "ToolCarousel", "PendantArm"] {
            vmc.lock_joint(&mut b.p, j);
        }

        if let (Some(vmc_base), Some(door_left), Some((pos, axis))) = (
            vmc.body("CncVerticalMachiningCentre"),
            vmc.body("DoorLeft"),
            vmc.joint_pos_axis(&b.p, "DoorLeft"),
        ) {
            let door_drive = b.add(
                "motor_lin",
                "DoorDrive",
                940.0,
                90.0,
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
            b.con(door_drive, "slider", door_left, "frame");
            b.con(door_drive, "guide", vmc_base, "frame");
        }

        // Real machined aluminum WorkpieceBillet + pneumatic ViseJaw mounted atop Vmc_Table
        // (table top Z = 1.012 m, center X = 0.329, Y = -0.242) instead of sliding the VMC Table.
        if let Some(table) = vmc.body("Table") {
            let billet = b.add(
                "body",
                "WorkpieceBillet",
                940.0,
                420.0,
                &[
                    ("mass_mode", ch("Given mass and inertia")),
                    ("mass", n(4.8)),
                    ("inertia", v3(0.015, 0.015, 0.020)),
                    ("pos", v3(0.329, -0.242, 1.047)),
                ],
            );
            b.set_geom(billet, box_asset("WorkpieceBillet", [0.0; 3], [0.18, 0.14, 0.07], [0.0; 3]));
            if let Some(c) = b.p.comp_mut(billet) {
                c.material = Some("al_6061_t6".into());
            }
            let billet_fix = b.add(
                "fixed_joint",
                "BilletFixture",
                940.0,
                520.0,
                &[("loc_mode", ch("Absolute")), ("pos", v3(0.329, -0.242, 1.012))],
            );
            b.con(billet_fix, "A", billet, "frame");
            b.con(billet_fix, "B", table, "frame");

            let vise_jaw = b.add(
                "body",
                "ViseJaw",
                1120.0,
                420.0,
                &[
                    ("mass_mode", ch("Given mass and inertia")),
                    ("mass", n(3.5)),
                    ("inertia", v3(0.010, 0.010, 0.012)),
                    ("pos", v3(0.329, -0.362, 1.042)),
                ],
            );
            b.set_geom(vise_jaw, box_asset("ViseJaw", [0.0; 3], [0.18, 0.04, 0.06], [0.0; 3]));
            if let Some(c) = b.p.comp_mut(vise_jaw) {
                c.material = Some("steel_s355".into());
            }
            let clamp_drive = b.add(
                "motor_lin",
                "ClampDrive",
                1120.0,
                90.0,
                &[
                    ("mode", ch("Speed")),
                    ("guide", ch("Prismatic")),
                    ("loc_mode", ch("Absolute")),
                    ("pos", v3(0.329, -0.362, 1.042)),
                    ("axis_mode", ch("Absolute")),
                    ("axis", v3(0.0, 1.0, 0.0)),
                    ("fn", fc(0.0)),
                ],
            );
            b.con(clamp_drive, "slider", vise_jaw, "frame");
            b.con(clamp_drive, "guide", table, "frame");
        }

        // VMC Spindle (0.583 kg, Rev Z): passive revolute + PLC-driven SpindleMotor (guide="Free").
        if let (Some(spindle_head), Some(spindle), Some((pos, axis))) = (
            vmc.body("SpindleHead"),
            vmc.body("Spindle"),
            vmc.joint_pos_axis(&b.p, "Spindle"),
        ) {
            let spindle_motor = b.add(
                "motor_rot",
                "SpindleMotor",
                1300.0,
                90.0,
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
            b.con(spindle_motor, "rotor", spindle, "frame");
            b.con(spindle_motor, "stator", spindle_head, "frame");
        }
    } else {
        // Offline fallback when the FabKit OpenUSD cache is absent: parametric CAD kits + synthetic actuators.
        if let Some(asm) = fallback_cobot_asm {
            b.p.assemblies.push(asm);
        }
        if let Some(asm) = fallback_vmc_asm {
            b.p.assemblies.push(asm);
        }

        let cell_base = b.add("ground", "CellBase", 80.0, 380.0, &[]);

        let cobot_arm = b.add(
            "body",
            "CobotArm",
            520.0,
            240.0,
            &[("mass", n(12.0)), ("pos", v3(-0.75, -0.35, 1.05))],
        );
        b.set_geom(
            cobot_arm,
            GeometryAsset {
                name: "CobotArm".into(),
                dim: GeomDim::D3,
                features: vec![
                    geom_union(GeomOp::Cylinder {
                        a: pv3([-0.38, 0.0, -0.06]),
                        b: pv3([-0.38, 0.0, 0.06]),
                        radius: ParamNum::Num(0.068),
                    }),
                    geom_union(GeomOp::Cylinder {
                        a: pv3([-0.36, 0.0, 0.0]),
                        b: pv3([0.34, 0.0, 0.0]),
                        radius: ParamNum::Num(0.044),
                    }),
                    geom_union(GeomOp::Cylinder {
                        a: pv3([0.36, -0.055, 0.0]),
                        b: pv3([0.36, 0.055, 0.0]),
                        radius: ParamNum::Num(0.048),
                    }),
                ],
                ..Default::default()
            },
        );
        if let Some(c) = b.p.comp_mut(cobot_arm) {
            c.material = Some("al_6061_t6".into());
        }
        let arm_swing = b.add(
            "motor_rot",
            "ArmSwing",
            300.0,
            240.0,
            &[
                ("mode", ch("Speed")),
                ("guide", ch("Revolute")),
                ("pos", v3(-1.15, -0.35, 1.05)),
                ("axis", v3(0.0, 0.0, 1.0)),
                ("fn", fc(0.0)),
            ],
        );
        b.con(arm_swing, "rotor", cobot_arm, "frame");
        b.con(arm_swing, "stator", cell_base, "frame");

        let vmc_door = b.add(
            "body",
            "VmcDoor",
            520.0,
            340.0,
            &[("mass", n(18.0)), ("pos", v3(0.10, -0.75, 1.25))],
        );
        b.set_geom(
            vmc_door,
            GeometryAsset {
                name: "VmcDoor".into(),
                dim: GeomDim::D3,
                features: vec![
                    geom_union(GeomOp::Box {
                        center: pv3([0.0, 0.0, 0.0]),
                        size: pv3([0.55, 0.032, 1.10]),
                        rot_deg: pv3([0.0; 3]),
                    }),
                    geom_union(GeomOp::Cylinder {
                        a: pv3([-0.22, -0.04, -0.18]),
                        b: pv3([-0.22, -0.04, 0.18]),
                        radius: ParamNum::Num(0.012),
                    }),
                ],
                ..Default::default()
            },
        );
        if let Some(c) = b.p.comp_mut(vmc_door) {
            c.material = Some("polycarbonate".into());
        }
        let door_drive = b.add(
            "motor_lin",
            "DoorDrive",
            300.0,
            340.0,
            &[
                ("mode", ch("Speed")),
                ("guide", ch("Prismatic")),
                ("pos", v3(0.10, -0.75, 1.25)),
                ("axis", v3(1.0, 0.0, 0.0)),
                ("fn", fc(0.0)),
            ],
        );
        b.con(door_drive, "slider", vmc_door, "frame");
        b.con(door_drive, "guide", cell_base, "frame");

        let vise_clamp = b.add(
            "body",
            "ViseClamp",
            520.0,
            440.0,
            &[("mass", n(6.0)), ("pos", v3(0.35, -0.15, 0.88))],
        );
        b.set_geom(
            vise_clamp,
            GeometryAsset {
                name: "ViseClamp".into(),
                dim: GeomDim::D3,
                features: vec![
                    geom_union(GeomOp::Box {
                        center: pv3([0.0, 0.0, -0.025]),
                        size: pv3([0.16, 0.12, 0.05]),
                        rot_deg: pv3([0.0; 3]),
                    }),
                    geom_union(GeomOp::Box {
                        center: pv3([0.0, -0.032, 0.025]),
                        size: pv3([0.16, 0.045, 0.05]),
                        rot_deg: pv3([0.0; 3]),
                    }),
                ],
                ..Default::default()
            },
        );
        if let Some(c) = b.p.comp_mut(vise_clamp) {
            c.material = Some("steel_s355".into());
        }
        let clamp_drive = b.add(
            "motor_lin",
            "ClampDrive",
            300.0,
            440.0,
            &[
                ("mode", ch("Speed")),
                ("guide", ch("Prismatic")),
                ("pos", v3(0.35, -0.15, 0.88)),
                ("axis", v3(0.0, 1.0, 0.0)),
                ("fn", fc(0.0)),
            ],
        );
        b.con(clamp_drive, "slider", vise_clamp, "frame");
        b.con(clamp_drive, "guide", cell_base, "frame");

        let vmc_spindle = b.add(
            "body",
            "VmcSpindle",
            520.0,
            540.0,
            &[("mass", n(8.0)), ("pos", v3(0.35, -0.20, 1.32))],
        );
        b.set_geom(
            vmc_spindle,
            GeometryAsset {
                name: "VmcSpindle".into(),
                dim: GeomDim::D3,
                features: vec![
                    geom_union(GeomOp::Cylinder {
                        a: pv3([0.0, 0.0, 0.0]),
                        b: pv3([0.0, 0.0, 0.10]),
                        radius: ParamNum::Num(0.055),
                    }),
                    geom_union(GeomOp::Cone {
                        a: pv3([0.0, 0.0, 0.0]),
                        b: pv3([0.0, 0.0, -0.06]),
                        ra: ParamNum::Num(0.042),
                        rb: ParamNum::Num(0.020),
                    }),
                    geom_union(GeomOp::Cylinder {
                        a: pv3([0.0, 0.0, -0.06]),
                        b: pv3([0.0, 0.0, -0.11]),
                        radius: ParamNum::Num(0.012),
                    }),
                ],
                ..Default::default()
            },
        );
        if let Some(c) = b.p.comp_mut(vmc_spindle) {
            c.material = Some("steel_aisi304".into());
        }
        let spindle_motor = b.add(
            "motor_rot",
            "SpindleMotor",
            300.0,
            540.0,
            &[
                ("mode", ch("Speed")),
                ("guide", ch("Revolute")),
                ("pos", v3(0.35, -0.20, 1.32)),
                ("axis", v3(0.0, 0.0, 1.0)),
                ("fn", fc(0.0)),
            ],
        );
        b.con(spindle_motor, "rotor", vmc_spindle, "frame");
        b.con(spindle_motor, "stator", cell_base, "frame");
    }

    // ------------------------------------------------------------------ 3. Guard-Lock Contact Fault Injector
    // Healthy guard-lock contact (1) that drops to 0 at t = 2.2 s when `door_fault = 1`; the PLC
    // combines it with the measured door position (`door_pos_fb`) to decide `door closed`.
    b.add(
        "ctl_math",
        "DoorInterlock",
        100.0,
        90.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt("if(ge(t, 2.2), 1.0 - door_fault, 1.0)")),
        ],
    );

    // ------------------------------------------------------------------ 4. IEC 61131-3 SFC Tending PLC (`CellPLC`)
    let sfc_program = r#"
STEP 0 Load INITIAL:
    ST safety_ok := TRUE;
    N arm_cmd = 0.50
    N door_cmd = 0.0
    N clamp_cmd = 0.0
    N vmc_VMC_SPINDLE_RPM_CMD = 0.0

STEP 1 DoorClose:
    ST safety_ok := TRUE;
    N arm_cmd = 0.0
    N door_cmd = 0.96
    N clamp_cmd = 0.0
    N vmc_VMC_SPINDLE_RPM_CMD = 0.0

STEP 2 Clamp:
    ST safety_ok := TRUE;
    N arm_cmd = 0.0
    N door_cmd = 0.0
    N clamp_cmd = 0.075
    N vmc_VMC_SPINDLE_RPM_CMD = 0.0

STEP 3 MachineCycle:
    ST safety_ok := TRUE;
    N arm_cmd = 0.0
    N door_cmd = 0.0
    N clamp_cmd = 0.0
    N vmc_VMC_SPINDLE_RPM_CMD = 2400.0

STEP 4 Unclamp:
    ST safety_ok := TRUE;
    N arm_cmd = 0.0
    N door_cmd = 0.0
    N clamp_cmd = -0.075
    N vmc_VMC_SPINDLE_RPM_CMD = 0.0

STEP 5 DoorOpen:
    ST safety_ok := TRUE;
    N arm_cmd = 0.0
    N door_cmd = -0.96
    N clamp_cmd = 0.0
    N vmc_VMC_SPINDLE_RPM_CMD = 0.0

STEP 6 Unload:
    ST safety_ok := TRUE;
    N arm_cmd = -0.50
    N door_cmd = 0.0
    N clamp_cmd = 0.0
    N vmc_VMC_SPINDLE_RPM_CMD = 0.0

STEP 7 SafeHalt:
    ST safety_ok := FALSE;
    N arm_cmd = 0.0
    N door_cmd = 0.0
    N clamp_cmd = 0.0
    N vmc_VMC_SPINDLE_RPM_CMD = 0.0

STEP 8 Complete:
    ST safety_ok := TRUE;
    N arm_cmd = 0.0
    N door_cmd = 0.0
    N clamp_cmd = 0.0
    N vmc_VMC_SPINDLE_RPM_CMD = 0.0

TRANS 0 -> 1 WHEN step_time >= 0.60
TRANS 1 -> 2 WHEN step_time >= 0.50
// door closed = measured door position (door_pos_fb) past 0.45 m AND the guard-lock contact healthy
TRANS 2 -> 3 WHEN step_time >= 0.40 AND (door_pos_fb >= 0.45 AND vmc_VMC_DOOR_CLOSED)
TRANS 3 -> 7 WHEN NOT (door_pos_fb >= 0.45 AND vmc_VMC_DOOR_CLOSED) PRIORITY 0
TRANS 3 -> 4 WHEN step_time >= 1.50 PRIORITY 1
TRANS 4 -> 5 WHEN step_time >= 0.40
TRANS 5 -> 6 WHEN step_time >= 0.50
TRANS 6 -> 8 WHEN step_time >= 0.60
"#;

    let plc_id = b.add(
        "ctl_plc",
        "CellPLC",
        400.0,
        90.0,
        &[
            ("lang", ch("Sequential Function Chart (SFC)")),
            ("program", txt(sfc_program)),
            ("scan_ms", n(10.0)),
            ("watchdog_ms", n(40.0)),
            ("safety_gate", yes()),
            ("emit_io_channels", yes()),
        ],
    );

    if let Some(plc_comp) = b.p.comp_mut(plc_id) {
        if let Some(ref prof) = cobot_plc_profile {
            bind_plc_io_profile(plc_comp, prof, "cbt");
        }
        if let Some(ref prof) = vmc_plc_profile {
            bind_plc_io_profile(plc_comp, prof, "vmc");
        }
        let mut bindings = parse_io_map_param(plc_comp).unwrap_or_default();
        for bind in &mut bindings {
            bind.target_component.clear();
            bind.target_channel.clear();
            match bind.tag.as_str() {
                "vmc_VMC_DOOR_CLOSED" => {
                    bind.target_component = "DoorInterlock".into();
                    bind.target_channel = "out".into();
                    bind.default_val = 1.0;
                }
                "vmc_VMC_SPINDLE_RPM_CMD" => {
                    bind.target_component = "SpindleMotor".into();
                    bind.target_channel = "fn".into();
                    bind.scale = std::f64::consts::PI / 30.0; // rpm -> rad/s (2400 rpm = 251.33 rad/s)
                    bind.default_val = 0.0;
                }
                _ => {}
            }
        }
        for (tag, unit, comp, desc) in [
            ("arm_cmd", "rad/s", "ArmSwing", "Cobot arm swing angular velocity command"),
            ("door_cmd", "m/s", "DoorDrive", "VMC guard door linear velocity command"),
            ("clamp_cmd", "m/s", "ClampDrive", "Workpiece vise clamp / table velocity command"),
        ] {
            bindings.push(IoBinding {
                tag: tag.into(),
                dir: IoDir::Ao,
                data_type: PlcType::Real,
                unit: unit.into(),
                default_val: 0.0,
                description: desc.into(),
                target_component: comp.into(),
                target_channel: "fn".into(),
                scale: 1.0,
                offset: 0.0,
                threshold: 0.5,
            });
        }
        for (tag, unit, comp, ch_name, desc) in [
            ("door_pos_fb", "m", "DoorDrive", "position", "VMC DoorLeft relative position feedback"),
            ("spindle_speed_fb", "rad/s", "SpindleMotor", "speed", "VMC Spindle angular velocity feedback"),
            ("cobot_angle_fb", "rad", "ArmSwing", "angle", "Cobot Shoulder swing angle feedback"),
        ] {
            bindings.push(IoBinding {
                tag: tag.into(),
                dir: IoDir::Ai,
                data_type: PlcType::Real,
                unit: unit.into(),
                default_val: 0.0,
                description: desc.into(),
                target_component: comp.into(),
                target_channel: ch_name.into(),
                scale: 1.0,
                offset: 0.0,
                threshold: 0.5,
            });
        }
        // Drop kit profile tags that neither drive/measure a component nor appear in the program.
        bindings.retain(|bind| !bind.target_component.is_empty() || sfc_program.contains(bind.tag.as_str()));
        if let Ok(json_str) = serde_json::to_string_pretty(&bindings) {
            plc_comp.params.insert("io_map".into(), Value::Text(json_str));
        }
        plc_comp.params.insert("scan_ms".into(), Value::Num(10.0));
    }

    b.p.cases.cases = vec![
        Case { name: "Normal 7-step tending cycle".into(), active: true },
        Case { name: "Door interlock opened mid-cut (t=2.2 s)".into(), active: true },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "door_fault".into(),
        unit: "-".into(),
        description: "guard door interlock fault at t = 2.2 s (0 = closed, 1 = opened mid-cut)".into(),
        values: vec![0.0, 1.0],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 4.7;
    s.dt = 5e-3;
    s.out_dt = 2e-2;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}

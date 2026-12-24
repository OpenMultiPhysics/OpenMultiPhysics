use crate::prelude::*;
use omp_core::geom::asset_kit::build_kit_asset;
use omp_core::geom::fabkit::{FabKitMergeOpts, merge_fabkit_into_project};
use omp_cad::{SizePreset, Transform3D};
use std::collections::BTreeMap;
use BoolOpOrMod::{Subtract, Union};

/// Al 6061 block with the slot the end mill has cut from its +X edge and two step clamps that hold it on the table.
/// Body frame at the block centre; the tool enters the slot `8 mm` below the top face.
fn workpiece_asset() -> GeometryAsset {
    let bx = |center: [f64; 3], size: [f64; 3]| GeomOp::Box {
        center: pv3(center),
        size: pv3(size),
        rot_deg: pv3([0.0; 3]),
    };
    let cyl = |x: f64, y: f64, z0: f64, z1: f64, r: f64| GeomOp::Cylinder {
        a: pv3([x, y, z0]),
        b: pv3([x, y, z1]),
        radius: pnum(r),
    };
    let mut ops = vec![
        ("Block", Union, bx([0.0, 0.0, 0.0], [0.24, 0.14, 0.060])),
        ("Milled slot", Subtract, bx([0.055, 0.0, 0.032], [0.134, 0.026, 0.02])),
        ("Slot end", Subtract, cyl(-0.012, 0.0, 0.022, 0.042, 0.013)),
    ];
    for (side, y) in [(1.0, 0.045), (-1.0, -0.045)] {
        ops.push(("Clamp heel", Union, bx([side * 0.1525, y, 0.0], [0.025, 0.03, 0.06])));
        ops.push(("Clamp bar", Union, bx([side * 0.135, y, 0.036], [0.06, 0.03, 0.013])));
        ops.push(("Clamp bolt", Union, cyl(side * 0.132, y, 0.035, 0.062, 0.008)));
    }
    cad_csg("WorkpieceBlock", ops)
}

/// Four-flute end mill in its collet nut: 24 mm diameter, 90 mm long, centred on the body frame.
fn end_mill_asset() -> GeometryAsset {
    let cyl = |x: f64, y: f64, z0: f64, z1: f64, r: f64| GeomOp::Cylinder {
        a: pv3([x, y, z0]),
        b: pv3([x, y, z1]),
        radius: pnum(r),
    };
    let mut ops = vec![
        ("Cutter body", Union, cyl(0.0, 0.0, -0.045, 0.045, 0.012)),
        ("Collet nut", Union, cyl(0.0, 0.0, 0.027, 0.045, 0.021)),
    ];
    for (x, y) in [(0.0125, 0.0), (0.0, 0.0125), (-0.0125, 0.0), (0.0, -0.0125)] {
        ops.push(("Flute", Subtract, cyl(x, y, -0.046, -0.004, 0.0048)));
    }
    cad_csg("SpindleTip", ops)
}

/// 3-axis CNC vertical machining center (`cnc_vertical_machining_centre` FabKit OpenUSD
/// SimReady rigid-body/joint hierarchy, with offline fallback to `cnc_vmc_3axis`) combining:
/// 1. 2-DOF spindle tool-tip dynamics with mechanistic Kienzle cutting force and exact
///    tooth-passing regenerative delay (`ctl_delay`) + out-of-cut saturation (`ctl_saturate`),
///    comparing Case 0 (stable cut a_p = 1.0 mm < a_lim) vs Case 1 (chatter a_p = 3.0 mm > a_lim).
/// 2. X-axis ballscrew PD servo feed tracking (`ctl_pid` + `motor_lin`) driving the real FabKit
///    `Table` (28.45 kg) along its `Saddle` prismatic guideway while the real `Spindle` spins at
///    the case speed `omega_s` (5172 rpm, or 3774 rpm in case 2).
/// 3. Live speed- and cutting-force-driven spindle bearing friction thermal-growth network
///    (`SpindleSpeedSens` + `CutForceMag` -> `BearingPowerCalc` -> `BearingHeatAct` -> `BearingLoss`
///    -> `SpindleHousing` -> `CoolantJacket`). The housing temperature is fed back through
///    `HousingTempSens` into the cutting force: the spindle grows dZ = alpha*L*(T - T0)
///    (alpha = 12e-6 /K, L = 0.30 m), which deepens the axial cut a_p + dZ.
///
/// Analytic checks (Tlusty & Polacek 1963; Altintas & Budak 1995; Altintas 2012 Ch. 4):
/// - Spindle tool-tip modal parameters: m = 2.0 kg, k_x = 5.0 MN/m (f_nx = 251.6 Hz, ω_nx = 1581.1 rad/s),
///   ζ = 0.04 (c_x = 253.0 N·s/m), k_y = 6.0 MN/m (c_y = 277.1 N·s/m).
/// - Minimum real part of X-direction FRF:
///     Re[G_x]_min = −1 / (4 k_x ζ (1 + ζ)) = −1.202 × 10⁻⁶ m/N at ω_c ≈ ω_nx √(1 + 2ζ) = 1643 rad/s (261.5 Hz).
/// - For Al 6061-T6 Kienzle cutting stiffness (K_t = 750 MPa, directional radial factor K_f = 250 MPa):
///     a_lim,min = −1 / (2 K_f Re[G_x]_min) = 2 k_x ζ (1 + ζ) / K_f = 1.664 mm.
/// - With 4-flute cutter at 5172 rpm (ω = 541.6 rad/s, tooth-passing delay τ = 60/(rpm·flutes) = 2.90 ms
///   computed from the spindle speed in the builder, ω_c τ ≈ 3π/2):
///   * Case 0 (a_p = 1.0 mm < 1.66 mm, a·K_f = 2.5×10⁵ N/m): stable cut settling to static deflection
///     x_ss = a·K_f·h_0 / k_x = 5.0 µm and y_ss = a·K_t·h_0 / k_y = 12.5 µm (h_0 = 0.10 mm/tooth).
///   * Case 1 (a_p = 3.0 mm > 1.66 mm, a·K_f = 7.5×10⁵ N/m): regenerative instability grows at
///     f_c ≈ 262 Hz into an out-of-cut chatter limit cycle (> 100 µm peak-to-peak).
///   * Case 2 (a_p = 3.0 mm, 3774 rpm: tooth passing 251.6 Hz = f_nx): the first stability pocket;
///     the cut stays stable at three times the depth of case 0.
/// - Spindle bearing contact thermal-growth network: live Palmgren-type friction power
///   P_brg = |ω|·(0.28 + 0.0006·√(F_x² + F_y²)) gives ~177 W during the Case 0 stable cut (F_r ≈ 79 N,
///   ΔT(0.15 s) ≈ 9.4 K, ΔT_ss ≈ 9.9 K for C = 0.90 J/K, h·A = 18 W/K, τ = 0.050 s) and spikes
///   significantly higher during Case 1 chatter.
/// - X-axis ballscrew PD servo (no integral action, which overshot by 1 mm) tracks a 0 -> 12.0 mm
///   feed ramp (0..0.07 s) and settles to 12.00 mm (`|err| < 0.1 mm` from 0.12 s).
pub fn build() -> Project {
    // Spindle speed, flute count and the exact tooth-passing delay tau = 60 / (rpm * flutes).
    let flutes = 4.0_f64;
    let rpm_to_rad_s = std::f64::consts::TAU / 60.0;
    // Spindle speed of the nominal case; the third case runs at the first stability pocket (3774 rpm).
    let spindle_w = 5172.0 * rpm_to_rad_s;
    // Thermal growth of the spindle nose: dZ = alpha * L * (T_brg - T_0) added to the axial depth of cut.
    let alpha_l = 12.0e-6 * 0.30;
    let mut b = B::new(
        "CNC VMC spindle regenerative chatter, ballscrew servo & thermal growth (cases)",
        "At what depth of cut and spindle speed does a milling cut start to chatter, and how much does the \
         warming spindle deepen the cut? Three cases show a stable cut, chatter, and a stable cut three times \
         as deep at a better speed (`SpindleTip | position x`, `SpindleHousing | temperature`). Model: a \
         flexible end mill `SpindleTip` (m = 2.0 kg, k_x = 5.0 MN/m, k_y = 6.0 MN/m, ζ = 0.04, \
         f_nx = 251.6 Hz) under the FabKit `cnc_vertical_machining_centre` spindle (offline fallback: \
         parametric `cnc_vmc_3axis`), with the Altintas–Budak / Kienzle regenerative loop `TipXSens` -> \
         `ToothDelay` τ = 60/(rpm·4 flutes) -> `ChipThick` h = h₀ − x(t) + x(t−τ) -> `CutForceX`/`CutForceY` \
         (K_f = 250 MPa, K_t = 750 MPa); an X ballscrew PD servo moves `Table` 12 mm in 0.07 s (settles \
         within 0.1 mm by 0.12 s); bearing friction P = |ω|·(0.28 + 0.0006·√(F_x² + F_y²)) heats \
         `SpindleHousing`, cooled with h·A = 18 W/K, and its growth dZ = α·L·(T − T₀) (α = 12e-6 /K, \
         L = 0.30 m) is added to a_p. The housing heat capacity (0.90 J/K) is about 1000 times smaller \
         than a real housing so that the thermal steady state is reached within the run: read the growth \
         (≈ 34 µm in case 0) as the steady value. Analytic checks (Altintas & Budak 1995): smallest critical \
         depth a_lim = 2·k_x·ζ·(1+ζ)/K_f = 1.66 mm. Case 0 (1.0 mm, 5172 rpm) settles to x = 5.0 µm \
         (run 5.5 µm with growth), y = 12.5 µm (run 12.9 µm), P ≈ 178 W, ΔT ≈ 9.4 K. Case 1 (3.0 mm) \
         chatters near 262 Hz with more than 1 mm peak to peak. Case 2 (3.0 mm, 3774 rpm: tooth passing \
         251.6 Hz = f_nx, so successive chip waves are in phase) stays stable with x ≈ 15 µm and y ≈ 38 µm.",
    );

    b.note(
        40.0,
        -40.0,
        "Top: 2-DOF spindle regenerative chatter (a_lim = 1.66 mm; 1 mm stable, 3 mm chatter, 3 mm stable at 3774 rpm). Mid: ballscrew X-servo. Bot: spindle thermal growth.",
    );

    // Try merging the real FabKit OpenUSD SimReady 3-axis VMC rigid-body & joint hierarchy.
    // Offset (+0.0714, +0.24162, 0) aligns the spindle centerline and saddle/table center at (0, 0, z).
    let fabkit = merge_fabkit_into_project(
        &mut b.p,
        "cnc_vertical_machining_centre",
        &FabKitMergeOpts {
            pos: [0.0714, 0.24161752, 0.0],
            canvas_origin: [60.0, 760.0],
            fix_root: Some(true),
            ..Default::default()
        },
    );

    // Anchor body and tool-tip world coordinates (from FabKit Spindle nose or origin in offline fallback).
    let (mount, tip_pos) = if let Some(ref fk) = fabkit {
        let col = fk
            .body("CncVerticalMachiningCentre")
            .or(fk.root_body)
            .unwrap_or_else(|| b.add("ground", "VmcColumn", 80.0, 260.0, &[]));

        // Raise SpindleHead + Spindle by +0.20 m so the spindle nose (Z_min = 1.154 m) sits cleanly
        // above the Table (Z_max = 1.012 m) and the Al 6061 WorkpieceBlock (Z = [1.012, 1.072] m),
        // with the endmill SpindleTip spanning Z = [1.064, 1.154] m (zero overlap with Spindle or Table).
        for name in ["SpindleHead", "Spindle"] {
            if let Some(bid) = fk.body(name)
                && let Some(c) = b.p.comp_mut(bid)
                && let Some(Value::Vec3(p)) = c.params.get_mut("pos")
            {
                p[2] += 0.20;
            }
            if let Some(jid) = fk.joint(name)
                && let Some(c) = b.p.comp_mut(jid)
                && let Some(Value::Vec3(p)) = c.params.get_mut("pos")
            {
                p[2] += 0.20;
            }
        }

        // Lock all auxiliary/non-fed axes so links remain rigid under dynamics.
        for jname in fk.joints.keys() {
            if !matches!(jname.as_str(), "Table" | "Spindle") {
                fk.lock_joint(&mut b.p, jname);
            }
        }

        // Spin real FabKit Spindle at 5172 rpm (541.6 rad/s) with matching initial angvel.
        if let Some(cid) = fk.set_motor(&mut b.p, "Spindle", "Speed", FnSpec::Const { v: spindle_w })
            && let Some(c) = b.p.comp_mut(cid)
        {
            c.fn_exprs.insert("fn.const.v".into(), "omega_s".into());
        }
        if let Some(sp_id) = fk.body("Spindle") {
            b.p.set(sp_id, "angvel", Value::Param("0; 0; omega_s".into()));
        }

        // Mount an Al 6061-T6 WorkpieceBlock flush on Table top (Z = [1.012, 1.072] m).
        if let Some(tbl_id) = fk.body("Table") {
            let wp = b.add(
                "body",
                "WorkpieceBlock",
                460.0,
                560.0,
                &[
                    ("mass_mode", ch("Given mass, COM and inertia")),
                    ("mass", n(2.5)),
                    ("com", v3(0.0, 0.0, 0.0)),
                    ("inertia", v3(0.01, 0.01, 0.015)),
                    ("pos", v3(0.0, 0.0, 1.042)),
                ],
            );
            b.set_geom(wp, workpiece_asset());
            if let Some(c) = b.p.comp_mut(wp) {
                c.material = Some("al_6061_t6".into());
            }
            let wp_fix = b.add(
                "fixed_joint",
                "WorkpieceClamp",
                260.0,
                560.0,
                &[("loc_mode", ch("Absolute")), ("pos", v3(0.0, 0.0, 1.012))],
            );
            b.con(wp_fix, "A", wp, "frame");
            b.con(wp_fix, "B", tbl_id, "frame");
        }

        let sp_pos = fk.body_pos(&b.p, "Spindle").unwrap_or([0.0, 0.0, 1.28]);
        // Spindle nose is at sp_pos.z - 0.126 = 1.154 m; place 90 mm endmill centered at 1.109 m.
        // The modal tool-tip springs and planar guide act on the (raised, locked) SpindleHead that
        // carries the spindle, so spindle-head motion and thermal drift reach the tool tip.
        let head = fk.body("SpindleHead").unwrap_or(col);
        (head, [sp_pos[0], sp_pos[1], sp_pos[2] - 0.171])
    } else {
        let col = b.add("ground", "VmcColumn", 80.0, 260.0, &[]);
        (col, [0.0, 0.0, 0.0])
    };

    // ------------------------------------------------------------------ 1. 2-DOF Spindle Tool-Tip & Regenerative Chatter Loop
    let tip = b.add(
        "body",
        "SpindleTip",
        460.0,
        260.0,
        // mass 2.0 kg with the inertia of a 24 mm x 90 mm cylinder, centred on the frame
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(2.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(1.422e-3, 1.422e-3, 1.44e-4)),
            ("pos", v3(tip_pos[0], tip_pos[1], tip_pos[2])),
        ],
    );
    b.set_geom(tip, end_mill_asset());
    if let Some(c) = b.p.comp_mut(tip) {
        c.material = Some("steel_aisi304".into());
    }

    let guide_xy = b.add(
        "planar",
        "SpindlePlanar",
        260.0,
        180.0,
        &[
            ("pos", v3(tip_pos[0], tip_pos[1], tip_pos[2])),
            ("axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    b.con(guide_xy, "A", tip, "frame");
    b.con(guide_xy, "B", mount, "frame");

    // Modal X (k_x = 5 MN/m, c_x = 2*0.04*sqrt(5e6*2) = 252.98 N·s/m) and Modal Y (6 MN/m, 277.13 N·s/m)
    let kx = b.add(
        "tsda",
        "ModalSpringX",
        260.0,
        260.0,
        &[
            ("pt_mode", ch("Absolute")),
            ("pa", v3(tip_pos[0], tip_pos[1], tip_pos[2])),
            ("pb", v3(tip_pos[0] - 0.20, tip_pos[1], tip_pos[2])),
            ("k", n(5.0e6)),
            ("c", n(252.98)),
            ("l0", n(0.20)),
        ],
    );
    let ky = b.add(
        "tsda",
        "ModalSpringY",
        260.0,
        340.0,
        &[
            ("pt_mode", ch("Absolute")),
            ("pa", v3(tip_pos[0], tip_pos[1], tip_pos[2])),
            ("pb", v3(tip_pos[0], tip_pos[1] - 0.20, tip_pos[2])),
            ("k", n(6.0e6)),
            ("c", n(277.13)),
            ("l0", n(0.20)),
        ],
    );
    b.con(kx, "A", tip, "frame");
    b.con(kx, "B", mount, "frame");
    b.con(ky, "A", tip, "frame");
    b.con(ky, "B", mount, "frame");

    // Mechanistic cutting force actuators (guide = Free so XY remain unconstrained)
    let cut_x = b.add(
        "motor_lin",
        "CutLoadX",
        680.0,
        210.0,
        &[
            ("mode", ch("Force")),
            ("guide", ch("Free")),
            ("pos", v3(tip_pos[0], tip_pos[1], tip_pos[2])),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("fn", fc(0.0)),
        ],
    );
    let cut_y = b.add(
        "motor_lin",
        "CutLoadY",
        680.0,
        310.0,
        &[
            ("mode", ch("Force")),
            ("guide", ch("Free")),
            ("pos", v3(tip_pos[0], tip_pos[1], tip_pos[2])),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("fn", fc(0.0)),
        ],
    );
    b.con(cut_x, "slider", tip, "frame");
    b.con(cut_x, "guide", mount, "frame");
    b.con(cut_y, "slider", tip, "frame");
    b.con(cut_y, "guide", mount, "frame");

    // Signal-graph regenerative chip-thickness loop: h(t) = max(0, h_0 - dx(t) + dx(t - tau))
    // Offset `-tip_pos[0]` zeroes relative X deflection at t = 0 regardless of world placement.
    let s_x = b.add(
        "ctl_sensor",
        "TipXSens",
        80.0,
        60.0,
        &[
            ("meas", txt("SpindleTip | position x")),
            ("scale", n(1.0)),
            ("offset", n(-tip_pos[0])),
            ("default_val", n(0.0)),
        ],
    );
    let delay = b.add(
        "ctl_delay",
        "ToothDelay",
        240.0,
        10.0,
        &[("tau", Value::Param(format!("2 * pi / ({flutes} * omega_s)"))), ("y0", n(0.0))],
    );
    let chip = b.add(
        "ctl_sum",
        "ChipThick",
        400.0,
        60.0,
        &[("s1", n(-1.0)), ("s2", n(1.0)), ("s3", n(0.0)), ("bias", n(1.0e-4))],
    );
    let engage = b.add(
        "ctl_saturate",
        "CutEngage",
        560.0,
        60.0,
        &[("u_min", n(0.0)), ("u_max", n(5.0e-3)), ("knee", n(0.0))],
    );
    // Cutting force F = K * (a_p + dZ_th) * h(t): the axial depth of cut a_p (case parameter) grows by
    // the thermal growth dZ_th = alpha * L * (T_housing - T_0) of the spindle, read from the bearing
    // thermal network below (u2 = SpindleHousing temperature [K]; u1 = engaged chip thickness [m]).
    let gain_x = b.add(
        "ctl_math",
        "CutForceX",
        720.0,
        20.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt(&format!("2.5e8 * (a_p + {alpha_l:e} * (u2 - 293.15)) * u1"))),
        ],
    );
    let gain_y = b.add(
        "ctl_math",
        "CutForceY",
        720.0,
        110.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt(&format!("7.5e8 * (a_p + {alpha_l:e} * (u2 - 293.15)) * u1"))),
        ],
    );
    let t_hsg = b.add(
        "ctl_sensor",
        "HousingTempSens",
        720.0,
        200.0,
        &[
            ("meas", txt("SpindleHousing | temperature")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("default_val", n(293.15)),
        ],
    );
    let act_x = b.add(
        "ctl_actuator",
        "ForceActX",
        900.0,
        20.0,
        &[
            ("target", txt("CutLoadX | fn")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("u_min", n(0.0)),
            ("u_max", n(5000.0)),
        ],
    );
    let act_y = b.add(
        "ctl_actuator",
        "ForceActY",
        900.0,
        110.0,
        &[
            ("target", txt("CutLoadY | fn")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("u_min", n(0.0)),
            ("u_max", n(15000.0)),
        ],
    );

    b.con(s_x, "out", delay, "in");
    b.con(s_x, "out", chip, "in1");
    b.con(delay, "out", chip, "in2");
    b.con(chip, "out", engage, "in");
    b.con(engage, "out", gain_x, "in1");
    b.con(engage, "out", gain_y, "in1");
    b.con(t_hsg, "out", gain_x, "in2");
    b.con(t_hsg, "out", gain_y, "in2");
    b.con(gain_x, "out", act_x, "in");
    b.con(gain_y, "out", act_y, "in");

    // ------------------------------------------------------------------ 2. X-Axis Ballscrew Worktable Servo
    if let Some(ref fk) = fabkit
        && let (Some(tbl_id), Some(sad_id)) = (fk.body("Table"), fk.body("Saddle"))
    {
        // Convert the FabKit `Table` drive into a passive prismatic guideway and couple the
        // closed-loop ballscrew PID force actuator directly between `Table` and `Saddle`.
        fk.set_joint_passive(&mut b.p, "Table");
        let (tbl_pos, tbl_axis) =
            fk.joint_pos_axis(&b.p, "Table").unwrap_or(([0.0, 0.0, 0.84145], [1.0, 0.0, 0.0]));

        let feed_motor = b.add(
            "motor_lin",
            "FeedMotor",
            260.0,
            460.0,
            &[
                ("mode", ch("Force")),
                ("guide", ch("Free")),
                ("pos", v3(tbl_pos[0], tbl_pos[1], tbl_pos[2])),
                ("axis", v3(tbl_axis[0], tbl_axis[1], tbl_axis[2])),
                ("fn", fc(0.0)),
            ],
        );
        b.con(feed_motor, "slider", tbl_id, "frame");
        b.con(feed_motor, "guide", sad_id, "frame");

        // Scale PID gains by FabKit Table+Workpiece mass ratio ((28.451 + 2.5) / 40.0) so the
        // ballscrew servo tracks the 0 -> 12 mm ramp (0..0.07 s) and settles cleanly to 12.00 mm.
        let mass_scale = (28.45106 + 2.5) / 40.0;
        b.add(
            "ctl_pid",
            "FeedPid",
            680.0,
            460.0,
            &[
                ("meas", txt("FeedMotor | position")),
                ("sp", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.07, 0.012], [0.15, 0.012]] })),
                ("target", txt("FeedMotor | fn")),
                ("kp", n(3.2e5 * mass_scale)),
                ("ki", n(0.0)),
                ("kd", n(6.5e3 * mass_scale)),
                ("kd_tau", n(5.0e-4)),
                ("u_min", n(-6000.0)),
                ("u_max", n(6000.0)),
            ],
        );
    } else {
        // Offline fallback when local FabKit OpenUSD cache is absent.
        let table = b.add(
            "body",
            "WorkTable",
            460.0,
            460.0,
            &[("mass", n(40.0)), ("pos", v3(0.0, 0.50, 0.0))],
        );
        b.set_geom(table, box_asset("WorkTable", [0.0; 3], [0.40, 0.25, 0.08], [0.0; 3]));

        let drive = b.add(
            "motor_lin",
            "TableDrive",
            260.0,
            460.0,
            &[
                ("mode", ch("Force")),
                ("guide", ch("Prismatic")),
                ("pos", v3(0.0, 0.50, 0.0)),
                ("axis", v3(1.0, 0.0, 0.0)),
                ("fn", fc(0.0)),
            ],
        );
        b.con(drive, "slider", table, "frame");
        b.con(drive, "guide", mount, "frame");

        b.add(
            "ctl_pid",
            "TableServo",
            680.0,
            460.0,
            &[
                ("meas", txt("TableDrive | position")),
                ("sp", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.07, 0.012], [0.15, 0.012]] })),
                ("target", txt("TableDrive | fn")),
                ("kp", n(3.2e5)),
                ("ki", n(0.0)),
                ("kd", n(6.5e3)),
                ("kd_tau", n(5.0e-4)),
                ("u_min", n(-6000.0)),
                ("u_max", n(6000.0)),
            ],
        );

        if let Ok((asm, _)) = build_kit_asset(
            "cnc_vmc_3axis",
            SizePreset::Default,
            &BTreeMap::new(),
            Transform3D::from_pos_rpy([0.0, 1.4, 0.0], [0.0; 3]),
        ) {
            b.p.assemblies.push(asm);
        }
    }

    // ------------------------------------------------------------------ 3. Live Spindle Bearing Thermal Growth Network
    // Live Palmgren-type bearing loss: P_brg = |omega_spindle| * (0.28 + 0.0006 * hypot(F_x, F_y))
    // Local bearing-race thermal mass C = 0.90 J/K with h*A = 18 W/K gives τ = 0.050 s.
    let speed_meas = if fabkit.as_ref().and_then(|fk| fk.body("Spindle")).is_some() {
        "Spindle | angular velocity z"
    } else {
        let speed0 = ("speed0", Value::Param("omega_s".into()));
        let sp_sh = b.add("shaft", "SpindleShaft", 80.0, 560.0, &[("inertia", n(0.005)), speed0]);
        let sp_drv = b.add("motor_speed", "SpindleDrive", 80.0, 660.0, &[("speed", fc(spindle_w))]);
        if let Some(c) = b.p.comp_mut(sp_drv) {
            c.fn_exprs.insert("speed.const.v".into(), "omega_s".into());
        }
        b.con(sp_drv, "out", sp_sh, "shaft");
        "SpindleShaft | speed"
    };
    let sp_spd_s = b.add(
        "ctl_sensor",
        "SpindleSpeedSens",
        860.0,
        240.0,
        &[
            ("meas", txt(speed_meas)),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("default_val", Value::Param("omega_s".into())),
        ],
    );
    let cut_mag = b.add("ctl_math", "CutForceMag", 860.0, 340.0, &[("op", ch("Hypot"))]);
    let brg_pwr = b.add(
        "ctl_math",
        "BearingPowerCalc",
        1020.0,
        290.0,
        &[("op", ch("CustomExpr")), ("expr", txt("abs(u1) * (0.28 + 0.0006 * u2)"))],
    );
    let brg_act = b.add(
        "ctl_actuator",
        "BearingHeatAct",
        1020.0,
        420.0,
        &[
            ("target", txt("BearingLoss | P")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("u_min", n(0.0)),
            ("u_max", n(2000.0)),
        ],
    );
    b.con(gain_x, "out", cut_mag, "in1");
    b.con(gain_y, "out", cut_mag, "in2");
    b.con(sp_spd_s, "out", brg_pwr, "in1");
    b.con(cut_mag, "out", brg_pwr, "in2");
    b.con(brg_pwr, "out", brg_act, "in");

    let brg_loss = b.add("th_heat_source", "BearingLoss", 160.0, 600.0, &[("P", fc(0.0))]);
    let housing = b.add(
        "th_mass",
        "SpindleHousing",
        380.0,
        600.0,
        &[("c", n(0.90)), ("T0", n(293.15))],
    );
    let jacket = b.add(
        "th_convection",
        "CoolantJacket",
        600.0,
        600.0,
        &[("h", n(450.0)), ("area", n(0.04)), ("Tf", fc(293.15))],
    );
    b.con(brg_loss, "node", housing, "node");
    b.con(jacket, "surface", housing, "node");

    b.p.cases.cases = vec![
        Case::new("Stable cut (5172 rpm, a_p = 1.0 mm < a_lim = 1.66 mm)"),
        Case::new("Regenerative chatter (5172 rpm, a_p = 3.0 mm > a_lim)"),
        Case::new("Stability pocket (3774 rpm, a_p = 3.0 mm)"),
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "a_p".into(),
            unit: "m".into(),
            description: "axial depth of cut a_p (cutting force F = K * (a_p + thermal growth) * h)".into(),
            values: vec![1.0e-3, 3.0e-3, 3.0e-3],
        },
        CaseParam {
            name: "omega_s".into(),
            unit: "rad/s".into(),
            description: "spindle speed (sets the tooth-passing delay 2 pi / (4 omega_s))".into(),
            values: vec![spindle_w, spindle_w, 3774.0 * rpm_to_rad_s],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.15;
    s.dt = 1.0e-4;
    s.out_dt = 5.0e-4;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0; 3];
    b.p
}

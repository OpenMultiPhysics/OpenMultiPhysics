use crate::prelude::*;
use omp_core::geom::asset_kit::build_kit_asset;
use omp_core::geom::fabkit::{FabKitMergeOpts, merge_fabkit_into_project};
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};
use omp_cad::{SizePreset, Transform3D};
use std::collections::BTreeMap;

/// Two-station robotic arc-welding workcell (`robotic_arc_welding_cell_two_station` FabKit
/// OpenUSD SimReady rigid-body hierarchy, with offline fallback to parametric
/// `robotic_arc_welding_cell`) evaluating joint torque, base overturning moment margin
/// (`M_tip / M_stab`), reach, and cycle time across payload / extension cases with an embedded
/// `OptSetup` optimization problem.
///
/// Modelling note: the overturning moment, the shoulder torque and the optimization use the lumped
/// planar 2-link model below (`Pedestal`, `UpperArm`, `Forearm`, `WeldPayload`, masses given as
/// inertia-only bodies without geometry). It is a stand-in with representative masses, not the
/// dynamics of the FabKit welding robot: the FabKit `Cell_Robot*` links (lower arm 38.0 kg, arm
/// housing 11.6 kg, forearm 17.5 kg) are only driven kinematically in sync with `t_move` / `q_reach`
/// for the 3D view and are not part of the reaction at `PedestalAnchor`.
///
/// Analytic checks (Rigid-body statics / ISO 10218-2 pedestal tipping check, `g = 9.81 m/s^2`):
/// - Steel pedestal (`M_ped = 240 kg`, square base width `B = 0.56 m`, half-width `b = 0.28 m`,
///   height `H0 = 0.70 m`) anchored at `(0, 0, 0)` via `PedestalAnchor` (`fixed_joint`).
///   Unbolted pedestal stabilizing gravity moment about the front edge:
///     `M_stab = M_ped * g * b = 240.0 * 9.81 * 0.28 = 659.23 N*m`.
///   This screening limit leaves out the arm and payload weight, which would add to it
///   (`F_z * b = 846 N*m` with 308 kg in case 0), so it errs on the safe side.
/// - Articulated welding manipulator mounted atop pedestal (`UpperArm` `m1 = 32 kg`, `L1 = 0.80 m`;
///   `Forearm` `m2 = 18 kg`, `L2 = 0.70 m`; `WeldPayload` `m_pay` at `L = 1.50 m`) starts upright
///   at `q2 = 0` and pitches forward by `q_reach` rad over `t_move` s, then dwells to `t = 4.5 s`.
///   Simultaneously, the merged FabKit 6-axis welding robot
///   (`Cell_RobotTurret`..`Cell_RobotToolFlange`) articulates synchronously over `t_move` toward
///   Station A while `StationTurntable`, `FixtureA`, `FixtureB`, and `ServiceAccessDoor` are locked.
/// - Exact horizontal reach at dwell: `R_h = 1.50 * sin(q_reach)`.
/// - Exact static shoulder / overturning moment at dwell:
///     `M_tip = sin(q_reach) * g * (32*0.40 + 18*1.15 + m_pay*1.50)`
///           `= sin(q_reach) * (328.635 + 14.715 * m_pay) N*m`.
/// - The stepped move adds inertial moment, so the tipping check uses the peak of `|T|` over the run,
///   not the dwell value. Parametric cases (static dwell / peak over the move):
///   * Case 0 (`m_pay = 18 kg`, `q_reach = 1.5708 rad`, `t_move = 3.5 s`): `R_h = 1.50 m`,
///     593.5 / 658.9 N*m, just inside `M_stab`.
///   * Case 1 (`m_pay = 10 kg`, `q_reach = 1.05 rad`, `t_move = 2.5 s`): `R_h = 1.30 m`,
///     412.7 / 475.4 N*m.
///   * Case 2 (`m_pay = 30 kg`, `q_reach = 1.5708 rad`, `t_move = 2.5 s`): `R_h = 1.50 m`,
///     770.1 / 955.8 N*m, beyond `M_stab`: this pedestal needs floor anchor bolts.
/// - Optimization (`OptSetup`): `[q_reach, t_move]` at `m_pay = 18 kg`, minimizing
///   `t_move - 0.8 sin(q_reach)` with `q_reach >= 1.05 rad` (seam at 1.30 m reach),
///   `1.0 <= t_move <= 4.0 s` and `max |T| <= M_stab`. The optimum sits on the reach bound with the
///   shortest move that keeps the peak at `M_stab`: `t_move = 1.98 s` (bisection on `t_move`).
pub fn build() -> Project {
    const H0: f64 = 0.70;
    const L1: f64 = 0.80;
    const L2: f64 = 0.70;
    const M_PED: f64 = 240.0;
    const M1: f64 = 32.0;
    const M2: f64 = 18.0;
    const G: f64 = 9.81;
    const B_HALF: f64 = 0.28;
    let m_stab = M_PED * G * B_HALF; // 659.23 N*m

    let desc = format!(
        "How fast may a welding arm swing out on a free-standing pedestal before the pedestal tips? \
         The plot of `PedestalAnchor | reaction |T|` shows the overturning moment of each move \
         against the stabilizing moment M_stab = M_ped·g·b = {m_stab:.2} N·m (240 kg pedestal, \
         half-width 0.28 m; arm and payload weight are left out, so the limit errs on the safe side), \
         and an embedded `OptSetup` finds the shortest safe move. Model: a lumped planar 2-link arm \
         (`UpperArm` 32 kg / 0.80 m, `Forearm` 18 kg / 0.70 m, `WeldPayload` m_pay at 1.50 m) pitches \
         from upright to q_reach in t_move. The visible welding cell (`robotic_arc_welding_cell_two_station` \
         kit; offline fallback: parametric `robotic_arc_welding_cell`) moves in step for the 3D view and \
         is not part of the reaction. Dwell moment: M_tip = sin(q_reach)·(328.64 + 14.715·m_pay) N·m. \
         Peaks over the move exceed it: 18 kg, 90°, 3.5 s: 593.5 static, 659 peak; 10 kg, 1.05 rad, \
         2.5 s: 412.7 static, 475 peak; 30 kg, 90°, 2.5 s: 770.1 static, 956 peak (tips without \
         anchor bolts). Optimum with a 1.30 m reach requirement (q_reach >= 1.05 rad): t_move = 1.98 s."
    );

    let mut b = B::new(
        "Robotic welding workcell reach, tipping margin & cycle-time optimization",
        &desc,
    );

    b.note(
        40.0,
        -40.0,
        "Top: FloorAnchor -> PedestalAnchor (overturning reaction |T|) -> Pedestal -> J2Shoulder -> UpperArm -> J3Elbow -> Forearm -> WeldPayload. Bottom: FabKit two-station robotic arc-welding cell.",
    );

    // Load FabKit OpenUSD SimReady two-station robotic arc-welding cell rotated +90 deg about Z
    // so RobotBase sits at (0, 0, 0) and StationTurntable faces +X (x = 1.62 m) along the reach
    // direction. Drive the 6 real welding robot joints synchronously over t_move and lock the
    // turntable, station fixtures, and service door.
    let cell_loaded = if let Some(cell) = merge_fabkit_into_project(
        &mut b.p,
        "robotic_arc_welding_cell_two_station",
        &FabKitMergeOpts {
            prefix: "Cell_".into(),
            pos: [1.345, 0.475, 0.0],
            rot_deg: [0.0, 0.0, 90.0],
            canvas_origin: [60.0, 420.0],
            fix_root: Some(true),
            ..Default::default()
        },
    ) {
        for j in ["StationTurntable", "FixtureA", "FixtureB", "ServiceAccessDoor"] {
            cell.lock_joint(&mut b.p, j);
        }
        // Actuate the 6 real FabKit welding robot joints smoothly within their USD travel limits
        // (RobotLowerArm [-24, +30] deg, RobotArmHousing [-95, +45] deg), synchronized with
        // t_move and q_reach so Cell_RobotToolFlange reaches directly over the Station A
        // weldment_butt_plate at [1.28, -0.05, 1.025] without intersecting StationTurntable.
        for (jname, y1_default, y1_expr) in [
            ("RobotTurret", -0.08, None),
            ("RobotLowerArm", 0.45, Some("0.29 * q_reach")),
            ("RobotArmHousing", 0.25, Some("0.16 * q_reach")),
            ("RobotForearm", 0.0, None),
            ("RobotWrist", 0.05, None),
            ("RobotToolFlange", 0.0, None),
        ] {
            if let Some(cid) = cell.set_motor(
                &mut b.p,
                jname,
                "Angle",
                FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.80, y1: y1_default },
            ) && let Some(c) = b.p.comp_mut(cid)
            {
                c.fn_exprs.insert("fn.step.t1".into(), "t_move".into());
                if let Some(expr) = y1_expr {
                    c.fn_exprs.insert("fn.step.y1".into(), expr.into());
                }
            }
        }
        // Mount a compact parametric butt-weld steel workpiece on Station A (FixtureA) so CAD
        // mass and interference KPIs evaluate the welded part without duplicating the workcell.
        if let Ok((asm, _)) = build_kit_asset(
            "weldment_butt_plate",
            SizePreset::Default,
            &BTreeMap::new(),
            Transform3D::from_translation([1.28, -0.05, 1.02]),
        ) {
            b.p.assemblies.push(asm);
        }
        true
    } else {
        false
    };

    // Offline fallback when FabKit cache is absent: attach parametric robotic arc-welding cell.
    if !cell_loaded {
        let mut ov = BTreeMap::new();
        ov.insert("robot_reach".into(), 1.65);
        ov.insert("track_length".into(), 0.0);
        ov.insert("table_diameter".into(), 0.70);
        if let Ok((asm, _)) = build_kit_asset(
            "robotic_arc_welding_cell",
            SizePreset::Default,
            &ov,
            Transform3D::from_translation([0.74, 0.0, 0.0]),
        ) {
            b.p.assemblies.push(asm);
        }
    }

    // ------------------------------------------------------------------ 1. Pedestal & Overturning Anchor
    // When the FabKit welding cell loads, keep the analytical overturning-moment submodel
    // (Pedestal -> UpperArm -> Forearm -> WeldPayload) as pure lumped-inertia bodies without
    // primitive box geometry so no placeholder boxes superimpose on the real FabKit robot or
    // sweep through Cell_StationTurntable.
    let clear_geom = |p: &mut Project, cid: u32| {
        if let Some(aid) = p.comp(cid).and_then(|c| c.geom.as_ref().map(|g| g.asset_id)) {
            if let Some(c) = p.comp_mut(cid) {
                c.geom = None;
            }
            if !p.is_geometry_referenced(aid) {
                p.geometries.retain(|g| g.id != aid);
            }
        }
    };

    let floor = b.add("ground", "FloorAnchor", 60.0, 240.0, &[]);

    let pedestal = b.add(
        "body",
        "Pedestal",
        340.0,
        240.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(M_PED)),
            ("inertia", v3(16.07, 16.07, 12.54)),
            ("pos", v3(0.0, 0.0, 0.5 * H0)),
        ],
    );
    if cell_loaded {
        clear_geom(&mut b.p, pedestal);
    } else {
        b.set_geom(pedestal, box_asset("Pedestal", [0.0; 3], [0.56, 0.56, H0], [0.0; 3]));
        if let Some(c) = b.p.comp_mut(pedestal) {
            c.material = Some("steel_s355".into());
        }
    }

    let anchor = b.add(
        "fixed_joint",
        "PedestalAnchor",
        200.0,
        240.0,
        &[("pos", v3(0.0, 0.0, 0.0))],
    );
    b.con(anchor, "A", pedestal, "frame");
    b.con(anchor, "B", floor, "frame");

    // ------------------------------------------------------------------ 2. Articulated Welding Arm & Variable Payload
    let upper = b.add(
        "body",
        "UpperArm",
        620.0,
        240.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(M1)),
            ("inertia", v3(1.75, 1.75, 0.09)),
            ("pos", v3(0.0, 0.0, H0 + 0.5 * L1)),
        ],
    );
    if cell_loaded {
        clear_geom(&mut b.p, upper);
    } else {
        b.set_geom(upper, box_asset("UpperArm", [0.0; 3], [0.13, 0.13, L1], [0.0; 3]));
        if let Some(c) = b.p.comp_mut(upper) {
            c.material = Some("al_6061_t6".into());
        }
    }

    let j2 = b.add(
        "motor_rot",
        "J2Shoulder",
        480.0,
        240.0,
        &[
            ("mode", ch("Angle")),
            ("guide", ch("Revolute")),
            ("pos", v3(0.0, 0.0, H0)),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.8, y1: 1.05 })),
        ],
    );
    if let Some(c) = b.p.comp_mut(j2) {
        c.fn_exprs.insert("fn.step.t1".into(), "t_move".into());
        c.fn_exprs.insert("fn.step.y1".into(), "q_reach".into());
    }
    b.con(j2, "rotor", upper, "frame");
    b.con(j2, "stator", pedestal, "frame");

    let forearm = b.add(
        "body",
        "Forearm",
        900.0,
        240.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(M2)),
            ("inertia", v3(0.75, 0.75, 0.03)),
            ("pos", v3(0.0, 0.0, H0 + L1 + 0.5 * L2)),
        ],
    );
    if cell_loaded {
        clear_geom(&mut b.p, forearm);
    } else {
        b.set_geom(forearm, box_asset("Forearm", [0.0; 3], [0.10, 0.10, L2], [0.0; 3]));
        if let Some(c) = b.p.comp_mut(forearm) {
            c.material = Some("al_6061_t6".into());
        }
    }

    let j3 = b.add(
        "motor_rot",
        "J3Elbow",
        760.0,
        240.0,
        &[
            ("mode", ch("Angle")),
            ("guide", ch("Revolute")),
            ("pos", v3(0.0, 0.0, H0 + L1)),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("fn", fc(0.0)),
        ],
    );
    b.con(j3, "rotor", forearm, "frame");
    b.con(j3, "stator", upper, "frame");

    let payload = b.add(
        "body",
        "WeldPayload",
        1180.0,
        240.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", Value::Param("m_pay".into())),
            ("inertia", v3(0.06, 0.06, 0.06)),
            ("pos", v3(0.0, 0.0, H0 + L1 + L2)),
        ],
    );
    if cell_loaded {
        clear_geom(&mut b.p, payload);
    } else {
        b.set_geom(payload, box_asset("WeldPayload", [0.0; 3], [0.14, 0.14, 0.14], [0.0; 3]));
        if let Some(c) = b.p.comp_mut(payload) {
            c.material = Some("steel_aisi304".into());
        }
    }

    let flange = b.add(
        "fixed_joint",
        "ToolFlange",
        1040.0,
        240.0,
        &[("pos", v3(0.0, 0.0, H0 + L1 + L2))],
    );
    b.con(flange, "A", payload, "frame");
    b.con(flange, "B", forearm, "frame");

    // ------------------------------------------------------------------ 3. Multi-Case Sweep & Optimization Setup
    b.p.cases.cases = vec![
        Case::new("Nominal dress-pack (18 kg, 90 deg full reach, 3.5 s move)"),
        Case::new("Light torch (10 kg, 60 deg reach, 2.5 s move)"),
        Case::new("Overload check (30 kg, 90 deg full reach, 2.5 s move, tips)"),
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "m_pay".into(),
            unit: "kg".into(),
            description: "end-effector welding torch and dress-pack payload mass".into(),
            values: vec![18.0, 10.0, 30.0],
        },
        CaseParam {
            name: "q_reach".into(),
            unit: "rad".into(),
            description: "shoulder forward reach pitch angle from vertical (pi/2 = horizontal)".into(),
            values: vec![std::f64::consts::FRAC_PI_2, 1.05, std::f64::consts::FRAC_PI_2],
        },
        CaseParam {
            name: "t_move".into(),
            unit: "s".into(),
            description: "point-to-point indexing move duration".into(),
            values: vec![3.5, 2.5, 2.5],
        },
    ];

    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar {
                param: "q_reach".into(),
                kind: VarKind::Continuous { lo: 1.05, hi: std::f64::consts::FRAC_PI_2, log_scale: false },
                unit: "rad".into(),
                initial: Some(1.10),
            },
            DesignVar {
                param: "t_move".into(),
                kind: VarKind::Continuous { lo: 1.0, hi: 4.0, log_scale: false },
                unit: "s".into(),
                initial: Some(2.5),
            },
        ],
        objectives: vec![Objective {
            name: "Cycle time minus horizontal reach".into(),
            expr: "t_move - 0.8 * sin(q_reach)".into(),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: "s".into(),
        }],
        constraints: vec![Constraint {
            name: "Peak base overturning moment over the move <= M_stab".into(),
            expr: "max(\"PedestalAnchor.reaction |T|\")".into(),
            op: CmpOp::Le,
            limit: m_stab,
            tol: 0.0,
        }],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 8,
            max_evals: 20,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 4.5;
    s.dt = 2e-3;
    s.out_dt = 2e-2;
    s.integrator = Integrator::EulerImplicit;
    s.gravity = [0.0, 0.0, -G];
    b.p
}

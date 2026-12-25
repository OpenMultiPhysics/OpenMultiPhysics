//! Six-DOF articulated industrial manipulator arm executing smooth minimum-jerk joint trajectories with analytical FK and gravity torque verification.
use crate::prelude::*;
use BoolOpOrMod::Union;

// Neutral 6-DOF anthropomorphic serial manipulator geometry [m] and link masses [kg]:
// All links start horizontally aligned along +X at shoulder height H0 = 0.20 m (q = 0 home pose):
//   J1: waist yaw (+Z) at (0, 0, 0)
//   J2: shoulder pitch (-Y, positive lifts arm up) at (0, 0, H0)
//   J3: elbow pitch (-Y) at (L2, 0, H0)
//   J4: forearm roll (+X) at (L2 + L3, 0, H0)
//   J5: wrist pitch (-Y) at (L2 + L3 + LW1, 0, H0)
//   J6: tool flange roll (+X) at (L2 + L3 + LW1 + LW2, 0, H0)
const H0: f64 = 0.20;
const L2: f64 = 0.45;
const L3: f64 = 0.40;
const LW1: f64 = 0.10;
const LW2: f64 = 0.10;
const LT: f64 = 0.12;
const G: f64 = 9.81;

const MASS: [f64; 6] = [6.0, 7.0, 4.0, 1.2, 1.0, 2.0];
const NAMES: [&str; 6] = ["Turret", "UpperArm", "Forearm", "Wrist1", "Wrist2", "EndEffector"];
const Q_MID_DEG: [f64; 6] = [45.0, 40.0, -55.0, 30.0, -25.0, 60.0];

// Motion schedule (t_end = 3.0 s):
//   0.0..1.2 s: minimum-jerk quintic move from q_home = 0 to q_mid
//   1.2..1.8 s: static dwell at q_mid (midpoint t_mid = 1.5 s, zero velocity & acceleration)
//   1.8..2.7 s: minimum-jerk quintic return to q_home = 0
//   2.7..3.0 s: static horizontal dwell at q_home = 0 (direct cantilever torque check tau_J2 = sum(m_i*g*x_i))
const T_MOVE1: f64 = 1.2;
const T_DWELL1_END: f64 = 1.8;
const T_MOVE2_END: f64 = 2.7;
const T_END: f64 = 3.0;
const TAB_DT: f64 = 0.01;

/// Smooth quintic minimum-jerk joint profile `[t, q_rad]` visiting `q_target_deg` with static dwells.
fn joint_table(q_target_deg: f64) -> Vec<[f64; 2]> {
    let q_tgt = q_target_deg.to_radians();
    let n = ((T_END / TAB_DT).round() as usize).max(1);
    let mut pts = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let t = (k as f64) * TAB_DT;
        let s = if t <= T_MOVE1 {
            min_jerk(t / T_MOVE1)
        } else if t <= T_DWELL1_END {
            1.0
        } else if t <= T_MOVE2_END {
            1.0 - min_jerk((t - T_DWELL1_END) / (T_MOVE2_END - T_DWELL1_END))
        } else {
            0.0
        };
        pts.push([t, q_tgt * s]);
    }
    pts
}

/// Bolted base flange of the arm.
fn flange_asset() -> GeometryAsset {
    let post = |z0: f64, z1: f64, radius: f64| GeomOp::Cylinder {
        a: pv3([0.0, 0.0, z0]),
        b: pv3([0.0, 0.0, z1]),
        radius: pnum(radius),
    };
    let mut shapes = vec![("Flange", Union, post(0.0, 0.025, 0.14))];
    for (name, x, y) in [("Bolt 1", 0.115, 0.0), ("Bolt 2", 0.0, 0.115), ("Bolt 3", -0.115, 0.0), ("Bolt 4", 0.0, -0.115)]
    {
        let head = GeomOp::Cylinder { a: pv3([x, y, 0.024]), b: pv3([x, y, 0.036]), radius: pnum(0.012) };
        shapes.push((name, Union, head));
    }
    cad_csg("BasePedestal", shapes)
}

/// First wrist housing: pitch boss in the forearm fork, roll drive along X and the fork of the second wrist pitch.
fn wrist1_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let block = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    cad_csg(
        "Wrist1",
        vec![
            ("Pitch boss", Union, cyl([-0.05, -0.025, 0.0], [-0.05, 0.025, 0.0], 0.03)),
            ("Roll drive", Union, cyl([-0.05, 0.0, 0.0], [0.022, 0.0, 0.0], 0.032)),
            ("Fork bridge", Union, block([0.018, 0.0, 0.0], [0.014, 0.07, 0.05])),
            ("Fork cheek left", Union, block([0.035, 0.029, 0.0], [0.03, 0.012, 0.05])),
            ("Fork cheek right", Union, block([0.035, -0.029, 0.0], [0.03, 0.012, 0.05])),
            ("Fork eye left", Union, cyl([0.05, 0.023, 0.0], [0.05, 0.035, 0.0], 0.029)),
            ("Fork eye right", Union, cyl([0.05, -0.035, 0.0], [0.05, -0.023, 0.0], 0.029)),
        ],
    )
}

/// Second wrist housing: pitch boss in the fork of the first, and the roll drive of the tool flange.
fn wrist2_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    cad_csg(
        "Wrist2",
        vec![
            ("Pitch boss", Union, cyl([-0.05, -0.021, 0.0], [-0.05, 0.021, 0.0], 0.027)),
            ("Housing", Union, cyl([-0.05, 0.0, 0.0], [0.036, 0.0, 0.0], 0.029)),
            ("Tool flange", Union, cyl([0.034, 0.0, 0.0], [0.05, 0.0, 0.0], 0.034)),
        ],
    )
}

/// Two-finger gripper on a flange.
fn tool_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let block = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let mut shapes = vec![
        ("Flange", Union, cyl([-0.06, 0.0, 0.0], [-0.044, 0.0, 0.0], 0.036)),
        ("Housing", Union, block([-0.02, 0.0, 0.0], [0.052, 0.078, 0.06])),
    ];
    for (finger, pad, s) in [("Finger left", "Pad left", -1.0), ("Finger right", "Pad right", 1.0)] {
        shapes.push((finger, Union, block([0.031, s * 0.03, 0.0], [0.058, 0.01, 0.026])));
        shapes.push((pad, Union, block([0.045, s * 0.0235, 0.0], [0.028, 0.004, 0.022])));
    }
    cad_csg("EndEffector", shapes)
}

/// Six-DOF articulated industrial manipulator arm with smooth minimum-jerk joint motion profiles
/// verifying 3D analytical forward kinematics and static gravity-holding joint torques.
///
/// Analytic checks (g = 9.81 m/s^2, exact at static dwells where q_dot = q_ddot = 0):
/// - Home horizontal dwell (t in [2.7, 3.0] s, q = [0, 0, 0, 0, 0, 0]):
///   * EndEffector CoM at (1.11000, 0.00000, 0.20000) m; TCP at (1.17000, 0.00000, 0.20000) m.
///   * Shoulder gravity torque: tau_J2 = sum_{i=2..6} m_i * g * x_i
///     = 9.81 * (7.0*0.225 + 4.0*0.650 + 1.2*0.900 + 1.0*1.000 + 2.0*1.110) = 83.140 N*m;
///     elbow tau_J3 = 31.490 N*m; wrist pitch tau_J5 = 3.630 N*m; tau_J1 = tau_J4 = tau_J6 = 0.000 N*m.
/// - Midpoint 3D waypoint dwell (t_mid = 1.5 s, q_mid = [45, 40, -55, 30, -25, 60] deg):
///   * Exact 3D forward kinematics places EndEffector CoM at (0.64968, 0.69749, 0.26575) m
///     (TCP at (0.67384, 0.73958, 0.23046) m).
///   * Exact 3D static gravity-holding torques:
///     tau_J1 = 0.000 N*m, tau_J2 = 69.311 N*m, tau_J3 = 29.745 N*m,
///     tau_J4 = 0.741 N*m, tau_J5 = 2.355 N*m, tau_J6 = 0.000 N*m.
pub fn build() -> Project {
    let x_com_home = [
        0.0,
        0.5 * L2,
        L2 + 0.5 * L3,
        L2 + L3 + 0.5 * LW1,
        L2 + L3 + LW1 + 0.5 * LW2,
        L2 + L3 + LW1 + LW2 + 0.5 * LT,
    ];
    let tau_j2_home: f64 = (1..6).map(|k| MASS[k] * G * x_com_home[k]).sum();
    let tau_j3_home: f64 = (2..6).map(|k| MASS[k] * G * (x_com_home[k] - L2)).sum();
    let tau_j5_home: f64 = (4..6).map(|k| MASS[k] * G * (x_com_home[k] - (L2 + L3 + LW1))).sum();

    let desc = format!(
        "Six-DOF anthropomorphic articulated industrial manipulator arm (1.17 m full horizontal reach, \
         6 rigid links totaling 21.2 kg: Turret, UpperArm, Forearm, Wrist1, Wrist2, EndEffector) driven by \
         six Angle-controlled Rotary Motors (J1 waist yaw, J2 shoulder pitch, J3 elbow pitch, J4 forearm roll, \
         J5 wrist pitch, J6 tool roll). Each joint follows a C^2-smooth quintic minimum-jerk trajectory \
         (s(u) = 10u^3 - 15u^4 + 6u^5) from horizontal home q = 0 to 3D waypoint \
         q_mid = [45, 40, -55, 30, -25, 60] deg (t = 0.0–1.2 s), dwells statically across t_mid = 1.5 s \
         (1.2–1.8 s), returns smoothly to horizontal home (1.8–2.7 s), and dwells horizontally (2.7–3.0 s). \
         Analytic checks: (1) At t_mid = 1.5 s, exact 3D forward kinematics places EndEffector CoM at \
         (0.6497, 0.6975, 0.2658) m with static gravity-holding joint torques J2 = 69.31 N·m, J3 = 29.74 N·m, \
         J4 = 0.741 N·m, J5 = 2.355 N·m (J1 = J6 = 0); (2) During the horizontal dwell (t = 2.85 s, q = 0), \
         EndEffector CoM is at (1.1100, 0.0000, 0.2000) m and shoulder static gravity torque equals \
         tau_J2 = sum(m_i*g*x_i) = {tau_j2_home:.2} N·m (elbow J3 = {tau_j3_home:.2} N·m, wrist J5 = {tau_j5_home:.2} N·m). \
         Plot EndEffector | position x / y / z, J1..J6 | angle, and J2 / J3 / J4 / J5 | torque."
    );

    let mut b = B::new("Six-DOF manipulator arm - smooth trajectory & FK/torque check", &desc);
    b.note(
        40.0,
        -40.0,
        "Left-to-right serial kinematic chain: Base -> J1..J6 Angle-controlled Rotary Motors (quintic minimum-jerk with dwells at t_mid = 1.5 s and t = 2.85 s) -> EndEffector.",
    );

    let base = b.add("ground", "Base", 60.0, 220.0, &[]);
    let floor = b.add("floor", "Floor", 60.0, 360.0, &[("friction", n(0.6)), ("restitution", n(0.05))]);
    b.set_geom(floor, box_asset("Floor", [0.40, 0.25, -0.03], [2.4, 2.0, 0.06], [0.0; 3]));
    let flange = b.add("body", "BasePedestal", 60.0, 290.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))]);
    b.set_geom(flange, flange_asset());
    b.p.comp_mut(flange).unwrap().material = Some("steel_s355".into());

    let joint_pos = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, H0],
        [L2, 0.0, H0],
        [L2 + L3, 0.0, H0],
        [L2 + L3 + LW1, 0.0, H0],
        [L2 + L3 + LW1 + LW2, 0.0, H0],
    ];
    let joint_axes = [
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
    ];
    let body_pos = [
        [0.0, 0.0, 0.5 * H0],
        [x_com_home[1], 0.0, H0],
        [x_com_home[2], 0.0, H0],
        [x_com_home[3], 0.0, H0],
        [x_com_home[4], 0.0, H0],
        [x_com_home[5], 0.0, H0],
    ];
    let body_size = [
        [0.16, 0.16, H0],
        [L2, 0.09, 0.09],
        [L3, 0.08, 0.08],
        [LW1, 0.07, 0.07],
        [LW2, 0.065, 0.065],
        [LT, 0.08, 0.08],
    ];

    let link_mats = ["steel_s355", "al_6061_t6", "steel_aisi304", "al_6061_t6", "steel_s355", "cfrp_t300_epoxy"];
    let mut parent = base;
    for k in 0..6 {
        let jx = 220.0 + 260.0 * (k as f32);
        let bx = jx + 130.0;
        let link = b.add(
            "body",
            NAMES[k],
            bx,
            220.0,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(MASS[k])),
                ("inertia", box_inertia(MASS[k], body_size[k])),
                ("pos", v3(body_pos[k][0], body_pos[k][1], body_pos[k][2])),
            ],
        );
        b.p.comp_mut(link).unwrap().material = Some(link_mats[k].into());
        match k {
            0 => _ = import_step(&mut b, link, "cobot_turret"),
            1 => _ = import_step(&mut b, link, "cobot_upper_450"),
            2 => _ = import_step(&mut b, link, "cobot_forearm_400"),
            3 => _ = b.set_geom(link, wrist1_asset()),
            4 => _ = b.set_geom(link, wrist2_asset()),
            _ => _ = b.set_geom(link, tool_asset()),
        }

        let mot = b.add(
            "motor_rot",
            &format!("J{}", k + 1),
            jx,
            220.0,
            &[
                ("mode", ch("Angle")),
                ("pos", v3(joint_pos[k][0], joint_pos[k][1], joint_pos[k][2])),
                ("axis", v3(joint_axes[k][0], joint_axes[k][1], joint_axes[k][2])),
                ("guide", ch("Revolute")),
                ("fn", f(FnSpec::Table { pts: joint_table(Q_MID_DEG[k]) })),
            ],
        );
        b.con(mot, "rotor", link, "frame");
        b.con(mot, "stator", parent, "frame");
        parent = link;
    }

    let st = &mut b.p.study;
    st.kind = StudyKind::Transient;
    st.integrator = Integrator::Hht;
    st.gravity = [0.0, 0.0, -G];
    st.t_end = T_END;
    st.dt = 1e-3;
    st.out_dt = 0.01;
    b.p
}

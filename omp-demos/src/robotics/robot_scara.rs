//! SCARA robot: two vertical-axis arms, a vertical quill and a tool rotation doing a pick-and-place cycle.
use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

const A1: f64 = 0.25; // first arm [m]
const A2: f64 = 0.225; // second arm [m]
const Z1: f64 = 0.30; // height of the first joint axis [m]
const Z2: f64 = 0.35; // height of the second joint axis [m]
const HOME: [f64; 2] = [0.30, 0.0];
const PICK: [f64; 2] = [0.33, 0.18];
const PLACE: [f64; 2] = [0.33, -0.18];
const DZ: f64 = -0.10; // quill stroke down [m]
const TAB_DT: f64 = 0.02;

/// Joint angles of the two arms for a tool point (x, y), elbow to the right [rad].
fn ik(x: f64, y: f64) -> (f64, f64) {
    let c2 = (x * x + y * y - A1 * A1 - A2 * A2) / (2.0 * A1 * A2);
    let q2 = -c2.acos();
    let q1 = y.atan2(x) - (A2 * q2.sin()).atan2(A1 + A2 * q2.cos());
    (q1, q2)
}

/// (name, tool point, quill displacement, rotation of the tool about the quill [rad], duration [s]).
fn cycle() -> Vec<(&'static str, [f64; 2], f64, f64, f64)> {
    let pi = std::f64::consts::PI;
    vec![
        ("hold", HOME, 0.0, 0.0, 0.2),
        ("to pick", PICK, 0.0, 0.0, 0.7),
        ("down", PICK, DZ, 0.0, 0.3),
        ("grip", PICK, DZ, 0.0, 0.2),
        ("up", PICK, 0.0, 0.0, 0.3),
        ("to place", PLACE, 0.0, pi, 0.8),
        ("down", PLACE, DZ, pi, 0.3),
        ("release", PLACE, DZ, pi, 0.2),
        ("up", PLACE, 0.0, pi, 0.3),
        ("home", HOME, 0.0, 0.0, 0.7),
        ("hold", HOME, 0.0, 0.0, 0.3),
    ]
}

/// Motion tables of J1, J2, the quill and the tool rotation from the ready pose: straight lines in the plane with a
/// minimum-jerk time law through the inverse kinematics.
fn trajectory() -> (Vec<f64>, Vec<[f64; 4]>) {
    let (q10, q20) = ik(HOME[0], HOME[1]);
    let mut t = 0.0;
    let (mut times, mut rows) = (vec![0.0], vec![[0.0; 4]]);
    let (mut p0, mut z0, mut a0) = (HOME, 0.0, 0.0);
    for (_, xy, dz, q4, dur) in cycle() {
        let n = ((dur / TAB_DT).round() as usize).max(1);
        for k in 1..=n {
            let s = min_jerk(k as f64 / n as f64);
            let (q1, q2) = ik(p0[0] + (xy[0] - p0[0]) * s, p0[1] + (xy[1] - p0[1]) * s);
            t += dur / n as f64;
            times.push(t);
            rows.push([q1 - q10, q2 - q20, z0 + (dz - z0) * s, a0 + (q4 - a0) * s]);
        }
        p0 = xy;
        z0 = dz;
        a0 = q4;
    }
    (times, rows)
}

/// Fixed column: bolted floor flange, tube and the housing of the first joint drive.
fn column_asset() -> GeometryAsset {
    let post = |z0: f64, z1: f64, radius: f64| GeomOp::Cylinder {
        a: pv3([0.0, 0.0, z0]),
        b: pv3([0.0, 0.0, z1]),
        radius: pnum(radius),
    };
    let mut shapes = vec![
        ("Floor flange", Union, post(0.0, 0.025, 0.105)),
        ("Tube", Union, post(0.0, Z1 - 0.06, 0.062)),
        ("Drive housing", Union, post(Z1 - 0.085, Z1 - 0.035, 0.07)),
        ("Joint collar", Union, post(Z1 - 0.04, Z1 - 0.027, 0.045)),
    ];
    for (name, x, y) in [("Bolt 1", 0.084, 0.0), ("Bolt 2", 0.0, 0.084), ("Bolt 3", -0.084, 0.0), ("Bolt 4", 0.0, -0.084)]
    {
        let head = GeomOp::Cylinder { a: pv3([x, y, 0.024]), b: pv3([x, y, 0.034]), radius: pnum(0.01) };
        shapes.push((name, Union, head));
    }
    cad_csg("BaseColumn", shapes)
}

/// Spline shaft of the vertical axis with a stop collar at the top and the tool flange at the bottom.
fn quill_asset() -> GeometryAsset {
    let post = |z0: f64, z1: f64, radius: f64| GeomOp::Cylinder {
        a: pv3([0.0, 0.0, z0]),
        b: pv3([0.0, 0.0, z1]),
        radius: pnum(radius),
    };
    cad_csg(
        "Quill",
        vec![
            ("Spline shaft", Union, post(-0.15, 0.15, 0.015)),
            ("Stop collar", Union, post(0.135, 0.15, 0.022)),
            ("Tool flange", Union, post(-0.15, -0.138, 0.024)),
        ],
    )
}

/// Parallel gripper below the tool flange: housing and two fingers with pads.
fn gripper_asset() -> GeometryAsset {
    let block = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let mut shapes = vec![("Housing", Union, block([0.0, 0.0, 0.009], [0.06, 0.04, 0.022]))];
    for (finger, pad, s) in [("Finger left", "Pad left", -1.0), ("Finger right", "Pad right", 1.0)] {
        shapes.push((finger, Union, block([s * 0.0245, 0.0, -0.008], [0.009, 0.022, 0.024])));
        shapes.push((pad, Union, block([s * 0.0195, 0.0, -0.014], [0.003, 0.018, 0.012])));
    }
    cad_csg("Gripper", shapes)
}

/// Shallow locating tray of the pick and place stations.
fn station_asset(name: &str) -> GeometryAsset {
    let block = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    cad_csg(
        name,
        vec![
            ("Tray", Union, block([0.0, 0.0, 0.0], [0.09, 0.09, 0.01])),
            ("Pocket", Subtract, block([0.0, 0.0, 0.0045], [0.066, 0.066, 0.005])),
        ],
    )
}

pub fn build() -> Project {
    let mut b = B::new(
        "SCARA robot pick and place",
        "A SCARA robot (two 0.25 m / 0.225 m horizontal arms of 4 kg and 3 kg, a 1.2 kg vertical quill with a 1 kg gripper including a lumped part, 0.1 m stroke) moves its gripper (the 1 kg gripper mass includes a nominal part) from a pick point to a place point 0.36 m to the side with a 180° tool turn, then returns home (4.3 s cycle). The brass `Workpiece` disc is fixed scenery at the pick station: it is not grasped or carried, and the part mass travels as a lumped part of the gripper. The two arm joints and the tool rotation are Rotary Motors in Angle control, the quill is a Linear Actuator in Position control; their set-points are the joint-space image (inverse kinematics with the elbow to the right) of straight tool-point lines with a minimum-jerk time law, sampled every 20 ms. Analytic check: the vertical axes carry no gravity, so J1 and J2 need torque only for the acceleration (peaks of 1.0 N·m and 1.5 N·m in the run), while the quill actuator holds the weight (m_quill + m_gripper)·g = 2.2·9.81 = 21.58 N at every dwell point (the run gives 21.58 N). The gripper reaches the pick point (0.33, 0.18) m and the place point (0.33, −0.18) m at the commanded height of 0.03 m (error below 1e-6 m) and returns to (0.30, 0).",
    );
    let (q10, q20) = ik(HOME[0], HOME[1]);
    let elbow = [A1 * q10.cos(), A1 * q10.sin()];
    let tcp = [elbow[0] + A2 * (q10 + q20).cos(), elbow[1] + A2 * (q10 + q20).sin()];
    let (times, rows) = trajectory();
    let col = |j: usize| f(FnSpec::Table { pts: times.iter().zip(&rows).map(|(t, r)| [*t, r[j]]).collect() });
    let column = b.add("ground", "Column", 60.0, 300.0, &[]);
    // Grounded work table (top at z = 0) and cylindrical SCARA base column reaching z = 0..Z1
    let table = b.add("floor", "WorkTable", 60.0, 440.0, &[("friction", n(0.6)), ("restitution", n(0.05))]);
    b.set_geom(table, box_asset("WorkTable", [0.20, 0.0, -0.03], [0.90, 0.80, 0.06], [0.0; 3]));
    let base_col = b.add("body", "BaseColumn", 60.0, 160.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))]);
    b.set_geom(base_col, column_asset());
    b.p.comp_mut(base_col).unwrap().material = Some("steel_s355".into());

    // Pick & place station pads + workpiece aligned with PICK (0.33, +0.18) and PLACE (0.33, -0.18)
    for (name, xy, y_ui) in [("PickStation", PICK, 440.0_f32), ("PlaceStation", PLACE, 540.0_f32)] {
        let st = b.add("body", name, 1000.0, y_ui, &[("fixed", yes()), ("pos", v3(xy[0], xy[1], 0.005))]);
        b.set_geom(st, station_asset(name));
        b.p.comp_mut(st).unwrap().material = Some("steel_s355".into());
    }
    // Fixed station scenery: the carried part mass is lumped into the Gripper body (no grasp or release is modelled).
    let wp = b.add("body", "Workpiece", 1300.0, 440.0, &[("fixed", yes()), ("pos", v3(PICK[0], PICK[1], 0.015))]);
    b.set_geom(wp, cyl_asset("Workpiece", [0.0, 0.0, -0.005], [0.0, 0.0, 0.005], 0.018));
    b.p.comp_mut(wp).unwrap().material = Some("brass_c360".into());

    let link1 = b.add(
        "body",
        "Link1",
        400.0,
        300.0,
        &[("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(4.0)), ("inertia", box_inertia(4.0, [A1, 0.08, 0.06])), ("pos", v3(0.5 * A1 * q10.cos(), 0.5 * A1 * q10.sin(), Z1)), ("rot", v3(0.0, 0.0, q10.to_degrees()))],
    );
    b.p.comp_mut(link1).unwrap().material = Some("al_6061_t6".into());
    import_step(&mut b, link1, "scara_link_250");
    let link2 = b.add(
        "body",
        "Link2",
        700.0,
        300.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(3.0)),
            ("inertia", box_inertia(3.0, [A2, 0.07, 0.05])),
            ("pos", v3(elbow[0] + 0.5 * A2 * (q10 + q20).cos(), elbow[1] + 0.5 * A2 * (q10 + q20).sin(), Z2)),
            ("rot", v3(0.0, 0.0, (q10 + q20).to_degrees())),
        ],
    );
    b.p.comp_mut(link2).unwrap().material = Some("al_6061_t6".into());
    import_step(&mut b, link2, "scara_link_225");
    // inertia of a solid cylinder, r = 15 mm and 0.3 m long
    let (m_q, r_q, l_q) = (1.2, 0.015, 0.3);
    let across = m_q * (3.0 * r_q * r_q + l_q * l_q) / 12.0;
    let quill = b.add(
        "body",
        "Quill",
        1000.0,
        300.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m_q)),
            ("inertia", v3(across, across, m_q * r_q * r_q / 2.0)),
            ("pos", v3(tcp[0], tcp[1], Z2 - 0.05)),
        ],
    );
    b.set_geom(quill, quill_asset());
    b.p.comp_mut(quill).unwrap().material = Some("steel_aisi304".into());
    let gripper = b.add(
        "body",
        "Gripper",
        1300.0,
        300.0,
        &[("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(1.0)), ("inertia", box_inertia(1.0, [0.06, 0.04, 0.04])), ("pos", v3(tcp[0], tcp[1], Z2 - 0.22)), ("rot", v3(0.0, 0.0, (q10 + q20).to_degrees()))],
    );
    b.set_geom(gripper, gripper_asset());
    b.p.comp_mut(gripper).unwrap().material = Some("cfrp_t300_epoxy".into());
    let j1 = b.add("motor_rot", "J1", 230.0, 300.0, &[("mode", ch("Angle")), ("pos", v3(0.0, 0.0, Z1)), ("axis", v3(0.0, 0.0, 1.0)), ("fn", col(0))]);
    let j2 = b.add("motor_rot", "J2", 550.0, 300.0, &[("mode", ch("Angle")), ("pos", v3(elbow[0], elbow[1], Z2)), ("axis", v3(0.0, 0.0, 1.0)), ("fn", col(1))]);
    let z = b.add("motor_lin", "Z", 850.0, 300.0, &[("mode", ch("Position")), ("pos", v3(tcp[0], tcp[1], Z2)), ("axis", v3(0.0, 0.0, 1.0)), ("fn", col(2))]);
    let j4 = b.add("motor_rot", "J4", 1150.0, 300.0, &[("mode", ch("Angle")), ("pos", v3(tcp[0], tcp[1], Z2 - 0.2)), ("axis", v3(0.0, 0.0, 1.0)), ("fn", col(3))]);
    b.con(j1, "rotor", link1, "frame");
    b.con(j1, "stator", column, "frame");
    b.con(j2, "rotor", link2, "frame");
    b.con(j2, "stator", link1, "frame");
    b.con(z, "slider", quill, "frame");
    b.con(z, "guide", link2, "frame");
    b.con(j4, "rotor", gripper, "frame");
    b.con(j4, "stator", quill, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = *times.last().unwrap();
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}

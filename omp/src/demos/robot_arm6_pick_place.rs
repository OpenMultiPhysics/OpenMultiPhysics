//! Six-axis serial robot with PMSM joint drives doing a pick-and-place cycle.
#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind, Value};

// Geometry [m] and masses [kg] of a 0.9 m reach, 2 kg payload arm (UR5 class, joints in an
// anthropomorphic layout: J1 vertical, J2 / J3 / J5 pitch, J4 / J6 roll):
const H0: f64 = 0.16; // shoulder height above the base
const L2: f64 = 0.425; // upper arm
const L3: f64 = 0.39; // forearm
const LW1: f64 = 0.10; // wrist link 1 (J4 to J5)
const LW2: f64 = 0.10; // wrist link 2 (J5 to J6)
const LT: f64 = 0.15; // gripper with the part
const D_TCP: f64 = LW2 + LT; // J5 axis to the tool centre point (the tool points down)
const LF: f64 = L3 + LW1; // elbow to the J5 axis (forearm and wrist link 1 are collinear)
const HOME: [f64; 3] = [0.50, 0.0, 0.35];
const PICK: [f64; 2] = [0.55, -0.30];
const PLACE: [f64; 2] = [0.55, 0.30];
const Z_UP: f64 = 0.25;
const Z_DOWN: f64 = 0.05;
/// Gear ratios (motor turns per joint turn), current limits [A], and the moment of inertia of everything beyond each
/// joint about its axis [kg·m²] (ready pose; sets the speed loop gains).
const GEAR: [f64; 6] = [100.0, 100.0, 100.0, 50.0, 50.0, 50.0];
const I_MAX: [f64; 6] = [30.0, 30.0, 30.0, 12.0, 12.0, 12.0];
const I_AXIS: [f64; 6] = [1.16, 2.6, 1.13, 0.071, 0.07, 0.002];
const J_ROTOR: f64 = 2.5e-4;
const KP_POS: f64 = 40.0; // position loop [1/s]
const TAB_DT: f64 = 0.02;

const BODIES: [&str; 6] = ["Turret", "UpperArm", "Forearm", "Wrist1", "Wrist2", "Tool"];
const MASS: [f64; 6] = [6.0, 7.0, 3.0, 1.0, 1.0, 2.0];
const SIZE: [[f64; 3]; 6] = [[0.16, 0.16, 0.16], [L2, 0.10, 0.10], [L3, 0.08, 0.08], [LW1, 0.07, 0.07], [LW2, 0.07, 0.07], [LT, 0.08, 0.08]];

/// (name, tool point x / y / z, duration [s], rotation of the part about the tool axis [rad]).
fn cycle() -> Vec<(&'static str, [f64; 3], f64, f64)> {
    let h = std::f64::consts::FRAC_PI_2;
    vec![
        ("hold", HOME, 0.3, 0.0),
        ("above pick", [PICK[0], PICK[1], Z_UP], 1.2, 0.0),
        ("pick", [PICK[0], PICK[1], Z_DOWN], 0.6, 0.0),
        ("grip", [PICK[0], PICK[1], Z_DOWN], 0.4, 0.0),
        ("lift", [PICK[0], PICK[1], Z_UP], 0.6, 0.0),
        ("above place", [PLACE[0], PLACE[1], Z_UP], 1.4, h),
        ("place", [PLACE[0], PLACE[1], Z_DOWN], 0.6, h),
        ("release", [PLACE[0], PLACE[1], Z_DOWN], 0.4, h),
        ("retreat", [PLACE[0], PLACE[1], Z_UP], 0.6, h),
        ("home", HOME, 1.2, 0.0),
        ("hold", HOME, 0.5, 0.0),
    ]
}

/// Inverse kinematics for a tool point pointing down (elbow up): base angle, direction of the upper arm and of the
/// forearm above the horizontal [rad].
fn ik(x: f64, y: f64, zt: f64) -> (f64, f64, f64) {
    let q1 = y.atan2(x);
    let r = x.hypot(y);
    let h = zt + D_TCP - H0;
    let d = r.hypot(h);
    let dlt = ((L2 * L2 + d * d - LF * LF) / (2.0 * L2 * d)).acos();
    let th_u = h.atan2(r) + dlt;
    let inner = ((L2 * L2 + LF * LF - d * d) / (2.0 * L2 * LF)).acos();
    let th_f = th_u - (std::f64::consts::PI - inner);
    (q1, th_u, th_f)
}

/// Joint displacements J1..J6 from the ready pose (the home point) [rad].
fn joints(p: [f64; 3], q6: f64) -> [f64; 6] {
    let (r1, ru, rf) = ik(HOME[0], HOME[1], HOME[2]);
    let (q1, tu, tf) = ik(p[0], p[1], p[2]);
    [q1 - r1, tu - ru, (tf - tu) - (rf - ru), 0.0, -(tf - rf), q6]
}

/// Joint displacement tables: straight Cartesian lines with a minimum-jerk time law, through the inverse kinematics.
fn trajectory() -> (Vec<f64>, Vec<[f64; 6]>) {
    let mut t = 0.0;
    let (mut times, mut rows) = (vec![0.0], vec![[0.0; 6]]);
    let (mut p0, mut a0) = (HOME, 0.0);
    for (_, tgt, dur, q6) in cycle() {
        let n = ((dur / TAB_DT).round() as usize).max(1);
        for k in 1..=n {
            let s = min_jerk(k as f64 / n as f64);
            let p = [p0[0] + (tgt[0] - p0[0]) * s, p0[1] + (tgt[1] - p0[1]) * s, p0[2] + (tgt[2] - p0[2]) * s];
            t += dur / n as f64;
            times.push(t);
            rows.push(joints(p, a0 + (q6 - a0) * s));
        }
        p0 = tgt;
        a0 = q6;
    }
    (times, rows)
}

/// Components of `a` (global) in the frame of a body whose long axis points `ang` above +X (about the Y axis).
fn local(a: [f64; 3], ang: Option<f64>) -> [f64; 3] {
    match ang {
        None => a,
        Some(t) => {
            let (s, c) = t.sin_cos();
            [c * a[0] + s * a[2], a[1], -s * a[0] + c * a[2]]
        }
    }
}

pub fn build() -> Project {
    let mut b = B::new(
        "Six-axis robot pick and place (PMSM joint drives)",
        "A six-axis serial robot (anthropomorphic, 0.9 m reach, 2 kg gripper and part) moves a part from a pick point to a place point 0.6 m away and rotates it by 90°, then returns home (7.8 s cycle). Every joint is a 48 V permanent-magnet synchronous motor under field-oriented speed control, a 100:1 (J1 to J3) or 50:1 (J4 to J6) gearbox whose reaction acts on the parent link, and a position loop (a PID Controller block, K_p = 40 1/s) that turns the joint-angle error into the speed reference of the drive. The reference is the joint-space image (inverse kinematics) of straight tool-point lines with a minimum-jerk time law, so the tool descends and lifts vertically. Analytic check: at the dwell points the speed loop's integrator carries the gravity load, so the joint torque (motor torque times the gear ratio) equals the gravity torque ∂U/∂q of the arm: 41.8 N·m at J2 and 21.4 N·m at J3 while gripping at the pick point and releasing at the place point (25.5 N·m and 24.5 N·m at home), zero at J1, J4, J5 (the tool hangs below the pitch axis) and J6; the run gives 41.76 / 21.44 N·m and 25.52 / 24.46 N·m, and the tool point is on target at the dwell points (error below 0.001 mm). While moving, the position loop lags the reference by about v/K_p (largest joint-angle error 2.0° at J1 and 3.4° at J6, 0.8° at J2); the peak joint torque is 62.6 N·m (J2, 5.2 A) well within the 30 A limit, the DC link voltage limit is never reached. Look at the J1 to J6 'relative rotation' and 'Position | setpoint' channels, the motor torque and current amplitude channels and the Base to Tool kinematics in the 3D view.",
    );
    let (times, rows) = trajectory();
    let (_, ru, rf) = ik(HOME[0], HOME[1], HOME[2]);
    // ready pose: joint points, joint axes, link centres
    let s = [0.0, 0.0, H0];
    let du = [ru.cos(), 0.0, ru.sin()];
    let df = [rf.cos(), 0.0, rf.sin()];
    let down = [0.0, 0.0, -1.0];
    let at = |p: [f64; 3], d: [f64; 3], l: f64| [p[0] + l * d[0], p[1] + l * d[1], p[2] + l * d[2]];
    let e = at(s, du, L2);
    let j4 = at(e, df, L3);
    let j5 = at(j4, df, LW1);
    let j6 = at(j5, down, LW2);
    let pts = [[0.0; 3], s, e, j4, j5, j6];
    let axes = [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [0.0, -1.0, 0.0], df, [0.0, -1.0, 0.0], down];
    let centers = [[0.0, 0.0, H0 / 2.0], at(s, du, L2 / 2.0), at(e, df, L3 / 2.0), at(j4, df, LW1 / 2.0), at(j5, down, LW2 / 2.0), at(j6, down, LT / 2.0)];
    // direction of each link above the horizontal (None: the turret is not rotated)
    let dirs = [None, Some(ru), Some(rf), Some(rf), Some(-std::f64::consts::FRAC_PI_2), Some(-std::f64::consts::FRAC_PI_2)];

    let base = b.add("ground", "Base", 60.0, 760.0, &[]);
    let vdc = b.add("el_vsource", "Vdc", 60.0, 60.0, &[("dc", n(48.0))]);
    let gnd = b.add("el_ground", "GND", 60.0, 200.0, &[]);
    b.con(vdc, "n", gnd, "p");
    let mut link = vec![];
    for k in 0..6 {
        let mut p: Vec<(&str, Value)> = vec![("shape", ch("Box")), ("size", v3(SIZE[k][0], SIZE[k][1], SIZE[k][2])), ("mass", n(MASS[k])), ("pos", v3(centers[k][0], centers[k][1], centers[k][2]))];
        if let Some(a) = dirs[k] {
            p.push(("rot", v3(0.0, -a.to_degrees(), 0.0)));
        }
        link.push(b.add("body", BODIES[k], 1300.0, 100.0 + 120.0 * k as f32, &p));
    }
    for i in 0..6 {
        let name = format!("J{}", i + 1);
        let (parent, parent_axis) = if i == 0 { (base, axes[0]) } else { (link[i - 1], local(axes[i], dirs[i - 1])) };
        let child_axis = local(axes[i], dirs[i]);
        let g = GEAR[i];
        let (x0, y0) = (200.0, 60.0 + 330.0 * i as f32);
        let j_est = I_AXIS[i] / (g * g) + J_ROTOR + 1e-4 / (g * g);
        let inv = b.add("el_inverter3", &format!("{name} Inverter"), x0, y0, &[("fsw", n(10e3)), ("vdc_nom", n(48.0))]);
        let foc = b.add(
            "el_foc",
            &format!("{name} FOC"),
            x0,
            y0 + 120.0,
            &[("mode", ch("Speed")), ("ref", f(FnSpec::Const { v: 0.0 })), ("alpha_c", n(500.0)), ("alpha_s", n(40.0)), ("j_est", n(j_est)), ("i_max", n(I_MAX[i]))],
        );
        let pm = b.add("el_pmsm", &format!("{name} Motor"), x0 + 200.0, y0, &[("preset", ch("0.75 kW / 48 V surface-magnet (generic)")), ("housing_axis", v3(parent_axis[0], parent_axis[1], parent_axis[2]))]);
        let rotor = b.add("shaft", &format!("{name} Rotor"), x0 + 380.0, y0, &[("inertia", n(J_ROTOR))]);
        let gear = b.add("gearbox", &format!("{name} Gear"), x0 + 540.0, y0, &[("ratio", n(1.0 / g)), ("dir", v3(parent_axis[0], parent_axis[1], parent_axis[2]))]);
        let out = b.add("shaft", &format!("{name} Output"), x0 + 700.0, y0, &[("inertia", n(1e-4))]);
        let drive = b.add("shaft_body", &format!("{name} Drive"), x0 + 860.0, y0, &[("axis", v3(child_axis[0], child_axis[1], child_axis[2]))]);
        let joint = b.add("revolute", &name, x0 + 860.0, y0 + 200.0, &[("pos", v3(pts[i][0], pts[i][1], pts[i][2])), ("axis", v3(axes[i][0], axes[i][1], axes[i][2]))]);
        let tab: Vec<[f64; 2]> = times.iter().zip(&rows).map(|(t, q)| [*t, q[i]]).collect();
        b.add(
            "ctl_pid",
            &format!("{name} Position"),
            x0,
            y0 + 250.0,
            &[
                ("meas", Value::Text(format!("{name} | relative rotation z (joint frame)"))),
                ("sp", f(FnSpec::Table { pts: tab })),
                ("target", Value::Text(format!("{name} FOC | ref"))),
                ("kp", n(KP_POS * g * 60.0 / (2.0 * std::f64::consts::PI))),
                ("u_min", n(-6000.0)),
                ("u_max", n(6000.0)),
            ],
        );
        b.con(vdc, "p", inv, "dcp");
        b.con(inv, "dcn", gnd, "p");
        b.con(inv, "a", pm, "a");
        b.con(inv, "b", pm, "b");
        b.con(inv, "c", pm, "c");
        b.con(foc, "meas", pm, "sense");
        b.con(foc, "cmd", inv, "cmd");
        b.con(pm, "shaft", rotor, "shaft");
        b.con(gear, "in", rotor, "shaft");
        b.con(gear, "out", out, "shaft");
        if i > 0 {
            // the reaction of the drive acts on the parent link (the base is ground)
            b.con(pm, "housing", parent, "frame");
            b.con(gear, "housing", parent, "frame");
        }
        b.con(drive, "shaft", out, "shaft");
        b.con(drive, "body", link[i], "frame");
        b.con(joint, "A", link[i], "frame");
        b.con(joint, "B", parent, "frame");
    }
    let st = &mut b.p.study;
    st.kind = StudyKind::Transient;
    st.t_end = *times.last().unwrap();
    st.dt = 5e-4;
    st.out_dt = 0.01;
    st.gravity = [0.0, 0.0, -9.81];
    b.p
}

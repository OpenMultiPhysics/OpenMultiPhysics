//! Planar 2R articulated robot arm tracking a smooth circular TCP trajectory via live `ctl_ik`.
#![allow(unused_imports)]
use super::*;
use omp_core::geom::{GeomDim, GeomOp, GeometryAsset};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};
use std::f64::consts::FRAC_PI_2;

// Planar 2R horizontal arm (XY plane, Z-axis revolute joints, zero gravity torque on joints):
// Link 1: L1 = 0.50 m, m1 = 2.0 kg, box 0.50 x 0.05 x 0.05 m, I_com = [0.000833, 0.042083, 0.042083] kg*m^2.
// Link 2: L2 = 0.40 m, m2 = 1.5 kg, box 0.40 x 0.045 x 0.045 m, I_com = [0.000506, 0.020253, 0.020253] kg*m^2.
// Initial assembly at q = [0, 0]: Link 1 along +X, Joint 2 rotated +90 deg about Z (maximum
// manipulability det(J) = L1*L2*sin(90 deg) = 0.20 m^2), placing the TCP at (0.50, 0.40, 0.00) m.
// Both motor_rot angles start at 0 rad and match the Featherstone chain_json coordinates identically.
const L1: f64 = 0.50;
const L2: f64 = 0.40;
const M1: f64 = 2.0;
const M2: f64 = 1.5;
const I1_XX: f64 = M1 * (0.05 * 0.05 + 0.05 * 0.05) / 12.0;
const I1_ZZ: f64 = M1 * (L1 * L1 + 0.05 * 0.05) / 12.0;
const I2_XX: f64 = M2 * (0.045 * 0.045 + 0.045 * 0.045) / 12.0;
const I2_ZZ: f64 = M2 * (L2 * L2 + 0.045 * 0.045) / 12.0;

/// Live inverse-kinematics circular TCP pose tracking on a planar 2R articulated robot arm.
///
/// Analytic reference:
/// - Cycloidal circular trajectory centered at (0.40, 0.40, 0) m with radius R = 0.10 m over
///   T = 4.0 s: phase phi(t) = (pi/2)*t - sin((pi/2)*t), x_d(t) = 0.40 + 0.10*cos(phi),
///   y_d(t) = 0.40 + 0.10*sin(phi). Starts at (0.50, 0.40, 0) m with zero initial velocity and
///   acceleration (no startup transient), stays in radial reach [0.466, 0.666] m well inside the
///   [0.10, 0.90] m workspace, and returns to (0.50, 0.40, 0) m at t = 4.0 s.
/// - `ctl_ik` solves Levenberg-Marquardt nonlinear IK at every 1 ms step to pos_err < 1e-7 m.
/// - Joint velocity servos (`motor_rot` in Speed mode closed by wired PI `ctl_pid_gs` with
///   K_p = 100 s^-1, K_i = 2500 s^-2 -> critically damped poles at s = -50 s^-1, wn = 50 rad/s)
///   track the IK joint angles with dynamic lag |e_q| < 1e-3 rad, keeping end-effector TCP error
///   ||p_probe(t) - p_d(t)|| < 0.5 mm (well below 2 mm) throughout the entire circle.
pub fn build() -> Project {
    let mut b = B::new(
        "Planar 2R arm - live IK circular TCP tracking",
        "A horizontal planar 2R robot arm (L1 = 0.50 m, m1 = 2.0 kg; L2 = 0.40 m, m2 = 1.5 kg; \
         assembled at a 90 deg elbow bend so TCP(0) = (0.50, 0.40, 0) m with peak manipulability) \
         is driven live by an Inverse Kinematics block (ctl_ik) tracking a smooth cycloidal circle \
         centered at (0.40, 0.40) m with radius R = 0.10 m over T = 4.0 s: phi(t) = 0.5*pi*t - \
         sin(0.5*pi*t), x_d = 0.40 + 0.10*cos(phi), y_d = 0.40 + 0.10*sin(phi). Two Signal Math \
         trajectory generators wire into ctl_ik (tx, ty), whose solved joint angles (out1, out2) \
         feed wired PI velocity servos (ctl_pid_gs: K_p = 100 s^-1, K_i = 2500 s^-2, critically \
         damped at wn = 50 rad/s) driving Shoulder and Elbow Rotary Motors in Speed mode. A Point \
         Probe (TcpProbe) at the end-effector records the live 3D TCP position. Analytic check: \
         ctl_ik converges every step to pos_err < 1e-7 m, and the closed-loop TCP follows the \
         exact circle (x - 0.40)^2 + (y - 0.40)^2 = 0.10^2 m with tracking error < 0.5 mm (well \
         below 2 mm) across the full 4.0 s cycle. Plot TcpProbe | position x and y against RefX | out \
         and RefY | out, plus IK | pos_err.",
    );

    b.note(
        60.0,
        20.0,
        "Top control lane: RefX/RefY -> IK (ctl_ik) -> Servo1/Servo2 (ctl_pid_gs) -> Act1/Act2 -> Shoulder/Elbow Speed motors. Bottom 3D lane: Planar 2R arm + TcpProbe at end-effector.",
    );

    // ------------------------------------------------------------------ 3D mechanics (bottom lane)
    let base = b.add("ground", "Base", 80.0, 440.0, &[]);
    let floor = b.add("floor", "Floor", 80.0, 540.0, &[("friction", n(0.6)), ("restitution", n(0.05))]);
    b.set_geom(floor, box_asset("Floor", [0.35, 0.25, -0.18], [1.20, 1.10, 0.06], [0.0; 3]));
    let pedestal = b.add("body", "BasePedestal", 230.0, 540.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))]);
    b.set_geom(pedestal, cyl_asset("BasePedestal", [0.0, 0.0, -0.15], [0.0, 0.0, -0.025], 0.06));
    b.p.comp_mut(pedestal).unwrap().material = Some("steel_s355".into());
    let target_ring = b.add("body", "TargetCircle", 860.0, 540.0, &[("fixed", yes()), ("pos", v3(0.40, 0.40, 0.0))]);
    b.set_geom(
        target_ring,
        GeometryAsset {
            name: "TargetCircle".into(),
            dim: GeomDim::D3,
            features: vec![geom_union(GeomOp::Torus {
                center: pv3([0.0, 0.0, 0.0]),
                axis: pv3([0.0, 0.0, 1.0]),
                major: pnum(0.10),
                minor: pnum(0.005),
            })],
            ..Default::default()
        },
    );
    b.p.comp_mut(target_ring).unwrap().material = Some("brass_c360".into());

    let link1 = b.add(
        "body",
        "Link1",
        380.0,
        440.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(M1)),
            ("inertia", v3(I1_XX, I1_ZZ, I1_ZZ)),
            ("pos", v3(0.5 * L1, 0.0, 0.0)),
            ("rot", v3(0.0, 0.0, 0.0)),
        ],
    );
    b.set_geom(link1, box_asset("Link1", [0.0; 3], [L1, 0.05, 0.05], [0.0; 3]));
    b.p.comp_mut(link1).unwrap().material = Some("al_6061_t6".into());

    // Link2 rotated +90 deg about Z so its local +X runs along world +Y from (0.50, 0, 0) to (0.50, 0.40, 0)
    let link2 = b.add(
        "body",
        "Link2",
        680.0,
        440.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(M2)),
            ("inertia", v3(I2_XX, I2_ZZ, I2_ZZ)),
            ("pos", v3(L1, 0.5 * L2, 0.0)),
            ("rot", v3(0.0, 0.0, 90.0)),
        ],
    );
    b.set_geom(link2, box_asset("Link2", [0.0; 3], [L2, 0.045, 0.045], [0.0; 3]));
    b.p.comp_mut(link2).unwrap().material = Some("steel_aisi304".into());

    let shoulder = b.add(
        "motor_rot",
        "Shoulder",
        230.0,
        440.0,
        &[
            ("mode", ch("Speed")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("guide", ch("Revolute")),
            ("fn", fc(0.0)),
        ],
    );
    let elbow = b.add(
        "motor_rot",
        "Elbow",
        530.0,
        440.0,
        &[
            ("mode", ch("Speed")),
            ("pos", v3(L1, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("guide", ch("Revolute")),
            ("fn", fc(0.0)),
        ],
    );
    let tcp_probe = b.add(
        "point_probe",
        "TcpProbe",
        860.0,
        440.0,
        &[("point", v3(0.5 * L2, 0.0, 0.0))],
    );

    b.con(shoulder, "rotor", link1, "frame");
    b.con(shoulder, "stator", base, "frame");
    b.con(elbow, "rotor", link2, "frame");
    b.con(elbow, "stator", link1, "frame");
    b.con(tcp_probe, "at", link2, "frame");

    // ------------------------------------------------------------------ 0D live IK + servo lane (top)
    let ref_x = b.add(
        "ctl_math",
        "RefX",
        60.0,
        90.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt("0.40 + 0.10*cos(0.5*pi*t - sin(0.5*pi*t))")),
        ],
    );
    let ref_y = b.add(
        "ctl_math",
        "RefY",
        60.0,
        180.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt("0.40 + 0.10*sin(0.5*pi*t - sin(0.5*pi*t))")),
        ],
    );

    // Serial chain JSON matching the assembled 3D arm identically at q = [0, 0]
    let chain_json = format!(
        r#"{{"joints":[{{"name":"j1","type":"R","axis":[0,0,1],"pos":[0,0,0],"rpy":[0,0,0],"mass":{M1},"com":[{c1},0,0],"inertia":[{I1_XX:.8},{I1_ZZ:.8},{I1_ZZ:.8}],"limits":[-3.14159,3.14159]}},{{"name":"j2","type":"R","axis":[0,0,1],"pos":[{L1},0,0],"rpy":[0,0,{FRAC_PI_2:.15}],"mass":{M2},"com":[{c2},0,0],"inertia":[{I2_XX:.8},{I2_ZZ:.8},{I2_ZZ:.8}],"limits":[-3.14159,3.14159]}}],"tcp_pos":[{L2},0,0],"gravity":[0,0,-9.81]}}"#,
        c1 = 0.5 * L1,
        c2 = 0.5 * L2,
    );

    let ik = b.add(
        "ctl_ik",
        "IK",
        270.0,
        135.0,
        &[
            ("preset", ch("Custom JSON")),
            ("chain_json", txt(&chain_json)),
            ("n_dof", i(2)),
            ("use_orientation", no()),
            ("damping", n(1e-4)),
            ("max_iters", i(30)),
            ("tol", n(1e-8)),
            ("posture_weight", n(0.0)),
            ("q0", txt("0, 0")),
            ("q_meas", txt("Shoulder | angle; Elbow | angle")),
        ],
    );

    let s_q1 = b.add(
        "ctl_sensor",
        "Q1Meas",
        270.0,
        260.0,
        &[("meas", txt("Shoulder | angle")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );
    let s_q2 = b.add(
        "ctl_sensor",
        "Q2Meas",
        270.0,
        340.0,
        &[("meas", txt("Elbow | angle")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );

    let servo1 = b.add(
        "ctl_pid_gs",
        "Servo1",
        520.0,
        110.0,
        &[
            ("sched_pts", txt("0, 1")),
            ("kp_pts", txt("100, 100")),
            ("ki_pts", txt("2500, 2500")),
            ("kd_pts", txt("0, 0")),
            ("u_min", n(-10.0)),
            ("u_max", n(10.0)),
            ("antiwindup", yes()),
        ],
    );
    let servo2 = b.add(
        "ctl_pid_gs",
        "Servo2",
        520.0,
        260.0,
        &[
            ("sched_pts", txt("0, 1")),
            ("kp_pts", txt("100, 100")),
            ("ki_pts", txt("2500, 2500")),
            ("kd_pts", txt("0, 0")),
            ("u_min", n(-10.0)),
            ("u_max", n(10.0)),
            ("antiwindup", yes()),
        ],
    );

    let act1 = b.add(
        "ctl_actuator",
        "Act1",
        760.0,
        110.0,
        &[("target", txt("Shoulder | fn")), ("u_min", n(-10.0)), ("u_max", n(10.0))],
    );
    let act2 = b.add(
        "ctl_actuator",
        "Act2",
        760.0,
        260.0,
        &[("target", txt("Elbow | fn")), ("u_min", n(-10.0)), ("u_max", n(10.0))],
    );

    b.con(ref_x, "out", ik, "tx");
    b.con(ref_y, "out", ik, "ty");
    b.con(ik, "out1", servo1, "sp");
    b.con(s_q1, "out", servo1, "meas");
    b.con(servo1, "out", act1, "in");
    b.con(ik, "out2", servo2, "sp");
    b.con(s_q2, "out", servo2, "meas");
    b.con(servo2, "out", act2, "in");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 4.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}

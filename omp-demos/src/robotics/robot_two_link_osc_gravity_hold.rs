//! Planar 2R arm held at a raised pose by an operational-space controller (model-based gravity compensation, no drift).
use crate::prelude::*;

// Vertical-plane (XZ) 2R arm with +Y revolute axes (positive q pitches downward from +X), shoulder at (0, 0, Z0).
// Link 1: 3 kg, 0.5 m uniform bar; link 2: 2 kg, 0.4 m uniform bar. Link 1 points 25 deg upward, link 2 is 45 deg below the horizontal.
const Z0: f64 = 0.8;
const L1: f64 = 0.5;
const L2: f64 = 0.4;
const M1: f64 = 3.0;
const M2: f64 = 2.0;
const A1_DEG: f64 = -25.0;
const A12_DEG: f64 = 45.0;
const G: f64 = 9.81;

/// Operational-space hold of a two-link arm: the Operational-Space Control block's gravity model keeps the tip where it starts.
///
/// With the controller target left at the forward-kinematics pose of the start posture, the torques that balance the arm are
///   tau1 = -g·[(m1·l1/2)·cos a1 + m2·(l1·cos a1 + (l2/2)·cos a12)] = -18.33 N·m   (shoulder),
///   tau2 = -g·m2·(l2/2)·cos a12 = -2.77 N·m                                        (elbow),
/// (a1 = -25 deg, a12 = 45 deg: moment arms of the link centres of mass from the vertical through each joint), and the tip stays
/// at (0.736, 0, 0.728) m. The negative sign is the +Y axis convention (positive angles pitch down).
pub fn build() -> Project {
    let a1 = A1_DEG.to_radians();
    let a12 = A12_DEG.to_radians();
    let a2 = a12 - a1;
    let elbow_x = L1 * a1.cos();
    let elbow_z = Z0 - L1 * a1.sin();
    let l1_com = (0.5 * L1 * a1.cos(), Z0 - 0.5 * L1 * a1.sin());
    let l2_com = (elbow_x + 0.5 * L2 * a12.cos(), elbow_z - 0.5 * L2 * a12.sin());
    let tip = (elbow_x + L2 * a12.cos(), elbow_z - L2 * a12.sin());
    let tau1 = -G * (M1 * l1_com.0 + M2 * l2_com.0);
    let tau2 = -G * M2 * (l2_com.0 - elbow_x);
    let i1_xx = M1 * (0.06 * 0.06 + 0.06 * 0.06) / 12.0;
    let i1_yy = M1 * (L1 * L1 + 0.06 * 0.06) / 12.0;
    let i2_xx = M2 * (0.05 * 0.05 + 0.05 * 0.05) / 12.0;
    let i2_yy = M2 * (L2 * L2 + 0.05 * 0.05) / 12.0;

    let mut b = B::new(
        "Planar 2R arm held by an operational-space controller - gravity compensation without drift",
        &format!(
            "A vertical-plane 2R arm (shoulder at 0.8 m height; link 1: 3 kg, 0.5 m, pointing 25° upward; link 2: 2 kg, 0.4 m, 45° below the horizontal) hangs on two Rotary Motors in torque control. An Operational-Space Control block (Khatib formulation, rigid-body model of the same chain, K_p = 100 1/s², K_d = 20 1/s) measures both joint angles and speeds and writes the joint torques through two Signal Actuators; its tip target is left empty, i.e. the forward-kinematics pose of the start posture. Analytic check: to hold the arm the shoulder torque must be {tau1:.2} N·m and the elbow torque {tau2:.2} N·m (negative in the +Y convention: -g·[(m1·l1/2)·cos a1 + m2·(l1·cos a1 + (l2/2)·cos a12)] and -g·m2·(l2/2)·cos a12), and the tip stays at ({tx:.3}, 0, {tz:.3}) m. Without the controller torques the arm falls.",
            tx = tip.0,
            tz = tip.1,
        ),
    );

    // ------------------------------------------------------------------ 3D mechanics (bottom lane)
    let base = b.add("ground", "Base", 60.0, 440.0, &[]);
    let link1 = b.add(
        "body",
        "Link1",
        300.0,
        440.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M1)),
            ("inertia", v3(i1_xx, i1_yy, i1_yy)),
            ("pos", v3(l1_com.0, 0.0, l1_com.1)),
            ("rot", v3(0.0, A1_DEG, 0.0)),
        ],
    );
    b.p.comp_mut(link1).unwrap().material = Some("al_6061_t6".into());
    import_step(&mut b, link1, "arm_link_500y");
    let link2 = b.add(
        "body",
        "Link2",
        560.0,
        440.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M2)),
            ("inertia", v3(i2_xx, i2_yy, i2_yy)),
            ("pos", v3(l2_com.0, 0.0, l2_com.1)),
            ("rot", v3(0.0, A12_DEG, 0.0)),
        ],
    );
    b.p.comp_mut(link2).unwrap().material = Some("al_6061_t6".into());
    import_step(&mut b, link2, "arm_link_400y");
    let shoulder = b.add("motor_rot", "Shoulder", 180.0, 440.0, &[("mode", ch("Torque")), ("pos", v3(0.0, 0.0, Z0)), ("axis", v3(0.0, 1.0, 0.0)), ("guide", ch("Revolute")), ("fn", fc(0.0))]);
    let elbow = b.add("motor_rot", "Elbow", 430.0, 440.0, &[("mode", ch("Torque")), ("pos", v3(elbow_x, 0.0, elbow_z)), ("axis", v3(0.0, 1.0, 0.0)), ("guide", ch("Revolute")), ("fn", fc(0.0))]);
    let tcp = b.add("point_probe", "TcpProbe", 700.0, 540.0, &[("point", v3(0.5 * L2, 0.0, 0.0))]);
    b.con(shoulder, "rotor", link1, "frame");
    b.con(shoulder, "stator", base, "frame");
    b.con(elbow, "rotor", link2, "frame");
    b.con(elbow, "stator", link1, "frame");
    b.con(tcp, "at", link2, "frame");

    // ------------------------------------------------------------------ operational-space controller (top lane)
    let chain_json = format!(
        r#"{{"joints":[{{"name":"j1","type":"R","axis":[0,1,0],"pos":[0,0,{Z0}],"rpy":[0,{a1:.15},0],"mass":{M1},"com":[{c1},0,0],"inertia":[{i1_xx:.8},{i1_yy:.8},{i1_yy:.8}],"limits":[-3.14159,3.14159]}},{{"name":"j2","type":"R","axis":[0,1,0],"pos":[{L1},0,0],"rpy":[0,{a2:.15},0],"mass":{M2},"com":[{c2},0,0],"inertia":[{i2_xx:.8},{i2_yy:.8},{i2_yy:.8}],"limits":[-3.14159,3.14159]}}],"tcp_pos":[{L2},0,0],"gravity":[0,0,-{G}]}}"#,
        c1 = 0.5 * L1,
        c2 = 0.5 * L2,
    );
    let osc = b.add(
        "ctl_osc",
        "Osc",
        430.0,
        150.0,
        &[
            ("preset", ch("Custom JSON")),
            ("chain_json", txt(&chain_json)),
            ("n_dof", i(2)),
            ("selection", txt("1, 1, 1")),
            ("use_orientation", no()),
            ("x_target", txt("")),
            ("kp_pos", n(100.0)),
            ("kd_pos", n(20.0)),
            ("damping", n(1e-4)),
            ("posture_kp", n(0.0)),
            ("posture_kd", n(0.0)),
            ("compensate_coriolis", yes()),
            ("tau_limit", n(100.0)),
            ("q0", txt("0, 0")),
            ("q_meas", txt("Shoulder | angle; Elbow | angle")),
            ("qd_meas", txt("Shoulder | speed; Elbow | speed")),
        ],
    );
    let t1 = b.add("ctl_actuator", "Tau1", 720.0, 90.0, &[("target", txt("Shoulder | fn")), ("u_min", n(-100.0)), ("u_max", n(100.0))]);
    let t2 = b.add("ctl_actuator", "Tau2", 720.0, 210.0, &[("target", txt("Elbow | fn")), ("u_min", n(-100.0)), ("u_max", n(100.0))]);
    b.con(osc, "out1", t1, "in");
    b.con(osc, "out2", t2, "in");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 3.0;
    s.dt = 5e-4;
    s.out_dt = 0.01;
    b.p
}

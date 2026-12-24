//! 2R vertical articulated arm swing-up optimized via Control-Limited iLQR and replayed in Chrono.
use crate::prelude::*;
use omp_core::robotics::featherstone::{I3, JointSpec, JointType, SerialChain};
use omp_core::robotics::trajopt::{IlqrConfig, solve_ilqr};
use std::f64::consts::PI;

// Planar vertical 2R arm (XZ plane, revolute axes along -Y, gravity along -Z):
// Shoulder pivot at (0, 0, Z_BASE = 1.05 m), hanging straight down at q = [0, 0].
// Link1: L1 = 0.50 m, m1 = 2.0 kg, inertia of a 0.05 x 0.05 x 0.50 m box.
// Link2: L2 = 0.40 m, m2 = 1.5 kg, inertia of a 0.045 x 0.045 x 0.40 m box.
const Z_BASE: f64 = 1.05;
const L1: f64 = 0.50;
const L2: f64 = 0.40;
const M1: f64 = 2.0;
const M2: f64 = 1.5;
const W1: f64 = 0.050;
const W2: f64 = 0.045;
const G: f64 = 9.81;

const I1_YY: f64 = M1 * (L1 * L1 + W1 * W1) / 12.0;
const I1_ZZ: f64 = M1 * (W1 * W1 + W1 * W1) / 12.0;
const I2_YY: f64 = M2 * (L2 * L2 + W2 * W2) / 12.0;
const I2_ZZ: f64 = M2 * (W2 * W2 + W2 * W2) / 12.0;

const TAU1_MAX: f64 = 16.0;
const TAU2_MAX: f64 = 8.0;
const N_STEPS: usize = 100;
const OPT_DT: f64 = 0.02;
const T_SWING: f64 = (N_STEPS as f64) * OPT_DT; // 2.00 s
const T_END: f64 = 3.00;

fn build_arm_chain() -> SerialChain {
    let j1 = JointSpec {
        name: "shoulder".into(),
        joint_type: JointType::Revolute,
        axis: [0.0, -1.0, 0.0],
        parent_to_joint_rot: I3,
        parent_to_joint_pos: [0.0, 0.0, Z_BASE],
        mass: M1,
        com: [0.0, 0.0, -0.5 * L1],
        inertia_com: [[I1_YY, 0.0, 0.0], [0.0, I1_YY, 0.0], [0.0, 0.0, I1_ZZ]],
        q_min: -2.0 * PI,
        q_max: 2.0 * PI,
        qd_max: 50.0,
        tau_max: TAU1_MAX,
    };
    let j2 = JointSpec {
        name: "elbow".into(),
        joint_type: JointType::Revolute,
        axis: [0.0, -1.0, 0.0],
        parent_to_joint_rot: I3,
        parent_to_joint_pos: [0.0, 0.0, -L1],
        mass: M2,
        com: [0.0, 0.0, -0.5 * L2],
        inertia_com: [[I2_YY, 0.0, 0.0], [0.0, I2_YY, 0.0], [0.0, 0.0, I2_ZZ]],
        q_min: -2.0 * PI,
        q_max: 2.0 * PI,
        qd_max: 50.0,
        tau_max: TAU2_MAX,
    };
    SerialChain::new(vec![j1, j2], I3, [0.0, 0.0, -L2], [0.0, 0.0, -G], vec![0.0, 0.0])
        .expect("valid 2R swing-up chain")
}

fn set_material(b: &mut B, comp: u32, material: &str) {
    if let Some(c) = b.p.comp_mut(comp) {
        c.material = Some(material.into());
    }
}

/// Floor-standing column with the shoulder drive and pivot pin at `z = Z_BASE`, set back in +Y from the arm.
fn shoulder_stand_asset() -> GeometryAsset {
    let bx = |center: [f64; 3], size: [f64; 3]| GeomOp::Box {
        center: pv3(center),
        size: pv3(size),
        rot_deg: pv3([0.0; 3]),
    };
    let cyl = |y0: f64, y1: f64, r: f64| GeomOp::Cylinder {
        a: pv3([0.0, y0, Z_BASE]),
        b: pv3([0.0, y1, Z_BASE]),
        radius: pnum(r),
    };
    cad_union(
        "ShoulderStand",
        vec![
            ("Base plate", bx([0.0, 0.13, 0.01], [0.45, 0.35, 0.02])),
            ("Column socket", bx([0.0, 0.13, 0.065], [0.18, 0.14, 0.1])),
            ("Column", bx([0.0, 0.13, 0.565], [0.1, 0.08, 1.09])),
            ("Shoulder drive", cyl(0.04, 0.095, 0.06)),
            ("Motor cap", cyl(0.165, 0.215, 0.05)),
            ("Pivot pin", cyl(-0.02, 0.05, 0.0086)),
        ],
    )
}

/// Optimal torque-bounded swing-up of a 2R vertical articulated arm from `[0, 0]` to `[pi, 0]`.
///
/// Analytic checks:
/// - Potential energy rise from hanging down (`q = [0, 0]`) to upright (`q = [pi, 0]`):
///   `ΔU = 2*g*(m1*L1/2 + m2*(L1 + L2/2)) = 2*9.81*(2.0*0.25 + 1.5*0.70) = 30.411 J`.
/// - Terminal TCP height: rises from `Z_BASE - L1 - L2 = 0.150 m` to `Z_BASE + L1 + L2 = 1.950 m`
///   (`ShoulderFF | angle -> pi = 3.1416 rad`, `ElbowFF | angle -> 0.000 rad`), held over `t in [2.0, 3.0] s`.
/// - Torque saturation: `|ShoulderFF | torque| <= 16.0 N·m` and `|ElbowFF | torque| <= 8.0 N·m`
///   with minimal closed-loop PD trim (`ShoulderPD | torque`, `ElbowPD | torque` `< 1 N·m`).
pub fn build() -> Project {
    let chain = build_arm_chain();
    let mut cfg = IlqrConfig::with_dof(2, OPT_DT);
    cfg.q_weights = vec![0.0, 0.0];
    cfg.qd_weights = vec![0.02, 0.02];
    cfg.r_weights = vec![1e-3, 1e-3];
    cfg.qf_weights = vec![800.0, 800.0];
    cfg.qdf_weights = vec![80.0, 80.0];
    cfg.u_min = vec![-TAU1_MAX, -TAU2_MAX];
    cfg.u_max = vec![TAU1_MAX, TAU2_MAX];
    cfg.q_ref = Some(vec![vec![PI, 0.0]; N_STEPS + 1]);
    cfg.max_iters = 120;

    let u_init = vec![vec![0.0, 0.0]; N_STEPS];
    let res = solve_ilqr(&chain, &[0.0, 0.0], &[0.0, 0.0], &u_init, &cfg)
        .expect("iLQR 2R swing-up solve");

    let delta_u_analytic = 2.0 * G * (M1 * 0.5 * L1 + M2 * (L1 + 0.5 * L2));
    let tcp_start = Z_BASE - L1 - L2;
    let tcp_end = Z_BASE + L1 + L2;
    let peak_u1 = res.u_traj.iter().map(|u| u[0].abs()).fold(0.0f64, f64::max);
    let peak_u2 = res.u_traj.iter().map(|u| u[1].abs()).fold(0.0f64, f64::max);
    let q_end = &res.q_traj[N_STEPS];
    let c0 = res.cost_history[0];
    let cf = *res.cost_history.last().unwrap_or(&c0);

    // Piecewise-linear feed-forward torque tables (midpoints of ZOH steps, then 0 hold on [T_SWING, T_END])
    let mut u1_pts = Vec::with_capacity(N_STEPS + 3);
    let mut u2_pts = Vec::with_capacity(N_STEPS + 3);
    u1_pts.push([0.0, res.u_traj[0][0]]);
    u2_pts.push([0.0, res.u_traj[0][1]]);
    for (k, uk) in res.u_traj.iter().enumerate() {
        let t_mid = (k as f64 + 0.5) * OPT_DT;
        u1_pts.push([t_mid, uk[0]]);
        u2_pts.push([t_mid, uk[1]]);
    }
    u1_pts.push([T_SWING, 0.0]);
    u2_pts.push([T_SWING, 0.0]);
    u1_pts.push([T_END, 0.0]);
    u2_pts.push([T_END, 0.0]);

    // Trajectory setpoints with exact derivative-on-measurement pre-compensation:
    // sp = q*(t) + (Kd/Kp) * qd*(t), recovering Kp*(q* - q) + Kd*(qd* - qd) in ctl_pid
    let (kp1, kd1) = (60.0, 3.0);
    let (kp2, kd2) = (25.0, 1.2);
    let mut q1_sp_pts = Vec::with_capacity(N_STEPS + 2);
    let mut q2_sp_pts = Vec::with_capacity(N_STEPS + 2);
    for k in 0..=N_STEPS {
        let t = (k as f64) * OPT_DT;
        q1_sp_pts.push([t, res.q_traj[k][0] + (kd1 / kp1) * res.qd_traj[k][0]]);
        q2_sp_pts.push([t, res.q_traj[k][1] + (kd2 / kp2) * res.qd_traj[k][1]]);
    }
    q1_sp_pts.push([T_END, PI]);
    q2_sp_pts.push([T_END, 0.0]);

    let desc = format!(
        "Energy-minimal, torque-bounded swing-up of a vertical planar 2R articulated arm \
         (shoulder pivot at z = {Z_BASE:.2} m; Link1: L1 = {L1:.2} m, m1 = {M1:.1} kg; \
         Link2: L2 = {L2:.2} m, m2 = {M2:.1} kg) from hanging equilibrium q = [0, 0] to inverted \
         upright q* = [pi, 0] over {T_SWING:.2} s, followed by upright stabilization through {T_END:.1} s. \
         Control-Limited iLQR (Tassa, Mansard & Todorov 2012/2014) differentiates all four RK4 stages \
         analytically through Featherstone ABA sensitivities (cost {c0:.1} -> {cf:.3}, \
         q_opt(T) = [{:.4}, {:.4}] rad, peak |u_1| = {peak_u1:.2} <= {TAU1_MAX:.1} N·m, \
         peak |u_2| = {peak_u2:.2} <= {TAU2_MAX:.1} N·m). Piecewise-linear FnSpec::Table \
         feed-forward torques drive ShoulderFF and ElbowFF directly while coaxial free-guide \
         motors (ShoulderPD, ElbowPD) apply light closed-loop PD tracking around q*(t). \
         Analytic checks: gravitational potential energy rises by ΔU = 2*g*(m1*L1/2 + m2*(L1 + L2/2)) \
         = {delta_u_analytic:.3} J (Energy | potential energy (gravity) rises from 20.846 J to \
         51.257 J), TcpProbe | position z rises from {tcp_start:.3} m to {tcp_end:.3} m, and \
         ShoulderFF | angle reaches pi = 3.1416 rad with ElbowFF | angle near 0.000 rad.",
        q_end[0],
        q_end[1],
    );

    let mut b = B::new("2R articulated arm swing-up - Control-Limited iLQR (FF + PD)", &desc);
    b.note(
        60.0,
        20.0,
        "Control lane (top): ShoulderTrack & ElbowTrack (ctl_pid) track optimal q*(t) via coaxial Free-guide motors. 3D lane (bottom): ShoulderFF & ElbowFF replay exact FnSpec::Table optimal torques from hanging [0, 0] to upright [pi, 0].",
    );

    // 3D mechanics (bottom lane): initial configuration hangs straight down (-Z) from Z_BASE
    let base = b.add("ground", "Base", 80.0, 380.0, &[]);
    let link1 = b.add(
        "body",
        "Link1",
        380.0,
        380.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M1)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(I1_YY, I1_YY, I1_ZZ)),
            ("pos", v3(0.0, 0.0, Z_BASE - 0.5 * L1)),
            ("rot", v3(0.0, 0.0, 0.0)),
        ],
    );
    set_material(&mut b, link1, "al_6061_t6");
    import_step(&mut b, link1, "arm_link_down_500");

    let link2 = b.add(
        "body",
        "Link2",
        700.0,
        380.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M2)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(I2_YY, I2_YY, I2_ZZ)),
            ("pos", v3(0.0, 0.0, Z_BASE - L1 - 0.5 * L2)),
            ("rot", v3(0.0, 0.0, 0.0)),
        ],
    );
    set_material(&mut b, link2, "al_6061_t6");
    import_step(&mut b, link2, "arm_link_down_400");

    // Drawn only (fixed, no contact): the column that carries the shoulder drive behind the plane of the arm.
    let stand = b.add(
        "body",
        "ShoulderStand",
        80.0,
        520.0,
        &[("fixed", yes()), ("mass", n(1.0)), ("pos", v3(0.0, 0.0, 0.0)), ("collide", no())],
    );
    set_material(&mut b, stand, "steel_s355");
    b.set_geom(stand, shoulder_stand_asset());

    let shoulder_ff = b.add(
        "motor_rot",
        "ShoulderFF",
        230.0,
        340.0,
        &[
            ("mode", ch("Torque")),
            ("pos", v3(0.0, 0.0, Z_BASE)),
            ("axis", v3(0.0, -1.0, 0.0)),
            ("guide", ch("Revolute")),
            ("fn", f(FnSpec::Table { pts: u1_pts })),
        ],
    );
    let shoulder_pd = b.add(
        "motor_rot",
        "ShoulderPD",
        230.0,
        440.0,
        &[
            ("mode", ch("Torque")),
            ("pos", v3(0.0, 0.0, Z_BASE)),
            ("axis", v3(0.0, -1.0, 0.0)),
            ("guide", ch("Free")),
            ("fn", fc(0.0)),
        ],
    );
    let elbow_ff = b.add(
        "motor_rot",
        "ElbowFF",
        540.0,
        340.0,
        &[
            ("mode", ch("Torque")),
            ("pos", v3(0.0, 0.0, Z_BASE - L1)),
            ("axis", v3(0.0, -1.0, 0.0)),
            ("guide", ch("Revolute")),
            ("fn", f(FnSpec::Table { pts: u2_pts })),
        ],
    );
    let elbow_pd = b.add(
        "motor_rot",
        "ElbowPD",
        540.0,
        440.0,
        &[
            ("mode", ch("Torque")),
            ("pos", v3(0.0, 0.0, Z_BASE - L1)),
            ("axis", v3(0.0, -1.0, 0.0)),
            ("guide", ch("Free")),
            ("fn", fc(0.0)),
        ],
    );

    let tcp_probe = b.add(
        "point_probe",
        "TcpProbe",
        880.0,
        380.0,
        &[("point", v3(0.0, 0.0, -0.5 * L2))],
    );
    b.add("energy_probe", "Energy", 880.0, 260.0, &[]);

    b.con(shoulder_ff, "rotor", link1, "frame");
    b.con(shoulder_ff, "stator", base, "frame");
    b.con(shoulder_pd, "rotor", link1, "frame");
    b.con(shoulder_pd, "stator", base, "frame");
    b.con(elbow_ff, "rotor", link2, "frame");
    b.con(elbow_ff, "stator", link1, "frame");
    b.con(elbow_pd, "rotor", link2, "frame");
    b.con(elbow_pd, "stator", link1, "frame");
    b.con(tcp_probe, "at", link2, "frame");

    // 0D PD feedback tracking blocks around optimal trajectory q*(t)
    b.add(
        "ctl_pid",
        "ShoulderTrack",
        230.0,
        120.0,
        &[
            ("meas", txt("ShoulderFF | angle")),
            ("sp", f(FnSpec::Table { pts: q1_sp_pts })),
            ("target", txt("ShoulderPD | fn")),
            ("kp", n(kp1)),
            ("ki", n(0.0)),
            ("kd", n(kd1)),
            ("kd_tau", n(2e-3)),
            ("bias", n(0.0)),
            ("u_min", n(-20.0)),
            ("u_max", n(20.0)),
        ],
    );
    b.add(
        "ctl_pid",
        "ElbowTrack",
        540.0,
        120.0,
        &[
            ("meas", txt("ElbowFF | angle")),
            ("sp", f(FnSpec::Table { pts: q2_sp_pts })),
            ("target", txt("ElbowPD | fn")),
            ("kp", n(kp2)),
            ("ki", n(0.0)),
            ("kd", n(kd2)),
            ("kd_tau", n(2e-3)),
            ("bias", n(0.0)),
            ("u_min", n(-12.0)),
            ("u_max", n(12.0)),
        ],
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = T_END;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    b.p
}

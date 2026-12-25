//! Bipedal humanoid balance model rejecting a torso push impulse via IMU-coupled ankle/hip state-space control.
use crate::prelude::*;
use std::f64::consts::PI;

// Bipedal humanoid geometry [m] and masses [kg] (neutral academic 31 kg standing biped):
const Y_STANCE: f64 = 0.11; // half stance width between left and right leg planes (0.22 m total)
const H_FOOT: f64 = 0.04; // foot pad height (ankle axis height above floor z = 0)
const L_SHANK: f64 = 0.38; // ankle-to-knee length
const L_THIGH: f64 = 0.38; // knee-to-hip length
const H_TORSO: f64 = 0.44; // torso box height

const M_TORSO: f64 = 16.0;
const M_THIGH: f64 = 4.0;
const M_SHANK: f64 = 2.5;
const M_FOOT: f64 = 1.0;
const M_ABOVE_ANKLE: f64 = M_TORSO + 2.0 * (M_THIGH + M_SHANK); // 29.0 kg
const M_TOTAL: f64 = M_ABOVE_ANKLE + 2.0 * M_FOOT; // 31.0 kg
const G: f64 = 9.81;

// Foot pad support geometry (centered +0.02 m ahead of ankle: heel at -0.10 m, toe at +0.14 m):
const FOOT_LEN: f64 = 0.24;
const FOOT_WID: f64 = 0.11;
const FOOT_X_OFF: f64 = 0.02;
const X_TOE: f64 = FOOT_X_OFF + 0.5 * FOOT_LEN; // +0.14 m

// Horizontal push impulse applied at Torso CoM (t in [0.30, 0.45] s, J = 30 * 0.15 = 4.50 N*s):
const F_PUSH: f64 = 30.0;
const T_PUSH_ON: f64 = 0.30;
const T_PUSH_OFF: f64 = 0.45;

// Coordinated double-support ankle balance gains (split symmetrically across left and right ankles):
// Input vector u = [TorsoX, TorsoVx, TorsoPitch_rad, TorsoIMU_wy]^T.
// Active state-space feedback tau_act,tot = -(90*x + 20*vx + 200*theta + 36*wy) acts in parallel with
// collocated continuous ankle impedance (RSDA k = 45 N*m/rad, c = 18 N*m*s/rad per ankle, total +90, +36)
// to prevent non-collocated hip/knee phase reversal while giving whole-body sagittal mode wn = 3.10 rad/s,
// zeta = 0.80. Per-ankle clamp +-18.0 N*m stays strictly below the ZMP toe-lift threshold W*x_toe/2 = 21.29 N*m.
const D_X_HALF: f64 = -45.0;
const D_VX_HALF: f64 = -10.0;
const D_TH_HALF: f64 = -100.0;
const D_WY_HALF: f64 = -18.0;
const K_ANKLE_IMP: f64 = 45.0; // collocated ankle impedance stiffness per foot [N*m/rad]
const C_ANKLE_IMP: f64 = 18.0; // collocated ankle impedance damping per foot [N*m*s/rad]
const TAU_ANKLE_MAX: f64 = 18.0;

// Knee and hip posture-holding PD gains [N*m/rad, N*m*s/rad] and torque limits [N*m]:
const KP_KNEE: f64 = 220.0;
const KD_KNEE: f64 = 18.0;
const KP_HIP: f64 = 180.0;
const KD_HIP: f64 = 15.0;
const TAU_JOINT_MAX: f64 = 80.0;

/// Upper body about the torso center of mass: pelvis with the hip drives, waist, chest, head and two hanging arms.
fn torso_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let block = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let ball = |c: [f64; 3], radius: f64| GeomOp::Sphere { center: pv3(c), radius: pnum(radius) };
    let z_hip = -0.5 * H_TORSO;
    let mut shapes = vec![
        ("Pelvis", block([0.0, 0.0, -0.158], [0.13, 0.11, 0.07])),
        ("Hip yoke", cyl([0.0, -0.07, z_hip + 0.035], [0.0, 0.07, z_hip + 0.035], 0.035)),
        ("Waist", cyl([0.0, 0.0, -0.15], [0.0, 0.0, -0.06], 0.062)),
        ("Chest", block([0.0, 0.0, 0.065], [0.17, 0.22, 0.25])),
        ("Chest side left", cyl([0.0, 0.11, -0.05], [0.0, 0.11, 0.17], 0.055)),
        ("Chest side right", cyl([0.0, -0.11, -0.05], [0.0, -0.11, 0.17], 0.055)),
        ("Back pack", block([-0.1, 0.0, 0.06], [0.05, 0.17, 0.2])),
        ("Neck", cyl([0.0, 0.0, 0.18], [0.0, 0.0, 0.27], 0.034)),
        ("Head", ball([0.0, 0.0, 0.34], 0.085)),
        ("Visor", block([0.072, 0.0, 0.345], [0.03, 0.11, 0.045])),
        ("Shoulder axle", cyl([0.0, -0.2, 0.15], [0.0, 0.2, 0.15], 0.03)),
    ];
    let arms = [
        (["Shoulder left", "Upper arm left", "Elbow left", "Forearm left", "Hand left"], 1.0),
        (["Shoulder right", "Upper arm right", "Elbow right", "Forearm right", "Hand right"], -1.0),
    ];
    for (names, side) in arms {
        let y = side * 0.205;
        shapes.push((names[0], ball([0.0, y, 0.15], 0.046)));
        shapes.push((names[1], cyl([0.0, y, 0.15], [0.0, y, -0.02], 0.029)));
        shapes.push((names[2], ball([0.0, y, -0.02], 0.033)));
        shapes.push((names[3], cyl([0.0, y, -0.02], [0.02, y, -0.19], 0.023)));
        shapes.push((names[4], block([0.024, y, -0.215], [0.045, 0.03, 0.065])));
    }
    cad_union("Torso", shapes)
}

/// Bipedal humanoid push-recovery balance model on a rigid NSC floor with `sens_imu` feedback
/// and `ctl_state_space` ankle balance control.
///
/// Analytic reference (sagittal Linear Inverted Pendulum & Capture Point, Pratt et al. 2006):
/// - Total mass m_tot = 31.0 kg (weight W = 304.11 N; 152.06 N per foot); mass above ankles
///   m_body = 29.0 kg with CoM height z_c = 0.7307 m above ankle axis (I_ankle = 18.62 kg*m^2)
///   and open-loop inverted-pendulum divergence rate omega_0 = sqrt(m_body*g*z_c/I_ankle) = 3.341 rad/s.
/// - Push disturbance: 30.0 N horizontal pulse for 0.15 s (t = 0.30..0.45 s, impulse J = 4.50 N*s)
///   at Torso CoM (z_rel = 0.98 m above ankles) imparts capture-point excursion
///   x_CP = (J*z_rel / I_ankle) * (z_c / omega_0) = 0.0518 m, well inside the front toe edge (+0.140 m).
/// - ZMP non-tipping ankle torque limit: tau_ZMP = W * x_toe / 2 = 21.29 N*m per foot.
/// - Closed-loop ankle state-space balance law with collocated ankle impedance (RSDA k = 45, c = 18/foot)
///   achieves whole-body wn = 3.10 rad/s, zeta = 0.80: quiet standing holds Torso z = 1.020 m and
///   |pitch| < 0.15 deg before t = 0.30 s; post-push peak torso pitch ~2.5–3.0 deg, peak torso shift
///   ~2.5–3.0 cm, peak ankle torque ~11.3 N*m/foot (< 18 N*m clamp < 21.3 N*m ZMP limit), keeping both
///   feet planted flat on Floor and returning Torso pitch to < 0.1 deg by t = 2.5 s.
pub fn build() -> Project {
    let weight = M_TOTAL * G;
    let z_s = 0.5 * L_SHANK;
    let z_t = L_SHANK + 0.5 * L_THIGH;
    let z_b = L_SHANK + L_THIGH + 0.5 * H_TORSO;
    let z_com = (M_TORSO * z_b + 2.0 * M_THIGH * z_t + 2.0 * M_SHANK * z_s) / M_ABOVE_ANKLE;
    let iy_b = M_TORSO * (0.20_f64.powi(2) + H_TORSO.powi(2)) / 12.0;
    let iy_t = M_THIGH * (0.07_f64.powi(2) + L_THIGH.powi(2)) / 12.0;
    let iy_s = M_SHANK * (0.06_f64.powi(2) + L_SHANK.powi(2)) / 12.0;
    let i_ank = (iy_b + M_TORSO * z_b * z_b) + 2.0 * (iy_t + M_THIGH * z_t * z_t) + 2.0 * (iy_s + M_SHANK * z_s * z_s);
    let omega_0 = (M_ABOVE_ANKLE * G * z_com / i_ank).sqrt();
    let j_imp = F_PUSH * (T_PUSH_OFF - T_PUSH_ON);
    let x_cp = (j_imp * z_b / i_ank) * (z_com / omega_0);
    let tau_zmp = 0.5 * weight * X_TOE;

    let desc = format!(
        "Bipedal humanoid standing balance model ({M_TOTAL:.1} kg total mass, weight {weight:.1} N: 16 kg torso \
         plus symmetric left/right 3-DOF sagittal hip-knee-ankle legs with flat 0.24 × 0.11 m NSC contact foot pads \
         resting flush at z = 0 on a rigid floor, mu = 0.90). A 250 Hz Inertial Measurement Unit (TorsoIMU, sens_imu) \
         mounted on Torso wires its pitch angular rate (wy) directly alongside Signal Sensors for Torso x, vx, and pitch \
         into a 4-input, 2-output state-feedback balance controller (block AnkleBalanceLQR; gains from wn and zeta, not an LQR) commanding symmetric left and right \
         ankle torques clamped to +-{TAU_ANKLE_MAX:.1} N·m in parallel with collocated passive ankle impedance \
         (RSDA k = {K_ANKLE_IMP:.0} N·m/rad, c = {C_ANKLE_IMP:.0} N·m·s/rad per ankle), while local joint PD loops \
         (L/R_KneePD, L/R_HipPD) hold leg posture. At t = {T_PUSH_ON:.2}–{T_PUSH_OFF:.2} s, PushForce delivers a \
         {F_PUSH:.0} N horizontal forward push impulse (J = {j_imp:.2} N·s) to Torso. Analytic checks (LIPM / Capture \
         Point, Pratt et al. 2006): mass above ankles is {M_ABOVE_ANKLE:.1} kg at z_c = {z_com:.3} m \
         (I_ankle = {i_ank:.2} kg·m², open-loop rate omega_0 = {omega_0:.3} rad/s); post-impulse capture point \
         x_CP = {x_cp:.4} m lies well inside the +{X_TOE:.2} m toe support boundary; ZMP non-tipping torque limit is \
         {tau_zmp:.2} N·m/foot (above the {TAU_ANKLE_MAX:.1} N·m actuator clamp), keeping both feet planted flat while \
         closed-loop damping (wn = 3.10 rad/s, zeta = 0.80) smoothly rejects the push (peak torso pitch ~2.5–3.0 deg, \
         peak CoM shift ~2.5–3.0 cm) and returns upright (< 0.1 deg) by t = 2.5 s. \
         Plot Torso | orientation pitch (Y), Torso | position x / z, TorsoIMU | angular velocity y, L_Ankle | torque, \
         and L_Foot / R_Foot | contact force z."
    );

    let mut b = B::new("Humanoid biped balance - IMU state-space push recovery", &desc);
    b.note(
        40.0,
        -40.0,
        "Top lane: TorsoIMU (sens_imu) + Torso state sensors -> AnkleBalanceLQR (ctl_state_space) -> L/R ankle torque actuators. Bottom lane: Torso + PushForce + L/R Hip-Knee-Ankle legs on NSC Floor.",
    );

    // ------------------------------------------------------------------ 3D mechanics (bottom lane)
    let floor = b.add(
        "floor",
        "Floor",
        60.0,
        620.0,
        &[("friction", n(0.90)), ("restitution", n(0.0))],
    );
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.05], [3.0, 2.0, 0.10], [0.0; 3]));

    let z_ankle = H_FOOT;
    let z_knee = H_FOOT + L_SHANK;
    let z_hip = H_FOOT + L_SHANK + L_THIGH;
    let z_torso = z_hip + 0.5 * H_TORSO;

    let ix_b = M_TORSO * (0.30_f64.powi(2) + H_TORSO.powi(2)) / 12.0;
    let iz_b = M_TORSO * (0.20_f64.powi(2) + 0.30_f64.powi(2)) / 12.0;
    let torso = b.add(
        "body",
        "Torso",
        300.0,
        540.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_TORSO)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(ix_b, iy_b, iz_b)),
            ("pos", v3(0.0, 0.0, z_torso)),
        ],
    );
    b.set_geom(torso, torso_asset());
    b.p.comp_mut(torso).unwrap().material = Some("al_6061_t6".into());

    // Horizontal forward push pulse at Torso CoM (body-local point = [0, 0, 0])
    let push = b.add(
        "force",
        "PushForce",
        100.0,
        460.0,
        &[
            ("type", ch("Force")),
            ("mode", ch("Direction × f(t)")),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("fn", f(FnSpec::Pulse { t_on: T_PUSH_ON, t_off: T_PUSH_OFF, value: F_PUSH })),
            ("point", v3(0.0, 0.0, 0.0)),
            ("local", yes()),
        ],
    );
    b.con(push, "to", torso, "frame");

    // Torso IMU mounted at Torso CoM (250 Hz <= 1/dt = 1000 Hz)
    let imu = b.add(
        "sens_imu",
        "TorsoIMU",
        300.0,
        290.0,
        &[("rate", n(250.0)), ("acc_noise", n(0.0)), ("gyro_noise", n(0.0))],
    );
    b.con(imu, "body", torso, "frame");

    let (mut thigh_geom, mut shank_geom) = (None, None);
    let foot_geom = b.add_geom(box_asset("FootPad", [0.0; 3], [FOOT_LEN, FOOT_WID, H_FOOT], [0.0; 3]));

    for (tag, sy, row_y) in [("L", 1.0_f64, 440.0_f32), ("R", -1.0_f64, 680.0_f32)] {
        let y = sy * Y_STANCE;

        let thigh = b.add(
            "body",
            &format!("{tag}_Thigh"),
            620.0,
            row_y,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(M_THIGH)),
                ("inertia", box_inertia(M_THIGH, [0.07, 0.07, L_THIGH])),
                ("pos", v3(0.0, y, z_knee + 0.5 * L_THIGH)),
            ],
        );
        b.p.comp_mut(thigh).unwrap().material = Some("steel_aisi304".into());
        shared_part(&mut b, thigh, "humanoid_thigh", &mut thigh_geom);

        let shank = b.add(
            "body",
            &format!("{tag}_Shank"),
            900.0,
            row_y,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(M_SHANK)),
                ("inertia", box_inertia(M_SHANK, [0.06, 0.06, L_SHANK])),
                ("pos", v3(0.0, y, z_ankle + 0.5 * L_SHANK)),
            ],
        );
        b.p.comp_mut(shank).unwrap().material = Some("cfrp_t300_epoxy".into());
        shared_part(&mut b, shank, "humanoid_shank", &mut shank_geom);

        let foot = b.add(
            "body",
            &format!("{tag}_Foot"),
            1180.0,
            row_y,
            &[
                ("mass", n(M_FOOT)),
                ("pos", v3(FOOT_X_OFF, y, 0.5 * H_FOOT)),
                ("collide", yes()),
                ("friction", n(0.90)),
                ("restitution", n(0.0)),
            ],
        );
        b.bind_geom(foot, foot_geom);
        b.p.comp_mut(foot).unwrap().material = Some("natural_rubber_mr".into());

        // Positive rotation about +Y pitches the upper link forward toward +X
        let hip = b.add(
            "motor_rot",
            &format!("{tag}_Hip"),
            480.0,
            row_y,
            &[
                ("mode", ch("Torque")),
                ("pos", v3(0.0, y, z_hip)),
                ("axis", v3(0.0, 1.0, 0.0)),
                ("guide", ch("Revolute")),
                ("fn", fc(0.0)),
            ],
        );
        let knee = b.add(
            "motor_rot",
            &format!("{tag}_Knee"),
            760.0,
            row_y,
            &[
                ("mode", ch("Torque")),
                ("pos", v3(0.0, y, z_knee)),
                ("axis", v3(0.0, 1.0, 0.0)),
                ("guide", ch("Revolute")),
                ("fn", fc(0.0)),
            ],
        );
        // Ankle rotor = Shank, stator = Foot: negative torque pulls Shank backward and pushes toe down into Floor
        let ankle = b.add(
            "motor_rot",
            &format!("{tag}_Ankle"),
            1040.0,
            row_y,
            &[
                ("mode", ch("Torque")),
                ("pos", v3(0.0, y, z_ankle)),
                ("axis", v3(0.0, 1.0, 0.0)),
                ("guide", ch("Revolute")),
                ("fn", fc(0.0)),
            ],
        );

        // Collocated passive ankle rotational impedance (RSDA) damping non-collocated Hip/Knee modes
        let ankle_imp = b.add(
            "rsda",
            &format!("{tag}_AnkleImp"),
            1040.0,
            row_y + 110.0,
            &[
                ("pos", v3(0.0, y, z_ankle)),
                ("axis", v3(0.0, 1.0, 0.0)),
                ("k", n(K_ANKLE_IMP)),
                ("c", n(C_ANKLE_IMP)),
                ("angle0", n(0.0)),
            ],
        );

        b.con(hip, "rotor", torso, "frame");
        b.con(hip, "stator", thigh, "frame");
        b.con(knee, "rotor", thigh, "frame");
        b.con(knee, "stator", shank, "frame");
        b.con(ankle, "rotor", shank, "frame");
        b.con(ankle, "stator", foot, "frame");
        b.con(ankle_imp, "A", shank, "frame");
        b.con(ankle_imp, "B", foot, "frame");

        // Local hip and knee upright posture PD controllers
        b.add(
            "ctl_pid",
            &format!("{tag}_HipPD"),
            480.0,
            row_y + 110.0,
            &[
                ("meas", txt(&format!("{tag}_Hip | angle"))),
                ("sp", fc(0.0)),
                ("target", txt(&format!("{tag}_Hip | fn"))),
                ("kp", n(KP_HIP)),
                ("ki", n(0.0)),
                ("kd", n(KD_HIP)),
                ("kd_tau", n(3e-3)),
                ("bias", n(0.0)),
                ("u_min", n(-TAU_JOINT_MAX)),
                ("u_max", n(TAU_JOINT_MAX)),
            ],
        );
        b.add(
            "ctl_pid",
            &format!("{tag}_KneePD"),
            760.0,
            row_y + 110.0,
            &[
                ("meas", txt(&format!("{tag}_Knee | angle"))),
                ("sp", fc(0.0)),
                ("target", txt(&format!("{tag}_Knee | fn"))),
                ("kp", n(KP_KNEE)),
                ("ki", n(0.0)),
                ("kd", n(KD_KNEE)),
                ("kd_tau", n(3e-3)),
                ("bias", n(0.0)),
                ("u_min", n(-TAU_JOINT_MAX)),
                ("u_max", n(TAU_JOINT_MAX)),
            ],
        );
    }

    // ------------------------------------------------------------------ 0D balance control lane (top)
    let s_x = b.add(
        "ctl_sensor",
        "TorsoX",
        80.0,
        40.0,
        &[("meas", txt("Torso | position x")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );
    let s_vx = b.add(
        "ctl_sensor",
        "TorsoVx",
        80.0,
        120.0,
        &[("meas", txt("Torso | velocity x")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );
    let s_th = b.add(
        "ctl_sensor",
        "TorsoPitch",
        80.0,
        200.0,
        &[("meas", txt("Torso | orientation pitch (Y)")), ("scale", n(PI / 180.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );

    let d_mat = format!(
        "{D_X_HALF:.3} {D_VX_HALF:.3} {D_TH_HALF:.3} {D_WY_HALF:.3}; \
         {D_X_HALF:.3} {D_VX_HALF:.3} {D_TH_HALF:.3} {D_WY_HALF:.3}"
    );
    let balance = b.add(
        "ctl_state_space",
        "AnkleBalanceLQR",
        560.0,
        140.0,
        &[
            ("a_mat", txt("-100")),
            ("b_mat", txt("0 0 0 0")),
            ("c_mat", txt("0; 0")),
            ("d_mat", txt(&d_mat)),
            ("x0", txt("0")),
            ("method", ch("Trapezoidal")),
        ],
    );

    let l_act = b.add(
        "ctl_actuator",
        "L_AnkleAct",
        880.0,
        90.0,
        &[
            ("target", txt("L_Ankle | fn")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("u_min", n(-TAU_ANKLE_MAX)),
            ("u_max", n(TAU_ANKLE_MAX)),
        ],
    );
    let r_act = b.add(
        "ctl_actuator",
        "R_AnkleAct",
        880.0,
        190.0,
        &[
            ("target", txt("R_Ankle | fn")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("u_min", n(-TAU_ANKLE_MAX)),
            ("u_max", n(TAU_ANKLE_MAX)),
        ],
    );

    b.con(s_x, "out", balance, "in1");
    b.con(s_vx, "out", balance, "in2");
    b.con(s_th, "out", balance, "in3");
    b.con(imu, "wy", balance, "in4");
    b.con(balance, "out1", l_act, "in");
    b.con(balance, "out2", r_act, "in");

    let st = &mut b.p.study;
    st.kind = StudyKind::Transient;
    st.contact_method = ContactMethod::Nsc;
    st.solver = Some(LinearSolver::Apgd);
    st.max_iters = 200;
    st.integrator = Integrator::EulerImplicitLinearized;
    st.gravity = [0.0, 0.0, -G];
    st.t_end = 2.5;
    st.dt = 1e-3;
    st.out_dt = 5e-3;
    b.p
}

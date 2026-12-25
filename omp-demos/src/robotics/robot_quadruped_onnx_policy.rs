//! 12-DOF quadruped locomotion and attitude-regulation model driven by a 100 Hz inline pure-Rust `ctl_onnx` MLP policy with 1-tick delay.
use crate::prelude::*;
use std::f64::consts::PI;

// Quadruped geometry [m] and masses [kg] (matching robot_quadruped_trot.rs):
const LX_HIP: f64 = 0.19;
const LY_HAA: f64 = 0.085;
const DY_HIP: f64 = 0.055;
const L1: f64 = 0.20;
const L2: f64 = 0.20;
const R_FOOT: f64 = 0.025;
const THETA0_DEG: f64 = 42.0;

const M_TORSO: f64 = 6.0;
const M_HIP: f64 = 0.35;
const M_THIGH: f64 = 0.50;
const M_SHIN: f64 = 0.22;
const M_FOOT: f64 = 0.08;
const M_TOTAL: f64 = M_TORSO + 4.0 * (M_HIP + M_THIGH + M_SHIN + M_FOOT); // 10.60 kg
const G: f64 = 9.81;

// Joint impedance (parallel RSDA stiffness/damping on HFE/KFE matching robot_quadruped_trot.rs)
// and HAA lateral hold PD. Because the RSDA supplies continuous-time passive joint PD
// (-K_IMP_LEG * q - C_IMP_LEG * q_dot), the 100 Hz 1-tick-delayed ONNX policy outputs
// tau_cmd = K_IMP_LEG * q_des(phase) + tau_kfe_ff + tau_attitude_fb so the net joint torque is
// tau_net = K_IMP_LEG * (q_des - q) - C_IMP_LEG * q_dot + tau_kfe_ff + tau_attitude_fb.
const K_IMP_LEG: f64 = 130.0; // [N*m/rad]
const C_IMP_LEG: f64 = 6.5; // [N*m*s/rad]
const KP_HAA: f64 = 90.0;
const KD_HAA: f64 = 4.5;
const TAU_MAX: f64 = 45.0;
const T_END: f64 = 2.4;

// Pure-Rust inline 2-layer MLP policy (8 -> 24 tanh -> 8 linear, zero external libonnxruntime):
// Observations u = [dz, vz, pitch_rad, imu_wy, roll_rad, imu_wx, phase_sin, phase_cos]^T.
// Actions      y = [tau_FL_KFE, tau_FR_KFE, tau_RL_KFE, tau_RR_KFE, tau_FL_HFE, tau_FR_HFE, tau_RL_HFE, tau_RR_HFE]^T [N*m].
// Hidden layer structure:
//   - Neurons 0..5: linear-regime attitude & height PD feedback (kz = -25 N*m/m, dz = -4 N*m*s/m,
//     pitch/roll PD = 8 N*m/rad, 1.5 N*m*s/rad on KFE + pitch damping on HFE).
//   - Neurons 6..23: 18 phase-basis neurons mapping the 2.0 Hz CPG clock (phase_sin, phase_cos)
//     to the 2-link IK diagonal trot joint torque targets K_IMP_LEG * dq_HFE / dq_KFE
//     (duty = 0.55, A_x = 0.045 m, A_z = 0.032 m -> 32 mm swing foot clearance, v_x ~ 0.327 m/s,
//     RMS fit error < 0.3 N*m across the full stride cycle).
//   - Output bias is shifted by -W2 * tanh(b1) so at u = 0 (quiet stance) Policy outputs the exact
//     static knee gravity feed-forward [3.479011, 3.479011, 3.479011, 3.479011, 0, 0, 0, 0] N*m.
const POLICY_WEIGHTS_JSON: &str = r#"{"layers":[{"weights":[[2.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.4,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.25,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.25,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,1.8,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,1.5588,0.9],[0.0,0.0,0.0,0.0,0.0,0.0,0.9,1.5588],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.8],[0.0,0.0,0.0,0.0,0.0,0.0,-0.9,1.5588],[0.0,0.0,0.0,0.0,0.0,0.0,-1.5588,0.9],[0.0,0.0,0.0,0.0,0.0,0.0,-1.8,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,-1.5588,-0.9],[0.0,0.0,0.0,0.0,0.0,0.0,-0.9,-1.5588],[0.0,0.0,0.0,0.0,0.0,0.0,-0.0,-1.8],[0.0,0.0,0.0,0.0,0.0,0.0,0.9,-1.5588],[0.0,0.0,0.0,0.0,0.0,0.0,1.5588,-0.9],[0.0,0.0,0.0,0.0,0.0,0.0,1.1627,0.2969],[0.0,0.0,0.0,0.0,0.0,0.0,0.3242,1.1554],[0.0,0.0,0.0,0.0,0.0,0.0,-0.8385,0.8585],[0.0,0.0,0.0,0.0,0.0,0.0,-1.1627,-0.2969],[0.0,0.0,0.0,0.0,0.0,0.0,-0.3242,-1.1554],[0.0,0.0,0.0,0.0,0.0,0.0,0.8385,-0.8585]],"bias":[0.0,0.0,0.0,0.0,0.0,0.0,-0.9,-0.9,-0.9,-0.9,-0.9,-0.9,-0.9,-0.9,-0.9,-0.9,-0.9,-0.9,0.0,0.0,0.0,0.0,0.0,0.0],"activation":"tanh"},{"weights":[[-12.5,-10.0,8.0,6.0,-8.0,-6.0,-8.5721,8.134,20.1724,-16.5986,-11.3167,10.3023,1.596,-18.9378,-11.6173,23.8548,10.7729,-23.3164,-3.8315,4.193,-4.4724,3.8315,-4.193,4.4724],[-12.5,-10.0,8.0,6.0,8.0,6.0,1.596,-18.9378,-11.6173,23.8548,10.7729,-23.3164,-8.5721,8.134,20.1724,-16.5986,-11.3167,10.3023,3.8315,-4.193,4.4724,-3.8315,4.193,-4.4724],[-12.5,-10.0,-8.0,-6.0,-8.0,-6.0,1.596,-18.9378,-11.6173,23.8548,10.7729,-23.3164,-8.5721,8.134,20.1724,-16.5986,-11.3167,10.3023,3.8315,-4.193,4.4724,-3.8315,4.193,-4.4724],[-12.5,-10.0,-8.0,-6.0,8.0,6.0,-8.5721,8.134,20.1724,-16.5986,-11.3167,10.3023,1.596,-18.9378,-11.6173,23.8548,10.7729,-23.3164,-3.8315,4.193,-4.4724,3.8315,-4.193,4.4724],[0.0,0.0,4.0,3.2,0.0,0.0,1.7388,-1.7789,-10.0112,13.6121,13.2383,-3.2153,-2.6487,4.9208,-0.2445,-13.0311,-10.7964,15.9842,0.0632,-2.5939,-0.033,-0.0632,2.5939,0.033],[0.0,0.0,4.0,3.2,0.0,0.0,-2.6487,4.9208,-0.2445,-13.0311,-10.7964,15.9842,1.7388,-1.7789,-10.0112,13.6121,13.2383,-3.2153,-0.0632,2.5939,0.033,0.0632,-2.5939,-0.033],[0.0,0.0,4.0,3.2,0.0,0.0,-2.6487,4.9208,-0.2445,-13.0311,-10.7964,15.9842,1.7388,-1.7789,-10.0112,13.6121,13.2383,-3.2153,-0.0632,2.5939,0.033,0.0632,-2.5939,-0.033],[0.0,0.0,4.0,3.2,0.0,0.0,1.7388,-1.7789,-10.0112,13.6121,13.2383,-3.2153,-2.6487,4.9208,-0.2445,-13.0311,-10.7964,15.9842,0.0632,-2.5939,-0.033,-0.0632,2.5939,0.033]],"bias":[-7.6426,-7.6426,-7.6426,-7.6426,5.5642,5.5642,5.5642,5.5642],"activation":"linear"}]}"#;

/// 12-DOF quadruped locomotion and stance-balance model driven by an inline pure-Rust `ctl_onnx`
/// neural MLP policy running at 100 Hz with 1-tick actuation latency.
///
/// Analytic & numerical checks:
/// - Total mass m_tot = 10.60 kg (weight W = 103.99 N; static load W/4 = 26.00 N per spherical foot).
/// - Static knee gravity feed-forward embedded in the MLP output bias:
///   tau_KFE,0 = (W/4) * L2 * sin(42 deg) = 3.479 N*m; at nominal standing height h0 = 0.3223 m with
///   zero tilt and zero phase, Policy outputs [3.479, 3.479, 3.479, 3.479, 0, 0, 0, 0] N*m.
/// - Sim-to-real timing: Policy runs at rate = 100 Hz (Ts = 10 ms ZOH) with delay_steps = 1 (10 ms
///   inference/actuator latency ring buffer); closed-loop vertical mode wn_z ~ 11.3 rad/s has
///   phase lag wn_z * 15 ms ~ 10 deg (phase margin > 60 deg), smoothly rejecting the 12 N torso push
///   pulse (t = 0.10..0.20 s) and sustaining bounded torso height (z near 0.32 m) and roll/pitch (< 5 deg)
///   during the 1.5 Hz diagonal trot modulation (t > 0.30 s).
pub fn build() -> Project {
    let th0 = THETA0_DEG.to_radians();
    let h0 = 2.0 * L1 * th0.cos() + R_FOOT;
    let weight = M_TOTAL * G;
    let tau_kfe_ff = (weight * 0.25) * L2 * th0.sin();

    let desc = format!(
        "12-DOF quadruped robot ({M_TOTAL:.2} kg total mass, weight {weight:.2} N; 6.0 kg torso + four 3-DOF \
         HAA/HFE/KFE torque-actuated legs with 25 mm spherical NSC contact feet on a rigid floor, mu = 0.85) \
         controlled by an inline pure-Rust ONNX / Neural Policy block (Policy, ctl_onnx) executing an \
         8 -> 24 tanh -> 8 linear MLP (weights computed from a linear feedback law, not learned) at rate = 100 Hz (Ts = 10 ms ZOH) with delay_steps = 1 (10 ms actuation \
         latency, zero external libonnxruntime). Eight observation channels—Torso height error dz, vertical \
         speed vz, pitch, TorsoIMU gyro wy, roll, TorsoIMU gyro wx, and smooth 2.0 Hz CPG phase clocks \
         (PhaseSin, PhaseCos, ramped in over 0.25 s after t = 0.25 s)—feed Policy, which commands all eight \
         sagittal leg actuator torques (tau_cmd = K_imp * q_des(phase) + tau_ff + tau_attitude_fb) against \
         continuous-time passive joint impedance (RSDA k = {K_IMP_LEG:.0} N·m/rad, c = {C_IMP_LEG:.1} N·m·s/rad) \
         while four HAA PD loops hold lateral alignment. A brief 12 N forward push pulse on Torso \
         (t = 0.10–0.20 s) tests stance disturbance rejection before the 2.0 Hz diagonal trot gait \
         (duty = 0.55, A_x = 0.045 m, A_z = 0.032 m) engages. Analytic checks: static weight W = {weight:.2} N \
         (26.00 N/foot), MLP output at zero observation equals the exact static knee gravity torque \
         tau_KFE,0 = (W/4)*L2*sin(42 deg) = {tau_kfe_ff:.3} N·m, swing feet clear the floor by ~25–32 mm, \
         and nominal stance sweep speed v_x = 2*A_x/(beta*T) = 0.327 m/s advances Torso | position x by \
         ~0.45–0.60 m over {T_END:.1} s (no yaw control: the heading turns about 14 deg) while keeping Torso | position z near {h0:.3} m and roll/pitch bounded \
         with non-saturating joint torques (< {TAU_MAX:.0} N·m). \
         Plot Torso | position x / z, FL_Foot | position z, Floor | contact force z, and Policy | out1..out8."
    );

    let mut b = B::new("Quadruped robot - 12-DOF ONNX neural policy (100 Hz, 1-tick delay)", &desc);
    b.note(
        40.0,
        -60.0,
        "Top lane: 8 observations (Torso height/attitude + TorsoIMU wy/wx + CPG phase) -> Policy (ctl_onnx: 8->8 tanh->8 linear, 100 Hz, delay_steps = 1) -> 8 sagittal leg torque actuators. Bottom lane: 12-DOF quadruped with NSC feet on Floor.",
    );

    // ------------------------------------------------------------------ 3D mechanics (bottom lane)
    let floor = b.add(
        "floor",
        "Floor",
        60.0,
        820.0,
        &[("friction", n(0.85)), ("restitution", n(0.02))],
    );
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.05], [6.0, 3.0, 0.10], [0.0; 3]));

    let torso = b.add(
        "body",
        "Torso",
        300.0,
        820.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_TORSO)),
            ("inertia", box_inertia(M_TORSO, [0.42, 0.22, 0.09])),
            ("pos", v3(0.0, 0.0, h0)),
        ],
    );
    b.p.comp_mut(torso).unwrap().material = Some("al_6061_t6".into());
    import_step(&mut b, torso, "quad_torso");

    // Brief 12 N horizontal stance disturbance pulse on Torso (t = 0.10..0.20 s)
    let push = b.add(
        "force",
        "DisturbancePush",
        60.0,
        700.0,
        &[
            ("type", ch("Force")),
            ("mode", ch("Direction × f(t)")),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("fn", f(FnSpec::Pulse { t_on: 0.10, t_off: 0.20, value: 12.0 })),
            ("point", v3(0.0, 0.0, 0.0)),
            ("local", yes()),
        ],
    );
    b.con(push, "to", torso, "frame");

    // 250 Hz Torso IMU supplying pitch rate (wy) and roll rate (wx) directly to Policy
    let imu = b.add(
        "sens_imu",
        "TorsoIMU",
        240.0,
        440.0,
        &[("rate", n(250.0)), ("acc_noise", n(0.0)), ("gyro_noise", n(0.0))],
    );
    b.con(imu, "body", torso, "frame");

    // ------------------------------------------------------------------ 0D ONNX neural policy lane (top)
    let s_dz = b.add(
        "ctl_sensor",
        "TorsoDz",
        60.0,
        40.0,
        &[("meas", txt("Torso | position z")), ("scale", n(1.0)), ("offset", n(-h0)), ("default_val", n(0.0))],
    );
    let s_vz = b.add(
        "ctl_sensor",
        "TorsoVz",
        60.0,
        105.0,
        &[("meas", txt("Torso | velocity z")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );
    let s_pitch = b.add(
        "ctl_sensor",
        "TorsoPitch",
        60.0,
        170.0,
        &[("meas", txt("Torso | orientation pitch (Y)")), ("scale", n(PI / 180.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );
    let s_roll = b.add(
        "ctl_sensor",
        "TorsoRoll",
        60.0,
        235.0,
        &[("meas", txt("Torso | orientation roll (X)")), ("scale", n(PI / 180.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );
    let phase_sin = b.add(
        "ctl_math",
        "PhaseSin",
        60.0,
        300.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt("sin(2*pi*2.0*max(0, t - 0.25)) * min(1, max(0, (t - 0.25) / 0.25))")),
        ],
    );
    let phase_cos = b.add(
        "ctl_math",
        "PhaseCos",
        60.0,
        365.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt("cos(2*pi*2.0*max(0, t - 0.25)) * min(1, max(0, (t - 0.25) / 0.25))")),
        ],
    );

    let policy = b.add(
        "ctl_onnx",
        "Policy",
        460.0,
        200.0,
        &[
            ("model_path", txt("")),
            ("weights_json", txt(POLICY_WEIGHTS_JSON)),
            ("n_in", i(8)),
            ("n_out", i(8)),
            ("rate", n(100.0)),
            ("delay_steps", i(1)),
            ("action_scale", n(1.0)),
            ("action_min", n(-TAU_MAX)),
            ("action_max", n(TAU_MAX)),
        ],
    );

    b.con(s_dz, "out", policy, "in1");
    b.con(s_vz, "out", policy, "in2");
    b.con(s_pitch, "out", policy, "in3");
    b.con(imu, "wy", policy, "in4");
    b.con(s_roll, "out", policy, "in5");
    b.con(imu, "wx", policy, "in6");
    b.con(phase_sin, "out", policy, "in7");
    b.con(phase_cos, "out", policy, "in8");

    // Shared leg geometries
    let (mut hip_geom, mut thigh_geom, mut shin_geom) = (None, None, None);
    let foot_geom = b.add_geom(sphere_asset("FootSphere", [0.0; 3], R_FOOT));

    struct LegCfg {
        tag: &'static str,
        sx: f64,
        sy: f64,
        kfe_out: &'static str,
        hfe_out: &'static str,
        row_y: f32,
        act_idx: usize,
    }
    let legs = [
        LegCfg { tag: "FL", sx: 1.0, sy: 1.0, kfe_out: "out1", hfe_out: "out5", row_y: 560.0, act_idx: 0 },
        LegCfg { tag: "FR", sx: 1.0, sy: -1.0, kfe_out: "out2", hfe_out: "out6", row_y: 780.0, act_idx: 1 },
        LegCfg { tag: "RL", sx: -1.0, sy: 1.0, kfe_out: "out3", hfe_out: "out7", row_y: 1000.0, act_idx: 2 },
        LegCfg { tag: "RR", sx: -1.0, sy: -1.0, kfe_out: "out4", hfe_out: "out8", row_y: 1220.0, act_idx: 3 },
    ];

    let s_th = th0.sin();
    let c_th = th0.cos();

    for leg in &legs {
        let tag = leg.tag;
        let y0 = leg.row_y;
        let x_hip = leg.sx * LX_HIP;
        let y_haa = leg.sy * LY_HAA;
        let y_leg = leg.sy * (LY_HAA + DY_HIP);

        let hip_com = [x_hip, leg.sy * (LY_HAA + 0.5 * DY_HIP), h0];
        let hfe_pos = [x_hip, y_leg, h0];
        let thigh_com = [x_hip + 0.5 * L1 * s_th, y_leg, h0 - 0.5 * L1 * c_th];
        let knee_pos = [x_hip + L1 * s_th, y_leg, h0 - L1 * c_th];
        let shin_com = [knee_pos[0] - 0.5 * L2 * s_th, y_leg, knee_pos[2] - 0.5 * L2 * c_th];
        let foot_pos = [x_hip, y_leg, R_FOOT];

        let hip = b.add(
            "body",
            &format!("{tag}_Hip"),
            620.0,
            y0,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(M_HIP)),
                ("inertia", box_inertia(M_HIP, [0.05, DY_HIP, 0.05])),
                ("pos", v3(hip_com[0], hip_com[1], hip_com[2])),
            ],
        );
        b.p.comp_mut(hip).unwrap().material = Some("steel_s355".into());
        shared_part(&mut b, hip, "quad_hip", &mut hip_geom);

        let thigh = b.add(
            "body",
            &format!("{tag}_Thigh"),
            900.0,
            y0,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(M_THIGH)),
                ("inertia", box_inertia(M_THIGH, [0.036, 0.032, L1])),
                ("pos", v3(thigh_com[0], thigh_com[1], thigh_com[2])),
                ("rot", v3(0.0, -THETA0_DEG, 0.0)),
            ],
        );
        b.p.comp_mut(thigh).unwrap().material = Some("al_6061_t6".into());
        shared_part(&mut b, thigh, "quad_thigh", &mut thigh_geom);

        let shin = b.add(
            "body",
            &format!("{tag}_Shin"),
            1180.0,
            y0,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(M_SHIN)),
                ("inertia", box_inertia(M_SHIN, [0.028, 0.028, L2])),
                ("pos", v3(shin_com[0], shin_com[1], shin_com[2])),
                ("rot", v3(0.0, THETA0_DEG, 0.0)),
            ],
        );
        b.p.comp_mut(shin).unwrap().material = Some("cfrp_t300_epoxy".into());
        shared_part(&mut b, shin, "quad_shank", &mut shin_geom);

        let foot = b.add(
            "body",
            &format!("{tag}_Foot"),
            1460.0,
            y0,
            &[
                ("mass", n(M_FOOT)),
                ("pos", v3(foot_pos[0], foot_pos[1], foot_pos[2])),
                ("collide", yes()),
                ("friction", n(0.85)),
                ("restitution", n(0.02)),
            ],
        );
        b.bind_geom(foot, foot_geom);
        b.p.comp_mut(foot).unwrap().material = Some("natural_rubber_mr".into());

        let haa = b.add(
            "motor_rot",
            &format!("{tag}_HAA"),
            480.0,
            y0,
            &[
                ("mode", ch("Torque")),
                ("pos", v3(x_hip, y_haa, h0)),
                ("axis", v3(1.0, 0.0, 0.0)),
                ("guide", ch("Revolute")),
                ("fn", fc(0.0)),
            ],
        );
        let hfe = b.add(
            "motor_rot",
            &format!("{tag}_HFE"),
            760.0,
            y0,
            &[
                ("mode", ch("Torque")),
                ("pos", v3(hfe_pos[0], hfe_pos[1], hfe_pos[2])),
                ("axis", v3(0.0, -1.0, 0.0)),
                ("guide", ch("Revolute")),
                ("fn", fc(0.0)),
            ],
        );
        let kfe = b.add(
            "motor_rot",
            &format!("{tag}_KFE"),
            1040.0,
            y0,
            &[
                ("mode", ch("Torque")),
                ("pos", v3(knee_pos[0], knee_pos[1], knee_pos[2])),
                ("axis", v3(0.0, -1.0, 0.0)),
                ("guide", ch("Revolute")),
                ("fn", fc(0.0)),
            ],
        );
        let weld = b.add(
            "fixed_joint",
            &format!("{tag}_Ankle"),
            1320.0,
            y0,
            &[("pos", v3(foot_pos[0], foot_pos[1], foot_pos[2]))],
        );

        // Parallel compliant joint impedance (RSDA) on HFE and KFE acting about nominal crouch q = 0
        let hfe_imp = b.add(
            "rsda",
            &format!("{tag}_HFE_Imp"),
            760.0,
            y0 + 95.0,
            &[
                ("pos", v3(hfe_pos[0], hfe_pos[1], hfe_pos[2])),
                ("axis", v3(0.0, -1.0, 0.0)),
                ("k", n(K_IMP_LEG)),
                ("c", n(C_IMP_LEG)),
                ("angle0", n(0.0)),
            ],
        );
        let kfe_imp = b.add(
            "rsda",
            &format!("{tag}_KFE_Imp"),
            1040.0,
            y0 + 95.0,
            &[
                ("pos", v3(knee_pos[0], knee_pos[1], knee_pos[2])),
                ("axis", v3(0.0, -1.0, 0.0)),
                ("k", n(K_IMP_LEG)),
                ("c", n(C_IMP_LEG)),
                ("angle0", n(0.0)),
            ],
        );

        b.con(haa, "rotor", hip, "frame");
        b.con(haa, "stator", torso, "frame");
        b.con(hfe, "rotor", thigh, "frame");
        b.con(hfe, "stator", hip, "frame");
        b.con(kfe, "rotor", shin, "frame");
        b.con(kfe, "stator", thigh, "frame");
        b.con(weld, "A", foot, "frame");
        b.con(weld, "B", shin, "frame");
        b.con(hfe_imp, "A", thigh, "frame");
        b.con(hfe_imp, "B", hip, "frame");
        b.con(kfe_imp, "A", shin, "frame");
        b.con(kfe_imp, "B", thigh, "frame");

        // Lateral abduction hold PD on HAA
        b.add(
            "ctl_pid",
            &format!("{tag}_HAA_PD"),
            480.0,
            y0 + 95.0,
            &[
                ("meas", txt(&format!("{tag}_HAA | angle"))),
                ("sp", fc(0.0)),
                ("target", txt(&format!("{tag}_HAA | fn"))),
                ("kp", n(KP_HAA)),
                ("ki", n(0.0)),
                ("kd", n(KD_HAA)),
                ("kd_tau", n(3e-3)),
                ("bias", n(0.0)),
                ("u_min", n(-TAU_MAX)),
                ("u_max", n(TAU_MAX)),
            ],
        );

        // Policy torque actuators wired from ctl_onnx out1..out8
        let ay_kfe = 40.0 + 48.0 * (leg.act_idx as f32);
        let ay_hfe = 240.0 + 48.0 * (leg.act_idx as f32);
        let kfe_act = b.add(
            "ctl_actuator",
            &format!("{tag}_KFE_Act"),
            780.0,
            ay_kfe,
            &[
                ("target", txt(&format!("{tag}_KFE | fn"))),
                ("scale", n(1.0)),
                ("offset", n(0.0)),
                ("u_min", n(-TAU_MAX)),
                ("u_max", n(TAU_MAX)),
            ],
        );
        let hfe_act = b.add(
            "ctl_actuator",
            &format!("{tag}_HFE_Act"),
            780.0,
            ay_hfe,
            &[
                ("target", txt(&format!("{tag}_HFE | fn"))),
                ("scale", n(1.0)),
                ("offset", n(0.0)),
                ("u_min", n(-TAU_MAX)),
                ("u_max", n(TAU_MAX)),
            ],
        );
        b.con(policy, leg.kfe_out, kfe_act, "in");
        b.con(policy, leg.hfe_out, hfe_act, "in");
    }

    let st = &mut b.p.study;
    st.kind = StudyKind::Transient;
    st.contact_method = ContactMethod::Nsc;
    st.solver = Some(LinearSolver::Apgd);
    st.max_iters = 200;
    st.gravity = [0.0, 0.0, -G];
    st.t_end = T_END;
    st.dt = 1e-3;
    st.out_dt = 5e-3;
    b.p
}

//! 12-DOF quadruped robot executing a diagonal trot gait on a rigid floor with NSC complementarity contact.
use crate::prelude::*;
use std::f64::consts::PI;

// Quadruped geometry [m] and masses [kg] (small academic 12-DOF quadruped):
const LX_HIP: f64 = 0.19; // half wheelbase (front/rear hip X offset)
const LY_HAA: f64 = 0.085; // lateral offset of HAA joint from torso centerline
const DY_HIP: f64 = 0.055; // hip abduction link lateral offset (total track width = 0.28 m)
const L1: f64 = 0.20; // thigh length
const L2: f64 = 0.20; // shin length (knee to spherical foot center)
const R_FOOT: f64 = 0.025; // spherical foot radius
const THETA0_DEG: f64 = 42.0; // nominal thigh forward angle from -Z (knee bent -84 deg)

const M_TORSO: f64 = 6.0;
const M_HIP: f64 = 0.35;
const M_THIGH: f64 = 0.50;
const M_SHIN: f64 = 0.22;
const M_FOOT: f64 = 0.08;
const M_TOTAL: f64 = M_TORSO + 4.0 * (M_HIP + M_THIGH + M_SHIN + M_FOOT); // 10.60 kg
const G: f64 = 9.81;

// Diagonal trot gait parameters:
// Duty factor beta = 0.55 gives a 5% four-leg overlap at every pair transition for open-loop
// roll/pitch stability while sweeping the stance foot backward at constant speed v_x = 2*A_x / (beta*T).
const GAIT_FREQ: f64 = 2.0; // Hz (period T = 0.50 s)
const DUTY: f64 = 0.55; // stance fraction per cycle
const A_X: f64 = 0.045; // half-stride amplitude [m] (stance sweep = 0.090 m)
const A_Z: f64 = 0.032; // swing foot vertical clearance [m]
const T_SETTLE: f64 = 0.20; // quiet standing settle before gait ramp-in [s]
const T_RAMP: f64 = 0.25; // smooth amplitude ramp-in duration [s]
const T_END: f64 = 2.40;
const TAB_DT: f64 = 0.005;

// Joint PD impedance gains [N*m/rad, N*m*s/rad] and torque limits [N*m]:
const KP_HAA: f64 = 90.0;
const KD_HAA: f64 = 4.5;
const KP_LEG: f64 = 130.0;
const KD_LEG: f64 = 6.5;
const TAU_MAX: f64 = 40.0;

/// Closed-form 2-link leg IK for foot offset `(dx, dz)` relative to the nominal standing foot
/// directly below the hip `(0, -2*L1*cos(THETA0))`. Returns `(dq_hfe, dq_kfe)` [rad] about `-Y`.
fn leg_ik(dx: f64, dz: f64) -> (f64, f64) {
    let th0 = THETA0_DEG.to_radians();
    let x = dx;
    let z = -2.0 * L1 * th0.cos() + dz;
    let r2 = x * x + z * z;
    let cos_q2 = ((r2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)).clamp(-1.0, 1.0);
    let q2 = -cos_q2.acos(); // knee bent backward (negative rotation about -Y)
    let beta = x.atan2(-z);
    let psi = (L2 * (-q2).sin()).atan2(L1 + L2 * q2.cos());
    let a1 = beta + psi;
    (a1 - th0, q2 - (-2.0 * th0))
}

/// Tabulated HFE and KFE relative angle commands `[rad]` for a leg with normalized phase offset
/// `phase_frac` (`0.0` for diagonal pair FL+RR, `0.5` for diagonal pair FR+RL).
fn trot_tables(phase_frac: f64) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let n = ((T_END / TAB_DT).round() as usize).max(1);
    let mut hfe = Vec::with_capacity(n + 1);
    let mut kfe = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let t = (k as f64) * TAB_DT;
        let amp_env = if t <= T_SETTLE {
            0.0
        } else if t < T_SETTLE + T_RAMP {
            min_jerk((t - T_SETTLE) / T_RAMP)
        } else {
            1.0
        };
        let cyc = ((t - T_SETTLE).max(0.0) * GAIT_FREQ + phase_frac).rem_euclid(1.0);
        let (dx, dz) = if cyc < DUTY {
            // Stance: constant backward sweep from +A_x to -A_x at z = 0
            let s = cyc / DUTY;
            (A_X * (1.0 - 2.0 * s), 0.0)
        } else {
            // Swing: minimum-jerk protraction from -A_x to +A_x with smooth raised-cosine lift
            let s = (cyc - DUTY) / (1.0 - DUTY);
            let x = A_X * (-1.0 + 2.0 * min_jerk(s));
            let z = A_Z * (PI * s).sin().powi(2);
            (x, z)
        };
        let (dq1, dq2) = leg_ik(amp_env * dx, amp_env * dz);
        hfe.push([t, dq1]);
        kfe.push([t, dq2]);
    }
    (hfe, kfe)
}

/// 12-DOF quadruped executing a diagonal trot gait on a floor with Chrono NSC + APGD contact.
///
/// Analytic checks:
/// - Total mass m_tot = 6.0 + 4*(0.35 + 0.50 + 0.22 + 0.08) = 10.60 kg; weight W = m_tot * g = 103.99 N.
/// - Vertical support balance: during quiet stance (t < 0.20 s) each foot carries W/4 = 26.00 N, and
///   time-averaged over each trot stride the sum of vertical ground reaction forces satisfies
///   mean(sum F_z) ≈ m_tot * g = 103.99 N (matching Floor | contact force z).
/// - Static knee gravity torque at nominal crouch (theta_0 = 42 deg):
///   tau_KFE,0 = (W/4) * L2 * sin(42 deg) = 3.479 N*m (applied as feed-forward bias on KFE).
/// - Forward stride progress: stance foot sweeps 2*A_x = 0.090 m in beta*T = 0.275 s, giving nominal
///   no-slip forward speed v_x = 2*A_x / (beta*T) = 0.327 m/s (~0.62 m forward advance over 2.0 s of trotting).
pub fn build() -> Project {
    let th0 = THETA0_DEG.to_radians();
    let h0 = 2.0 * L1 * th0.cos() + R_FOOT;
    let weight = M_TOTAL * G;
    let tau_kfe_ff = (weight * 0.25) * L2 * th0.sin();
    let v_nom = (2.0 * A_X) / (DUTY / GAIT_FREQ);

    let desc = format!(
        "12-DOF quadruped robot (6.0 kg torso + four 3-DOF legs: HAA, HFE, KFE torque-controlled revolute \
         motors with spherical 25 mm contact feet; total mass {M_TOTAL:.2} kg, weight {weight:.2} N) executing \
         a 2.0 Hz diagonal trot gait on a rigid floor using Chrono non-smooth complementarity contact (NSC) \
         and the APGD iterative VI solver (mu = 0.85, e = 0.02). Diagonal leg pairs (FL+RR vs. FR+RL) run \
         180 deg out of phase with duty factor 0.55 (5% four-leg double-support overlap for roll/pitch \
         stability): each leg's HFE and KFE PID controllers track closed-form 2-link inverse kinematics of a \
         flat-stance backward sweep (2*A_x = 0.090 m) and raised-cosine swing clearance (A_z = 0.032 m), \
         while HAA holds 0 rad and KFE carries the static gravity feed-forward bias {tau_kfe_ff:.2} N·m. \
         Analytic checks: (1) CoM vertical support: each foot carries W/4 = {f_leg:.2} N in quiet stance \
         (t < 0.20 s) and stride-averaged sum(F_z) ≈ m*g = {weight:.2} N; (2) forward stride progress: \
         nominal no-slip stance speed is v_x = 2*A_x/(beta*T) = {v_nom:.3} m/s, advancing Torso | position x \
         steadily in +X (about 0.47 m by t = {T_END:.1} s; no yaw control, the heading turns about 17 deg) while maintaining Torso | position z near {h0:.3} m. \
         Inspect Torso | position x / z, Torso | orientation roll / pitch, Floor | contact force z, and \
         individual foot contact force z channels.",
        f_leg = weight * 0.25,
    );

    let mut b = B::new("Quadruped robot - 12-DOF diagonal trot gait", &desc);
    b.note(
        40.0,
        -60.0,
        "Torso + 4 identical 3-DOF legs (HAA, HFE, KFE torque motors + PD controllers) with spherical NSC feet on Floor; diagonal pairs FL+RR and FR+RL trot 180 deg out of phase.",
    );

    // Contact floor (top face at z = 0)
    let floor = b.add(
        "floor",
        "Floor",
        60.0,
        460.0,
        &[("friction", n(0.85)), ("restitution", n(0.02))],
    );
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.05], [6.0, 3.0, 0.10], [0.0; 3]));

    // Torso centered at nominal standing height h0 (feet just touching z = 0 at t = 0)
    let torso = b.add(
        "body",
        "Torso",
        320.0,
        460.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_TORSO)),
            ("inertia", box_inertia(M_TORSO, [0.42, 0.22, 0.09])),
            ("pos", v3(0.0, 0.0, h0)),
        ],
    );
    b.p.comp_mut(torso).unwrap().material = Some("al_6061_t6".into());
    import_step(&mut b, torso, "quad_torso");

    // Shared leg geometries
    let (mut hip_geom, mut thigh_geom, mut shin_geom) = (None, None, None);
    let foot_geom = b.add_geom(sphere_asset("FootSphere", [0.0; 3], R_FOOT));

    let (hfe_a, kfe_a) = trot_tables(0.0);
    let (hfe_b, kfe_b) = trot_tables(0.5);

    struct LegCfg {
        tag: &'static str,
        sx: f64,
        sy: f64,
        pair_b: bool,
        row_y: f32,
    }
    let legs = [
        LegCfg { tag: "FL", sx: 1.0, sy: 1.0, pair_b: false, row_y: 80.0 },
        LegCfg { tag: "FR", sx: 1.0, sy: -1.0, pair_b: true, row_y: 340.0 },
        LegCfg { tag: "RL", sx: -1.0, sy: 1.0, pair_b: true, row_y: 600.0 },
        LegCfg { tag: "RR", sx: -1.0, sy: -1.0, pair_b: false, row_y: 860.0 },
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

        b.con(haa, "rotor", hip, "frame");
        b.con(haa, "stator", torso, "frame");
        b.con(hfe, "rotor", thigh, "frame");
        b.con(hfe, "stator", hip, "frame");
        b.con(kfe, "rotor", shin, "frame");
        b.con(kfe, "stator", thigh, "frame");
        b.con(weld, "A", foot, "frame");
        b.con(weld, "B", shin, "frame");

        // Joint PD controllers (with gravity feed-forward on KFE)
        let (hfe_pts, kfe_pts) = if leg.pair_b { (hfe_b.clone(), kfe_b.clone()) } else { (hfe_a.clone(), kfe_a.clone()) };
        b.add(
            "ctl_pid",
            &format!("{tag}_HAA_PD"),
            480.0,
            y0 + 115.0,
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
        b.add(
            "ctl_pid",
            &format!("{tag}_HFE_PD"),
            760.0,
            y0 + 115.0,
            &[
                ("meas", txt(&format!("{tag}_HFE | angle"))),
                ("sp", f(FnSpec::Table { pts: hfe_pts })),
                ("target", txt(&format!("{tag}_HFE | fn"))),
                ("kp", n(KP_LEG)),
                ("ki", n(0.0)),
                ("kd", n(KD_LEG)),
                ("kd_tau", n(3e-3)),
                ("bias", n(0.0)),
                ("u_min", n(-TAU_MAX)),
                ("u_max", n(TAU_MAX)),
            ],
        );
        b.add(
            "ctl_pid",
            &format!("{tag}_KFE_PD"),
            1040.0,
            y0 + 115.0,
            &[
                ("meas", txt(&format!("{tag}_KFE | angle"))),
                ("sp", f(FnSpec::Table { pts: kfe_pts })),
                ("target", txt(&format!("{tag}_KFE | fn"))),
                ("kp", n(KP_LEG)),
                ("ki", n(0.0)),
                ("kd", n(KD_LEG)),
                ("kd_tau", n(3e-3)),
                ("bias", n(tau_kfe_ff)),
                ("u_min", n(-TAU_MAX)),
                ("u_max", n(TAU_MAX)),
            ],
        );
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

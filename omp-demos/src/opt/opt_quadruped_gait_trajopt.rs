//! 2-DOF planar quadruped leg periodic obstacle-clearing gait via Hermite–Simpson direct collocation.
use crate::prelude::*;
use omp_core::robotics::featherstone::{I3, JointSpec, JointType, SerialChain};
use omp_core::robotics::trajopt::{CollocationConfig, solve_direct_collocation};
use std::f64::consts::PI;

// Planar sagittal 2-DOF hip-knee leg (XZ plane, revolute axes along -Y, gravity along -Z):
// Hip pivot fixed at (0, 0, Z_HIP = 0.34 m) above a flat floor at z = 0.0 m.
// Thigh: L1 = 0.22 m, m = 0.60 kg, box 0.036 x 0.032 x 0.22 m.
// Shin:  L2 = 0.22 m, m = 0.27 kg, box 0.028 x 0.028 x 0.22 m, welded to Foot sphere (r = 0.015 m, m = 0.08 kg).
const Z_HIP: f64 = 0.34;
const L1: f64 = 0.22;
const L2: f64 = 0.22;
const M_THIGH: f64 = 0.60;
const M_SHIN: f64 = 0.27;
const M_FOOT: f64 = 0.08;
const R_FOOT: f64 = 0.015;
const G: f64 = 9.81;

const I_THIGH_XX: f64 = M_THIGH * (0.032 * 0.032 + L1 * L1) / 12.0;
const I_THIGH_YY: f64 = M_THIGH * (0.036 * 0.036 + L1 * L1) / 12.0;
const I_THIGH_ZZ: f64 = M_THIGH * (0.036 * 0.036 + 0.032 * 0.032) / 12.0;
const I_SHIN_YY: f64 = M_SHIN * (0.028 * 0.028 + L2 * L2) / 12.0;
const I_SHIN_ZZ: f64 = M_SHIN * (0.028 * 0.028 + 0.028 * 0.028) / 12.0;
const I_FOOT: f64 = 0.4 * M_FOOT * R_FOOT * R_FOOT;

const TAU_MAX: f64 = 12.0;
const STRIDE_HALF_X: f64 = 0.10;
const Z_FOOT_STANCE: f64 = 0.020; // foot bottom at z = 0.005 m above floor
const H_OBSTACLE: f64 = 0.060; // 60 mm hurdle height at x = 0
const Z_CLEAR_PEAK: f64 = 0.115; // peak foot-center height -> bottom = 0.100 m (+40 mm margin)

const N_SEG: usize = 20;
const T_PHASE: f64 = 0.30; // 0.30 s swing + 0.30 s stance/return = 0.60 s cycle
const N_CYCLES: usize = 2;
const T_END: f64 = (N_CYCLES as f64) * 2.0 * T_PHASE; // 1.20 s

/// Closed-form 2-link leg IK for foot center `(x, z_rel)` relative to the hip pivot `(0, 0, Z_HIP)`
/// with backward-bent knee (`q2 < 0` about `-Y`).
fn leg_ik(x: f64, z_rel: f64) -> [f64; 2] {
    let r2 = x * x + z_rel * z_rel;
    let c2 = ((r2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)).clamp(-1.0, 1.0);
    let q2 = -c2.acos();
    let beta = x.atan2(-z_rel);
    let psi = (L2 * (-q2).sin()).atan2(L1 + L2 * q2.cos());
    [beta + psi, q2]
}

fn build_leg_chain() -> SerialChain {
    let m2_tot = M_SHIN + M_FOOT;
    let c2_tot = (M_SHIN * 0.5 * L2 + M_FOOT * L2) / m2_tot;
    let i2_tot_yy = I_SHIN_YY
        + M_SHIN * (0.5 * L2 - c2_tot).powi(2)
        + I_FOOT
        + M_FOOT * (L2 - c2_tot).powi(2);
    let i2_tot_zz = I_SHIN_ZZ + I_FOOT;

    let hip = JointSpec {
        name: "hip".into(),
        joint_type: JointType::Revolute,
        axis: [0.0, -1.0, 0.0],
        parent_to_joint_rot: I3,
        parent_to_joint_pos: [0.0, 0.0, Z_HIP],
        mass: M_THIGH,
        com: [0.0, 0.0, -0.5 * L1],
        inertia_com: [[I_THIGH_XX, 0.0, 0.0], [0.0, I_THIGH_YY, 0.0], [0.0, 0.0, I_THIGH_ZZ]],
        q_min: -PI,
        q_max: PI,
        qd_max: 40.0,
        tau_max: TAU_MAX,
    };
    let knee = JointSpec {
        name: "knee".into(),
        joint_type: JointType::Revolute,
        axis: [0.0, -1.0, 0.0],
        parent_to_joint_rot: I3,
        parent_to_joint_pos: [0.0, 0.0, -L1],
        mass: m2_tot,
        com: [0.0, 0.0, -c2_tot],
        inertia_com: [[i2_tot_yy, 0.0, 0.0], [0.0, i2_tot_yy, 0.0], [0.0, 0.0, i2_tot_zz]],
        q_min: -PI,
        q_max: -0.05,
        qd_max: 40.0,
        tau_max: TAU_MAX,
    };
    SerialChain::new(vec![hip, knee], I3, [0.0, 0.0, -L2], [0.0, 0.0, -G], vec![0.0, -1.2])
        .expect("valid 2-DOF quadruped leg chain")
}

fn set_material(b: &mut B, comp: u32, material: &str) {
    if let Some(c) = b.p.comp_mut(comp) {
        c.material = Some(material.into());
    }
}

/// Test-rig post beside the leg, standing on the floor plate, with a boss at the hip axis `z = Z_HIP`.
fn hip_rig_asset() -> GeometryAsset {
    let bx = |center: [f64; 3], size: [f64; 3]| GeomOp::Box {
        center: pv3(center),
        size: pv3(size),
        rot_deg: pv3([0.0; 3]),
    };
    cad_union(
        "HipRig",
        vec![
            ("Foot plate", bx([0.0, 0.075, 0.005], [0.12, 0.08, 0.01])),
            ("Post", bx([0.0, 0.075, 0.19], [0.03, 0.03, 0.38])),
            (
                "Hip boss",
                GeomOp::Cylinder { a: pv3([0.0, 0.019, Z_HIP]), b: pv3([0.0, 0.065, Z_HIP]), radius: pnum(0.028) },
            ),
        ],
    )
}

/// Hurdle of height `H_OBSTACLE`: two uprights and a top bar, centred on the body frame.
fn hurdle_asset() -> GeometryAsset {
    let bx = |x: f64, z: f64, sx: f64, sz: f64| GeomOp::Box {
        center: pv3([x, 0.0, z]),
        size: pv3([sx, 0.02, sz]),
        rot_deg: pv3([0.0; 3]),
    };
    cad_union(
        "ClearanceGate",
        vec![
            ("Upright 1", bx(-0.016, 0.0, 0.008, H_OBSTACLE)),
            ("Upright 2", bx(0.016, 0.0, 0.008, H_OBSTACLE)),
            ("Top bar", bx(0.0, 0.5 * H_OBSTACLE - 0.004, 0.04, 0.008)),
        ],
    )
}

/// Optimal minimum-effort periodic obstacle-clearing gait on a 2-DOF hip-knee planar leg via
/// Hermite–Simpson direct collocation (`solve_direct_collocation`) replayed in Chrono.
///
/// Analytic checks:
/// - Hermite–Simpson defect tolerance: cubic-spline dynamics defects converge below `1e-5` on both
///   the 0.30 s obstacle-clearing swing phase and the 0.30 s stance retraction phase.
/// - Foot clearance: `FootProbe | position x` sweeps `[-0.100, +0.100] m` (`0.200 m` stride), while
///   during swing `FootProbe | position z` peaks near `0.115 m` (foot bottom `0.100 m`, clearing
///   the `0.060 m` obstacle height with `~40 mm` margin) and stays `>= 0.020 m` (bottom `>= 0.005 m`
///   above the floor) during retraction.
/// - Torque limits: both `HipFF | torque` and `KneeFF | torque` stay below `~2 N·m` (well inside the
///   `+-12.0 N·m` motor limits), with minimal closed-loop PD trim (`< 0.6 N·m`).
pub fn build() -> Project {
    let chain = build_leg_chain();
    let z_rel_stance = Z_FOOT_STANCE - Z_HIP; // -0.320 m
    let z_rel_peak = Z_CLEAR_PEAK - Z_HIP; // -0.225 m
    let q_rear = leg_ik(-STRIDE_HALF_X, z_rel_stance);
    let q_front = leg_ik(STRIDE_HALF_X, z_rel_stance);
    let q_mid = leg_ik(0.0, z_rel_peak);

    let h = T_PHASE / (N_SEG as f64);
    // Phase 1: Swing (-0.10 -> +0.10 m) clearing 60 mm obstacle envelope
    let mut q_init_sw = Vec::with_capacity(N_SEG + 1);
    let mut qd_init_sw = Vec::with_capacity(N_SEG + 1);
    let mut z_req_sw = Vec::with_capacity(N_SEG + 1);
    for k in 0..=N_SEG {
        let s = (k as f64) / (N_SEG as f64);
        let q1 = (1.0 - s) * q_rear[0] + s * q_front[0] + 4.0 * s * (1.0 - s) * (q_mid[0] - 0.5 * (q_rear[0] + q_front[0]));
        let q2 = (1.0 - s) * q_rear[1] + s * q_front[1] + 4.0 * s * (1.0 - s) * (q_mid[1] - 0.5 * (q_rear[1] + q_front[1]));
        let qd1 = (q_front[0] - q_rear[0]) / T_PHASE + 4.0 * (1.0 - 2.0 * s) * (q_mid[0] - 0.5 * (q_rear[0] + q_front[0])) / T_PHASE;
        let qd2 = (q_front[1] - q_rear[1]) / T_PHASE + 4.0 * (1.0 - 2.0 * s) * (q_mid[1] - 0.5 * (q_rear[1] + q_front[1])) / T_PHASE;
        q_init_sw.push(vec![q1, q2]);
        qd_init_sw.push(vec![qd1, qd2]);
        z_req_sw.push(Z_FOOT_STANCE + (Z_CLEAR_PEAK - Z_FOOT_STANCE) * (PI * s).sin().powi(2));
    }

    let mut cfg_sw = CollocationConfig::with_dof(2, N_SEG, T_PHASE);
    cfg_sw.q_start = Some(q_rear.to_vec());
    cfg_sw.qd_start = Some(vec![0.0, 0.0]);
    cfg_sw.q_end = Some(q_front.to_vec());
    cfg_sw.qd_end = Some(vec![0.0, 0.0]);
    cfg_sw.u_min = vec![-TAU_MAX, -TAU_MAX];
    cfg_sw.u_max = vec![TAU_MAX, TAU_MAX];
    cfg_sw.r_weights = vec![1.0, 1.0];
    cfg_sw.w_du = 5e-3;
    cfg_sw.tcp_z_min = Some(z_req_sw);
    cfg_sw.w_obstacle = 3000.0;
    cfg_sw.defect_tol = 1e-6;
    let res_sw = solve_direct_collocation(&chain, &q_init_sw, &qd_init_sw, &vec![vec![0.0, 0.0]; N_SEG + 1], &cfg_sw)
        .expect("direct collocation swing solve");

    // Phase 2: Stance retraction (+0.10 -> -0.10 m) along floor clearance >= 0.018 m
    let mut q_init_ret = Vec::with_capacity(N_SEG + 1);
    let mut qd_init_ret = Vec::with_capacity(N_SEG + 1);
    for k in 0..=N_SEG {
        let s = (k as f64) / (N_SEG as f64);
        let qk = leg_ik(STRIDE_HALF_X * (1.0 - 2.0 * s), z_rel_stance);
        q_init_ret.push(qk.to_vec());
    }
    for k in 0..=N_SEG {
        let km = k.saturating_sub(1);
        let kp = (k + 1).min(N_SEG);
        let dt_fd = ((kp - km) as f64) * h;
        qd_init_ret.push(vec![
            (q_init_ret[kp][0] - q_init_ret[km][0]) / dt_fd,
            (q_init_ret[kp][1] - q_init_ret[km][1]) / dt_fd,
        ]);
    }

    let mut cfg_ret = CollocationConfig::with_dof(2, N_SEG, T_PHASE);
    cfg_ret.q_start = Some(q_front.to_vec());
    cfg_ret.qd_start = Some(vec![0.0, 0.0]);
    cfg_ret.q_end = Some(q_rear.to_vec());
    cfg_ret.qd_end = Some(vec![0.0, 0.0]);
    cfg_ret.u_min = vec![-TAU_MAX, -TAU_MAX];
    cfg_ret.u_max = vec![TAU_MAX, TAU_MAX];
    cfg_ret.r_weights = vec![1.0, 1.0];
    cfg_ret.w_du = 5e-3;
    cfg_ret.tcp_z_min = Some(vec![Z_FOOT_STANCE; N_SEG + 1]);
    cfg_ret.w_obstacle = 1000.0;
    cfg_ret.defect_tol = 1e-6;
    let res_ret = solve_direct_collocation(&chain, &q_init_ret, &qd_init_ret, &vec![vec![0.0, 0.0]; N_SEG + 1], &cfg_ret)
        .expect("direct collocation stance return solve");

    let max_z_sw = res_sw
        .q_traj
        .iter()
        .map(|qk| chain.fk(qk).map(|f| f.tcp_pos[2]).unwrap_or(0.0))
        .fold(0.0f64, f64::max);
    let peak_u = res_sw
        .u_traj
        .iter()
        .chain(res_ret.u_traj.iter())
        .flat_map(|u| u.iter().map(|v| v.abs()))
        .fold(0.0f64, f64::max);

    // Assemble 2-cycle periodic FnSpec::Table histories (angles relative to initial assembly q_rear)
    let (kp_h, kd_h) = (45.0, 1.8);
    let (kp_k, kd_k) = (35.0, 1.4);
    let mut q1_pts = Vec::with_capacity(N_CYCLES * 2 * N_SEG + 2);
    let mut q2_pts = Vec::with_capacity(N_CYCLES * 2 * N_SEG + 2);
    let mut u1_pts = Vec::with_capacity(N_CYCLES * 4 * N_SEG + 4);
    let mut u2_pts = Vec::with_capacity(N_CYCLES * 4 * N_SEG + 4);

    for cyc in 0..N_CYCLES {
        let t_cyc = (cyc as f64) * 2.0 * T_PHASE;
        for (ph_idx, (res, tp_off)) in [(&res_sw, 0.0), (&res_ret, T_PHASE)].iter().enumerate() {
            let start_k = usize::from(!(cyc == 0 && ph_idx == 0));
            for k in start_k..=N_SEG {
                let t = t_cyc + tp_off + (k as f64) * h;
                let sp1 = (res.q_traj[k][0] - q_rear[0]) + (kd_h / kp_h) * res.qd_traj[k][0];
                let sp2 = (res.q_traj[k][1] - q_rear[1]) + (kd_k / kp_k) * res.qd_traj[k][1];
                q1_pts.push([t, sp1]);
                q2_pts.push([t, sp2]);
            }
            for k in 0..N_SEG {
                let t0 = t_cyc + tp_off + (k as f64) * h;
                let tk = if k == 0 && !(cyc == 0 && ph_idx == 0) { t0 + 1e-3 } else { t0 };
                u1_pts.push([tk, res.u_traj[k][0]]);
                u2_pts.push([tk, res.u_traj[k][1]]);
                u1_pts.push([t0 + 0.5 * h, res.u_mid[k][0]]);
                u2_pts.push([t0 + 0.5 * h, res.u_mid[k][1]]);
            }
            let is_very_end = cyc + 1 == N_CYCLES && ph_idx == 1;
            let t_last = if is_very_end { t_cyc + tp_off + T_PHASE } else { t_cyc + tp_off + T_PHASE - 1e-3 };
            u1_pts.push([t_last, res.u_traj[N_SEG][0]]);
            u2_pts.push([t_last, res.u_traj[N_SEG][1]]);
        }
    }

    let desc = format!(
        "2-DOF planar quadruped hip-knee leg (Hip at z = {Z_HIP:.2} m; Thigh L1 = {L1:.2} m, {M_THIGH:.2} kg; \
         Shin L2 = {L2:.2} m, {M_SHIN:.2} kg; spherical Foot r = {R_FOOT:.3} m, {M_FOOT:.2} kg) executing \
         two periodic minimum-effort stride cycles (T_cycle = {:.2} s, T_end = {T_END:.2} s) optimized via \
         Hermite–Simpson Direct Collocation (Kelly 2017; exact analytical ABA defect Jacobians). \
         Each cycle pairs a {T_PHASE:.2} s obstacle-clearing swing (x: -{STRIDE_HALF_X:.2} -> +{STRIDE_HALF_X:.2} m) \
         with a {T_PHASE:.2} s stance retraction (+{STRIDE_HALF_X:.2} -> -{STRIDE_HALF_X:.2} m), converging \
         collocation defects to {:.2e} (swing) and {:.2e} (retraction). Piecewise-linear FnSpec::Table \
         feed-forward torques drive HipFF and KneeFF directly while coaxial free-guide motors (HipPD, KneePD) \
         track the optimal joint trajectories. Analytic checks: FootProbe | position x sweeps [-0.100, +0.100] m; \
         FootProbe | position z clears the {H_OBSTACLE:.3} m hurdle height with peak foot center z_max = {max_z_sw:.3} m \
         (bottom {:.3} m) and stays >= {Z_FOOT_STANCE:.3} m above the floor during retraction; joint torques stay \
         bounded within peak |tau| = {peak_u:.2} <= {TAU_MAX:.1} N·m.",
        2.0 * T_PHASE,
        res_sw.max_defect,
        res_ret.max_defect,
        max_z_sw - R_FOOT,
    );

    let mut b = B::new("Quadruped leg gait - Hermite-Simpson direct collocation", &desc);
    b.note(
        60.0,
        20.0,
        "Control lane (top): HipTrack & KneeTrack (ctl_pid) track optimal periodic q*(t). 3D lane (bottom): 2-DOF hip-knee leg replays Hermite–Simpson optimal torques over the 60 mm clearance gate.",
    );

    // 3D mechanics (bottom lane) assembled at initial pose q_rear
    let base = b.add("ground", "Base", 80.0, 380.0, &[]);
    let floor = b.add(
        "body",
        "Floor",
        80.0,
        520.0,
        &[("fixed", yes()), ("mass", n(10.0)), ("pos", v3(0.0, 0.0, -0.02)), ("collide", no())],
    );
    b.set_geom(floor, box_asset("Floor", [0.0; 3], [0.50, 0.24, 0.04], [0.0; 3]));

    let hurdle = b.add(
        "body",
        "ClearanceGate",
        300.0,
        520.0,
        &[("fixed", yes()), ("mass", n(1.0)), ("pos", v3(0.0, -0.055, 0.5 * H_OBSTACLE)), ("collide", no())],
    );
    b.set_geom(hurdle, hurdle_asset());

    // Drawn only (fixed, no contact): the test-rig post that carries the hip.
    let rig = b.add(
        "body",
        "HipRig",
        520.0,
        520.0,
        &[("fixed", yes()), ("mass", n(1.0)), ("pos", v3(0.0, 0.0, 0.0)), ("collide", no())],
    );
    set_material(&mut b, rig, "steel_s355");
    b.set_geom(rig, hip_rig_asset());

    let q1_0 = q_rear[0];
    let q12_0 = q_rear[0] + q_rear[1];
    let thigh_com = [0.5 * L1 * q1_0.sin(), 0.0, Z_HIP - 0.5 * L1 * q1_0.cos()];
    let knee_pos = [L1 * q1_0.sin(), 0.0, Z_HIP - L1 * q1_0.cos()];
    let shin_com = [knee_pos[0] + 0.5 * L2 * q12_0.sin(), 0.0, knee_pos[2] - 0.5 * L2 * q12_0.cos()];
    let foot_pos = [knee_pos[0] + L2 * q12_0.sin(), 0.0, knee_pos[2] - L2 * q12_0.cos()];

    let thigh = b.add(
        "body",
        "Thigh",
        380.0,
        380.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_THIGH)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(I_THIGH_XX, I_THIGH_YY, I_THIGH_ZZ)),
            ("pos", v3(thigh_com[0], thigh_com[1], thigh_com[2])),
            ("rot", v3(0.0, -q1_0.to_degrees(), 0.0)),
        ],
    );
    set_material(&mut b, thigh, "al_6061_t6");
    import_step(&mut b, thigh, "quad_thigh_220");

    let shin = b.add(
        "body",
        "Shin",
        700.0,
        380.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_SHIN)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(I_SHIN_YY, I_SHIN_YY, I_SHIN_ZZ)),
            ("pos", v3(shin_com[0], shin_com[1], shin_com[2])),
            ("rot", v3(0.0, -q12_0.to_degrees(), 0.0)),
        ],
    );
    set_material(&mut b, shin, "al_6061_t6");
    import_step(&mut b, shin, "quad_shank_220");

    let foot = b.add(
        "body",
        "Foot",
        980.0,
        380.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(M_FOOT)),
            ("inertia", v3(I_FOOT, I_FOOT, I_FOOT)),
            ("pos", v3(foot_pos[0], foot_pos[1], foot_pos[2])),
            ("collide", no()),
        ],
    );
    b.set_geom(foot, sphere_asset("Foot", [0.0; 3], R_FOOT));

    let hip_ff = b.add(
        "motor_rot",
        "HipFF",
        230.0,
        340.0,
        &[
            ("mode", ch("Torque")),
            ("pos", v3(0.0, 0.0, Z_HIP)),
            ("axis", v3(0.0, -1.0, 0.0)),
            ("guide", ch("Revolute")),
            ("fn", f(FnSpec::Table { pts: u1_pts })),
        ],
    );
    let hip_pd = b.add(
        "motor_rot",
        "HipPD",
        230.0,
        440.0,
        &[
            ("mode", ch("Torque")),
            ("pos", v3(0.0, 0.0, Z_HIP)),
            ("axis", v3(0.0, -1.0, 0.0)),
            ("guide", ch("Free")),
            ("fn", fc(0.0)),
        ],
    );
    let knee_ff = b.add(
        "motor_rot",
        "KneeFF",
        540.0,
        340.0,
        &[
            ("mode", ch("Torque")),
            ("pos", v3(knee_pos[0], knee_pos[1], knee_pos[2])),
            ("axis", v3(0.0, -1.0, 0.0)),
            ("guide", ch("Revolute")),
            ("fn", f(FnSpec::Table { pts: u2_pts })),
        ],
    );
    let knee_pd = b.add(
        "motor_rot",
        "KneePD",
        540.0,
        440.0,
        &[
            ("mode", ch("Torque")),
            ("pos", v3(knee_pos[0], knee_pos[1], knee_pos[2])),
            ("axis", v3(0.0, -1.0, 0.0)),
            ("guide", ch("Free")),
            ("fn", fc(0.0)),
        ],
    );
    let foot_mount = b.add(
        "fixed_joint",
        "FootMount",
        840.0,
        380.0,
        &[("pos", v3(foot_pos[0], foot_pos[1], foot_pos[2]))],
    );
    let foot_probe = b.add(
        "point_probe",
        "FootProbe",
        1120.0,
        380.0,
        &[("point", v3(0.0, 0.0, 0.0))],
    );

    b.con(hip_ff, "rotor", thigh, "frame");
    b.con(hip_ff, "stator", base, "frame");
    b.con(hip_pd, "rotor", thigh, "frame");
    b.con(hip_pd, "stator", base, "frame");
    b.con(knee_ff, "rotor", shin, "frame");
    b.con(knee_ff, "stator", thigh, "frame");
    b.con(knee_pd, "rotor", shin, "frame");
    b.con(knee_pd, "stator", thigh, "frame");
    b.con(foot_mount, "A", foot, "frame");
    b.con(foot_mount, "B", shin, "frame");
    b.con(foot_probe, "at", foot, "frame");

    // 0D PD feedback tracking blocks around optimal periodic joint trajectory q*(t)
    b.add(
        "ctl_pid",
        "HipTrack",
        230.0,
        120.0,
        &[
            ("meas", txt("HipFF | angle")),
            ("sp", f(FnSpec::Table { pts: q1_pts })),
            ("target", txt("HipPD | fn")),
            ("kp", n(kp_h)),
            ("ki", n(0.0)),
            ("kd", n(kd_h)),
            ("kd_tau", n(2e-3)),
            ("bias", n(0.0)),
            ("u_min", n(-TAU_MAX)),
            ("u_max", n(TAU_MAX)),
        ],
    );
    b.add(
        "ctl_pid",
        "KneeTrack",
        540.0,
        120.0,
        &[
            ("meas", txt("KneeFF | angle")),
            ("sp", f(FnSpec::Table { pts: q2_pts })),
            ("target", txt("KneePD | fn")),
            ("kp", n(kp_k)),
            ("ki", n(0.0)),
            ("kd", n(kd_k)),
            ("kd_tau", n(2e-3)),
            ("bias", n(0.0)),
            ("u_min", n(-TAU_MAX)),
            ("u_max", n(TAU_MAX)),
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

//! Chain-preset and orientation-convention options of the robotics control blocks (`ctl_ik`, `ctl_diff_ik`, `ctl_osc`):
//! every option is built into a small model of constant signals, run, and compared with kinematics and statics worked
//! out independently in this file from the geometry of the preset (joint axes, joint offsets, tool-centre-point offset,
//! link masses and centres of mass) with a Rodrigues-rotation forward-kinematics chain.
//!
//! References:
//! * Rodrigues rotation formula R = I + sin(q) K + (1 - cos q) K^2, K the cross-product matrix of the unit axis; serial
//!   forward kinematics p_i = p_(i-1) + R_(i-1) d_i, R_i = R_(i-1) Rot(a_i, q_i) (Craig, Introduction to Robotics, ch. 3).
//! * Inverse kinematics: the joint solution must reproduce the target tool-centre pose through the forward kinematics of
//!   the same chain; a wrong preset (another geometry) cannot do so to 1e-8 m.
//! * Rotation-vector (axis-angle) and Euler Z-Y-X (roll, pitch, yaw) conventions: R = Rz(yaw) Ry(pitch) Rx(roll); the
//!   geodesic angle between two rotations is acos((tr(R1^T R2) - 1) / 2).
//! * Differential kinematics: the damped minimum-norm solution qd = J^T (J J^T + lambda^2 I)^-1 v (Nakamura & Hanafusa
//!   1986; Chiaverini 1997), with J the positional Jacobian taken here from central differences of the forward kinematics
//!   (step 1e-6, error below 1e-9).
//! * Operational-space control (Khatib 1987): with the tool-centre target equal to the pose at q0 and the arm at rest, the
//!   torque is the holding torque tau = dU/dq, U = sum m_i g z_i of the link centres of mass (central difference of the
//!   potential, step 1e-5, error below 1e-8 N m). For a planar arm whose axes are all vertical gravity does no work, and a
//!   tool-point acceleration command a = kp (x_d - x) at rest gives tau = M(q) J^-1 a, with the planar two-link inertia
//!   matrix M11 = I1 + I2 + m1 c1^2 + m2 (L1^2 + c2^2 + 2 L1 c2 cos q2), M12 = I2 + m2 (c2^2 + L1 c2 cos q2),
//!   M22 = I2 + m2 c2^2 (links L1 = 0.5 m and 0.4 m to the tool point, centre-of-mass distances c1 = 0.25 m, c2 = 0.20 m,
//!   masses 2.0 and 1.5 kg, inertias about the centres of mass 0.05 and 0.03 kg m^2).
//!
//! Tolerances, set from the observed deviations of a run: the inverse kinematics is iterated to tol = 1e-8 (position error
//! norm; observed tool-point error 5.2e-9 m at most) and checked to 1e-8 m; angles from a rotation matrix come from an
//! arccosine, whose roundoff floor is about 1.5e-8 rad, so orientation checks use 1e-7 rad (observed 3e-10 rad); the
//! velocity and torque closed forms are compared to 1e-9 rad/s (observed 6e-10) and 1e-8 N m (observed 3.2e-9, the
//! finite-difference gradient of the potential), the planar torque to 1e-10 N m (observed 7e-13; the regularisation
//! lambda^2 = 1e-12 of the task inertia changes it by about 1e-11 relative).

use crate::common::*;

fn txt(s: &str) -> Value {
    Value::Text(s.into())
}

fn fixed_transient(p: &mut Project, t_end: f64, dt: f64) {
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = dt;
    p.study.out_dt = dt;
    p.study.substeps.mode = omp::model::SteppingMode::Fixed;
}


type V3 = [f64; 3];
type M3 = [[f64; 3]; 3];

const I3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
const G: f64 = 9.81;

fn mm(a: &M3, b: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

fn mv(a: &M3, v: V3) -> V3 {
    [0, 1, 2].map(|i| a[i][0] * v[0] + a[i][1] * v[1] + a[i][2] * v[2])
}

fn rodrigues(axis: V3, q: f64) -> M3 {
    let k = [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]];
    let k2 = mm(&k, &k);
    let (s, c) = q.sin_cos();
    let mut r = I3;
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] += s * k[i][j] + (1.0 - c) * k2[i][j];
        }
    }
    r
}

fn transpose(a: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[j][i];
        }
    }
    r
}

/// Geodesic angle of the rotation R1^T R2.
fn geodesic(r1: &M3, r2: &M3) -> f64 {
    let m = mm(&transpose(r1), r2);
    (0.5 * (m[0][0] + m[1][1] + m[2][2] - 1.0)).clamp(-1.0, 1.0).acos()
}

/// Rotation vector (axis times angle) of R, valid away from an angle of pi.
fn rotation_vector(r: &M3) -> V3 {
    let th = (0.5 * (r[0][0] + r[1][1] + r[2][2] - 1.0)).clamp(-1.0, 1.0).acos();
    let k = th / (2.0 * th.sin());
    [k * (r[2][1] - r[1][2]), k * (r[0][2] - r[2][0]), k * (r[1][0] - r[0][1])]
}

/// Rz(yaw) Ry(pitch) Rx(roll) for rpy = [roll, pitch, yaw].
fn euler_zyx(rpy: V3) -> M3 {
    let rx = rodrigues([1.0, 0.0, 0.0], rpy[0]);
    let ry = rodrigues([0.0, 1.0, 0.0], rpy[1]);
    let rz = rodrigues([0.0, 0.0, 1.0], rpy[2]);
    mm(&rz, &mm(&ry, &rx))
}

/// Serial revolute chain of a preset: per joint (axis, offset from the previous joint frame in that frame, centre of mass
/// in the joint frame, mass), plus the tool offset.
struct Arm {
    joints: Vec<(V3, V3, V3, f64)>,
    tcp: V3,
}

fn arm(preset: &str) -> Arm {
    let (z, y, x) = ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]);
    match preset {
        "Planar 2R" => Arm {
            joints: vec![(z, [0.0, 0.0, 0.0], [0.25, 0.0, 0.0], 2.0), (z, [0.5, 0.0, 0.0], [0.20, 0.0, 0.0], 1.5)],
            tcp: [0.4, 0.0, 0.0],
        },
        "3R Spatial" => Arm {
            joints: vec![
                (z, [0.0, 0.0, 0.25], [0.0, 0.0, 0.1], 3.0),
                (y, [0.0, 0.0, 0.15], [0.25, 0.0, 0.0], 2.5),
                (y, [0.5, 0.0, 0.0], [0.20, 0.0, 0.0], 1.8),
            ],
            tcp: [0.4, 0.0, 0.0],
        },
        "6R Articulated" => Arm {
            joints: vec![
                (z, [0.0, 0.0, 0.30], [0.0, 0.0, 0.08], 3.5),
                (y, [0.0, 0.0, 0.12], [0.0, 0.0, 0.22], 3.0),
                (y, [0.0, 0.0, 0.45], [0.20, 0.0, 0.0], 2.2),
                (x, [0.40, 0.0, 0.05], [0.08, 0.0, 0.0], 1.2),
                (y, [0.12, 0.0, 0.0], [0.04, 0.0, 0.0], 0.8),
                (x, [0.08, 0.0, 0.0], [0.03, 0.0, 0.0], 0.5),
            ],
            tcp: [0.10, 0.0, 0.0],
        },
        other => panic!("unknown preset {other}"),
    }
}

impl Arm {
    /// Tool-centre position, orientation and the world positions of the link centres of mass.
    fn kinematics(&self, q: &[f64]) -> (V3, M3, Vec<V3>) {
        let (mut p, mut r) = ([0.0; 3], I3);
        let mut coms = Vec::new();
        for ((axis, off, com, ..), qi) in self.joints.iter().zip(q) {
            let o = mv(&r, *off);
            p = [p[0] + o[0], p[1] + o[1], p[2] + o[2]];
            r = mm(&r, &rodrigues(*axis, *qi));
            let c = mv(&r, *com);
            coms.push([p[0] + c[0], p[1] + c[1], p[2] + c[2]]);
        }
        let t = mv(&r, self.tcp);
        ([p[0] + t[0], p[1] + t[1], p[2] + t[2]], r, coms)
    }

    fn tcp_position(&self, q: &[f64]) -> V3 {
        self.kinematics(q).0
    }

    /// Gravity potential energy sum m g z of the link centres of mass.
    fn potential(&self, q: &[f64]) -> f64 {
        let (_, _, coms) = self.kinematics(q);
        self.joints.iter().zip(coms).map(|(j, c)| j.3 * G * c[2]).sum()
    }

    /// Holding torque dU/dq (central differences).
    fn holding_torque(&self, q: &[f64]) -> Vec<f64> {
        let h = 1.0e-5;
        (0..q.len())
            .map(|i| {
                let (mut a, mut b) = (q.to_vec(), q.to_vec());
                a[i] += h;
                b[i] -= h;
                (self.potential(&a) - self.potential(&b)) / (2.0 * h)
            })
            .collect()
    }

    /// Positional Jacobian, rows x, y, z (central differences).
    fn jacobian(&self, q: &[f64]) -> Vec<[f64; 3]> {
        let h = 1.0e-6;
        (0..q.len())
            .map(|i| {
                let (mut a, mut b) = (q.to_vec(), q.to_vec());
                a[i] += h;
                b[i] -= h;
                let (pa, pb) = (self.tcp_position(&a), self.tcp_position(&b));
                [(pa[0] - pb[0]) / (2.0 * h), (pa[1] - pb[1]) / (2.0 * h), (pa[2] - pb[2]) / (2.0 * h)]
            })
            .collect()
    }
}

/// Solves A x = b by Gaussian elimination with partial pivoting.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().partial_cmp(&a[j][c].abs()).unwrap()).unwrap();
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            for k in c..n {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        x[r] = (b[r] - (r + 1..n).map(|k| a[r][k] * x[k]).sum::<f64>()) / a[r][r];
    }
    x
}

fn konst(bld: &mut B, name: &str, y: f32, v: f64) -> u32 {
    bld.add("ctl_math", name, 0.0, y, &[("op", ch("CustomExpr")), ("expr", txt(&format!("{v:.15e}")))])
}

fn first(r: &CaseResult, comp: &str, name: &str) -> f64 {
    channel(r, comp, name)[0]
}

fn last_of(r: &CaseResult, comp: &str, name: &str) -> f64 {
    *channel(r, comp, name).last().unwrap()
}

fn qlist(vals: &[f64]) -> String {
    vals.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(", ")
}

/// (kind, key, option, block name, joints, goal posture, start posture).
type IkRow = (&'static str, &'static str, &'static str, &'static str, i64, &'static [f64], &'static [f64]);

const IK_PRESETS: &[IkRow] = &[
    ("ctl_ik", "preset", "Planar 2R", "IK_2R", 2, &[0.5, 0.8], &[0.2, 0.4]),
    ("ctl_ik", "preset", "3R Spatial", "IK_3R", 3, &[0.4, 0.5, -0.6], &[0.3, 0.4, -0.5]),
    (
        "ctl_ik",
        "preset",
        "6R Articulated",
        "IK_6R",
        6,
        &[0.45, -0.55, 0.70, -0.40, 0.35, -0.60],
        &[0.55, -0.45, 0.80, -0.30, 0.45, -0.50],
    ),
];

#[test]
fn ik_chain_presets_reach_the_target_through_their_own_forward_kinematics() {
    let mut bld = B::new("options_ctl_ik_presets", "");
    for (r, (kind, key, option, name, n_dof, goal, start)) in IK_PRESETS.iter().enumerate() {
        let target = arm(option).tcp_position(goal);
        let y = 120.0 * r as f32;
        let blk = bld.add(
            kind,
            name,
            240.0,
            y,
            &[
                (*key, ch(option)),
                ("n_dof", i(*n_dof)),
                ("q0", txt(&qlist(start))),
                ("tol", n(1.0e-8)),
                ("max_iters", i(100)),
            ],
        );
        for (k, port) in ["tx", "ty", "tz"].iter().enumerate() {
            let c = konst(&mut bld, &format!("{name}_{port}"), y + 30.0 * k as f32, target[k]);
            bld.con(c, "out", blk, port);
        }
    }
    let mut p = bld.p;
    fixed_transient(&mut p, 0.05, 0.01);
    let res = run(&p, 0);

    for (_, _, option, name, n_dof, goal, _) in IK_PRESETS {
        let q: Vec<f64> = (1..=*n_dof).map(|k| last_of(&res, name, &format!("out{k}"))).collect();
        let a = arm(option);
        let (want, got) = (a.tcp_position(goal), a.tcp_position(&q));
        let err = ((0..3).map(|k| (got[k] - want[k]).powi(2)).sum::<f64>()).sqrt();
        measure(&format!("ik_{option}_tcp_error_m"), err, 0.0);
        assert!(err < 1.0e-8, "{option}: forward kinematics of the IK solution misses the target by {err} m");
        let reported = last_of(&res, name, "pos_err");
        assert!(reported < 1.0e-8, "{option}: reported position error {reported} m");
    }
}

/// (kind, key, option, block name).
type RotRow = (&'static str, &'static str, &'static str, &'static str);

const IK_ROT_MODES: &[RotRow] =
    &[("ctl_ik", "rot_mode", "Rotation vector (SO3)", "IK_so3"), ("ctl_ik", "rot_mode", "Euler XYZ (RPY)", "IK_rpy")];

#[test]
fn ik_rotation_vector_option_reads_the_orientation_input_as_axis_angle_not_euler_angles() {
    let a = arm("6R Articulated");
    let goal = [0.45, -0.55, 0.70, -0.40, 0.35, -0.60];
    let start = [0.55, -0.45, 0.80, -0.30, 0.45, -0.50];
    let (pos, r_goal, _) = a.kinematics(&goal);
    let rv = rotation_vector(&r_goal);
    // Angle between the pose the three numbers mean as an axis-angle vector and as roll-pitch-yaw angles.
    let r_rpy = euler_zyx(rv);
    let mismatch = geodesic(&r_goal, &r_rpy);
    assert!(mismatch > 0.2, "test design: the two conventions must differ clearly ({mismatch} rad)");

    let mut bld = B::new("options_ctl_ik_rot_modes", "");
    for (r, (kind, key, option, name)) in IK_ROT_MODES.iter().enumerate() {
        let y = 200.0 * r as f32;
        let blk = bld.add(
            kind,
            name,
            240.0,
            y,
            &[
                (*key, ch(option)),
                ("preset", ch("6R Articulated")),
                ("n_dof", i(6)),
                ("use_orientation", b(true)),
                ("q0", txt(&qlist(&start))),
                ("tol", n(1.0e-8)),
                ("max_iters", i(100)),
            ],
        );
        for (k, port) in ["tx", "ty", "tz"].iter().enumerate() {
            let c = konst(&mut bld, &format!("{name}_{port}"), y + 25.0 * k as f32, pos[k]);
            bld.con(c, "out", blk, port);
        }
        for (k, port) in ["rx", "ry", "rz"].iter().enumerate() {
            let c = konst(&mut bld, &format!("{name}_{port}"), y + 75.0 + 25.0 * k as f32, rv[k]);
            bld.con(c, "out", blk, port);
        }
    }
    let mut p = bld.p;
    fixed_transient(&mut p, 0.05, 0.01);
    let res = run(&p, 0);

    for (_, _, option, name) in IK_ROT_MODES {
        let q: Vec<f64> = (1..=6).map(|k| last_of(&res, name, &format!("out{k}"))).collect();
        let (got_pos, got_rot, _) = a.kinematics(&q);
        let dp = ((0..3).map(|k| (got_pos[k] - pos[k]).powi(2)).sum::<f64>()).sqrt();
        let to_goal = geodesic(&r_goal, &got_rot);
        measure(
            &format!("ik_{option}_angle_to_axis_angle_pose_rad"),
            to_goal,
            if name.ends_with("so3") { 0.0 } else { mismatch },
        );
        assert!(dp < 1.0e-7, "{option}: position error {dp} m");
        assert!(
            last_of(&res, name, "rot_err") < 1.0e-7,
            "{option}: the block did not reach the orientation it was given"
        );
        if name.ends_with("so3") {
            // Axis-angle reading: the solution has the pose the vector describes.
            assert!(to_goal < 1.0e-7, "{option}: orientation misses the axis-angle pose by {to_goal} rad");
        } else {
            // Euler reading of the same three numbers: the solution has a different pose, by the angle between the two.
            close(to_goal, mismatch, 1.0e-7, &format!("{option}: angle from the axis-angle pose"));
        }
    }
}

/// (kind, key, option, block name, joints, start posture, twist vx, vy, vz).
type DiffRow = (&'static str, &'static str, &'static str, &'static str, i64, &'static [f64], [f64; 3]);

const DIFF_PRESETS: &[DiffRow] = &[
    ("ctl_diff_ik", "preset", "Planar 2R", "DIK_2R", 2, &[0.3, 0.7], [0.12, -0.08, 0.0]),
    ("ctl_diff_ik", "preset", "3R Spatial", "DIK_3R", 3, &[0.1, 0.4, -0.5], [0.12, -0.08, 0.05]),
    ("ctl_diff_ik", "preset", "6R Articulated", "DIK_6R", 6, &[0.3, -0.4, 0.5, -0.3, 0.6, -0.2], [0.12, -0.08, 0.05]),
];

#[test]
fn differential_ik_chain_presets_give_the_damped_minimum_norm_joint_velocity_of_their_own_jacobian() {
    let lambda = 1.0e-6;
    let mut bld = B::new("options_ctl_diff_ik_presets", "");
    for (r, (kind, key, option, name, n_dof, start, v)) in DIFF_PRESETS.iter().enumerate() {
        let y = 120.0 * r as f32;
        let blk = bld.add(
            kind,
            name,
            240.0,
            y,
            &[
                (*key, ch(option)),
                ("n_dof", i(*n_dof)),
                ("q0", txt(&qlist(start))),
                ("use_orientation", b(false)),
                ("clamp_vel", b(false)),
                ("damping", n(lambda)),
            ],
        );
        for (k, port) in ["in1", "in2", "in3"].iter().enumerate() {
            let c = konst(&mut bld, &format!("{name}_{port}"), y + 30.0 * k as f32, v[k]);
            bld.con(c, "out", blk, port);
        }
    }
    let mut p = bld.p;
    fixed_transient(&mut p, 0.05, 0.01);
    let res = run(&p, 0);

    for (_, _, option, name, n_dof, start, v) in DIFF_PRESETS {
        let a = arm(option);
        let jac = a.jacobian(start); // jac[joint][row]
        // y = (J J^T + lambda^2 I)^-1 v, qd = J^T y
        let mat: Vec<Vec<f64>> = (0..3)
            .map(|r| {
                (0..3)
                    .map(|c| {
                        jac.iter().map(|col| col[r] * col[c]).sum::<f64>() + if r == c { lambda * lambda } else { 0.0 }
                    })
                    .collect()
            })
            .collect();
        let y = solve(mat, v.to_vec());
        let qd_want: Vec<f64> = jac.iter().map(|col| (0..3).map(|r| col[r] * y[r]).sum()).collect();
        let qd: Vec<f64> = (1..=*n_dof).map(|k| first(&res, name, &format!("out{k}"))).collect();
        for (k, (got, want)) in qd.iter().zip(&qd_want).enumerate() {
            measure(&format!("diff_ik_{option}_qd{}", k + 1), *got, *want);
            close(*got, *want, 1.0e-9, &format!("{option}: joint {} velocity", k + 1));
        }
        // the commanded joint velocity produces the requested tool velocity (rows with a Jacobian; the planar z row is empty)
        let rows = if *n_dof == 2 { 2 } else { 3 };
        for r in 0..rows {
            let vr: f64 = jac.iter().zip(&qd).map(|(col, q)| col[r] * q).sum();
            close(vr, v[r], 1.0e-8, &format!("{option}: tool velocity component {r}"));
        }
    }
}

/// (kind, key, option, block name, joints, start posture).
type OscRow = (&'static str, &'static str, &'static str, &'static str, i64, &'static [f64]);

const OSC_GRAVITY_PRESETS: &[OscRow] = &[
    ("ctl_osc", "preset", "3R Spatial", "OSC_3R", 3, &[0.1, 0.4, -0.5]),
    ("ctl_osc", "preset", "6R Articulated", "OSC_6R", 6, &[0.2, -0.3, 0.5, 0.4, -0.6, 0.3]),
];

#[test]
fn osc_spatial_chain_presets_hold_the_arm_with_the_gravity_torque_of_their_masses() {
    let mut bld = B::new("options_ctl_osc_gravity_presets", "");
    for (r, (kind, key, option, name, n_dof, start)) in OSC_GRAVITY_PRESETS.iter().enumerate() {
        bld.add(
            kind,
            name,
            240.0,
            120.0 * r as f32,
            &[
                (*key, ch(option)),
                ("n_dof", i(*n_dof)),
                ("q0", txt(&qlist(start))),
                ("posture_kp", n(0.0)),
                ("posture_kd", n(0.0)),
            ],
        );
    }
    let mut p = bld.p;
    fixed_transient(&mut p, 0.05, 0.01);
    let res = run(&p, 0);

    for (_, _, option, name, n_dof, start) in OSC_GRAVITY_PRESETS {
        let tau_want = arm(option).holding_torque(start);
        for (k, want) in tau_want.iter().enumerate().take(*n_dof as usize) {
            let got = last_of(&res, name, &format!("out{}", k + 1));
            measure(&format!("osc_{option}_tau{}", k + 1), got, *want);
            close(got, *want, 1.0e-8, &format!("{option}: holding torque of joint {}", k + 1));
        }
        close(last_of(&res, name, "pos_err_norm"), 0.0, 1.0e-12, &format!("{option}: position error at the held pose"));
    }
}

const OSC_PLANAR_PRESET: OscRow = ("ctl_osc", "preset", "Planar 2R", "OSC_2R", 2, &[0.3, 0.7]);

#[test]
fn osc_planar_chain_preset_commands_the_inertia_weighted_joint_acceleration_for_a_tool_offset() {
    let (kind, key, option, name, n_dof, start) = OSC_PLANAR_PRESET;
    let (q0, dx, kp) = ([start[0], start[1]], 0.02_f64, 100.0_f64);
    let a = arm(option);
    let x0 = a.tcp_position(&q0);
    let mut bld = B::new("options_ctl_osc_planar_preset", "");
    let blk = bld.add(
        kind,
        name,
        240.0,
        0.0,
        &[
            (key, ch(option)),
            ("n_dof", i(n_dof)),
            ("q0", txt(&qlist(&q0))),
            ("kp_pos", n(kp)),
            ("damping", n(1.0e-6)),
            ("posture_kp", n(0.0)),
            ("posture_kd", n(0.0)),
        ],
    );
    let tx = konst(&mut bld, "Tx", 0.0, x0[0] + dx);
    bld.con(tx, "out", blk, "tx");
    let mut p = bld.p;
    fixed_transient(&mut p, 0.05, 0.01);
    let res = run(&p, 0);

    // tau = M J^-1 a with a = kp (dx, 0), the arm at rest (no Coriolis, no gravity torque about vertical axes)
    let (m1, m2, i1, i2, c1, c2, l1) = (2.0, 1.5, 0.05, 0.03, 0.25, 0.20, 0.5);
    let (l2, q2) = (0.4, q0[1]);
    let m11 = i1 + i2 + m1 * c1 * c1 + m2 * (l1 * l1 + c2 * c2 + 2.0 * l1 * c2 * q2.cos());
    let m12 = i2 + m2 * (c2 * c2 + l1 * c2 * q2.cos());
    let m22 = i2 + m2 * c2 * c2;
    let (s1, c1q, s12, c12) = (q0[0].sin(), q0[0].cos(), (q0[0] + q2).sin(), (q0[0] + q2).cos());
    let jac = [[-l1 * s1 - l2 * s12, -l2 * s12], [l1 * c1q + l2 * c12, l2 * c12]];
    let acc = solve(vec![vec![jac[0][0], jac[0][1]], vec![jac[1][0], jac[1][1]]], vec![kp * dx, 0.0]);
    let tau_want = [m11 * acc[0] + m12 * acc[1], m12 * acc[0] + m22 * acc[1]];
    for (k, want) in tau_want.iter().enumerate() {
        let got = last_of(&res, name, &format!("out{}", k + 1));
        measure(&format!("osc_planar_tau{}", k + 1), got, *want);
        close(got, *want, 1.0e-10, &format!("{option}: torque of joint {}", k + 1));
    }
    close(last_of(&res, name, "pos_err_norm"), dx, 1.0e-12, &format!("{option}: reported position error"));
}

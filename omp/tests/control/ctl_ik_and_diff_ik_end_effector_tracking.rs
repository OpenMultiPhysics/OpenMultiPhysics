//! Behavioral validation of `ctl_ik` (position inverse kinematics) and `ctl_diff_ik`
//! (damped-pseudoinverse velocity differential IK) for a planar 2R serial manipulator.
//!
//! Geometry (`Custom JSON`, `L1 = 0.5 m`, `L2 = 0.4 m`, z-axis revolute joints):
//! - Forward kinematics:
//!     `x = L1 * cos(q1) + L2 * cos(q1 + q2)`
//!     `y = L1 * sin(q1) + L2 * sin(q1 + q2)`
//! - Analytic Jacobian `J(q)`:
//!     `J = [[-L1*s1 - L2*s12, -L2*s12], [L1*c1 + L2*c12, L2*c12]]`
//! - Velocity identity for `ctl_diff_ik`: `xdot = J(q) * qdot`.
//!
//! Tolerances:
//! - `ctl_ik` end-effector position error `< 1 mm` (`1e-3 m`).
//! - `ctl_diff_ik` velocity consistency `||J*qdot - xdot_des|| < 1e-3 m/s` (damping `lambda = 1e-4`).

use crate::common::*;
use omp::demos::{txt};

const L1: f64 = 0.5;
const L2: f64 = 0.4;
const CHAIN_2R: &str = r#"{"joints":[{"name":"j1","type":"R","axis":[0,0,1],"pos":[0,0,0],"mass":2.0,"com":[0.25,0,0],"inertia":[0.01,0.05,0.05]},{"name":"j2","type":"R","axis":[0,0,1],"pos":[0.5,0,0],"mass":1.5,"com":[0.2,0,0],"inertia":[0.01,0.03,0.03]}],"tcp_pos":[0.4,0,0]}"#;

fn fk_2r(q1: f64, q2: f64) -> (f64, f64) {
    (L1 * q1.cos() + L2 * (q1 + q2).cos(), L1 * q1.sin() + L2 * (q1 + q2).sin())
}

fn jac_2r(q1: f64, q2: f64) -> [[f64; 2]; 2] {
    let (s1, c1) = q1.sin_cos();
    let (s12, c12) = (q1 + q2).sin_cos();
    [[-L1 * s1 - L2 * s12, -L2 * s12], [L1 * c1 + L2 * c12, L2 * c12]]
}

#[test]
fn ctl_ik_tracks_planar_2r_target_within_1mm() {
    let mut bld = B::new("ctl_ik_2r", "");
    bld.add("body", "Ref", 0.0, 0.0, &[("mass_mode", ch("Point mass")), ("fixed", b(true))]);
    let tx = bld.add("ctl_math", "Tx", 120.0, 0.0, &[("op", ch("CustomExpr")), ("expr", txt("0.55 + 0.10*cos(2*pi*t)"))]);
    let ty = bld.add("ctl_math", "Ty", 120.0, 100.0, &[("op", ch("CustomExpr")), ("expr", txt("0.25 + 0.10*sin(2*pi*t)"))]);
    let tz = bld.add("ctl_math", "Tz", 120.0, 200.0, &[("op", ch("CustomExpr")), ("expr", txt("0.0"))]);
    let ik = bld.add(
        "ctl_ik",
        "IK",
        320.0,
        100.0,
        &[
            ("preset", ch("Custom JSON")),
            ("chain_json", txt(CHAIN_2R)),
            ("n_dof", i(2)),
            ("use_orientation", b(false)),
            ("damping", n(1e-4)),
            ("max_iters", i(50)),
            ("tol", n(1e-7)),
            ("q0", txt("0.3, 0.8")),
        ],
    );
    bld.con(tx, "out", ik, "tx");
    bld.con(ty, "out", ik, "ty");
    bld.con(tz, "out", ik, "tz");
    bld.p.study.kind = StudyKind::Transient;
    bld.p.study.t_end = 1.0;
    bld.p.study.dt = 0.02;
    bld.p.study.out_dt = 0.05;
    let r = run(&bld.p, 0);
    let q1 = channel(&r, "IK", "out1");
    let q2 = channel(&r, "IK", "out2");
    let mut max_pos_err = 0.0_f64;
    for (k, &t) in r.time.iter().enumerate() {
        // Control graph runs at step start t0 = t - dt before outputs are sampled at t1 = t.
        let t_eval = if k == 0 { t } else { (t - 0.02).max(0.0) };
        let xd = 0.55 + 0.10 * (2.0 * std::f64::consts::PI * t_eval).cos();
        let yd = 0.25 + 0.10 * (2.0 * std::f64::consts::PI * t_eval).sin();
        let (x, y) = fk_2r(q1[k], q2[k]);
        max_pos_err = max_pos_err.max((x - xd).hypot(y - yd));
    }
    measure("ctl_ik_2r_max_pos_err_m", max_pos_err, 0.0);
    assert!(max_pos_err < 1e-3, "ctl_ik tracking error {max_pos_err:.4e} m >= 1 mm");
}

#[test]
fn ctl_diff_ik_satisfies_xdot_equals_j_qdot() {
    let q0 = [0.4_f64, 0.9_f64];
    let vx_des = -0.10_f64;
    let vy_des = 0.15_f64;
    let mut bld = B::new("ctl_diff_ik_2r", "");
    bld.add("body", "Ref", 0.0, 0.0, &[("mass_mode", ch("Point mass")), ("fixed", b(true))]);
    let vx = bld.add("ctl_math", "Vx", 120.0, 0.0, &[("op", ch("CustomExpr")), ("expr", txt("-0.10"))]);
    let vy = bld.add("ctl_math", "Vy", 120.0, 100.0, &[("op", ch("CustomExpr")), ("expr", txt("0.15"))]);
    let vz = bld.add("ctl_math", "Vz", 120.0, 200.0, &[("op", ch("CustomExpr")), ("expr", txt("0.0"))]);
    let dik = bld.add(
        "ctl_diff_ik",
        "DiffIK",
        320.0,
        100.0,
        &[
            ("preset", ch("Custom JSON")),
            ("chain_json", txt(CHAIN_2R)),
            ("n_dof", i(2)),
            ("use_orientation", b(false)),
            ("damping", n(1e-4)),
            ("posture_weight", n(0.0)),
            ("clamp_vel", b(false)),
            ("q0", txt("0.4, 0.9")),
        ],
    );
    bld.con(vx, "out", dik, "in1");
    bld.con(vy, "out", dik, "in2");
    bld.con(vz, "out", dik, "in3");
    bld.p.study.kind = StudyKind::Transient;
    bld.p.study.t_end = 0.2;
    bld.p.study.dt = 0.01;
    bld.p.study.out_dt = 0.05;
    let r = run(&bld.p, 0);
    let qd1 = channel(&r, "DiffIK", "out1");
    let qd2 = channel(&r, "DiffIK", "out2");

    // At the initial configuration q0 (first sample), check J(q0) * qdot == [vx_des, vy_des].
    let j0 = jac_2r(q0[0], q0[1]);
    let v_check_x = j0[0][0] * qd1[0] + j0[0][1] * qd2[0];
    let v_check_y = j0[1][0] * qd1[0] + j0[1][1] * qd2[0];
    let err0 = (v_check_x - vx_des).hypot(v_check_y - vy_des);
    measure("ctl_diff_ik_initial_xdot_err", err0, 0.0);
    assert!(err0 < 1e-3, "ctl_diff_ik |J*qdot - xdot| = {err0:.4e} m/s >= 1e-3");

    // Integrated trajectory check: trapezoidal q(t) yields TCP displacement matching v_des * t.
    let mut q = q0;
    for k in 1..r.time.len() {
        let dt = r.time[k] - r.time[k - 1];
        q[0] += 0.5 * (qd1[k - 1] + qd1[k]) * dt;
        q[1] += 0.5 * (qd2[k - 1] + qd2[k]) * dt;
    }
    let (x0, y0) = fk_2r(q0[0], q0[1]);
    let (xf, yf) = fk_2r(q[0], q[1]);
    let t_tot = *r.time.last().unwrap() - r.time[0];
    let end_err = (xf - (x0 + vx_des * t_tot)).hypot(yf - (y0 + vy_des * t_tot));
    measure("ctl_diff_ik_integrated_tcp_err_m", end_err, 0.0);
    assert!(end_err < 2e-3, "integrated diff-IK TCP drift {end_err:.4e} m >= 2 mm");
}

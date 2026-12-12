//! Inverse kinematics (Levenberg–Marquardt DLS with $\mathrm{SO}(3)$ orientation error, joint
//! limits, and null-space posture regularization) and velocity-level differential IK.

use crate::robotics::featherstone::{
    FkState, MAX_DOF, SerialChain, mat3_mul, mat3_t, norm3, so3_log, solve_spd, sub3,
};

/// Configuration for nonlinear damped-least-squares / Levenberg–Marquardt IK ([`solve_ik`]).
#[derive(Clone, Debug, PartialEq)]
pub struct IkConfig {
    /// Solve 6D position + $\mathrm{SO}(3)$ orientation (`true`) or 3D position only (`false`).
    pub use_orientation: bool,
    /// Minimum damping factor $\lambda$ for damped least squares ($J^T W J + \lambda^2 I$).
    pub damping: f64,
    /// Maximum Levenberg–Marquardt iterations.
    pub max_iters: usize,
    /// Convergence tolerance for both position [m] and orientation [rad] errors.
    pub tol: f64,
    /// Null-space posture regularization weight pulling redundant DOFs toward `q_nom`.
    pub posture_weight: f64,
    /// Weighting of angular error [rad] relative to linear error [m] in the LM objective.
    pub rot_weight: f64,
}

impl Default for IkConfig {
    fn default() -> Self {
        IkConfig {
            use_orientation: false,
            damping: 1e-3,
            max_iters: 30,
            tol: 1e-6,
            posture_weight: 0.01,
            rot_weight: 1.0,
        }
    }
}

/// Output of nonlinear inverse kinematics [`solve_ik`].
#[derive(Clone, Debug, PartialEq)]
pub struct IkResult {
    pub q: Vec<f64>,
    pub iters: usize,
    pub converged: bool,
    /// Euclidean position error $\|\mathbf{p}_d - \mathbf{p}(q)\|_2$ [m].
    pub pos_err_norm: f64,
    /// Geodesic $\mathrm{SO}(3)$ orientation error $\|\log(R_d R(q)^T)\|_2$ [rad] (0 when `use_orientation = false`).
    pub rot_err_norm: f64,
}

/// Configuration for velocity-level differential inverse kinematics ([`solve_diff_ik`]).
#[derive(Clone, Debug, PartialEq)]
pub struct DiffIkConfig {
    /// Track 6D spatial twist `[vx, vy, vz, wx, wy, wz]` (`true`) or 3D linear velocity (`false`).
    pub use_orientation: bool,
    /// Damping factor $\lambda$ in $J^\dagger_\lambda = J^T (J J^T + \lambda^2 I)^{-1}$.
    pub damping: f64,
    /// Null-space posture feedback gain $k_{\text{null}}$ [1/s] pulling toward `q_nom`.
    pub null_gain: f64,
    /// Clamp computed joint velocities to each joint's `qd_max`.
    pub clamp_vel_limits: bool,
}

impl Default for DiffIkConfig {
    fn default() -> Self {
        DiffIkConfig {
            use_orientation: true,
            damping: 1e-3,
            null_gain: 0.0,
            clamp_vel_limits: true,
        }
    }
}

/// Solves nonlinear inverse kinematics for `chain` via damped Levenberg–Marquardt with active-set
/// joint limits and null-space posture regularization.
pub fn solve_ik(
    chain: &SerialChain,
    target_pos: [f64; 3],
    target_rot: Option<[[f64; 3]; 3]>,
    q_init: &[f64],
    q_nom: Option<&[f64]>,
    cfg: &IkConfig,
) -> Result<IkResult, String> {
    let n = chain.n_dof();
    if q_init.len() != n {
        return Err(format!("q_init length ({}) does not match chain DOF ({n})", q_init.len()));
    }
    if !target_pos.iter().all(|v| v.is_finite()) || !q_init.iter().all(|v| v.is_finite()) {
        return Err("IK input contains non-finite value".into());
    }
    if cfg.use_orientation && target_rot.is_none() {
        return Err("solve_ik with use_orientation=true requires target_rot".into());
    }
    let tol = cfg.tol.max(1e-12);
    let damp_min = (cfg.damping.abs().max(1e-8)).powi(2);
    let rot_w = cfg.rot_weight.max(0.0);

    let mut q = [0.0; MAX_DOF];
    let mut q_ref = [0.0; MAX_DOF];
    for i in 0..n {
        let j = &chain.joints[i];
        q[i] = q_init[i].clamp(j.q_min, j.q_max);
        let qr = q_nom
            .and_then(|v| v.get(i).copied())
            .or_else(|| chain.q_nom.get(i).copied())
            .unwrap_or(0.0);
        q_ref[i] = if qr.is_finite() { qr.clamp(j.q_min, j.q_max) } else { 0.0 };
    }

    let eval_err = |qv: &[f64]| -> Result<(FkState, [f64; 6], f64, f64, f64), String> {
        let fk = chain.fk(qv)?;
        let ep = sub3(target_pos, fk.tcp_pos);
        let ep_n = norm3(ep);
        if cfg.use_orientation {
            let rd = target_rot.unwrap();
            let ew = so3_log(mat3_mul(rd, mat3_t(fk.tcp_rot)));
            let ew_n = norm3(ew);
            let e = [ep[0], ep[1], ep[2], rot_w * ew[0], rot_w * ew[1], rot_w * ew[2]];
            let cost = 0.5 * e.iter().map(|v| v * v).sum::<f64>();
            Ok((fk, e, cost, ep_n, ew_n))
        } else {
            let e = [ep[0], ep[1], ep[2], 0.0, 0.0, 0.0];
            let cost = 0.5 * (ep[0] * ep[0] + ep[1] * ep[1] + ep[2] * ep[2]);
            Ok((fk, e, cost, ep_n, 0.0))
        }
    };

    let m_dim = if cfg.use_orientation { 6 } else { 3 };
    let (mut fk, mut e, mut cost, mut ep_n, mut ew_n) = eval_err(&q[..n])?;
    let mut q_best = q;
    let mut cost_best = cost;
    let mut _e_best = e;
    let mut ep_best = ep_n;
    let mut ew_best = ew_n;
    let mut mu = damp_min;
    let mut iters_done = 0;

    for it in 0..cfg.max_iters {
        if ep_n <= tol && (!cfg.use_orientation || ew_n <= tol) {
            return Ok(IkResult {
                q: q[..n].to_vec(),
                iters: it,
                converged: true,
                pos_err_norm: ep_n,
                rot_err_norm: ew_n,
            });
        }
        iters_done = it + 1;

        let tj = chain.task_jacobian_from_fk(&fk);
        let mut j_w = [[0.0; MAX_DOF]; 6];
        for c in 0..n {
            for r in 0..3 {
                j_w[r][c] = tj.cols[c][r];
            }
            if cfg.use_orientation {
                for r in 3..6 {
                    j_w[r][c] = rot_w * tj.cols[c][r];
                }
            }
        }

        // Gradient g = J^T e for active-set bound masking
        let mut grad = [0.0; MAX_DOF];
        let mut free = [true; MAX_DOF];
        for c in 0..n {
            let mut s = 0.0;
            for r in 0..m_dim {
                s += j_w[r][c] * e[r];
            }
            grad[c] = s;
            let jnt = &chain.joints[c];
            if (q[c] <= jnt.q_min + 1e-12 && grad[c] < 0.0)
                || (q[c] >= jnt.q_max - 1e-12 && grad[c] > 0.0)
            {
                free[c] = false;
            }
        }
        for c in 0..n {
            if !free[c] {
                for r in 0..m_dim {
                    j_w[r][c] = 0.0;
                }
                grad[c] = 0.0;
            }
        }

        let mut jtj = [[0.0; MAX_DOF]; MAX_DOF];
        for i in 0..n {
            for j in i..n {
                let mut s = 0.0;
                for r in 0..m_dim {
                    s += j_w[r][i] * j_w[r][j];
                }
                jtj[i][j] = s;
                jtj[j][i] = s;
            }
        }

        let mut dq_null = [0.0; MAX_DOF];
        if cfg.posture_weight > 0.0 {
            let mut h_pinv = jtj;
            for i in 0..n {
                h_pinv[i][i] += damp_min.max(1e-10);
            }
            // P_null = I - H_pinv^-1 * (J^T J) via single SPD solve instead of full inversion
            let mut dq_raw = [0.0; MAX_DOF];
            for i in 0..n {
                dq_raw[i] = if free[i] { q_ref[i] - q[i] } else { 0.0 };
            }
            let mut jtj_dq = [0.0; MAX_DOF];
            for i in 0..n {
                let mut s = 0.0;
                for j in 0..n {
                    s += jtj[i][j] * dq_raw[j];
                }
                jtj_dq[i] = s;
            }
            let proj = solve_spd(&h_pinv, &jtj_dq, n)?;
            for i in 0..n {
                if free[i] {
                    dq_null[i] = cfg.posture_weight * (dq_raw[i] - proj[i]);
                }
            }
        }

        // Inner Levenberg-Marquardt trust-region loop with step-size clamping so rejected damping
        // adjustments do not burn outer iterations or jump past singularities.
        let mut accepted = false;
        for _trial in 0..10 {
            let mut h_lm = jtj;
            let mu_eff = (mu + cost.min(1.0) * 1e-2).max(1e-12);
            for i in 0..n {
                h_lm[i][i] += mu_eff;
            }
            let mut dq_task = solve_spd(&h_lm, &grad, n)?;
            let mut max_dq = 0.0_f64;
            for c in 0..n {
                if !free[c] {
                    dq_task[c] = 0.0;
                } else {
                    max_dq = max_dq.max(dq_task[c].abs());
                }
            }
            if max_dq > 0.5 {
                let s = 0.5 / max_dq;
                for c in 0..n {
                    dq_task[c] *= s;
                }
            }

            for use_null in [true, false] {
                let mut q_try = [0.0; MAX_DOF];
                for i in 0..n {
                    let step = if use_null { dq_task[i] + dq_null[i] } else { dq_task[i] };
                    let jnt = &chain.joints[i];
                    q_try[i] = (q[i] + step).clamp(jnt.q_min, jnt.q_max);
                }
                let (fk_try, e_try, c_try, ep_try, ew_try) = eval_err(&q_try[..n])?;
                if c_try < cost {
                    q = q_try;
                    fk = fk_try;
                    e = e_try;
                    cost = c_try;
                    ep_n = ep_try;
                    ew_n = ew_try;
                    mu = (mu * 0.3).max(damp_min);
                    if cost < cost_best {
                        q_best = q;
                        cost_best = cost;
                        _e_best = e;
                        ep_best = ep_n;
                        ew_best = ew_n;
                    }
                    accepted = true;
                    break;
                }
            }
            if accepted {
                break;
            }
            mu = (mu * 5.0).min(1e6);
        }
        if !accepted {
            // If stuck at an exact kinematic singularity (e.g. fully extended arm), try a small
            // posture perturbation to break symmetry, accepting only when it improves cost.
            if cfg.posture_weight > 0.0 {
                let mut q_try = [0.0; MAX_DOF];
                for i in 0..n {
                    let jnt = &chain.joints[i];
                    q_try[i] = (q[i] + dq_null[i]).clamp(jnt.q_min, jnt.q_max);
                }
                let (fk_try, e_try, c_try, ep_try, ew_try) = eval_err(&q_try[..n])?;
                if c_try < cost {
                    q = q_try;
                    fk = fk_try;
                    e = e_try;
                    cost = c_try;
                    ep_n = ep_try;
                    ew_n = ew_try;
                    mu = damp_min;
                    if cost < cost_best {
                        q_best = q;
                        cost_best = cost;
                        _e_best = e;
                        ep_best = ep_n;
                        ew_best = ew_n;
                    }
                } else {
                    break;
                }
            } else {
                break;
            }
        }
    }

    let converged = ep_best <= tol && (!cfg.use_orientation || ew_best <= tol);
    Ok(IkResult {
        q: q_best[..n].to_vec(),
        iters: iters_done,
        converged,
        pos_err_norm: ep_best,
        rot_err_norm: ew_best,
    })
}

/// Velocity-level differential inverse kinematics writing directly into `out_qd` (`len == n_dof`).
pub(crate) fn solve_diff_ik_into(
    chain: &SerialChain,
    q: &[f64],
    twist_des: &[f64; 6],
    q_nom: Option<&[f64]>,
    cfg: &DiffIkConfig,
    out_qd: &mut [f64],
) -> Result<(), String> {
    let n = chain.n_dof();
    if q.len() != n || out_qd.len() != n {
        return Err(format!("q ({}) and out_qd ({}) lengths must match chain DOF ({n})", q.len(), out_qd.len()));
    }
    if !q.iter().all(|v| v.is_finite()) || !twist_des.iter().all(|v| v.is_finite()) {
        return Err("diff IK input contains non-finite value".into());
    }
    let m_dim = if cfg.use_orientation { 6 } else { 3 };
    let tj = chain.task_jacobian(q)?;
    let damp2 = cfg.damping.abs().max(1e-8).powi(2);

    // Null-space velocity v_null = null_gain * (q_nom - q)
    let mut v_null = [0.0; MAX_DOF];
    if cfg.null_gain.abs() > 0.0 {
        for i in 0..n {
            let qr = q_nom
                .and_then(|v| v.get(i).copied())
                .or_else(|| chain.q_nom.get(i).copied())
                .unwrap_or(0.0);
            let qr = if qr.is_finite() { qr } else { 0.0 };
            v_null[i] = cfg.null_gain * (qr - q[i]);
        }
    }

    // Active-set projection for joint position limits: mask joints resting at q_min/q_max whose
    // unconstrained velocity points outward, and redistribute the task twist over free joints.
    let mut free = [true; MAX_DOF];
    for i in 0..n {
        let jnt = &chain.joints[i];
        if jnt.q_max - jnt.q_min <= 1e-14 {
            free[i] = false;
        }
    }

    for _active_iter in 0..=n {
        if !free[..n].iter().any(|&f| f) {
            out_qd[..n].fill(0.0);
            break;
        }

        // Build A = J_free * J_free^T + lambda^2 * I_m (m <= 6)
        let mut a = [[0.0; 6]; 6];
        for i in 0..m_dim {
            for j in i..m_dim {
                let mut s = 0.0;
                for k in 0..n {
                    if free[k] {
                        s += tj.cols[k][i] * tj.cols[k][j];
                    }
                }
                if i == j {
                    s += damp2;
                }
                a[i][j] = s;
                a[j][i] = s;
            }
        }

        // rhs = twist_des - J_free * v_null_free => qd = v_null + J^T * A^-1 * rhs
        let mut rhs = [0.0; 6];
        for r in 0..m_dim {
            let mut jv = 0.0;
            for c in 0..n {
                if free[c] {
                    jv += tj.cols[c][r] * v_null[c];
                }
            }
            rhs[r] = twist_des[r] - jv;
        }

        let y = solve_spd(&a, &rhs, m_dim)?;
        let mut newly_masked = false;
        for i in 0..n {
            if !free[i] {
                out_qd[i] = 0.0;
                continue;
            }
            let mut jt_y = 0.0;
            for r in 0..m_dim {
                jt_y += tj.cols[i][r] * y[r];
            }
            let val = v_null[i] + jt_y;
            let jnt = &chain.joints[i];
            if (q[i] <= jnt.q_min + 1e-12 && val < 0.0)
                || (q[i] >= jnt.q_max - 1e-12 && val > 0.0)
            {
                free[i] = false;
                out_qd[i] = 0.0;
                newly_masked = true;
            } else {
                out_qd[i] = val;
            }
        }
        if !newly_masked {
            break;
        }
    }

    if cfg.clamp_vel_limits {
        let mut s = 1.0_f64;
        for i in 0..n {
            let lim = chain.joints[i].qd_max;
            let mag = out_qd[i].abs();
            if mag > lim && mag > 0.0 {
                s = s.min(lim / mag);
            }
        }
        if s < 1.0 {
            for i in 0..n {
                let lim = chain.joints[i].qd_max;
                out_qd[i] = (out_qd[i] * s).clamp(-lim, lim);
            }
        }
    }
    Ok(())
}

/// Velocity-level differential inverse kinematics:
/// $$\dot{q} = J^\dagger_\lambda \dot{x}_d + (I - J^\dagger_\lambda J)\, k_{\mathrm{null}}(q_{\mathrm{nom}} - q)$$
/// using the damped pseudoinverse $J^\dagger_\lambda = J^T(J J^T + \lambda^2 I)^{-1}$ with
/// active-set joint position limit projection and direction-preserving uniform velocity scaling.
pub fn solve_diff_ik(
    chain: &SerialChain,
    q: &[f64],
    twist_des: &[f64; 6],
    q_nom: Option<&[f64]>,
    cfg: &DiffIkConfig,
) -> Result<Vec<f64>, String> {
    let mut qd = vec![0.0; chain.n_dof()];
    solve_diff_ik_into(chain, q, twist_des, q_nom, cfg, &mut qd)?;
    Ok(qd)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::robotics::featherstone::{euler_xyz_to_rot, rodrigues, rotvec_to_rot};
    use std::f64::consts::PI;

    #[test]
    fn lm_ik_converges_6d_within_submicron() {
        let chain = SerialChain::preset("6R Articulated", 6).unwrap();
        let q_goal = [0.45, -0.55, 0.70, -0.40, 0.35, -0.60];
        let fk_goal = chain.fk(&q_goal).unwrap();

        let cfg = IkConfig {
            use_orientation: true,
            damping: 1e-3,
            max_iters: 50,
            tol: 1e-8,
            posture_weight: 0.01,
            rot_weight: 1.0,
        };
        let res = solve_ik(
            &chain,
            fk_goal.tcp_pos,
            Some(fk_goal.tcp_rot),
            &[0.1, -0.1, 0.2, 0.0, 0.1, 0.0],
            None,
            &cfg,
        )
        .unwrap();
        assert!(res.converged, "IK did not converge: ep={}, ew={}", res.pos_err_norm, res.rot_err_norm);
        assert!(res.pos_err_norm < 1e-6, "pos_err_norm={}", res.pos_err_norm);
        assert!(res.rot_err_norm < 1e-6, "rot_err_norm={}", res.rot_err_norm);
    }

    #[test]
    fn redundant_ik_uses_null_space_and_respects_limits() {
        let mut chain = SerialChain::preset("Planar 2R", 4).unwrap();
        chain.joints[0].q_min = -0.6;
        chain.joints[0].q_max = 0.6;
        let target = [0.9, 0.4, 0.0];
        let q_nom = [0.2, -0.3, 0.4, -0.2];
        let cfg = IkConfig {
            use_orientation: false,
            damping: 1e-3,
            max_iters: 60,
            tol: 1e-7,
            posture_weight: 0.15,
            rot_weight: 1.0,
        };
        let res = solve_ik(&chain, target, None, &[0.0; 4], Some(&q_nom), &cfg).unwrap();
        assert!(res.converged && res.pos_err_norm < 1e-6);
        for i in 0..4 {
            assert!(res.q[i] >= chain.joints[i].q_min - 1e-12 && res.q[i] <= chain.joints[i].q_max + 1e-12);
        }
    }

    #[test]
    fn diff_ik_tracks_spatial_twist_and_null_space() {
        let chain = SerialChain::preset("6R Articulated", 7).unwrap();
        let q = [0.3, -0.4, 0.5, -0.3, 0.6, -0.2, 0.1];
        let twist = [0.12, -0.08, 0.05, 0.2, -0.15, 0.3];
        let cfg = DiffIkConfig {
            use_orientation: true,
            damping: 1e-6,
            null_gain: 2.0,
            clamp_vel_limits: false,
        };
        let qd = solve_diff_ik(&chain, &q, &twist, Some(&[0.0; 7]), &cfg).unwrap();
        let j = chain.task_jacobian(&q).unwrap();
        for r in 0..6 {
            let v: f64 = (0..7).map(|c| j.cols[c][r] * qd[c]).sum();
            assert!((v - twist[r]).abs() < 1e-7, "twist mismatch at row {r}: {v} vs {}", twist[r]);
        }
    }

    #[test]
    fn so3_log_near_pi_and_zero() {
        let r0 = euler_xyz_to_rot([1e-9, -2e-9, 1.5e-9]);
        let l0 = so3_log(r0);
        assert!(norm3(sub3(l0, [1e-9, -2e-9, 1.5e-9])) < 1e-12);

        let r_pi = rodrigues([1.0, -2.0, 0.5], PI);
        let l_pi = so3_log(r_pi);
        assert!((norm3(l_pi) - PI).abs() < 1e-10);
        let rot = rotvec_to_rot(l_pi);
        for r in 0..3 {
            for c in 0..3 {
                assert!((rot[r][c] - r_pi[r][c]).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn ik_never_degrades_unreachable_or_limited_pose() {
        let mut chain = SerialChain::preset("Planar 2R", 2).unwrap();
        chain.joints[1].q_min = 0.0;
        chain.joints[1].q_max = 1.0;
        let q_init = [0.0, 0.0];
        let fk0 = chain.fk(&q_init).unwrap();
        // Unreachable target along +x with posture pull far away
        let target = [2.5, 0.0, 0.0];
        let cfg = IkConfig {
            use_orientation: false,
            damping: 1e-3,
            max_iters: 25,
            tol: 1e-6,
            posture_weight: 0.5,
            rot_weight: 1.0,
        };
        let res = solve_ik(&chain, target, None, &q_init, Some(&[1.2, 0.9]), &cfg).unwrap();
        let err0 = norm3(sub3(target, fk0.tcp_pos));
        assert!(
            res.pos_err_norm <= err0 + 1e-12,
            "IK degraded unreachable pose: {} > {err0}",
            res.pos_err_norm
        );
    }

    #[test]
    fn diff_ik_masks_joint_limits_and_scales_uniformly() {
        let mut chain = SerialChain::preset("Planar 2R", 3).unwrap();
        chain.joints[0].q_max = 0.2;
        chain.joints[0].qd_max = 0.5;
        chain.joints[1].qd_max = 10.0;
        chain.joints[2].qd_max = 10.0;
        // Joint 0 sits at upper limit q_max; moving in +y would push q0 > q_max
        let q = [0.2, 0.3, -0.2];
        let twist = [0.0, 0.4, 0.0, 0.0, 0.0, 0.0];
        let cfg_lim = DiffIkConfig {
            use_orientation: false,
            damping: 1e-6,
            null_gain: 0.0,
            clamp_vel_limits: true,
        };
        let qd = solve_diff_ik(&chain, &q, &twist, None, &cfg_lim).unwrap();
        assert!(qd[0] <= 1e-12, "joint 0 at q_max moved outward: qd[0]={}", qd[0]);
        let j = chain.task_jacobian(&q).unwrap();
        let vx: f64 = (0..3).map(|c| j.cols[c][0] * qd[c]).sum();
        let vy: f64 = (0..3).map(|c| j.cols[c][1] * qd[c]).sum();
        assert!(vx.abs() < 1e-6 && vy > 0.39, "twist not redistributed: ({vx}, {vy})");

        // Uniform velocity scaling test: large twist exceeding qd_max[0] preserves twist direction
        let q_mid = [0.0, 0.4, -0.3];
        let twist_big = [2.0, -3.0, 0.0, 0.0, 0.0, 0.0];
        let qd_s = solve_diff_ik(&chain, &q_mid, &twist_big, None, &cfg_lim).unwrap();
        assert!(qd_s[0].abs() <= 0.5 + 1e-12);
        let j_mid = chain.task_jacobian(&q_mid).unwrap();
        let vx_s: f64 = (0..3).map(|c| j_mid.cols[c][0] * qd_s[c]).sum();
        let vy_s: f64 = (0..3).map(|c| j_mid.cols[c][1] * qd_s[c]).sum();
        let ratio = (vy_s / vx_s) - (twist_big[1] / twist_big[0]);
        assert!(ratio.abs() < 1e-5, "Cartesian direction distorted by scaling: ({vx_s}, {vy_s})");
    }
}

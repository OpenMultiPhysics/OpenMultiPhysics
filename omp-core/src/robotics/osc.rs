//! Operational-space hybrid force/motion controller (Khatib 1987).
//!
//! Computes dynamically decoupled joint torques/forces
//! $$\boldsymbol{\tau} = J(q)^T\big(\mathbf{F}_{\mathrm{motion}} + \mathbf{F}_{\mathrm{force}}\big) + \mathbf{h}(q,\dot{q}) + N(q)^T \boldsymbol{\tau}_{\mathrm{null}}$$
//! where $\Lambda = (J M^{-1} J^T + \lambda^2 I)^{-1}$ is the damped operational-space inertia
//! matrix, $S = \operatorname{diag}(s_x, s_y, s_z) \in [0, 1]^3$ selects motion vs. force axes,
//! $\mathbf{h}(q,\dot{q}) = C(q,\dot{q})\dot{q} + \mathbf{g}(q)$ (or $\mathbf{g}(q)$ when
//! `compensate_coriolis = false`), and $N^T = I - J^T \bar{J}^T$ ($\bar{J} = M^{-1} J^T \Lambda$)
//! projects null-space posture control orthogonally to the task.

use crate::robotics::featherstone::{
    I3, MAX_DOF, SerialChain, cholesky_solve, cholesky_spd, mat3_mul, mat3_t, so3_log, sub3,
};

/// Configuration parameters for [`compute_osc_torque`].
#[derive(Clone, Debug, PartialEq)]
pub struct OscConfig {
    /// Diagonal translational selection weights `[sx, sy, sz]` in `[0, 1]`:
    /// `1` = motion axis, `0` = force axis.
    pub selection: [f64; 3],
    /// Control 6D pose (position + $\mathrm{SO}(3)$ orientation) (`true`) or 3D position/force (`false`).
    pub use_orientation: bool,
    /// Operational-space translational stiffness gains `[kx, ky, kz]` [1/s²].
    pub kp_pos: [f64; 3],
    /// Operational-space translational damping gains `[dx, dy, dz]` [1/s].
    pub kd_pos: [f64; 3],
    /// Operational-space rotational stiffness gains [1/s²].
    pub kp_rot: [f64; 3],
    /// Operational-space rotational damping gains [1/s].
    pub kd_rot: [f64; 3],
    /// Proportional force-tracking gains $K_{fp}$ [-] on force axes $(I - S)$.
    pub kp_force: [f64; 3],
    /// Integral force-tracking gains $K_{fi}$ [1/s] on force axes $(I - S)$.
    pub ki_force: [f64; 3],
    /// Translational velocity damping [N·s/m] applied on force axes $(I - S)$.
    pub kd_vel_force: [f64; 3],
    /// Singularity damping $\lambda$ for $\Lambda = (J M^{-1} J^T + \lambda^2 I)^{-1}$.
    pub damping: f64,
    /// Null-space posture stiffness $k_{\mathrm{null}}$ [N·m/rad or N/m].
    pub posture_kp: f64,
    /// Null-space joint velocity damping $d_{\mathrm{null}}$ [N·m·s/rad or N·s/m].
    pub posture_kd: f64,
    /// Compensate full Coriolis/centrifugal bias $C(q,\dot{q})\dot{q}$ and $\dot{J}\dot{q}$ (`true`)
    /// or gravity $\mathbf{g}(q)$ only (`false`).
    pub compensate_coriolis: bool,
    /// When `true` (default, matching `sensor_contact`), `force_d` and `force_meas` represent
    /// contact reaction forces acting **on** the end-effector; when `false`, they represent forces
    /// applied **by** the end-effector onto the environment.
    pub measured_is_reaction: bool,
    /// Anti-windup limit on integrated force error [N·s].
    pub force_integral_limit: f64,
    /// Global joint torque magnitude clamp [N·m or N].
    pub tau_limit: f64,
}

impl Default for OscConfig {
    fn default() -> Self {
        OscConfig {
            selection: [1.0, 1.0, 1.0],
            use_orientation: false,
            kp_pos: [100.0; 3],
            kd_pos: [20.0; 3],
            kp_rot: [50.0; 3],
            kd_rot: [10.0; 3],
            kp_force: [0.5; 3],
            ki_force: [0.0; 3],
            kd_vel_force: [10.0; 3],
            damping: 1e-3,
            posture_kp: 1.0,
            posture_kd: 0.2,
            compensate_coriolis: true,
            measured_is_reaction: true,
            force_integral_limit: 1e4,
            tau_limit: 1e6,
        }
    }
}

/// Desired operational-space motion and force targets in world coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct OscTarget {
    /// Desired TCP position [m].
    pub pos_d: [f64; 3],
    /// Desired TCP orientation matrix in world frame (used when `use_orientation = true`).
    pub rot_d: [[f64; 3]; 3],
    /// Desired spatial twist `[vx, vy, vz, wx, wy, wz]` [m/s, rad/s].
    pub twist_d: [f64; 6],
    /// Desired spatial acceleration `[ax, ay, az, alphax, alphay, alphaz]` [m/s², rad/s²].
    pub accel_d: [f64; 6],
    /// Desired contact force `[fx, fy, fz]` [N] on force-controlled axes.
    pub force_d: [f64; 3],
}

impl Default for OscTarget {
    fn default() -> Self {
        OscTarget {
            pos_d: [0.0; 3],
            rot_d: I3,
            twist_d: [0.0; 6],
            accel_d: [0.0; 6],
            force_d: [0.0; 3],
        }
    }
}

/// Persistent integrator state for hybrid force control in [`compute_osc_torque`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OscState {
    pub force_integral: [f64; 3],
}

/// Output torque command and task-space diagnostics from [`compute_osc_torque`].
#[derive(Clone, Debug, PartialEq)]
pub struct OscOutput {
    /// Computed joint efforts $\tau$ [N·m or N].
    pub tau: Vec<f64>,
    /// Position tracking error $\mathbf{p}_d - \mathbf{p}(q)$ [m].
    pub pos_err: [f64; 3],
    /// $\mathrm{SO}(3)$ orientation error $\log(R_d R(q)^T)$ [rad].
    pub rot_err: [f64; 3],
    /// Force tracking error $F_d - F_m$ [N].
    pub force_err: [f64; 3],
    /// Decoupled operational-space motion wrench $[F_{x,y,z}, M_{x,y,z}]$.
    pub f_motion: [f64; 6],
    /// Operational-space force control term $[F_{fx}, F_{fy}, F_{fz}]$ [N].
    pub f_force: [f64; 3],
}

/// Internal stack-allocated core of [`compute_osc_torque`] writing efforts into `out_tau`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_osc_torque_into(
    chain: &SerialChain,
    q: &[f64],
    qd: &[f64],
    target: &OscTarget,
    force_meas: [f64; 3],
    q_nom: Option<&[f64]>,
    cfg: &OscConfig,
    state: Option<&mut OscState>,
    dt: f64,
    out_tau: &mut [f64],
) -> Result<([f64; 3], [f64; 3], [f64; 3], [f64; 6], [f64; 3]), String> {
    let n = chain.n_dof();
    if q.len() != n || qd.len() != n || out_tau.len() != n {
        return Err(format!(
            "q ({}), qd ({}), and out_tau ({}) lengths must match chain DOF ({n})",
            q.len(),
            qd.len(),
            out_tau.len()
        ));
    }
    if !q.iter().all(|v| v.is_finite())
        || !qd.iter().all(|v| v.is_finite())
        || !force_meas.iter().all(|v| v.is_finite())
        || !target.pos_d.iter().all(|v| v.is_finite())
        || !target.force_d.iter().all(|v| v.is_finite())
    {
        return Err("OSC input contains non-finite value".into());
    }

    let fk = chain.fk(q)?;
    let tj = chain.task_jacobian_from_fk(&fk);
    let m_mat = chain.crba_from_fk(&fk);
    let l_m = cholesky_spd(&m_mat, n)?;
    let m_dim = if cfg.use_orientation { 6 } else { 3 };

    // Current task twist x_dot = J * qd
    let mut twist_now = [0.0; 6];
    for r in 0..6 {
        let mut s = 0.0;
        for c in 0..n {
            s += tj.cols[c][r] * qd[c];
        }
        twist_now[r] = s;
    }

    let pos_err = sub3(target.pos_d, fk.tcp_pos);
    let rot_err = if cfg.use_orientation {
        so3_log(mat3_mul(target.rot_d, mat3_t(fk.tcp_rot)))
    } else {
        [0.0; 3]
    };

    let s_sel = [
        cfg.selection[0].clamp(0.0, 1.0),
        cfg.selection[1].clamp(0.0, 1.0),
        cfg.selection[2].clamp(0.0, 1.0),
    ];
    let s_bar = [1.0 - s_sel[0], 1.0 - s_sel[1], 1.0 - s_sel[2]];

    let mut a_cmd = [0.0; 6];
    for i in 0..3 {
        let a_i = target.accel_d[i]
            + cfg.kp_pos[i] * pos_err[i]
            + cfg.kd_pos[i] * (target.twist_d[i] - twist_now[i]);
        a_cmd[i] = s_sel[i] * a_i;
    }
    if cfg.use_orientation {
        for i in 0..3 {
            a_cmd[3 + i] = target.accel_d[3 + i]
                + cfg.kp_rot[i] * rot_err[i]
                + cfg.kd_rot[i] * (target.twist_d[3 + i] - twist_now[3 + i]);
        }
    }

    let zeros = [0.0; MAX_DOF];
    let (h_bias, jdot_qd) = if cfg.compensate_coriolis {
        chain.rnea_bias_and_tcp_drift_from_fk(&fk, qd)
    } else {
        (chain.rnea_from_fk(&fk, &zeros[..n], &zeros[..n], &[]), [0.0; 6])
    };

    // Solve M * (M^-1 J^T) = J^T via one Cholesky factorization and m_dim back-substitutions.
    let mut minv_jt = [[0.0; 6]; MAX_DOF];
    for r in 0..m_dim {
        let mut col = [0.0; MAX_DOF];
        for i in 0..n {
            col[i] = tj.cols[i][r];
        }
        let solved = cholesky_solve(&l_m, &col, n);
        for i in 0..n {
            minv_jt[i][r] = solved[i];
        }
    }

    let damp2 = cfg.damping.abs().max(1e-8).powi(2);
    let mut lambda_inv = [[0.0; 6]; 6];
    for i in 0..m_dim {
        for j in i..m_dim {
            let mut sum = 0.0;
            for k in 0..n {
                sum += tj.cols[k][i] * minv_jt[k][j];
            }
            if i == j {
                sum += damp2;
            }
            lambda_inv[i][j] = sum;
            lambda_inv[j][i] = sum;
        }
    }
    let l_lam = cholesky_spd(&lambda_inv, m_dim)?;

    // F_motion = Lambda * (a_cmd - jdot_qd) via Cholesky solve on Lambda^-1
    let mut a_eff = [0.0; 6];
    for i in 0..m_dim {
        a_eff[i] = a_cmd[i] - jdot_qd[i];
    }
    let f_motion = cholesky_solve(&l_lam, &a_eff, m_dim);

    // F_force = S_bar * (sigma * (F_d + Kp_f * e_f + Ki_f * I_f) - Kd_vf * v)
    let force_err = sub3(target.force_d, force_meas);
    let mut int_f = [0.0; 3];
    if let Some(st) = state {
        if dt > 0.0 && dt.is_finite() {
            let lim = cfg.force_integral_limit.abs();
            for i in 0..3 {
                st.force_integral[i] += s_bar[i] * force_err[i] * dt;
                if lim > 0.0 {
                    st.force_integral[i] = st.force_integral[i].clamp(-lim, lim);
                }
            }
        }
        int_f = st.force_integral;
    }
    let sigma = if cfg.measured_is_reaction { -1.0 } else { 1.0 };
    let mut f_force = [0.0; 3];
    for i in 0..3 {
        let f_law = sigma
            * (target.force_d[i] + cfg.kp_force[i] * force_err[i] + cfg.ki_force[i] * int_f[i])
            - cfg.kd_vel_force[i] * twist_now[i];
        f_force[i] = s_bar[i] * f_law;
    }

    let mut f_task = f_motion;
    for i in 0..3 {
        f_task[i] += f_force[i];
    }

    // Null-space posture torque: tau_null = (I - J^T * Lambda * J * M^-1) * tau_0
    let mut tau_0 = [0.0; MAX_DOF];
    let has_posture = cfg.posture_kp.abs() > 0.0 || cfg.posture_kd.abs() > 0.0;
    let lam_j_minv_tau0 = if has_posture {
        for i in 0..n {
            let qr = q_nom
                .and_then(|v| v.get(i).copied())
                .or_else(|| chain.q_nom.get(i).copied())
                .unwrap_or(0.0);
            let qr = if qr.is_finite() { qr } else { 0.0 };
            tau_0[i] = cfg.posture_kp * (qr - q[i]) - cfg.posture_kd * qd[i];
        }
        let mut j_minv_tau0 = [0.0; 6];
        for r in 0..m_dim {
            let mut s = 0.0;
            for i in 0..n {
                s += minv_jt[i][r] * tau_0[i];
            }
            j_minv_tau0[r] = s;
        }
        cholesky_solve(&l_lam, &j_minv_tau0, m_dim)
    } else {
        [0.0; 6]
    };

    let global_lim = cfg.tau_limit.abs();
    for i in 0..n {
        let mut jt_ftask = 0.0;
        let mut jt_null = 0.0;
        for r in 0..m_dim {
            let j_ri = tj.cols[i][r];
            jt_ftask += j_ri * f_task[r];
            if has_posture {
                jt_null += j_ri * lam_j_minv_tau0[r];
            }
        }
        let tau_null_i = if has_posture { tau_0[i] - jt_null } else { 0.0 };
        let lim = chain.joints[i].tau_max.min(global_lim);
        out_tau[i] = (jt_ftask + h_bias[i] + tau_null_i).clamp(-lim, lim);
    }

    Ok((pos_err, rot_err, force_err, f_motion, f_force))
}

/// Computes Khatib (1987) operational-space hybrid force/motion joint torques for `chain`.
#[allow(clippy::too_many_arguments)]
pub fn compute_osc_torque(
    chain: &SerialChain,
    q: &[f64],
    qd: &[f64],
    target: &OscTarget,
    force_meas: [f64; 3],
    q_nom: Option<&[f64]>,
    cfg: &OscConfig,
    state: Option<&mut OscState>,
    dt: f64,
) -> Result<OscOutput, String> {
    let mut tau = vec![0.0; chain.n_dof()];
    let (pos_err, rot_err, force_err, f_motion, f_force) = compute_osc_torque_into(
        chain, q, qd, target, force_meas, q_nom, cfg, state, dt, &mut tau,
    )?;
    Ok(OscOutput {
        tau,
        pos_err,
        rot_err,
        force_err,
        f_motion,
        f_force,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::robotics::featherstone::add3;

    #[test]
    fn osc_hybrid_force_motion_equilibrium_and_decoupling() {
        let chain = SerialChain::preset("6R Articulated", 7).unwrap();
        let q = [0.25, -0.45, 0.65, -0.35, 0.50, -0.20, 0.15];
        let qd = [0.4, -0.3, 0.5, -0.2, 0.35, -0.15, 0.25];
        let fk = chain.fk(&q).unwrap();

        let target = OscTarget {
            pos_d: add3(fk.tcp_pos, [0.02, -0.015, 0.0]), // 2 cm in x, -1.5 cm in y; z is force-controlled
            rot_d: fk.tcp_rot,
            twist_d: [0.0; 6],
            accel_d: [0.0; 6],
            force_d: [0.0, 0.0, 25.0],
        };
        let cfg = OscConfig {
            selection: [1.0, 1.0, 0.0],
            use_orientation: false,
            kp_pos: [100.0; 3],
            kd_pos: [0.0; 3],
            kp_rot: [0.0; 3],
            kd_rot: [0.0; 3],
            kp_force: [0.5; 3],
            ki_force: [0.0; 3],
            kd_vel_force: [0.0; 3],
            damping: 1e-8,
            posture_kp: 1.5,
            posture_kd: 0.3,
            compensate_coriolis: true,
            measured_is_reaction: true,
            force_integral_limit: 100.0,
            tau_limit: 1e6,
        };

        // 1. Static equilibrium check: qd = 0, pos_err = 0, force_meas = force_d, no posture pull
        let mut cfg_eq = cfg.clone();
        cfg_eq.posture_kp = 0.0;
        cfg_eq.posture_kd = 0.0;
        let target_eq = OscTarget { pos_d: fk.tcp_pos, ..target.clone() };
        let out_eq = compute_osc_torque(&chain, &q, &[0.0; 7], &target_eq, [0.0, 0.0, 25.0], None, &cfg_eq, None, 0.001).unwrap();
        let mut f_ext = vec![[0.0; 6]; 7];
        f_ext[6] = SerialChain::wrench_at_world_point(fk.tcp_pos, [0.0, 0.0, 25.0], [0.0; 3]);
        let qdd_eq = chain.aba_with_ext(&q, &[0.0; 7], &out_eq.tau, &f_ext).unwrap();
        for i in 0..7 {
            assert!(qdd_eq[i].abs() < 1e-10, "non-zero equilibrium accel at joint {i}: {}", qdd_eq[i]);
        }

        // 2. Nonzero velocity + active x/y motion + z force + null-space posture torque:
        //    Verify exact Cartesian acceleration decoupling on x, y while holding F_z = 25 N!
        let j = chain.task_jacobian(&q).unwrap();
        let jdot_qd = chain.classical_tcp_drift_accel(&q, &qd).unwrap();
        let mut twist_now = [0.0; 3];
        for r in 0..3 {
            twist_now[r] = (0..7).map(|c| j.cols[c][r] * qd[c]).sum();
        }
        // Set twist_d = twist_now so expected xdd = [kp_pos * pos_err_x, kp_pos * pos_err_y, 0]
        let mut target_dyn = target;
        target_dyn.twist_d = [twist_now[0], twist_now[1], twist_now[2], 0.0, 0.0, 0.0];
        let out_dyn = compute_osc_torque(&chain, &q, &qd, &target_dyn, [0.0, 0.0, 25.0], Some(&[0.0; 7]), &cfg, None, 0.001).unwrap();
        let qdd_dyn = chain.aba_with_ext(&q, &qd, &out_dyn.tau, &f_ext).unwrap();
        let mut xdd = [0.0; 3];
        for r in 0..3 {
            xdd[r] = (0..7).map(|c| j.cols[c][r] * qdd_dyn[c]).sum::<f64>() + jdot_qd[r];
        }
        assert!((xdd[0] - 2.0).abs() < 1e-9, "xdd[0]={} vs 2.0", xdd[0]);
        assert!((xdd[1] - (-1.5)).abs() < 1e-9, "xdd[1]={} vs -1.5", xdd[1]);
        assert!(xdd[2].abs() < 1e-9, "z force axis coupled into accel: xdd[2]={}", xdd[2]);
    }
}

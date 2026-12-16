//! Analytical differentiable trajectory optimization for [`SerialChain`] manipulators and legs.
//!
//! Grounded strictly in open peer-reviewed literature:
//! * Featherstone, R. (2008). *Rigid Body Dynamics Algorithms*. Springer — Articulated Body
//!   Algorithm (ABA) forward dynamics.
//! * Carpentier, J., & Mansard, N. (2018). *Analytical Derivatives of Rigid Body Dynamics
//!   Algorithms*. Robotics: Science and Systems (RSS) — analytical partial derivatives
//!   $\partial\ddot{q}/\partial q$, $\partial\ddot{q}/\partial\dot{q}$, and $\partial\ddot{q}/\partial\tau$.
//! * Tassa, Y., Erez, T., & Todorov, E. (2012). *Synthesis and Stabilization of Complex
//!   Behaviors through Online Trajectory Optimization*. IEEE/RSJ IROS — regularized iLQR/DDP.
//! * Tassa, Y., Mansard, N., & Todorov, E. (2014). *Control-Limited Differential Dynamic
//!   Programming*. IEEE ICRA — Projected-Newton box-constrained backward Riccati pass.
//! * Hargraves, C. R., & Paris, S. W. (1987). *Direct Trajectory Optimization Using Nonlinear
//!   Programming and Collocation*. J. Guidance, Control, and Dynamics, 10(4), 338–342; and
//!   Kelly, M. (2017). *An Introduction to Trajectory Optimization: How to Do Your Own Direct
//!   Collocation*. SIAM Review, 59(4), 849–904 — Hermite–Simpson direct collocation.
//!
//! All quantities use SI units (`[rad]`/`[m]`, `[rad/s]`/`[m/s]`, `[N·m]`/`[N]`, `[s]`).

use crate::robotics::featherstone::{
    AbaDerivativesStack, MAX_DOF, SerialChain, cholesky_solve, cholesky_spd, invert_spd_from_chol,
};

const MAX_STATE: usize = 2 * MAX_DOF;

/// Result of one discrete-time RK4 step with exact analytical sensitivities
/// $\mathbf{A}_k = \partial\mathbf{x}_{k+1}/\partial\mathbf{x}_k \in \mathbb{R}^{2n\times 2n}$
/// and $\mathbf{B}_k = \partial\mathbf{x}_{k+1}/\partial\mathbf{u}_k \in \mathbb{R}^{2n\times n}$.
#[derive(Clone, Debug, PartialEq)]
pub struct Rk4StepSens {
    pub x_next: Vec<f64>,
    pub a: Vec<Vec<f64>>,
    pub b: Vec<Vec<f64>>,
}

/// Configuration for Control-Limited iLQR / DDP ([`solve_ilqr`]).
#[derive(Clone, Debug, PartialEq)]
pub struct IlqrConfig {
    /// Discrete integration step $\Delta t$ [s].
    pub dt: f64,
    /// Diagonal running joint-position weights (length `n_dof`).
    pub q_weights: Vec<f64>,
    /// Diagonal running joint-velocity weights (length `n_dof`).
    pub qd_weights: Vec<f64>,
    /// Diagonal running joint-effort weights (length `n_dof`).
    pub r_weights: Vec<f64>,
    /// Diagonal terminal joint-position weights (length `n_dof`).
    pub qf_weights: Vec<f64>,
    /// Diagonal terminal joint-velocity weights (length `n_dof`).
    pub qdf_weights: Vec<f64>,
    /// Lower joint effort bounds `u_min[i]` [N·m or N] (length `n_dof`).
    pub u_min: Vec<f64>,
    /// Upper joint effort bounds `u_max[i]` [N·m or N] (length `n_dof`).
    pub u_max: Vec<f64>,
    /// Optional reference joint positions (`N+1` × `n_dof`); defaults to zero.
    pub q_ref: Option<Vec<Vec<f64>>>,
    /// Optional reference joint velocities (`N+1` × `n_dof`); defaults to zero.
    pub qd_ref: Option<Vec<Vec<f64>>>,
    /// Optional reference joint efforts (`N` × `n_dof`); defaults to zero.
    pub u_ref: Option<Vec<Vec<f64>>>,
    /// Optional terminal TCP world target `[x, y, z]` [m].
    pub tcp_target_f: Option<[f64; 3]>,
    /// Weights `[wx, wy, wz]` for terminal TCP target tracking.
    pub tcp_weights_f: [f64; 3],
    /// Optional per-knot TCP world targets (`N+1` points) [m].
    pub tcp_targets: Option<Vec<[f64; 3]>>,
    /// Weights `[wx, wy, wz]` for running TCP target tracking.
    pub tcp_weights: [f64; 3],
    /// Optional minimum TCP world $z$ envelope (`N+1` points) [m] for obstacle clearance.
    pub tcp_z_min: Option<Vec<f64>>,
    /// Penalty weight for TCP obstacle-clearance violation $\max(0, z_{\min} - z_{\text{tcp}})^2$.
    pub w_obstacle: f64,
    /// Maximum outer iLQR iterations.
    pub max_iters: usize,
    /// Relative cost / feed-forward step convergence tolerance.
    pub tol: f64,
    /// Initial Levenberg–Marquardt regularization $\mu$.
    pub mu_init: f64,
    /// Minimum nonzero regularization $\mu_{\min}$.
    pub mu_min: f64,
    /// Maximum regularization $\mu_{\max}$ before early termination.
    pub mu_max: f64,
}

impl IlqrConfig {
    /// Creates a default configuration for a chain with `n_dof` degrees of freedom.
    pub fn with_dof(n_dof: usize, dt: f64) -> Self {
        Self {
            dt,
            q_weights: vec![0.0; n_dof],
            qd_weights: vec![0.01; n_dof],
            r_weights: vec![1e-3; n_dof],
            qf_weights: vec![100.0; n_dof],
            qdf_weights: vec![10.0; n_dof],
            u_min: vec![-100.0; n_dof],
            u_max: vec![100.0; n_dof],
            q_ref: None,
            qd_ref: None,
            u_ref: None,
            tcp_target_f: None,
            tcp_weights_f: [0.0; 3],
            tcp_targets: None,
            tcp_weights: [0.0; 3],
            tcp_z_min: None,
            w_obstacle: 0.0,
            max_iters: 150,
            tol: 1e-6,
            mu_init: 1e-6,
            mu_min: 1e-6,
            mu_max: 1e8,
        }
    }
}

/// Output of [`solve_ilqr`].
#[derive(Clone, Debug, PartialEq)]
pub struct IlqrResult {
    /// Optimal joint positions (`N+1` × `n_dof`).
    pub q_traj: Vec<Vec<f64>>,
    /// Optimal joint velocities (`N+1` × `n_dof`).
    pub qd_traj: Vec<Vec<f64>>,
    /// Optimal box-constrained joint efforts (`N` × `n_dof`).
    pub u_traj: Vec<Vec<f64>>,
    /// Time-varying local Riccati feedback gains `K_k` (`N` × `n_dof` × `2*n_dof`),
    /// with saturated control rows zeroed per Tassa et al. (2014).
    pub k_gains: Vec<Vec<Vec<f64>>>,
    /// Total objective history (initial + each accepted iteration).
    pub cost_history: Vec<f64>,
    /// Whether the solver met the convergence criteria.
    pub converged: bool,
}

/// Configuration for Hermite–Simpson direct collocation ([`solve_direct_collocation`]).
#[derive(Clone, Debug, PartialEq)]
pub struct CollocationConfig {
    /// Number of collocation segments `N` (gives `N+1` knots).
    pub n_segments: usize,
    /// Total trajectory duration $T$ [s].
    pub horizon: f64,
    /// Optional fixed initial joint positions (`n_dof`).
    pub q_start: Option<Vec<f64>>,
    /// Optional fixed initial joint velocities (`n_dof`).
    pub qd_start: Option<Vec<f64>>,
    /// Optional fixed terminal joint positions (`n_dof`).
    pub q_end: Option<Vec<f64>>,
    /// Optional fixed terminal joint velocities (`n_dof`).
    pub qd_end: Option<Vec<f64>>,
    /// Enforce exact periodicity $\mathbf{q}_N = \mathbf{q}_0$.
    pub periodic_q: bool,
    /// Enforce exact periodicity $\dot{\mathbf{q}}_N = \dot{\mathbf{q}}_0$.
    pub periodic_qd: bool,
    /// Optional lower joint position bounds (`n_dof`); defaults to `chain.joints[i].q_min`.
    pub q_min: Option<Vec<f64>>,
    /// Optional upper joint position bounds (`n_dof`); defaults to `chain.joints[i].q_max`.
    pub q_max: Option<Vec<f64>>,
    /// Optional lower joint velocity bounds (`n_dof`); defaults to `-chain.joints[i].qd_max`.
    pub qd_min: Option<Vec<f64>>,
    /// Optional upper joint velocity bounds (`n_dof`); defaults to `+chain.joints[i].qd_max`.
    pub qd_max: Option<Vec<f64>>,
    /// Lower joint effort bounds (`n_dof`).
    pub u_min: Vec<f64>,
    /// Upper joint effort bounds (`n_dof`).
    pub u_max: Vec<f64>,
    /// Diagonal effort cost weights $R$ (length `n_dof`).
    pub r_weights: Vec<f64>,
    /// Control smoothness weight on step-to-step differences and midpoint deviation.
    pub w_du: f64,
    /// Optional reference joint positions (`N+1` × `n_dof`).
    pub q_ref: Option<Vec<Vec<f64>>>,
    /// Diagonal joint-position tracking weights (`n_dof`) used when `q_ref` is provided.
    pub q_weights: Vec<f64>,
    /// Optional minimum TCP world $z$ envelope (`N+1` points) [m] for obstacle clearance.
    pub tcp_z_min: Option<Vec<f64>>,
    /// Penalty weight on TCP obstacle-clearance violation $\max(0, z_{\min} - z_{\text{tcp}})^2$.
    pub w_obstacle: f64,
    /// Optional terminal TCP target position `[x, y, z]` [m].
    pub tcp_target_end: Option<[f64; 3]>,
    /// Diagonal weights `[wx, wy, wz]` on terminal TCP error.
    pub w_tcp_end: [f64; 3],
    /// Maximum Augmented Lagrangian outer iterations.
    pub max_outer_iters: usize,
    /// Maximum Projected Gauss–Newton inner iterations per outer pass.
    pub max_inner_iters: usize,
    /// Maximum collocation + periodicity equality defect tolerance.
    pub defect_tol: f64,
    /// Initial Augmented Lagrangian penalty $\rho$.
    pub rho_init: f64,
}

impl CollocationConfig {
    /// Creates a default Hermite–Simpson collocation configuration for `n_dof` and `n_segments`.
    pub fn with_dof(n_dof: usize, n_segments: usize, horizon: f64) -> Self {
        Self {
            n_segments,
            horizon,
            q_start: None,
            qd_start: None,
            q_end: None,
            qd_end: None,
            periodic_q: false,
            periodic_qd: false,
            q_min: None,
            q_max: None,
            qd_min: None,
            qd_max: None,
            u_min: vec![-100.0; n_dof],
            u_max: vec![100.0; n_dof],
            r_weights: vec![1.0; n_dof],
            w_du: 1e-2,
            q_ref: None,
            q_weights: vec![0.0; n_dof],
            tcp_z_min: None,
            w_obstacle: 1000.0,
            tcp_target_end: None,
            w_tcp_end: [0.0; 3],
            max_outer_iters: 10,
            max_inner_iters: 30,
            defect_tol: 1e-6,
            rho_init: 50.0,
        }
    }
}

/// Output of [`solve_direct_collocation`].
#[derive(Clone, Debug, PartialEq)]
pub struct CollocationResult {
    /// Collocation knot times `[0, ..., T]` (length `N+1`).
    pub t_grid: Vec<f64>,
    /// Joint positions at knots (`N+1` × `n_dof`).
    pub q_traj: Vec<Vec<f64>>,
    /// Joint velocities at knots (`N+1` × `n_dof`).
    pub qd_traj: Vec<Vec<f64>>,
    /// Joint efforts at knots (`N+1` × `n_dof`).
    pub u_traj: Vec<Vec<f64>>,
    /// Joint efforts at segment midpoints (`N` × `n_dof`).
    pub u_mid: Vec<Vec<f64>>,
    /// Objective cost at the end of each outer iteration.
    pub cost_history: Vec<f64>,
    /// Maximum equality defect $\|\mathbf{c}_{\text{eq}}\|_\infty$ at each outer iteration.
    pub defect_history: Vec<f64>,
    /// Final maximum equality defect.
    pub max_defect: f64,
    /// Whether `max_defect <= cfg.defect_tol`.
    pub converged: bool,
}

// ------------------------------------------------------------------------------------------------
// Continuous dynamics & exact analytical RK4 sensitivities
// ------------------------------------------------------------------------------------------------

fn check_state_control(chain: &SerialChain, x: &[f64], u: &[f64]) -> Result<usize, String> {
    let n = chain.n_dof();
    if x.len() != 2 * n {
        return Err(format!("state length ({}) must equal 2*n_dof ({})", x.len(), 2 * n));
    }
    if u.len() != n {
        return Err(format!("control length ({}) must equal n_dof ({n})", u.len()));
    }
    if !x.iter().all(|v| v.is_finite()) || !u.iter().all(|v| v.is_finite()) {
        return Err("state or control contains non-finite value".into());
    }
    Ok(n)
}

#[inline]
fn cont_rhs_stack(chain: &SerialChain, x: &[f64], u: &[f64], n: usize) -> Result<[f64; MAX_STATE], String> {
    let q = &x[..n];
    let qd = &x[n..2 * n];
    let qdd = chain.aba_stack(q, qd, u)?;
    let mut f = [0.0; MAX_STATE];
    for i in 0..n {
        f[i] = qd[i];
        f[n + i] = qdd[i];
    }
    Ok(f)
}

#[inline]
fn cont_rhs_and_blocks(
    chain: &SerialChain,
    x: &[f64],
    u: &[f64],
    n: usize,
) -> Result<([f64; MAX_STATE], AbaDerivativesStack), String> {
    let q = &x[..n];
    let qd = &x[n..2 * n];
    let d = chain.aba_derivatives_stack(q, qd, u)?;
    let mut f = [0.0; MAX_STATE];
    for i in 0..n {
        f[i] = qd[i];
        f[n + i] = d.qdd[i];
    }
    Ok((f, d))
}

fn rk4_step_stack(
    chain: &SerialChain,
    x: &[f64],
    u: &[f64],
    dt: f64,
    n: usize,
    x_next: &mut [f64],
) -> Result<(), String> {
    let nx = 2 * n;
    let k1 = cont_rhs_stack(chain, x, u, n)?;

    let mut x_tmp = [0.0; MAX_STATE];
    for i in 0..nx {
        x_tmp[i] = x[i] + 0.5 * dt * k1[i];
    }
    let k2 = cont_rhs_stack(chain, &x_tmp[..nx], u, n)?;

    for i in 0..nx {
        x_tmp[i] = x[i] + 0.5 * dt * k2[i];
    }
    let k3 = cont_rhs_stack(chain, &x_tmp[..nx], u, n)?;

    for i in 0..nx {
        x_tmp[i] = x[i] + dt * k3[i];
    }
    let k4 = cont_rhs_stack(chain, &x_tmp[..nx], u, n)?;

    let h6 = dt / 6.0;
    for i in 0..nx {
        x_next[i] = x[i] + h6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    Ok(())
}

/// Propagates state $\mathbf{x}_k = [\mathbf{q}_k; \dot{\mathbf{q}}_k]$ by one 4-stage classical
/// Runge–Kutta step of width `dt` [s] under zero-order hold joint efforts `u`.
pub fn rk4_step(chain: &SerialChain, x: &[f64], u: &[f64], dt: f64) -> Result<Vec<f64>, String> {
    let n = check_state_control(chain, x, u)?;
    if !dt.is_finite() || dt <= 0.0 {
        return Err(format!("dt ({dt}) must be finite and > 0"));
    }
    let mut x_next = vec![0.0; 2 * n];
    rk4_step_stack(chain, x, u, dt, n, &mut x_next)?;
    Ok(x_next)
}

#[inline]
fn stage_chain_blocks(
    d: &AbaDerivativesStack,
    prev_dx: &[[f64; MAX_STATE]; MAX_STATE],
    prev_du: &[[f64; MAX_DOF]; MAX_STATE],
    c_dt: f64,
    n: usize,
) -> ([[f64; MAX_STATE]; MAX_STATE], [[f64; MAX_DOF]; MAX_STATE]) {
    let nx = 2 * n;
    let mut dx = [[0.0; MAX_STATE]; MAX_STATE];
    let mut du = [[0.0; MAX_DOF]; MAX_STATE];
    // Exploit Fx = [[0, I], [Fx10, Fx11]] and Fu = [[0], [Fu1]].
    for r in 0..n {
        for col in 0..nx {
            let eye_top = if col == n + r { 1.0 } else { 0.0 };
            dx[r][col] = eye_top + c_dt * prev_dx[n + r][col];

            let base_bot = if col < n { d.dqdd_dq[r][col] } else { d.dqdd_dqd[r][col - n] };
            let mut corr = 0.0;
            for m in 0..n {
                corr += d.dqdd_dq[r][m] * prev_dx[m][col] + d.dqdd_dqd[r][m] * prev_dx[n + m][col];
            }
            dx[n + r][col] = base_bot + c_dt * corr;
        }
        for col in 0..n {
            du[r][col] = c_dt * prev_du[n + r][col];

            let mut corr = 0.0;
            for m in 0..n {
                corr += d.dqdd_dq[r][m] * prev_du[m][col] + d.dqdd_dqd[r][m] * prev_du[n + m][col];
            }
            du[n + r][col] = d.dqdd_dtau[r][col] + c_dt * corr;
        }
    }
    (dx, du)
}

fn rk4_step_and_sens_stack(
    chain: &SerialChain,
    x: &[f64],
    u: &[f64],
    dt: f64,
    n: usize,
    x_next: &mut [f64],
    a_out: &mut [[f64; MAX_STATE]; MAX_STATE],
    b_out: &mut [[f64; MAX_DOF]; MAX_STATE],
) -> Result<(), String> {
    let nx = 2 * n;
    let (k1, d1) = cont_rhs_and_blocks(chain, x, u, n)?;

    let mut x2 = [0.0; MAX_STATE];
    for i in 0..nx {
        x2[i] = x[i] + 0.5 * dt * k1[i];
    }
    let (k2, d2) = cont_rhs_and_blocks(chain, &x2[..nx], u, n)?;

    let mut x3 = [0.0; MAX_STATE];
    for i in 0..nx {
        x3[i] = x[i] + 0.5 * dt * k2[i];
    }
    let (k3, d3) = cont_rhs_and_blocks(chain, &x3[..nx], u, n)?;

    let mut x4 = [0.0; MAX_STATE];
    for i in 0..nx {
        x4[i] = x[i] + dt * k3[i];
    }
    let (k4, d4) = cont_rhs_and_blocks(chain, &x4[..nx], u, n)?;

    let h6 = dt / 6.0;
    for i in 0..nx {
        x_next[i] = x[i] + h6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }

    let mut dk1_dx = [[0.0; MAX_STATE]; MAX_STATE];
    let mut dk1_du = [[0.0; MAX_DOF]; MAX_STATE];
    for r in 0..n {
        dk1_dx[r][n + r] = 1.0;
        for c in 0..n {
            dk1_dx[n + r][c] = d1.dqdd_dq[r][c];
            dk1_dx[n + r][n + c] = d1.dqdd_dqd[r][c];
            dk1_du[n + r][c] = d1.dqdd_dtau[r][c];
        }
    }

    let (dk2_dx, dk2_du) = stage_chain_blocks(&d2, &dk1_dx, &dk1_du, 0.5 * dt, n);
    let (dk3_dx, dk3_du) = stage_chain_blocks(&d3, &dk2_dx, &dk2_du, 0.5 * dt, n);
    let (dk4_dx, dk4_du) = stage_chain_blocks(&d4, &dk3_dx, &dk3_du, dt, n);

    for r in 0..nx {
        for col in 0..nx {
            let eye = if r == col { 1.0 } else { 0.0 };
            a_out[r][col] = eye + h6 * (dk1_dx[r][col] + 2.0 * dk2_dx[r][col] + 2.0 * dk3_dx[r][col] + dk4_dx[r][col]);
        }
        for col in 0..n {
            b_out[r][col] = h6 * (dk1_du[r][col] + 2.0 * dk2_du[r][col] + 2.0 * dk3_du[r][col] + dk4_du[r][col]);
        }
    }
    Ok(())
}

/// Propagates state $\mathbf{x}_k$ by one RK4 step and computes exact analytical discrete-time
/// sensitivities $\mathbf{A}_k = \partial\mathbf{x}_{k+1}/\partial\mathbf{x}_k$ and
/// $\mathbf{B}_k = \partial\mathbf{x}_{k+1}/\partial\mathbf{u}_k$ by differentiating through
/// [`SerialChain::aba_derivatives`] across all four RK4 stages (zero finite differences).
pub fn rk4_step_and_sens(chain: &SerialChain, x: &[f64], u: &[f64], dt: f64) -> Result<Rk4StepSens, String> {
    let n = check_state_control(chain, x, u)?;
    if !dt.is_finite() || dt <= 0.0 {
        return Err(format!("dt ({dt}) must be finite and > 0"));
    }
    let nx = 2 * n;
    let mut x_next = vec![0.0; nx];
    let mut a_stack = [[0.0; MAX_STATE]; MAX_STATE];
    let mut b_stack = [[0.0; MAX_DOF]; MAX_STATE];
    rk4_step_and_sens_stack(chain, x, u, dt, n, &mut x_next, &mut a_stack, &mut b_stack)?;
    let a = (0..nx).map(|r| a_stack[r][..nx].to_vec()).collect();
    let b = (0..nx).map(|r| b_stack[r][..n].to_vec()).collect();
    Ok(Rk4StepSens { x_next, a, b })
}

// ------------------------------------------------------------------------------------------------
// Control-Limited iLQR / DDP (Tassa, Mansard & Todorov 2012, 2014)
// ------------------------------------------------------------------------------------------------

struct BoxQpSolution {
    du: [f64; MAX_DOF],
    free: [bool; MAX_DOF],
    hff_inv: [[f64; MAX_DOF]; MAX_DOF],
    free_indices: [usize; MAX_DOF],
    n_free: usize,
}

/// Solves $\min_{l \le \delta u \le h} \frac{1}{2}\delta u^T H \delta u + g^T \delta u$ via
/// Projected-Newton (Bertsekas 1982; Tassa et al. 2014).
fn solve_box_qp(
    h: &[[f64; MAX_DOF]; MAX_DOF],
    g: &[f64; MAX_DOF],
    lo: &[f64; MAX_DOF],
    hi: &[f64; MAX_DOF],
    dim: usize,
) -> Result<BoxQpSolution, String> {
    let qp_val = |v: &[f64; MAX_DOF]| -> f64 {
        let mut q = 0.0;
        for i in 0..dim {
            let mut hv = 0.0;
            for j in 0..dim {
                hv += h[i][j] * v[j];
            }
            q += 0.5 * v[i] * hv + g[i] * v[i];
        }
        q
    };

    let mut du = [0.0; MAX_DOF];
    for i in 0..dim {
        du[i] = 0.0_f64.clamp(lo[i], hi[i]);
    }
    if let Ok(l_h) = cholesky_spd(h, dim) {
        let neg_sol = cholesky_solve(&l_h, g, dim);
        let mut cand = [0.0; MAX_DOF];
        for i in 0..dim {
            cand[i] = (-neg_sol[i]).clamp(lo[i], hi[i]);
        }
        if qp_val(&cand) < qp_val(&du) {
            du = cand;
        }
    }

    let mut grad = [0.0; MAX_DOF];
    for _iter in 0..25 {
        for i in 0..dim {
            let mut s = g[i];
            for j in 0..dim {
                s += h[i][j] * du[j];
            }
            grad[i] = s;
        }
        let mut free_idx = [0usize; MAX_DOF];
        let mut n_free = 0usize;
        let mut max_free_g = 0.0f64;
        for i in 0..dim {
            let fixed_zero = (hi[i] - lo[i]) <= 1e-14;
            let active_lo = du[i] <= lo[i] + 1e-11 && grad[i] > 0.0;
            let active_hi = du[i] >= hi[i] - 1e-11 && grad[i] < 0.0;
            if !fixed_zero && !active_lo && !active_hi {
                free_idx[n_free] = i;
                n_free += 1;
                max_free_g = max_free_g.max(grad[i].abs());
            }
        }
        if n_free == 0 || max_free_g < 1e-10 {
            break;
        }

        let mut hff = [[0.0; MAX_DOF]; MAX_DOF];
        let mut neg_gf = [0.0; MAX_DOF];
        for r in 0..n_free {
            let ir = free_idx[r];
            neg_gf[r] = -grad[ir];
            for c in 0..n_free {
                hff[r][c] = h[ir][free_idx[c]];
            }
        }
        let mut d = [0.0; MAX_DOF];
        if let Ok(l_ff) = cholesky_spd(&hff, n_free) {
            let df = cholesky_solve(&l_ff, &neg_gf, n_free);
            for r in 0..n_free {
                d[free_idx[r]] = df[r];
            }
        } else {
            for r in 0..n_free {
                d[free_idx[r]] = neg_gf[r];
            }
        }

        let q0 = qp_val(&du);
        let mut step = 1.0;
        let mut accepted = false;
        for _ls in 0..16 {
            let mut cand = [0.0; MAX_DOF];
            let mut g_diff = 0.0;
            for i in 0..dim {
                cand[i] = (du[i] + step * d[i]).clamp(lo[i], hi[i]);
                g_diff += grad[i] * (cand[i] - du[i]);
            }
            let qc = qp_val(&cand);
            if qc <= q0 + 1e-4 * g_diff || qc < q0 {
                du = cand;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    for i in 0..dim {
        let mut s = g[i];
        for j in 0..dim {
            s += h[i][j] * du[j];
        }
        grad[i] = s;
    }
    let mut free = [false; MAX_DOF];
    let mut free_indices = [0usize; MAX_DOF];
    let mut n_free = 0usize;
    for i in 0..dim {
        let fixed_zero = (hi[i] - lo[i]) <= 1e-14;
        let active_lo = du[i] <= lo[i] + 1e-11 && grad[i] > 0.0;
        let active_hi = du[i] >= hi[i] - 1e-11 && grad[i] < 0.0;
        if !fixed_zero && !active_lo && !active_hi {
            free[i] = true;
            free_indices[n_free] = i;
            n_free += 1;
        }
    }

    let mut hff_inv = [[0.0; MAX_DOF]; MAX_DOF];
    if n_free > 0 {
        let mut hff = [[0.0; MAX_DOF]; MAX_DOF];
        for r in 0..n_free {
            let ir = free_indices[r];
            for c in 0..n_free {
                hff[r][c] = h[ir][free_indices[c]];
            }
        }
        let l_ff = cholesky_spd(&hff, n_free)?;
        hff_inv = invert_spd_from_chol(&l_ff, n_free);
    }

    Ok(BoxQpSolution { du, free, hff_inv, free_indices, n_free })
}

/// Solves a finite-horizon optimal control problem with box-constrained joint efforts using
/// Control-Limited iLQR / DDP (Tassa, Mansard & Todorov 2012, 2014) and analytical RK4
/// sensitivities through [`SerialChain::aba_derivatives`].
pub fn solve_ilqr(
    chain: &SerialChain,
    q0: &[f64],
    qd0: &[f64],
    u_init: &[Vec<f64>],
    cfg: &IlqrConfig,
) -> Result<IlqrResult, String> {
    let n = chain.n_dof();
    let nx = 2 * n;
    let horizon_n = u_init.len();
    if horizon_n == 0 {
        return Err("u_init must contain at least 1 control step".into());
    }
    if q0.len() != n || qd0.len() != n {
        return Err(format!("q0/qd0 lengths must match chain DOF ({n})"));
    }
    if !cfg.dt.is_finite() || cfg.dt <= 0.0 {
        return Err(format!("IlqrConfig::dt ({}) must be finite and > 0", cfg.dt));
    }
    for (label, v) in [
        ("q_weights", &cfg.q_weights),
        ("qd_weights", &cfg.qd_weights),
        ("r_weights", &cfg.r_weights),
        ("qf_weights", &cfg.qf_weights),
        ("qdf_weights", &cfg.qdf_weights),
        ("u_min", &cfg.u_min),
        ("u_max", &cfg.u_max),
    ] {
        if v.len() != n || v.iter().any(|x| !x.is_finite()) {
            return Err(format!("IlqrConfig::{label} must have length {n} and finite values"));
        }
    }
    for i in 0..n {
        if cfg.u_max[i] < cfg.u_min[i] {
            return Err(format!("u_max[{i}] ({}) < u_min[{i}] ({})", cfg.u_max[i], cfg.u_min[i]));
        }
    }
    for (k, uk) in u_init.iter().enumerate() {
        if uk.len() != n || uk.iter().any(|x| !x.is_finite()) {
            return Err(format!("u_init[{k}] must have length {n} and finite values"));
        }
    }

    let get_q_ref = |k: usize, i: usize| -> f64 {
        cfg.q_ref.as_ref().and_then(|v| v.get(k)).and_then(|r| r.get(i)).copied().unwrap_or(0.0)
    };
    let get_qd_ref = |k: usize, i: usize| -> f64 {
        cfg.qd_ref.as_ref().and_then(|v| v.get(k)).and_then(|r| r.get(i)).copied().unwrap_or(0.0)
    };
    let get_u_ref = |k: usize, i: usize| -> f64 {
        cfg.u_ref.as_ref().and_then(|v| v.get(k)).and_then(|r| r.get(i)).copied().unwrap_or(0.0)
    };

    let tcp_cost_and_derivs = |q: &[f64],
                               target: [f64; 3],
                               w: [f64; 3],
                               z_min: Option<f64>,
                               w_obs: f64,
                               grad_q: &mut [f64; MAX_DOF],
                               hess_qq: &mut [[f64; MAX_DOF]; MAX_DOF]|
     -> Result<f64, String> {
        let need_tcp = w.iter().any(|&v| v > 0.0);
        let need_obs = z_min.is_some() && w_obs > 0.0;
        if !need_tcp && !need_obs {
            return Ok(0.0);
        }
        let fk = chain.fk(q)?;
        let tj = chain.task_jacobian_from_fk(&fk);
        let mut c = 0.0;
        if need_tcp {
            for axis in 0..3 {
                if w[axis] > 0.0 {
                    let e = fk.tcp_pos[axis] - target[axis];
                    c += 0.5 * w[axis] * e * e;
                    for i in 0..n {
                        grad_q[i] += w[axis] * e * tj.cols[i][axis];
                        for j in 0..n {
                            hess_qq[i][j] += w[axis] * tj.cols[i][axis] * tj.cols[j][axis];
                        }
                    }
                }
            }
        }
        if let Some(zm) = z_min
            && w_obs > 0.0
            && fk.tcp_pos[2] < zm
        {
            let e = fk.tcp_pos[2] - zm;
            c += 0.5 * w_obs * e * e;
            for i in 0..n {
                grad_q[i] += w_obs * e * tj.cols[i][2];
                for j in 0..n {
                    hess_qq[i][j] += w_obs * tj.cols[i][2] * tj.cols[j][2];
                }
            }
        }
        Ok(c)
    };

    let mut x = vec![[0.0; MAX_STATE]; horizon_n + 1];
    let mut u = vec![[0.0; MAX_DOF]; horizon_n];
    for i in 0..n {
        x[0][i] = q0[i];
        x[0][n + i] = qd0[i];
    }
    let x0 = x[0];
    for (k, uk) in u_init.iter().enumerate() {
        for i in 0..n {
            u[k][i] = uk[i].clamp(cfg.u_min[i], cfg.u_max[i]);
        }
    }
    for k in 0..horizon_n {
        let mut x_next = [0.0; MAX_STATE];
        rk4_step_stack(chain, &x[k][..nx], &u[k][..n], cfg.dt, n, &mut x_next[..nx])?;
        x[k + 1] = x_next;
    }

    let eval_cost = |xs: &[[f64; MAX_STATE]], us: &[[f64; MAX_DOF]]| -> Result<f64, String> {
        let mut total = 0.0;
        for k in 0..horizon_n {
            for i in 0..n {
                let dq = xs[k][i] - get_q_ref(k, i);
                let dqd = xs[k][n + i] - get_qd_ref(k, i);
                let du = us[k][i] - get_u_ref(k, i);
                total +=
                    0.5 * (cfg.q_weights[i] * dq * dq + cfg.qd_weights[i] * dqd * dqd + cfg.r_weights[i] * du * du);
            }
            let tcp_t = cfg.tcp_targets.as_ref().and_then(|v| v.get(k).copied());
            let z_min = cfg.tcp_z_min.as_ref().and_then(|v| v.get(k).copied());
            if tcp_t.is_some() || z_min.is_some() {
                let fk = chain.fk(&xs[k][..n])?;
                if let Some(tgt) = tcp_t {
                    for axis in 0..3 {
                        let e = fk.tcp_pos[axis] - tgt[axis];
                        total += 0.5 * cfg.tcp_weights[axis] * e * e;
                    }
                }
                if let Some(zm) = z_min
                    && cfg.w_obstacle > 0.0
                    && fk.tcp_pos[2] < zm
                {
                    let e = fk.tcp_pos[2] - zm;
                    total += 0.5 * cfg.w_obstacle * e * e;
                }
            }
        }
        let xf = &xs[horizon_n];
        for i in 0..n {
            let dq = xf[i] - get_q_ref(horizon_n, i);
            let dqd = xf[n + i] - get_qd_ref(horizon_n, i);
            total += 0.5 * (cfg.qf_weights[i] * dq * dq + cfg.qdf_weights[i] * dqd * dqd);
        }
        if let Some(tgt_f) = cfg.tcp_target_f {
            let fk = chain.fk(&xf[..n])?;
            for axis in 0..3 {
                let e = fk.tcp_pos[axis] - tgt_f[axis];
                total += 0.5 * cfg.tcp_weights_f[axis] * e * e;
            }
        }
        if let Some(zm) = cfg.tcp_z_min.as_ref().and_then(|v| v.get(horizon_n).copied())
            && cfg.w_obstacle > 0.0
        {
            let fk = chain.fk(&xf[..n])?;
            if fk.tcp_pos[2] < zm {
                let e = fk.tcp_pos[2] - zm;
                total += 0.5 * cfg.w_obstacle * e * e;
            }
        }
        Ok(total)
    };

    let mut cost = eval_cost(&x, &u)?;
    let mut cost_history = vec![cost];
    let mut mu = cfg.mu_init.max(0.0);
    let mut dmu = 2.0f64;
    let mut k_gains = vec![[[0.0; MAX_STATE]; MAX_DOF]; horizon_n];
    let mut k_ff = vec![[0.0; MAX_DOF]; horizon_n];
    let mut converged = false;

    // Preallocated buffers reused across outer iterations, mu retries, and line-search trials.
    let mut a_mats = vec![[[0.0; MAX_STATE]; MAX_STATE]; horizon_n];
    let mut b_mats = vec![[[0.0; MAX_DOF]; MAX_STATE]; horizon_n];
    let mut lx_buf = vec![[0.0; MAX_STATE]; horizon_n];
    let mut lu_buf = vec![[0.0; MAX_DOF]; horizon_n];
    let mut lxx_buf = vec![[[0.0; MAX_STATE]; MAX_STATE]; horizon_n];
    let mut luu_buf = vec![[[0.0; MAX_DOF]; MAX_DOF]; horizon_n];
    let mut xn = vec![[0.0; MAX_STATE]; horizon_n + 1];
    let mut un = vec![[0.0; MAX_DOF]; horizon_n];

    for _iter in 0..cfg.max_iters {
        for k in 0..horizon_n {
            let mut x_unused = [0.0; MAX_STATE];
            rk4_step_and_sens_stack(
                chain,
                &x[k][..nx],
                &u[k][..n],
                cfg.dt,
                n,
                &mut x_unused[..nx],
                &mut a_mats[k],
                &mut b_mats[k],
            )?;

            let mut lx = [0.0; MAX_STATE];
            let mut lu = [0.0; MAX_DOF];
            let mut lxx = [[0.0; MAX_STATE]; MAX_STATE];
            let mut luu = [[0.0; MAX_DOF]; MAX_DOF];
            for i in 0..n {
                lx[i] = cfg.q_weights[i] * (x[k][i] - get_q_ref(k, i));
                lx[n + i] = cfg.qd_weights[i] * (x[k][n + i] - get_qd_ref(k, i));
                lu[i] = cfg.r_weights[i] * (u[k][i] - get_u_ref(k, i));
                lxx[i][i] = cfg.q_weights[i];
                lxx[n + i][n + i] = cfg.qd_weights[i];
                luu[i][i] = cfg.r_weights[i];
            }
            let tcp_t = cfg.tcp_targets.as_ref().and_then(|v| v.get(k).copied());
            let z_min_k = cfg.tcp_z_min.as_ref().and_then(|v| v.get(k).copied());
            if tcp_t.is_some() || z_min_k.is_some() {
                let mut gq = [0.0; MAX_DOF];
                let mut hqq = [[0.0; MAX_DOF]; MAX_DOF];
                let _ = tcp_cost_and_derivs(
                    &x[k][..n],
                    tcp_t.unwrap_or([0.0; 3]),
                    if tcp_t.is_some() { cfg.tcp_weights } else { [0.0; 3] },
                    z_min_k,
                    cfg.w_obstacle,
                    &mut gq,
                    &mut hqq,
                )?;
                for i in 0..n {
                    lx[i] += gq[i];
                    for j in 0..n {
                        lxx[i][j] += hqq[i][j];
                    }
                }
            }
            lx_buf[k] = lx;
            lu_buf[k] = lu;
            lxx_buf[k] = lxx;
            luu_buf[k] = luu;
        }

        let mut vx_f = [0.0; MAX_STATE];
        let mut vxx_f = [[0.0; MAX_STATE]; MAX_STATE];
        for i in 0..n {
            vx_f[i] = cfg.qf_weights[i] * (x[horizon_n][i] - get_q_ref(horizon_n, i));
            vx_f[n + i] = cfg.qdf_weights[i] * (x[horizon_n][n + i] - get_qd_ref(horizon_n, i));
            vxx_f[i][i] = cfg.qf_weights[i];
            vxx_f[n + i][n + i] = cfg.qdf_weights[i];
        }
        let mut gq_f = [0.0; MAX_DOF];
        let mut hqq_f = [[0.0; MAX_DOF]; MAX_DOF];
        let z_min_f = cfg.tcp_z_min.as_ref().and_then(|v| v.get(horizon_n).copied());
        let _ = tcp_cost_and_derivs(
            &x[horizon_n][..n],
            cfg.tcp_target_f.unwrap_or([0.0; 3]),
            if cfg.tcp_target_f.is_some() { cfg.tcp_weights_f } else { [0.0; 3] },
            z_min_f,
            cfg.w_obstacle,
            &mut gq_f,
            &mut hqq_f,
        )?;
        for i in 0..n {
            vx_f[i] += gq_f[i];
            for j in 0..n {
                vxx_f[i][j] += hqq_f[i][j];
            }
        }

        // Backward Riccati pass with Levenberg-Marquardt damping retry
        let mut back_ok = false;
        let mut dv1_sum = 0.0;
        let mut dv2_sum = 0.0;
        while !back_ok {
            let mut vx = vx_f;
            let mut vxx = vxx_f;
            dv1_sum = 0.0;
            dv2_sum = 0.0;
            let mut failed = false;

            for k in (0..horizon_n).rev() {
                let lx = &lx_buf[k];
                let lu = &lu_buf[k];
                let lxx = &lxx_buf[k];
                let luu = &luu_buf[k];
                let ak = &a_mats[k];
                let bk = &b_mats[k];

                // Q_x = l_x + A^T V_x,  Q_u = l_u + B^T V_x
                let mut qx = *lx;
                for i in 0..nx {
                    let mut s = 0.0;
                    for m in 0..nx {
                        s += ak[m][i] * vx[m];
                    }
                    qx[i] += s;
                }
                let mut qu = *lu;
                for i in 0..n {
                    let mut s = 0.0;
                    for m in 0..nx {
                        s += bk[m][i] * vx[m];
                    }
                    qu[i] += s;
                }

                // (V_xx + mu*I) * A = V_xx*A + mu*A, (V_xx + mu*I) * B = V_xx*B + mu*B
                let mut vxx_a = [[0.0; MAX_STATE]; MAX_STATE];
                let mut vxx_b = [[0.0; MAX_DOF]; MAX_STATE];
                let mut vreg_a = [[0.0; MAX_STATE]; MAX_STATE];
                let mut vreg_b = [[0.0; MAX_DOF]; MAX_STATE];
                for r in 0..nx {
                    for c in 0..nx {
                        let mut s = 0.0;
                        for m in 0..nx {
                            s += vxx[r][m] * ak[m][c];
                        }
                        vxx_a[r][c] = s;
                        vreg_a[r][c] = s + mu * ak[r][c];
                    }
                    for c in 0..n {
                        let mut s = 0.0;
                        for m in 0..nx {
                            s += vxx[r][m] * bk[m][c];
                        }
                        vxx_b[r][c] = s;
                        vreg_b[r][c] = s + mu * bk[r][c];
                    }
                }

                let mut qxx = *lxx;
                let mut qux = [[0.0; MAX_STATE]; MAX_DOF];
                let mut quu = *luu;
                let mut qux_reg = [[0.0; MAX_STATE]; MAX_DOF];
                let mut quu_reg = *luu;
                for r in 0..nx {
                    for c in 0..nx {
                        let mut s = 0.0;
                        for m in 0..nx {
                            s += ak[m][r] * vxx_a[m][c];
                        }
                        qxx[r][c] += s;
                    }
                }
                for r in 0..n {
                    for c in 0..nx {
                        let mut s = 0.0;
                        let mut sr = 0.0;
                        for m in 0..nx {
                            s += bk[m][r] * vxx_a[m][c];
                            sr += bk[m][r] * vreg_a[m][c];
                        }
                        qux[r][c] = s;
                        qux_reg[r][c] = sr;
                    }
                    for c in 0..n {
                        let mut s = 0.0;
                        let mut sr = 0.0;
                        for m in 0..nx {
                            s += bk[m][r] * vxx_b[m][c];
                            sr += bk[m][r] * vreg_b[m][c];
                        }
                        quu[r][c] += s;
                        quu_reg[r][c] += sr;
                    }
                }
                for r in 0..n {
                    for c in 0..=r {
                        let sym = 0.5 * (quu[r][c] + quu[c][r]);
                        quu[r][c] = sym;
                        quu[c][r] = sym;
                        let sym_r = 0.5 * (quu_reg[r][c] + quu_reg[c][r]);
                        quu_reg[r][c] = sym_r;
                        quu_reg[c][r] = sym_r;
                    }
                    quu_reg[r][r] += 1e-9 + 1e-3 * mu;
                }

                let mut lo_k = [0.0; MAX_DOF];
                let mut hi_k = [0.0; MAX_DOF];
                for i in 0..n {
                    lo_k[i] = cfg.u_min[i] - u[k][i];
                    hi_k[i] = cfg.u_max[i] - u[k][i];
                }

                let Ok(qp) = solve_box_qp(&quu_reg, &qu, &lo_k, &hi_k, n) else {
                    failed = true;
                    break;
                };

                let mut kk_mat = [[0.0; MAX_STATE]; MAX_DOF];
                for r in 0..qp.n_free {
                    let ir = qp.free_indices[r];
                    for c in 0..nx {
                        let mut s = 0.0;
                        for m in 0..qp.n_free {
                            s -= qp.hff_inv[r][m] * qux_reg[qp.free_indices[m]][c];
                        }
                        kk_mat[ir][c] = s;
                    }
                }

                k_ff[k] = qp.du;
                for r in 0..n {
                    for c in 0..nx {
                        k_gains[k][r][c] = if qp.free[r] { kk_mat[r][c] } else { 0.0 };
                    }
                }

                // Expected cost model reduction terms & exact constrained value backup
                let mut quu_k = [0.0; MAX_DOF];
                for i in 0..n {
                    let mut s = 0.0;
                    for j in 0..n {
                        s += quu[i][j] * qp.du[j];
                    }
                    quu_k[i] = s;
                    dv1_sum += qp.du[i] * qu[i];
                    dv2_sum += 0.5 * qp.du[i] * quu_k[i];
                }

                for i in 0..nx {
                    let mut vxi = qx[i];
                    for r in 0..n {
                        vxi += kk_mat[r][i] * (quu_k[r] + qu[r]) + qux[r][i] * qp.du[r];
                    }
                    vx[i] = vxi;
                }
                let mut quu_kk = [[0.0; MAX_STATE]; MAX_DOF];
                for r in 0..n {
                    for c in 0..nx {
                        let mut s = 0.0;
                        for m in 0..n {
                            s += quu[r][m] * kk_mat[m][c];
                        }
                        quu_kk[r][c] = s;
                    }
                }
                for i in 0..nx {
                    for j in 0..=i {
                        let mut mij = qxx[i][j];
                        for r in 0..n {
                            mij += kk_mat[r][i] * (quu_kk[r][j] + qux[r][j]) + qux[r][i] * kk_mat[r][j];
                        }
                        let mut mji = qxx[j][i];
                        for r in 0..n {
                            mji += kk_mat[r][j] * (quu_kk[r][i] + qux[r][i]) + qux[r][j] * kk_mat[r][i];
                        }
                        let sym = 0.5 * (mij + mji);
                        vxx[i][j] = sym;
                        vxx[j][i] = sym;
                    }
                }
            }

            if !failed {
                back_ok = true;
            } else {
                dmu = (dmu * 2.0).max(2.0);
                mu = (mu * dmu).max(cfg.mu_min);
                if mu > cfg.mu_max {
                    break;
                }
            }
        }

        if !back_ok {
            break;
        }

        // Backtracking line search
        let mut accepted = false;
        let alphas = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125];
        for &alpha in &alphas {
            xn[0] = x0;
            let mut rollout_ok = true;
            for k in 0..horizon_n {
                for i in 0..n {
                    let mut fb = 0.0;
                    for j in 0..nx {
                        fb += k_gains[k][i][j] * (xn[k][j] - x[k][j]);
                    }
                    un[k][i] = (u[k][i] + alpha * k_ff[k][i] + fb).clamp(cfg.u_min[i], cfg.u_max[i]);
                }
                let (xk, xnext) = xn.split_at_mut(k + 1);
                match rk4_step_stack(chain, &xk[k][..nx], &un[k][..n], cfg.dt, n, &mut xnext[0][..nx]) {
                    Ok(()) => {
                        if xnext[0][..nx].iter().any(|v| !v.is_finite())
                            || xnext[0][n..nx].iter().any(|v| v.abs() > 1e4)
                        {
                            rollout_ok = false;
                            break;
                        }
                    }
                    Err(_) => {
                        rollout_ok = false;
                        break;
                    }
                }
            }
            if !rollout_ok {
                continue;
            }
            let new_cost = match eval_cost(&xn, &un) {
                Ok(c) if c.is_finite() => c,
                _ => continue,
            };
            let dj_exp = -(alpha * dv1_sum + alpha * alpha * dv2_sum);
            let dcost = cost - new_cost;
            let accept_step = if dj_exp > 1e-12 { dcost / dj_exp > 1e-4 } else { dcost > 0.0 };
            if accept_step {
                let max_k = k_ff.iter().flat_map(|row| row[..n].iter().map(|v| v.abs())).fold(0.0f64, f64::max);
                std::mem::swap(&mut x, &mut xn);
                std::mem::swap(&mut u, &mut un);
                cost = new_cost;
                cost_history.push(cost);
                dmu = (dmu * 0.5).min(0.5);
                mu = if mu * dmu > cfg.mu_min { mu * dmu } else { 0.0 };
                accepted = true;
                if dcost.abs() / cost.abs().max(1.0) < cfg.tol && max_k < 1e-4 {
                    converged = true;
                }
                break;
            }
        }

        if converged {
            break;
        }
        if !accepted {
            dmu = (dmu * 2.0).max(2.0);
            mu = (mu * dmu).max(cfg.mu_min);
            if mu > cfg.mu_max {
                let max_k = k_ff.iter().flat_map(|row| row[..n].iter().map(|v| v.abs())).fold(0.0f64, f64::max);
                if max_k < 1e-3 {
                    converged = true;
                }
                break;
            }
        }
    }

    let q_traj = x.iter().map(|s| s[..n].to_vec()).collect();
    let qd_traj = x.iter().map(|s| s[n..nx].to_vec()).collect();
    let u_traj = u.iter().map(|row| row[..n].to_vec()).collect();
    let k_gains_out = k_gains.iter().map(|mat| (0..n).map(|r| mat[r][..nx].to_vec()).collect()).collect();
    Ok(IlqrResult { q_traj, qd_traj, u_traj, k_gains: k_gains_out, cost_history, converged })
}

// ------------------------------------------------------------------------------------------------
// Hermite-Simpson Direct Collocation (Hargraves & Paris 1987; Kelly 2017)
// ------------------------------------------------------------------------------------------------

#[inline]
fn add_gn_residual_band(
    f_cost: &mut f64,
    g_cost: &mut [f64],
    h_cost_band: &mut [f64],
    stride: usize,
    need_jac: bool,
    cols: &[(usize, f64)],
    val: f64,
) {
    *f_cost += 0.5 * val * val;
    if need_jac {
        for &(ci, wi) in cols {
            g_cost[ci] += wi * val;
            for &(cj, wj) in cols {
                if ci >= cj {
                    h_cost_band[ci * stride + (ci - cj)] += wi * wj;
                }
            }
        }
    }
}

/// In-place lower-triangular banded Cholesky factorization $A = L L^T$.
/// Entry $(i, j)$ with $i \ge j$ and $i - j \le \text{bw}$ is stored at `band[i * (bw + 1) + (i - j)]`.
fn banded_cholesky(band: &mut [f64], dim: usize, bw: usize) -> Result<(), String> {
    let stride = bw + 1;
    for i in 0..dim {
        let j_start = i.saturating_sub(bw);
        let row_i = i * stride;
        for j in j_start..=i {
            let d = i - j;
            let row_j = j * stride;
            let max_m = j - j_start;
            let mut sum = band[row_i + d];
            for m in 1..=max_m {
                sum -= band[row_i + d + m] * band[row_j + m];
            }
            if d == 0 {
                if !sum.is_finite() || sum <= 1e-18 {
                    return Err("banded SPD Cholesky failed".into());
                }
                band[row_i] = sum.sqrt();
            } else {
                band[row_i + d] = sum / band[row_j];
            }
        }
    }
    Ok(())
}

/// Solves $(L L^T) x = b$ where lower-triangular banded factor $L$ has half-bandwidth `bw`.
fn banded_solve(l_band: &[f64], dim: usize, bw: usize, rhs: &[f64], x: &mut [f64]) {
    let stride = bw + 1;
    for i in 0..dim {
        let row_i = i * stride;
        let max_m = i.min(bw);
        let mut s = rhs[i];
        for m in 1..=max_m {
            s -= l_band[row_i + m] * x[i - m];
        }
        x[i] = s / l_band[row_i];
    }
    for i in (0..dim).rev() {
        let mut s = x[i];
        let max_d = (dim - 1 - i).min(bw);
        for d in 1..=max_d {
            s -= l_band[(i + d) * stride + d] * x[i + d];
        }
        x[i] = s / l_band[i * stride];
    }
}

/// Evaluates the cubic-spline Hermite–Simpson defect residuals $\mathbf{d}_k \in \mathbb{R}^{2n}$
/// across all `N` segments (Kelly 2017, Eqs. 3.12–3.16).
pub fn hermite_simpson_defects(
    chain: &SerialChain,
    q: &[Vec<f64>],
    qd: &[Vec<f64>],
    u: &[Vec<f64>],
    u_mid: &[Vec<f64>],
    horizon: f64,
) -> Result<Vec<Vec<f64>>, String> {
    let n = chain.n_dof();
    let n_seg = u_mid.len();
    if n_seg == 0 || q.len() != n_seg + 1 || qd.len() != n_seg + 1 || u.len() != n_seg + 1 {
        return Err("Hermite–Simpson arrays must have N+1 knot states/controls and N midpoint controls".into());
    }
    if !horizon.is_finite() || horizon <= 0.0 {
        return Err(format!("horizon ({horizon}) must be > 0"));
    }
    let h = horizon / (n_seg as f64);
    let nx = 2 * n;

    let mut x = vec![[0.0; MAX_STATE]; n_seg + 1];
    let mut f = vec![[0.0; MAX_STATE]; n_seg + 1];
    for k in 0..=n_seg {
        if q[k].len() != n || qd[k].len() != n || u[k].len() != n {
            return Err(format!("knot {k} length mismatch with chain DOF ({n})"));
        }
        x[k][..n].copy_from_slice(&q[k]);
        x[k][n..nx].copy_from_slice(&qd[k]);
        f[k] = cont_rhs_stack(chain, &x[k][..nx], &u[k], n)?;
    }

    let mut defects = Vec::with_capacity(n_seg);
    for k in 0..n_seg {
        if u_mid[k].len() != n {
            return Err(format!("u_mid[{k}] length mismatch with chain DOF ({n})"));
        }
        let mut xc = [0.0; MAX_STATE];
        for i in 0..nx {
            xc[i] = 0.5 * (x[k][i] + x[k + 1][i]) + (h / 8.0) * (f[k][i] - f[k + 1][i]);
        }
        let fc = cont_rhs_stack(chain, &xc[..nx], &u_mid[k], n)?;
        let mut dk = vec![0.0; nx];
        for i in 0..nx {
            dk[i] = x[k + 1][i] - x[k][i] - (h / 6.0) * (f[k][i] + 4.0 * fc[i] + f[k + 1][i]);
        }
        defects.push(dk);
    }
    Ok(defects)
}

/// Solves a boundary-value trajectory optimization problem using Hermite–Simpson direct
/// collocation with Augmented Lagrangian + banded active-set Projected Gauss–Newton using exact
/// analytical dynamics derivatives from [`SerialChain::aba_derivatives`].
pub fn solve_direct_collocation(
    chain: &SerialChain,
    q_init: &[Vec<f64>],
    qd_init: &[Vec<f64>],
    u_init: &[Vec<f64>],
    cfg: &CollocationConfig,
) -> Result<CollocationResult, String> {
    let n = chain.n_dof();
    let nx = 2 * n;
    let n_seg = cfg.n_segments;
    if n_seg == 0 || !cfg.horizon.is_finite() || cfg.horizon <= 0.0 {
        return Err("CollocationConfig requires n_segments >= 1 and horizon > 0".into());
    }
    if q_init.len() != n_seg + 1 || qd_init.len() != n_seg + 1 {
        return Err(format!("q_init/qd_init must have length n_segments + 1 ({})", n_seg + 1));
    }
    if u_init.len() < n_seg || u_init.len() > n_seg + 1 {
        return Err(format!("u_init must have length {n_seg} or {}", n_seg + 1));
    }
    if cfg.u_min.len() != n || cfg.u_max.len() != n || cfg.r_weights.len() != n {
        return Err(format!("u_min/u_max/r_weights must have length {n}"));
    }

    let h = cfg.horizon / (n_seg as f64);
    // Interleaved segment ordering: [q_k(n), qd_k(n), u_k(n), u_mid_k(n)] for k < n_seg,
    // followed by terminal knot [q_N(n), qd_N(n), u_N(n)]. Segment k spans 7*n contiguous vars,
    // bounding the normal matrix half-bandwidth to <= 7*n - 1 regardless of n_seg.
    let knot_stride = 4 * n;
    let dim = n_seg * knot_stride + 3 * n;

    let mut z = vec![0.0; dim];
    let mut lo = vec![-1e6; dim];
    let mut hi = vec![1e6; dim];

    for k in 0..=n_seg {
        if q_init[k].len() != n || qd_init[k].len() != n {
            return Err(format!("q_init/qd_init[{k}] length mismatch with DOF ({n})"));
        }
        let uk = &u_init[k.min(u_init.len() - 1)];
        if uk.len() != n {
            return Err(format!("u_init[{k}] length mismatch with DOF ({n})"));
        }
        let base = k * knot_stride;
        for i in 0..n {
            let q_lo = cfg.q_min.as_ref().and_then(|v| v.get(i).copied()).unwrap_or(chain.joints[i].q_min);
            let q_hi = cfg.q_max.as_ref().and_then(|v| v.get(i).copied()).unwrap_or(chain.joints[i].q_max);
            let qd_lo = cfg.qd_min.as_ref().and_then(|v| v.get(i).copied()).unwrap_or(-chain.joints[i].qd_max);
            let qd_hi = cfg.qd_max.as_ref().and_then(|v| v.get(i).copied()).unwrap_or(chain.joints[i].qd_max);
            lo[base + i] = q_lo;
            hi[base + i] = q_hi;
            lo[base + n + i] = qd_lo;
            hi[base + n + i] = qd_hi;
            lo[base + 2 * n + i] = cfg.u_min[i];
            hi[base + 2 * n + i] = cfg.u_max[i];

            z[base + i] = q_init[k][i];
            z[base + n + i] = qd_init[k][i];
            z[base + 2 * n + i] = uk[i];
        }
    }
    for k in 0..n_seg {
        let u0 = &u_init[k.min(u_init.len() - 1)];
        let u1 = &u_init[(k + 1).min(u_init.len() - 1)];
        let um_base = k * knot_stride + 3 * n;
        for i in 0..n {
            lo[um_base + i] = cfg.u_min[i];
            hi[um_base + i] = cfg.u_max[i];
            z[um_base + i] = 0.5 * (u0[i] + u1[i]);
        }
    }

    // Apply exact start/end boundary constraints as fixed box variables
    let pin_slice =
        |offset: usize, vals: Option<&Vec<f64>>, z: &mut [f64], lo: &mut [f64], hi: &mut [f64]| -> Result<(), String> {
            if let Some(v) = vals {
                if v.len() != n {
                    return Err(format!("boundary constraint length ({}) != DOF ({n})", v.len()));
                }
                for i in 0..n {
                    lo[offset + i] = v[i];
                    hi[offset + i] = v[i];
                    z[offset + i] = v[i];
                }
            }
            Ok(())
        };
    pin_slice(0, cfg.q_start.as_ref(), &mut z, &mut lo, &mut hi)?;
    pin_slice(n, cfg.qd_start.as_ref(), &mut z, &mut lo, &mut hi)?;
    pin_slice(n_seg * knot_stride, cfg.q_end.as_ref(), &mut z, &mut lo, &mut hi)?;
    pin_slice(n_seg * knot_stride + n, cfg.qd_end.as_ref(), &mut z, &mut lo, &mut hi)?;

    for i in 0..dim {
        if hi[i] < lo[i] {
            return Err(format!("collocation variable {i} has hi ({}) < lo ({})", hi[i], lo[i]));
        }
        z[i] = z[i].clamp(lo[i], hi[i]);
    }

    let n_def = n_seg * nx;
    let n_per = usize::from(cfg.periodic_q) * n + usize::from(cfg.periodic_qd) * n;
    let m_eq = n_def + n_per;

    let bw_max = (7 * n - 1).min(dim.saturating_sub(1));
    let stride_max = bw_max + 1;

    struct CollocWork {
        f_k: Vec<[f64; MAX_STATE]>,
        d_k: Vec<AbaDerivativesStack>,
        g_cost: Vec<f64>,
        h_cost_band: Vec<f64>,
        c_eq: Vec<f64>,
        /// Column-major `2n x 7n` defect Jacobian per segment: `j_segs[seg][col][row]`.
        j_segs: Vec<[[f64; MAX_STATE]; 7 * MAX_DOF]>,
    }

    let zero_deriv = AbaDerivativesStack {
        qdd: [0.0; MAX_DOF],
        dqdd_dq: [[0.0; MAX_DOF]; MAX_DOF],
        dqdd_dqd: [[0.0; MAX_DOF]; MAX_DOF],
        dqdd_dtau: [[0.0; MAX_DOF]; MAX_DOF],
    };
    let mut work = CollocWork {
        f_k: vec![[0.0; MAX_STATE]; n_seg + 1],
        d_k: Vec::new(),
        g_cost: Vec::new(),
        h_cost_band: Vec::new(),
        c_eq: vec![0.0; m_eq],
        j_segs: Vec::new(),
    };

    let eval_all = |zv: &[f64], need_jac: bool, w: &mut CollocWork| -> Result<f64, String> {
        if need_jac {
            if w.d_k.is_empty() {
                w.d_k.resize(n_seg + 1, zero_deriv.clone());
                w.g_cost.resize(dim, 0.0);
                w.h_cost_band.resize(dim * stride_max, 0.0);
                w.j_segs.resize(n_seg, [[0.0; MAX_STATE]; 7 * MAX_DOF]);
            } else {
                w.g_cost.fill(0.0);
                w.h_cost_band.fill(0.0);
            }
        }
        for k in 0..=n_seg {
            let base = k * knot_stride;
            let xk = &zv[base..base + nx];
            let uk = &zv[base + nx..base + 3 * n];
            if need_jac {
                let (fk, dk) = cont_rhs_and_blocks(chain, xk, uk, n)?;
                w.f_k[k] = fk;
                w.d_k[k] = dk;
            } else {
                w.f_k[k] = cont_rhs_stack(chain, xk, uk, n)?;
            }
        }

        let mut f_cost = 0.0;
        let wd = cfg.w_du.max(0.0).sqrt();
        for k in 0..n_seg {
            let uk_off = k * knot_stride + nx;
            let um_off = k * knot_stride + 3 * n;
            let uk1_off = (k + 1) * knot_stride + nx;
            for i in 0..n {
                let rw = cfg.r_weights[i].max(0.0);
                if rw > 0.0 {
                    let w1 = ((h / 6.0) * rw).sqrt();
                    let w2 = ((4.0 * h / 6.0) * rw).sqrt();
                    add_gn_residual_band(
                        &mut f_cost,
                        &mut w.g_cost,
                        &mut w.h_cost_band,
                        stride_max,
                        need_jac,
                        &[(uk_off + i, w1)],
                        w1 * zv[uk_off + i],
                    );
                    add_gn_residual_band(
                        &mut f_cost,
                        &mut w.g_cost,
                        &mut w.h_cost_band,
                        stride_max,
                        need_jac,
                        &[(um_off + i, w2)],
                        w2 * zv[um_off + i],
                    );
                    add_gn_residual_band(
                        &mut f_cost,
                        &mut w.g_cost,
                        &mut w.h_cost_band,
                        stride_max,
                        need_jac,
                        &[(uk1_off + i, w1)],
                        w1 * zv[uk1_off + i],
                    );
                }
                if wd > 0.0 {
                    add_gn_residual_band(
                        &mut f_cost,
                        &mut w.g_cost,
                        &mut w.h_cost_band,
                        stride_max,
                        need_jac,
                        &[(uk1_off + i, wd), (uk_off + i, -wd)],
                        wd * (zv[uk1_off + i] - zv[uk_off + i]),
                    );
                    add_gn_residual_band(
                        &mut f_cost,
                        &mut w.g_cost,
                        &mut w.h_cost_band,
                        stride_max,
                        need_jac,
                        &[(um_off + i, wd), (uk_off + i, -0.5 * wd), (uk1_off + i, -0.5 * wd)],
                        wd * (zv[um_off + i] - 0.5 * (zv[uk_off + i] + zv[uk1_off + i])),
                    );
                }
            }
        }

        // Optional joint-reference tracking & TCP obstacle clearance / terminal TCP target
        let mut cols_buf = [(0usize, 0.0f64); MAX_DOF];
        for k in 0..=n_seg {
            let q_off = k * knot_stride;
            if let Some(qref) = &cfg.q_ref
                && let Some(qr) = qref.get(k)
            {
                for i in 0..n {
                    let wq = cfg.q_weights.get(i).copied().unwrap_or(0.0);
                    if wq > 0.0 {
                        let sw = wq.sqrt();
                        add_gn_residual_band(
                            &mut f_cost,
                            &mut w.g_cost,
                            &mut w.h_cost_band,
                            stride_max,
                            need_jac,
                            &[(q_off + i, sw)],
                            sw * (zv[q_off + i] - qr[i]),
                        );
                    }
                }
            }
            let zm = cfg.tcp_z_min.as_ref().and_then(|v| v.get(k).copied());
            let is_end = k == n_seg && cfg.tcp_target_end.is_some();
            if (zm.is_some() && cfg.w_obstacle > 0.0) || is_end {
                let qk = &zv[q_off..q_off + n];
                let fk = chain.fk(qk)?;
                let tj = if need_jac { Some(chain.task_jacobian_from_fk(&fk)) } else { None };
                if let Some(z_req) = zm
                    && cfg.w_obstacle > 0.0
                    && fk.tcp_pos[2] < z_req
                {
                    let wo = cfg.w_obstacle.sqrt();
                    let err = fk.tcp_pos[2] - z_req;
                    if let Some(ref jac) = tj {
                        for i in 0..n {
                            cols_buf[i] = (q_off + i, wo * jac.cols[i][2]);
                        }
                        add_gn_residual_band(
                            &mut f_cost,
                            &mut w.g_cost,
                            &mut w.h_cost_band,
                            stride_max,
                            true,
                            &cols_buf[..n],
                            wo * err,
                        );
                    } else {
                        f_cost += 0.5 * cfg.w_obstacle * err * err;
                    }
                }
                if is_end && let Some(tgt) = cfg.tcp_target_end {
                    for axis in 0..3 {
                        let wt = cfg.w_tcp_end[axis];
                        if wt > 0.0 {
                            let sw = wt.sqrt();
                            let err = fk.tcp_pos[axis] - tgt[axis];
                            if let Some(ref jac) = tj {
                                for i in 0..n {
                                    cols_buf[i] = (q_off + i, sw * jac.cols[i][axis]);
                                }
                                add_gn_residual_band(
                                    &mut f_cost,
                                    &mut w.g_cost,
                                    &mut w.h_cost_band,
                                    stride_max,
                                    true,
                                    &cols_buf[..n],
                                    sw * err,
                                );
                            } else {
                                f_cost += 0.5 * wt * err * err;
                            }
                        }
                    }
                }
            }
        }

        // Hermite-Simpson defects and block-sparse segment Jacobian [2n x 7n]
        let h6 = h / 6.0;
        let h_half = 0.5 * h;
        let h2_12 = h * h / 12.0;
        let two_h_3 = (2.0 * h) / 3.0;

        for k in 0..n_seg {
            let xk_off = k * knot_stride;
            let um_off = xk_off + 3 * n;
            let xk1_off = (k + 1) * knot_stride;

            let mut xc = [0.0; MAX_STATE];
            for i in 0..nx {
                xc[i] = 0.5 * (zv[xk_off + i] + zv[xk1_off + i]) + (h / 8.0) * (w.f_k[k][i] - w.f_k[k + 1][i]);
            }
            let um = &zv[um_off..um_off + n];
            let (fc, dc_opt) = if need_jac {
                let (fc, dc) = cont_rhs_and_blocks(chain, &xc[..nx], um, n)?;
                (fc, Some(dc))
            } else {
                (cont_rhs_stack(chain, &xc[..nx], um, n)?, None)
            };

            let r_off = k * nx;
            for i in 0..nx {
                w.c_eq[r_off + i] =
                    zv[xk1_off + i] - zv[xk_off + i] - h6 * (w.f_k[k][i] + 4.0 * fc[i] + w.f_k[k + 1][i]);
            }

            if let Some(dc) = dc_opt {
                let d0 = &w.d_k[k];
                let d1 = &w.d_k[k + 1];
                let jk = &mut w.j_segs[k];
                for c in 0..n {
                    // 1. q_k (col c), 2. qd_k (col n+c), 3. u_k (col 2n+c),
                    // 4. u_mid (col 3n+c), 5. q_{k+1} (col 4n+c), 6. qd_{k+1} (col 5n+c), 7. u_{k+1} (col 6n+c)
                    for r in 0..n {
                        let eye = if r == c { 1.0 } else { 0.0 };

                        let mut c1_k0 = 0.0;
                        let mut c1_k1 = 0.0;
                        let mut c1_uk = 0.0;
                        let mut c1_k10 = 0.0;
                        let mut c1_k11 = 0.0;
                        let mut c1_uk1 = 0.0;
                        for m in 0..n {
                            let c1rm = dc.dqdd_dqd[r][m];
                            c1_k0 += c1rm * d0.dqdd_dq[m][c];
                            c1_k1 += c1rm * d0.dqdd_dqd[m][c];
                            c1_uk += c1rm * d0.dqdd_dtau[m][c];
                            c1_k10 += c1rm * d1.dqdd_dq[m][c];
                            c1_k11 += c1rm * d1.dqdd_dqd[m][c];
                            c1_uk1 += c1rm * d1.dqdd_dtau[m][c];
                        }

                        jk[c][r] = -eye - h2_12 * d0.dqdd_dq[r][c];
                        jk[c][n + r] = -h6 * (d0.dqdd_dq[r][c] + 2.0 * dc.dqdd_dq[r][c] + h_half * c1_k0);

                        jk[n + c][r] = -h_half * eye - h2_12 * d0.dqdd_dqd[r][c];
                        jk[n + c][n + r] = -eye
                            - h6 * (d0.dqdd_dqd[r][c] + 2.0 * dc.dqdd_dqd[r][c] + h_half * (dc.dqdd_dq[r][c] + c1_k1));

                        jk[2 * n + c][r] = -h2_12 * d0.dqdd_dtau[r][c];
                        jk[2 * n + c][n + r] = -h6 * (d0.dqdd_dtau[r][c] + h_half * c1_uk);

                        jk[3 * n + c][r] = 0.0;
                        jk[3 * n + c][n + r] = -two_h_3 * dc.dqdd_dtau[r][c];

                        jk[4 * n + c][r] = eye + h2_12 * d1.dqdd_dq[r][c];
                        jk[4 * n + c][n + r] = -h6 * (d1.dqdd_dq[r][c] + 2.0 * dc.dqdd_dq[r][c] - h_half * c1_k10);

                        jk[5 * n + c][r] = -h_half * eye + h2_12 * d1.dqdd_dqd[r][c];
                        jk[5 * n + c][n + r] = eye
                            - h6 * (d1.dqdd_dqd[r][c] + 2.0 * dc.dqdd_dqd[r][c] - h_half * (dc.dqdd_dq[r][c] + c1_k11));

                        jk[6 * n + c][r] = h2_12 * d1.dqdd_dtau[r][c];
                        jk[6 * n + c][n + r] = -h6 * (d1.dqdd_dtau[r][c] - h_half * c1_uk1);
                    }
                }
            }
        }

        let mut p_off = n_def;
        if cfg.periodic_q {
            for i in 0..n {
                w.c_eq[p_off + i] = zv[n_seg * knot_stride + i] - zv[i];
            }
            p_off += n;
        }
        if cfg.periodic_qd {
            for i in 0..n {
                w.c_eq[p_off + i] = zv[n_seg * knot_stride + n + i] - zv[n + i];
            }
        }

        Ok(f_cost)
    };

    let mut lam = vec![0.0; m_eq];
    let mut rho = cfg.rho_init.max(1.0);
    let mut cost_history = Vec::new();
    let mut defect_history = Vec::new();
    let mut max_defect = f64::INFINITY;

    let mut mult = vec![0.0; m_eq];
    let mut g = vec![0.0; dim];
    let mut free = Vec::with_capacity(dim);
    let mut free_map = vec![-1isize; dim];
    let mut b_ff = Vec::new();
    let mut rhs_f = Vec::new();
    let mut d0_f = Vec::new();
    let mut rhs_col = Vec::new();
    let mut u_per = Vec::new();
    let mut d = vec![0.0; dim];
    let mut zc = vec![0.0; dim];

    for _outer in 0..cfg.max_outer_iters {
        for _inner in 0..cfg.max_inner_iters {
            let f_cost = eval_all(&z, true, &mut work)?;
            let mut phi = f_cost;
            for m in 0..m_eq {
                let cm = work.c_eq[m];
                phi += lam[m] * cm + 0.5 * rho * cm * cm;
                mult[m] = lam[m] + rho * cm;
            }

            // Full Augmented Lagrangian gradient g = g_cost + J_eq^T (lam + rho * c_eq)
            g.copy_from_slice(&work.g_cost);
            for k in 0..n_seg {
                let seg_off = k * knot_stride;
                let m_k = &mult[k * nx..(k + 1) * nx];
                let jk = &work.j_segs[k];
                for lc in 0..(7 * n) {
                    let mut s = 0.0;
                    for row in 0..nx {
                        s += jk[lc][row] * m_k[row];
                    }
                    g[seg_off + lc] += s;
                }
            }
            let mut p_off = n_def;
            if cfg.periodic_q {
                for i in 0..n {
                    let wm = mult[p_off + i];
                    g[n_seg * knot_stride + i] += wm;
                    g[i] -= wm;
                }
                p_off += n;
            }
            if cfg.periodic_qd {
                for i in 0..n {
                    let wm = mult[p_off + i];
                    g[n_seg * knot_stride + n + i] += wm;
                    g[n + i] -= wm;
                }
            }

            let grad_scale = 1.0 / (1.0 + rho);
            free.clear();
            free_map.fill(-1);
            let mut proj_norm = 0.0f64;
            for i in 0..dim {
                let p = (z[i] - grad_scale * g[i]).clamp(lo[i], hi[i]) - z[i];
                proj_norm = proj_norm.max(p.abs());
                let fixed_zero = (hi[i] - lo[i]) <= 1e-14;
                let act_lo = z[i] <= lo[i] + 1e-12 && g[i] > 0.0;
                let act_hi = z[i] >= hi[i] - 1e-12 && g[i] < 0.0;
                if !fixed_zero && !act_lo && !act_hi {
                    free_map[i] = free.len() as isize;
                    free.push(i);
                }
            }
            if free.is_empty() || proj_norm < 1e-6 {
                break;
            }

            // Banded Gauss-Newton Hessian on free variables + Woodbury periodic border
            let nf = free.len();
            let bw = bw_max.min(nf.saturating_sub(1));
            let stride = bw + 1;
            b_ff.resize(nf * stride, 0.0);
            b_ff[..nf * stride].fill(0.0);
            rhs_f.resize(nf, 0.0);
            d0_f.resize(nf, 0.0);

            for r in 0..nf {
                let orig_i = free[r];
                rhs_f[r] = -g[orig_i];
                let max_d = bw_max.min(orig_i);
                for d_orig in 0..=max_d {
                    let fj = free_map[orig_i - d_orig];
                    if fj >= 0 {
                        let c = fj as usize;
                        b_ff[r * stride + (r - c)] = work.h_cost_band[orig_i * stride_max + d_orig];
                    }
                }
                b_ff[r * stride] += 1e-6;
            }

            for k in 0..n_seg {
                let seg_off = k * knot_stride;
                let mut active_cols = [(0usize, 0usize); 7 * MAX_DOF];
                let mut n_act = 0usize;
                for lc in 0..(7 * n) {
                    let fc = free_map[seg_off + lc];
                    if fc >= 0 {
                        active_cols[n_act] = (lc, fc as usize);
                        n_act += 1;
                    }
                }
                let jk = &work.j_segs[k];
                for a in 0..n_act {
                    let (lc_a, f_a) = active_cols[a];
                    let col_a = &jk[lc_a][..nx];
                    for b in 0..=a {
                        let (lc_b, f_b) = active_cols[b];
                        let col_b = &jk[lc_b][..nx];
                        let mut dot = 0.0;
                        for row in 0..nx {
                            dot += col_a[row] * col_b[row];
                        }
                        b_ff[f_a * stride + (f_a - f_b)] += rho * dot;
                    }
                }
            }

            d.fill(0.0);
            if banded_cholesky(&mut b_ff[..nf * stride], nf, bw).is_ok() {
                banded_solve(&b_ff[..nf * stride], nf, bw, &rhs_f[..nf], &mut d0_f[..nf]);
                let mut solve_ok = true;
                if n_per > 0 {
                    let mut per_pairs = [(-1isize, -1isize); MAX_STATE];
                    let mut pm = 0usize;
                    if cfg.periodic_q {
                        for i in 0..n {
                            per_pairs[pm] = (free_map[i], free_map[n_seg * knot_stride + i]);
                            pm += 1;
                        }
                    }
                    if cfg.periodic_qd {
                        for i in 0..n {
                            per_pairs[pm] = (free_map[n + i], free_map[n_seg * knot_stride + n + i]);
                            pm += 1;
                        }
                    }
                    rhs_col.resize(nf, 0.0);
                    u_per.resize(n_per * nf, 0.0);
                    for m in 0..n_per {
                        rhs_col[..nf].fill(0.0);
                        let (nf_idx, pf_idx) = per_pairs[m];
                        if nf_idx >= 0 {
                            rhs_col[nf_idx as usize] = -1.0;
                        }
                        if pf_idx >= 0 {
                            rhs_col[pf_idx as usize] = 1.0;
                        }
                        banded_solve(&b_ff[..nf * stride], nf, bw, &rhs_col[..nf], &mut u_per[m * nf..(m + 1) * nf]);
                    }
                    let mut s_mat = [[0.0; MAX_STATE]; MAX_STATE];
                    let mut c_d0 = [0.0; MAX_STATE];
                    let inv_rho = 1.0 / rho;
                    for r in 0..n_per {
                        let (rn, rp) = per_pairs[r];
                        c_d0[r] = (if rp >= 0 { d0_f[rp as usize] } else { 0.0 })
                            - (if rn >= 0 { d0_f[rn as usize] } else { 0.0 });
                        for c in 0..=r {
                            let u_col = &u_per[c * nf..(c + 1) * nf];
                            let cu = (if rp >= 0 { u_col[rp as usize] } else { 0.0 })
                                - (if rn >= 0 { u_col[rn as usize] } else { 0.0 });
                            let val = cu + if r == c { inv_rho } else { 0.0 };
                            s_mat[r][c] = val;
                            s_mat[c][r] = val;
                        }
                    }
                    if let Ok(l_s) = cholesky_spd(&s_mat, n_per) {
                        let w_per = cholesky_solve(&l_s, &c_d0, n_per);
                        for m in 0..n_per {
                            let wm = w_per[m];
                            let u_col = &u_per[m * nf..(m + 1) * nf];
                            for r in 0..nf {
                                d0_f[r] -= wm * u_col[r];
                            }
                        }
                    } else {
                        solve_ok = false;
                    }
                }
                if solve_ok {
                    for (r, &idx) in free.iter().enumerate() {
                        d[idx] = d0_f[r];
                    }
                } else {
                    for &idx in &free {
                        d[idx] = -g[idx];
                    }
                }
            } else {
                for &idx in &free {
                    d[idx] = -g[idx];
                }
            }
            let gd: f64 = g.iter().zip(d.iter()).map(|(a, b)| a * b).sum();
            if !gd.is_finite() || gd >= 0.0 {
                d.fill(0.0);
                for &idx in &free {
                    d[idx] = -g[idx];
                }
            }

            // Projected backtracking line search (with projected-gradient fallback if bound clamping
            // prevents descent along the full Newton step).
            let mut step = 1.0;
            let mut accepted = false;
            for _ls in 0..16 {
                let mut moved = false;
                let mut g_dz = 0.0;
                for i in 0..dim {
                    let v = (z[i] + step * d[i]).clamp(lo[i], hi[i]);
                    zc[i] = v;
                    let dz = v - z[i];
                    if dz.abs() > 0.0 {
                        moved = true;
                        g_dz += g[i] * dz;
                    }
                }
                if moved
                    && g_dz < 0.0
                    && let Ok(fc) = eval_all(&zc, false, &mut work)
                {
                    let mut phi_c = fc;
                    for m in 0..m_eq {
                        let cm = work.c_eq[m];
                        phi_c += lam[m] * cm + 0.5 * rho * cm * cm;
                    }
                    if phi_c.is_finite() && phi_c < phi {
                        z.copy_from_slice(&zc);
                        accepted = true;
                        break;
                    }
                }
                step *= 0.5;
            }
            if !accepted {
                let mut pg_step = grad_scale;
                for _ls in 0..20 {
                    let mut moved = false;
                    for i in 0..dim {
                        let v = (z[i] - pg_step * g[i]).clamp(lo[i], hi[i]);
                        zc[i] = v;
                        if (v - z[i]).abs() > 0.0 {
                            moved = true;
                        }
                    }
                    if !moved {
                        break;
                    }
                    if let Ok(fc) = eval_all(&zc, false, &mut work) {
                        let mut phi_c = fc;
                        for m in 0..m_eq {
                            let cm = work.c_eq[m];
                            phi_c += lam[m] * cm + 0.5 * rho * cm * cm;
                        }
                        if phi_c.is_finite() && phi_c < phi {
                            z.copy_from_slice(&zc);
                            accepted = true;
                            break;
                        }
                    }
                    pg_step *= 0.5;
                }
            }
            if !accepted {
                break;
            }
        }

        let f_cost = eval_all(&z, false, &mut work)?;
        max_defect = work.c_eq.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
        cost_history.push(f_cost);
        defect_history.push(max_defect);
        for m in 0..m_eq {
            lam[m] += rho * work.c_eq[m];
        }
        if max_defect <= cfg.defect_tol {
            break;
        }
        rho = (rho * 4.0).min(1e6);
    }

    let t_grid: Vec<f64> = (0..=n_seg).map(|k| (k as f64) * h).collect();
    let mut q_traj = Vec::with_capacity(n_seg + 1);
    let mut qd_traj = Vec::with_capacity(n_seg + 1);
    let mut u_traj = Vec::with_capacity(n_seg + 1);
    for k in 0..=n_seg {
        let base = k * knot_stride;
        q_traj.push(z[base..base + n].to_vec());
        qd_traj.push(z[base + n..base + 2 * n].to_vec());
        u_traj.push(z[base + 2 * n..base + 3 * n].to_vec());
    }
    let mut u_mid = Vec::with_capacity(n_seg);
    for k in 0..n_seg {
        let um_base = k * knot_stride + 3 * n;
        u_mid.push(z[um_base..um_base + n].to_vec());
    }

    Ok(CollocationResult {
        t_grid,
        q_traj,
        qd_traj,
        u_traj,
        u_mid,
        cost_history,
        defect_history,
        max_defect,
        converged: max_defect <= cfg.defect_tol,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::robotics::featherstone::{I3, JointSpec, JointType};
    use std::f64::consts::PI;

    fn vertical_2r_chain(l1: f64, l2: f64, m1: f64, m2: f64, i1_y: f64, i2_y: f64) -> SerialChain {
        let j1 = JointSpec {
            name: "j1".into(),
            joint_type: JointType::Revolute,
            axis: [0.0, -1.0, 0.0],
            parent_to_joint_rot: I3,
            parent_to_joint_pos: [0.0, 0.0, 0.0],
            mass: m1,
            com: [0.0, 0.0, -0.5 * l1],
            inertia_com: [[i1_y, 0.0, 0.0], [0.0, i1_y, 0.0], [0.0, 0.0, 1e-3]],
            q_min: -2.0 * PI,
            q_max: 2.0 * PI,
            qd_max: 50.0,
            tau_max: 100.0,
        };
        let j2 = JointSpec {
            name: "j2".into(),
            joint_type: JointType::Revolute,
            axis: [0.0, -1.0, 0.0],
            parent_to_joint_rot: I3,
            parent_to_joint_pos: [0.0, 0.0, -l1],
            mass: m2,
            com: [0.0, 0.0, -0.5 * l2],
            inertia_com: [[i2_y, 0.0, 0.0], [0.0, i2_y, 0.0], [0.0, 0.0, 1e-3]],
            q_min: -2.0 * PI,
            q_max: 2.0 * PI,
            qd_max: 50.0,
            tau_max: 100.0,
        };
        SerialChain::new(vec![j1, j2], I3, [0.0, 0.0, -l2], [0.0, 0.0, -9.81], vec![0.0, 0.0]).unwrap()
    }

    #[test]
    fn rk4_analytical_sensitivities_match_finite_diff() {
        for (preset, dof, x, u) in [
            ("Planar 2R", 2usize, vec![0.45, -0.75, 0.9, -0.6], vec![4.5, -2.2]),
            ("3R Spatial", 3usize, vec![0.35, -0.55, 0.65, 0.8, -0.7, 0.5], vec![5.0, -3.5, 1.8]),
        ] {
            let chain = SerialChain::preset(preset, dof).unwrap();
            let dt = 0.02;
            let sens = rk4_step_and_sens(&chain, &x, &u, dt).unwrap();
            let eps = 1e-6;
            let nx = 2 * dof;

            for j in 0..nx {
                let mut xp = x.clone();
                let mut xm = x.clone();
                xp[j] += eps;
                xm[j] -= eps;
                let fp = rk4_step(&chain, &xp, &u, dt).unwrap();
                let fm = rk4_step(&chain, &xm, &u, dt).unwrap();
                for i in 0..nx {
                    let fd = (fp[i] - fm[i]) / (2.0 * eps);
                    assert!(
                        (sens.a[i][j] - fd).abs() < 1e-6,
                        "{preset} A[{i},{j}]: analytical {} vs FD {fd}",
                        sens.a[i][j]
                    );
                }
            }
            for j in 0..dof {
                let mut up = u.clone();
                let mut um = u.clone();
                up[j] += eps;
                um[j] -= eps;
                let fp = rk4_step(&chain, &x, &up, dt).unwrap();
                let fm = rk4_step(&chain, &x, &um, dt).unwrap();
                for i in 0..nx {
                    let fd = (fp[i] - fm[i]) / (2.0 * eps);
                    assert!(
                        (sens.b[i][j] - fd).abs() < 1e-6,
                        "{preset} B[{i},{j}]: analytical {} vs FD {fd}",
                        sens.b[i][j]
                    );
                }
            }
        }
    }

    #[test]
    fn ilqr_solves_2r_arm_reach_within_millimeter_and_respects_torque_limits() {
        let chain = SerialChain::preset("Planar 2R", 2).unwrap();
        let n_steps = 60;
        let mut cfg = IlqrConfig::with_dof(2, 0.02);
        cfg.q_weights = vec![0.0, 0.0];
        cfg.qd_weights = vec![0.05, 0.05];
        cfg.r_weights = vec![1e-4, 1e-4];
        cfg.qf_weights = vec![0.0, 0.0];
        cfg.qdf_weights = vec![20.0, 20.0];
        cfg.u_min = vec![-25.0, -15.0];
        cfg.u_max = vec![25.0, 15.0];
        let target = [0.45, 0.55, 0.0];
        cfg.tcp_target_f = Some(target);
        cfg.tcp_weights_f = [2e4, 2e4, 0.0];

        let u_init = vec![vec![0.0, 0.0]; n_steps];
        let res = solve_ilqr(&chain, &[0.0, 0.0], &[0.0, 0.0], &u_init, &cfg).unwrap();
        assert!(res.converged, "iLQR did not converge: cost_history={:?}", res.cost_history);

        let fk_end = chain.fk(&res.q_traj[n_steps]).unwrap();
        let err = ((fk_end.tcp_pos[0] - target[0]).powi(2)
            + (fk_end.tcp_pos[1] - target[1]).powi(2)
            + (fk_end.tcp_pos[2] - target[2]).powi(2))
        .sqrt();
        assert!(err < 1e-3, "TCP reach error {err:.6} m exceeds 1 mm");

        for uk in &res.u_traj {
            assert!(uk[0] >= -25.0 - 1e-12 && uk[0] <= 25.0 + 1e-12);
            assert!(uk[1] >= -15.0 - 1e-12 && uk[1] <= 15.0 + 1e-12);
        }
    }

    #[test]
    fn ilqr_solves_underactuated_acrobot_swingup() {
        let acrobot = vertical_2r_chain(1.0, 1.0, 1.0, 1.0, 1.0 / 12.0, 1.0 / 12.0);
        let n_steps = 150;
        let mut cfg = IlqrConfig::with_dof(2, 0.025);
        cfg.q_weights = vec![0.05, 0.02];
        cfg.qd_weights = vec![0.01, 0.01];
        cfg.r_weights = vec![1.0, 5e-3];
        cfg.qf_weights = vec![250.0, 150.0];
        cfg.qdf_weights = vec![30.0, 20.0];
        // Joint 1 is completely passive (underactuated); Joint 2 is bounded to +-8 N*m
        cfg.u_min = vec![0.0, -8.0];
        cfg.u_max = vec![0.0, 8.0];
        cfg.q_ref = Some(vec![vec![PI, 0.0]; n_steps + 1]);
        cfg.max_iters = 200;

        let u_init: Vec<Vec<f64>> = (0..n_steps)
            .map(|k| {
                let s = 2.0 * PI * (k as f64) / (n_steps as f64);
                vec![0.0, 0.2 * s.sin()]
            })
            .collect();
        let res = solve_ilqr(&acrobot, &[0.0, 0.0], &[0.0, 0.0], &u_init, &cfg).unwrap();
        let c0 = res.cost_history[0];
        let cf = *res.cost_history.last().unwrap();
        assert!(cf < 0.1 * c0, "acrobot cost did not drop dramatically: {c0:.2} -> {cf:.2}");

        let q_end = &res.q_traj[n_steps];
        assert!((q_end[0] - PI).abs() < 0.08, "acrobot shoulder angle {:.4} not near pi", q_end[0]);
        assert!(q_end[1].abs() < 0.08, "acrobot elbow angle {:.4} not near 0", q_end[1]);
        for uk in &res.u_traj {
            assert!(uk[0].abs() < 1e-12, "passive joint 1 torque must remain 0, got {}", uk[0]);
            assert!(uk[1].abs() <= 8.0 + 1e-12, "elbow torque {} exceeded limit 8 N*m", uk[1]);
        }
    }

    #[test]
    fn direct_collocation_reduces_defect_and_cost() {
        let leg = vertical_2r_chain(0.22, 0.22, 0.6, 0.35, 0.6 * 0.22 * 0.22 / 12.0, 0.35 * 0.22 * 0.22 / 12.0);
        let n_seg = 20;
        let horizon = 0.40;
        let q_start = vec![0.25, -0.95];
        let q_end = vec![0.75, -0.95];

        let mut q_init = Vec::with_capacity(n_seg + 1);
        let mut qd_init = Vec::with_capacity(n_seg + 1);
        for k in 0..=n_seg {
            let s = (k as f64) / (n_seg as f64);
            let q1 = (1.0 - s) * q_start[0] + s * q_end[0];
            let q2 = (1.0 - s) * q_start[1] + s * q_end[1] + 0.35 * (PI * s).sin();
            q_init.push(vec![q1, q2]);
            let dq1 = (q_end[0] - q_start[0]) / horizon;
            let dq2 = 0.35 * (PI / horizon) * (PI * s).cos();
            qd_init.push(vec![dq1, dq2]);
        }
        // Intentionally poor initial torque guess so both cost & defect drop strongly
        let u_init = vec![vec![4.0, -3.0]; n_seg + 1];
        let u_mid_init = vec![vec![4.0, -3.0]; n_seg];
        let init_defects = hermite_simpson_defects(&leg, &q_init, &qd_init, &u_init, &u_mid_init, horizon).unwrap();
        let init_max_def = init_defects.iter().flat_map(|r| r.iter().map(|v| v.abs())).fold(0.0f64, f64::max);

        let mut cfg = CollocationConfig::with_dof(2, n_seg, horizon);
        cfg.q_start = Some(q_start.clone());
        cfg.qd_start = Some(vec![0.0, 0.0]);
        cfg.q_end = Some(q_end.clone());
        cfg.qd_end = Some(vec![0.0, 0.0]);
        cfg.u_min = vec![-15.0, -15.0];
        cfg.u_max = vec![15.0, 15.0];
        cfg.r_weights = vec![1.0, 1.0];
        cfg.w_du = 1e-2;
        cfg.defect_tol = 1e-6;

        let res = solve_direct_collocation(&leg, &q_init, &qd_init, &u_init, &cfg).unwrap();
        assert!(res.converged, "collocation did not converge: max_defect={:.3e}", res.max_defect);
        assert!(res.max_defect < 1e-5 && res.max_defect < 1e-3 * init_max_def);

        // Check effort cost dropped relative to initial guess and boundary values are exact
        let init_cost: f64 = 0.5 * horizon * (16.0 + 9.0);
        let final_cost = *res.cost_history.last().unwrap();
        assert!(final_cost < 0.25 * init_cost, "effort cost did not drop: {init_cost:.3} -> {final_cost:.3}");
        assert!((res.q_traj[0][0] - q_start[0]).abs() < 1e-12);
        assert!((res.q_traj[n_seg][0] - q_end[0]).abs() < 1e-12);
        assert!(res.qd_traj[0][0].abs() < 1e-12 && res.qd_traj[n_seg][1].abs() < 1e-12);

        let check_def =
            hermite_simpson_defects(&leg, &res.q_traj, &res.qd_traj, &res.u_traj, &res.u_mid, horizon).unwrap();
        let check_max = check_def.iter().flat_map(|r| r.iter().map(|v| v.abs())).fold(0.0f64, f64::max);
        assert!(check_max < 1e-6, "recomputed Hermite–Simpson defect {check_max:.3e} >= 1e-6");
    }

    #[test]
    fn direct_collocation_periodic_gait_with_woodbury_border() {
        let leg = vertical_2r_chain(0.22, 0.22, 0.6, 0.35, 0.6 * 0.22 * 0.22 / 12.0, 0.35 * 0.22 * 0.22 / 12.0);
        let n_seg = 16;
        let horizon = 0.40;
        let mut q_init = Vec::with_capacity(n_seg + 1);
        let mut qd_init = Vec::with_capacity(n_seg + 1);
        for k in 0..=n_seg {
            let s = 2.0 * PI * (k as f64) / (n_seg as f64);
            q_init.push(vec![0.15 * s.sin(), -0.9 + 0.1 * s.cos()]);
            qd_init.push(vec![0.15 * (2.0 * PI / horizon) * s.cos(), -0.1 * (2.0 * PI / horizon) * s.sin()]);
        }
        let u_init = vec![vec![0.0, 0.0]; n_seg + 1];
        let mut cfg = CollocationConfig::with_dof(2, n_seg, horizon);
        cfg.periodic_q = true;
        cfg.periodic_qd = true;
        cfg.u_min = vec![-20.0, -20.0];
        cfg.u_max = vec![20.0, 20.0];
        cfg.r_weights = vec![1.0, 1.0];
        cfg.q_ref = Some(vec![vec![0.25, -0.9]; n_seg + 1]);
        cfg.q_weights = vec![2.0, 2.0];
        cfg.defect_tol = 1e-6;

        let res = solve_direct_collocation(&leg, &q_init, &qd_init, &u_init, &cfg).unwrap();
        assert!(res.converged, "periodic collocation did not converge: max_defect={:.3e}", res.max_defect);
        for i in 0..2 {
            assert!((res.q_traj[0][i] - res.q_traj[n_seg][i]).abs() < 1e-6);
            assert!((res.qd_traj[0][i] - res.qd_traj[n_seg][i]).abs() < 1e-6);
        }
    }
}

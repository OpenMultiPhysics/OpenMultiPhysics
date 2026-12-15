//! Unified surrogate interface (`SurrogateModel`), Radial Basis Function surrogates with
//! linear polynomial tail and Rippa (1999) LOO diagnostics (`RbfSurrogate`), Kennedy & O'Hagan
//! (2000) autoregressive multi-fidelity Co-Kriging (`CoKriging`), and QMC + evolutionary/gradient
//! surrogate screening (`screen_surrogate`).

use crate::opt::bo::{log_ei, log_ei_and_grad};
use crate::opt::gp::{
    build_r_from_f, dot, dubrule_bii_diag, solve_gls_and_lml, solve_lower, solve_lower_t,
    solve_upper, solve_upper_t, GaussianProcess, MeanKind,
};
use crate::opt::kpi::objective_to_min;
use crate::opt::lbfgsb::{minimize_box_split, slsqp_penalty, LbfgsbConfig, LbfgsbResult};
use crate::opt::nsga2::{assign_crowding_distance, fast_nondominated_sort, Individual, Nsga2Solver};
use crate::opt::pce::Pce;
use crate::opt::pinn::{MlpPinn, PinnConfig};
use crate::opt::samplers::{DomainCodec, SobolSeq};
use crate::opt::schema::{
    Candidate, Constraint, EvalStatus, Objective, OptGoal, SurrogateConfig, SurrogateDiagnostics,
    SurrogateKind,
};
use faer::linalg::solvers::SolveLstsq;
use faer::{Mat, Side};
use rayon::prelude::*;

const SQRT_5: f64 = 2.236_067_977_499_79;

// -----------------------------------------------------------------------------------------
// RBF Surrogate + Rippa (1999) LOO
// -----------------------------------------------------------------------------------------

/// Radial Basis Function kernel family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RbfKernel {
    #[default]
    ThinPlateSpline,
    Gaussian,
    WendlandC2,
}

/// Radial Basis Function surrogate with a linear polynomial tail and exact Rippa (1999) LOO
/// cross-validation diagnostics.
#[derive(Clone, Debug)]
pub struct RbfSurrogate {
    pub dim: usize,
    pub kernel: RbfKernel,
    pub eps: f64,
    pub ridge: f64,
    x_train: Vec<Vec<f64>>,
    x_lo: Vec<f64>,
    x_span: Vec<f64>,
    y_mean: f64,
    y_std: f64,
    weights: Vec<f64>,
    poly_coeffs: Vec<f64>,
    has_linear_tail: bool,
    pub q2_loo: f64,
    pub nrmse_loo: f64,
    pub n_train: usize,
}

#[inline]
fn wendland_c2_power(dim: usize) -> usize {
    (dim / 2 + 3).max(4)
}

#[inline]
fn rbf_phi(r: f64, kernel: RbfKernel, eps: f64, dim: usize) -> f64 {
    match kernel {
        RbfKernel::ThinPlateSpline => {
            if r <= 0.0 {
                0.0
            } else {
                r * r * r.ln()
            }
        }
        RbfKernel::Gaussian => {
            let er = eps * r;
            (-er * er).exp()
        }
        RbfKernel::WendlandC2 => {
            let s = eps * r;
            if s >= 1.0 {
                0.0
            } else {
                let m = wendland_c2_power(dim) as i32;
                (1.0 - s).powi(m) * ((m as f64) * s + 1.0)
            }
        }
    }
}

/// Returns `(1 / r) * dphi/dr` (finite at `r = 0`).
#[inline]
fn rbf_dphi_over_r(r: f64, kernel: RbfKernel, eps: f64, dim: usize) -> f64 {
    match kernel {
        RbfKernel::ThinPlateSpline => {
            if r <= 1e-15 {
                0.0
            } else {
                2.0 * r.ln() + 1.0
            }
        }
        RbfKernel::Gaussian => {
            let er = eps * r;
            -2.0 * eps * eps * (-er * er).exp()
        }
        RbfKernel::WendlandC2 => {
            let s = eps * r;
            if s >= 1.0 {
                0.0
            } else {
                let m = wendland_c2_power(dim) as i32;
                let mf = m as f64;
                -mf * (mf + 1.0) * eps * eps * (1.0 - s).powi(m - 1)
            }
        }
    }
}

fn euclid_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn solve_rbf_system(
    x_norm: &[Vec<f64>],
    y: &[f64],
    y_norm: &[f64],
    _y_mean: f64,
    y_std: f64,
    dist_mat: &[Vec<f64>],
    has_linear_tail: bool,
    kernel: RbfKernel,
    eps: f64,
) -> Option<(Vec<f64>, Vec<f64>, f64, f64, f64, f64)> {
    let n = x_norm.len();
    let d = x_norm[0].len();
    let p = if has_linear_tail { d + 1 } else { 1 };
    let total = n + p;

    let mut aug_rhs = Mat::<f64>::zeros(total, 1 + total);
    for i in 0..n {
        aug_rhs[(i, 0)] = y_norm[i];
    }
    for i in 0..total {
        aug_rhs[(i, 1 + i)] = 1.0;
    }

    let mut phi_base = Mat::<f64>::zeros(total, total);
    for i in 0..n {
        phi_base[(i, i)] = rbf_phi(0.0, kernel, eps, d);
        for j in 0..i {
            let v = rbf_phi(dist_mat[i][j], kernel, eps, d);
            phi_base[(i, j)] = v;
            phi_base[(j, i)] = v;
        }
        phi_base[(i, n)] = 1.0;
        phi_base[(n, i)] = 1.0;
        if has_linear_tail {
            for m in 0..d {
                phi_base[(i, n + 1 + m)] = x_norm[i][m];
                phi_base[(n + 1 + m, i)] = x_norm[i][m];
            }
        }
    }

    let mut fallback: Option<(usize, f64, f64, (Vec<f64>, Vec<f64>, f64, f64, f64, f64))> = None;

    for &ridge in &[1e-10f64, 1e-8, 1e-6, 1e-4, 1e-2] {
        let mut m_mat = phi_base.clone();
        for i in 0..n {
            m_mat[(i, i)] += ridge;
        }
        let sol = m_mat.col_piv_qr().solve_lstsq(&aug_rhs);
        let weights: Vec<f64> = (0..n).map(|i| sol[(i, 0)]).collect();
        let poly_coeffs: Vec<f64> = (0..p).map(|k| sol[(n + k, 0)]).collect();
        if weights.iter().any(|v| !v.is_finite()) || poly_coeffs.iter().any(|v| !v.is_finite()) {
            continue;
        }

        // 1-norm condition number estimate ||M||_1 * ||M^-1||_1
        let mut norm_m = 0.0f64;
        let mut norm_inv = 0.0f64;
        let mut inv_finite = true;
        for j in 0..total {
            let mut col_m = 0.0f64;
            let mut col_inv = 0.0f64;
            for i in 0..total {
                col_m += m_mat[(i, j)].abs();
                let inv_ij = sol[(i, 1 + j)];
                if !inv_ij.is_finite() {
                    inv_finite = false;
                }
                col_inv += inv_ij.abs();
            }
            norm_m = norm_m.max(col_m);
            norm_inv = norm_inv.max(col_inv);
        }
        let cond_est = if inv_finite {
            norm_m * norm_inv
        } else {
            f64::INFINITY
        };

        // Relative linear residual ||M x - rhs||_2 / ||rhs||_2
        let mut res_sq = 0.0f64;
        let mut rhs_sq = 0.0f64;
        for i in 0..total {
            let mut mv = 0.0f64;
            for j in 0..total {
                mv += m_mat[(i, j)] * sol[(j, 0)];
            }
            let rhs_i = if i < n { y_norm[i] } else { 0.0 };
            let diff = mv - rhs_i;
            res_sq += diff * diff;
            rhs_sq += rhs_i * rhs_i;
        }
        let rel_res = if res_sq.is_finite() {
            (res_sq / rhs_sq.max(1e-30)).sqrt()
        } else {
            f64::INFINITY
        };

        // Exact Rippa (1999) LOO error vector: e_i = w_i / (M^{-1})_{ii}
        let mut errs_valid: Vec<(usize, f64)> = Vec::with_capacity(n);
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        for i in 0..n {
            let mii = sol[(i, 1 + i)];
            if mii.is_finite() && mii.abs() >= 1e-10 {
                let err_phys = (weights[i] / mii) * y_std;
                errs_valid.push((i, err_phys));
                y_min = y_min.min(y[i]);
                y_max = y_max.max(y[i]);
            }
        }
        let valid_diag = errs_valid.len();
        if valid_diag == 0 {
            continue;
        }
        let y_mean_v = errs_valid.iter().map(|&(i, _)| y[i]).sum::<f64>() / valid_diag as f64;
        let mut ss_err = 0.0;
        let mut ss_tot = 0.0;
        for &(i, err_phys) in &errs_valid {
            ss_err += err_phys * err_phys;
            ss_tot += (y[i] - y_mean_v).powi(2);
        }
        let q2 = if valid_diag < n {
            f64::NAN
        } else if ss_tot > 1e-30 {
            1.0 - ss_err / ss_tot
        } else {
            1.0
        };
        let rmse = (ss_err / valid_diag as f64).sqrt();
        let span = (y_max - y_min).max(y_std).max(1e-12);
        let nrmse = rmse / span;
        if !ss_err.is_finite() || !nrmse.is_finite() {
            continue;
        }

        let cand = (weights, poly_coeffs, ridge, ss_err, q2, nrmse);
        if cond_est <= 1e12 && rel_res <= 1e-6 && valid_diag == n {
            return Some(cand);
        }

        let take_fb = match &fallback {
            None => true,
            Some((fb_valid, fb_res, fb_cond, _)) => {
                valid_diag > *fb_valid
                    || (valid_diag == *fb_valid
                        && (rel_res < *fb_res || (rel_res == *fb_res && cond_est < *fb_cond)))
            }
        };
        if take_fb {
            fallback = Some((valid_diag, rel_res, cond_est, cand));
        }
    }
    fallback.map(|(_, _, _, cand)| cand)
}

impl RbfSurrogate {
    /// Fits an RBF surrogate with linear polynomial tail on inputs `x` and targets `y`,
    /// automatically tuning the shape parameter via Rippa (1999) LOO for `Gaussian` and
    /// `WendlandC2` kernels.
    pub fn fit(x: &[Vec<f64>], y: &[f64], kernel: RbfKernel) -> Result<Self, String> {
        Self::fit_with_eps(x, y, kernel, None)
    }

    /// Fits an RBF surrogate with an optional explicit shape parameter `eps` (`1 / support_radius`
    /// for `WendlandC2`).
    pub fn fit_with_eps(
        x: &[Vec<f64>],
        y: &[f64],
        kernel: RbfKernel,
        eps_override: Option<f64>,
    ) -> Result<Self, String> {
        if x.is_empty() || x.len() != y.len() {
            return Err("RbfSurrogate::fit requires non-empty matching X and y".into());
        }
        let n = x.len();
        let d = x[0].len();
        if d == 0 {
            return Err("RbfSurrogate::fit requires dimension >= 1".into());
        }
        if x.iter().any(|r| r.len() != d || r.iter().any(|v| !v.is_finite()))
            || y.iter().any(|v| !v.is_finite())
        {
            return Err("RbfSurrogate::fit received mismatched or non-finite inputs".into());
        }

        let mut x_lo = vec![f64::INFINITY; d];
        let mut x_hi = vec![f64::NEG_INFINITY; d];
        for row in x {
            for j in 0..d {
                x_lo[j] = x_lo[j].min(row[j]);
                x_hi[j] = x_hi[j].max(row[j]);
            }
        }
        let mut x_span = vec![1.0; d];
        for j in 0..d {
            let sp = x_hi[j] - x_lo[j];
            if sp > 1e-12 {
                x_span[j] = sp;
            }
        }
        let x_norm: Vec<Vec<f64>> = x
            .iter()
            .map(|r| (0..d).map(|j| (r[j] - x_lo[j]) / x_span[j]).collect())
            .collect();

        let y_mean = y.iter().sum::<f64>() / n as f64;
        let var = if n > 1 {
            y.iter().map(|&v| (v - y_mean).powi(2)).sum::<f64>() / n as f64
        } else {
            0.0
        };
        let y_std_raw = var.sqrt();
        if n == 1 || y_std_raw <= 1e-15 {
            return Ok(Self {
                dim: d,
                kernel,
                eps: eps_override.unwrap_or(1.0),
                ridge: 0.0,
                x_train: x_norm,
                x_lo,
                x_span,
                y_mean,
                y_std: 1.0,
                weights: vec![0.0; n],
                poly_coeffs: vec![0.0],
                has_linear_tail: false,
                q2_loo: 1.0,
                nrmse_loo: 0.0,
                n_train: n,
            });
        }
        let y_norm: Vec<f64> = y.iter().map(|&v| (v - y_mean) / y_std_raw).collect();

        // Use linear polynomial tail when P = [1, X_norm] has full column rank
        let has_linear_tail = if n >= d + 2 {
            let p_mat = Mat::<f64>::from_fn(n, d + 1, |i, j| {
                if j == 0 {
                    1.0
                } else {
                    x_norm[i][j - 1]
                }
            });
            let pt_p = p_mat.transpose() * p_mat.as_ref();
            pt_p.llt(Side::Lower).is_ok()
        } else {
            false
        };

        let mut dist_mat = vec![vec![0.0; n]; n];
        let mut nn_dists = Vec::with_capacity(n);
        for i in 0..n {
            let mut min_d = f64::INFINITY;
            for j in 0..n {
                if i != j {
                    let dist = euclid_dist(&x_norm[i], &x_norm[j]);
                    dist_mat[i][j] = dist;
                    min_d = min_d.min(dist);
                }
            }
            if min_d.is_finite() {
                nn_dists.push(min_d);
            }
        }
        nn_dists.sort_by(|a, b| a.total_cmp(b));
        let median_nn = nn_dists
            .get(nn_dists.len() / 2)
            .copied()
            .unwrap_or(0.5)
            .max(1e-4);
        let max_nn = nn_dists.last().copied().unwrap_or(0.5).max(1e-4);

        let candidates_eps: Vec<f64> = if let Some(e) = eps_override {
            vec![e.max(1e-6)]
        } else {
            match kernel {
                RbfKernel::ThinPlateSpline => vec![1.0],
                RbfKernel::Gaussian => [
                    0.01, 0.02, 0.04, 0.07, 0.12, 0.2, 0.35, 0.6, 1.0, 1.7, 2.8, 4.8,
                ]
                .iter()
                .map(|&c| c / median_nn)
                .collect(),
                RbfKernel::WendlandC2 => [1.5, 2.2, 3.2, 4.5, 6.5, 10.0]
                    .iter()
                    .map(|&mult| 1.0 / (mult * max_nn))
                    .collect(),
            }
        };

        let mut best: Option<(f64, Vec<f64>, Vec<f64>, f64, f64, f64, f64)> = None;
        for eps in candidates_eps {
            if let Some((w, pc, ridge, ss_err, q2, nrmse)) = solve_rbf_system(
                &x_norm,
                y,
                &y_norm,
                y_mean,
                y_std_raw,
                &dist_mat,
                has_linear_tail,
                kernel,
                eps,
            ) {
                let take = match &best {
                    None => true,
                    Some((_, _, _, _, best_sse, best_q2, _)) => {
                        let cur_full = q2.is_finite();
                        let best_full = best_q2.is_finite();
                        (cur_full && !best_full)
                            || (cur_full == best_full && ss_err < *best_sse)
                    }
                };
                if take {
                    best = Some((eps, w, pc, ridge, ss_err, q2, nrmse));
                }
            }
        }

        let (eps, weights, poly_coeffs, ridge, _, q2_loo, nrmse_loo) =
            best.ok_or_else(|| "RbfSurrogate linear system failed across all regularizations".to_string())?;

        Ok(Self {
            dim: d,
            kernel,
            eps,
            ridge,
            x_train: x_norm,
            x_lo,
            x_span,
            y_mean,
            y_std: y_std_raw,
            weights,
            poly_coeffs,
            has_linear_tail,
            q2_loo,
            nrmse_loo,
            n_train: n,
        })
    }

    #[inline]
    fn normalize_x(&self, x: &[f64]) -> Vec<f64> {
        (0..self.dim)
            .map(|j| (x.get(j).copied().unwrap_or(0.0) - self.x_lo[j]) / self.x_span[j])
            .collect()
    }

    /// Evaluates the RBF prediction at `x`.
    pub fn predict(&self, x: &[f64]) -> f64 {
        let xn = self.normalize_x(x);
        let mut val_norm = self.poly_coeffs[0];
        if self.has_linear_tail {
            for j in 0..self.dim {
                val_norm += self.poly_coeffs[1 + j] * xn[j];
            }
        }
        for (i, xi) in self.x_train.iter().enumerate() {
            let r = euclid_dist(&xn, xi);
            val_norm += self.weights[i] * rbf_phi(r, self.kernel, self.eps, self.dim);
        }
        self.y_mean + self.y_std * val_norm
    }

    /// Evaluates the exact spatial gradient `df/dx` at `x`.
    pub fn predict_grad(&self, x: &[f64]) -> Vec<f64> {
        let xn = self.normalize_x(x);
        let mut grad_norm = vec![0.0; self.dim];
        if self.has_linear_tail {
            for j in 0..self.dim {
                grad_norm[j] += self.poly_coeffs[1 + j];
            }
        }
        for (i, xi) in self.x_train.iter().enumerate() {
            let r = euclid_dist(&xn, xi);
            let fac = self.weights[i] * rbf_dphi_over_r(r, self.kernel, self.eps, self.dim);
            if fac != 0.0 {
                for j in 0..self.dim {
                    grad_norm[j] += fac * (xn[j] - xi[j]);
                }
            }
        }
        (0..self.dim)
            .map(|j| (self.y_std / self.x_span[j]) * grad_norm[j])
            .collect()
    }

    /// Evaluates `(value, df/dx)` at `x` in a single pass over RBF centers.
    pub fn predict_with_grad(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let xn = self.normalize_x(x);
        let mut val_norm = self.poly_coeffs[0];
        let mut grad_norm = vec![0.0; self.dim];
        if self.has_linear_tail {
            for j in 0..self.dim {
                let c = self.poly_coeffs[1 + j];
                val_norm += c * xn[j];
                grad_norm[j] += c;
            }
        }
        for (i, xi) in self.x_train.iter().enumerate() {
            let r = euclid_dist(&xn, xi);
            let w = self.weights[i];
            val_norm += w * rbf_phi(r, self.kernel, self.eps, self.dim);
            let fac = w * rbf_dphi_over_r(r, self.kernel, self.eps, self.dim);
            if fac != 0.0 {
                for j in 0..self.dim {
                    grad_norm[j] += fac * (xn[j] - xi[j]);
                }
            }
        }
        let val = self.y_mean + self.y_std * val_norm;
        let grad = (0..self.dim)
            .map(|j| (self.y_std / self.x_span[j]) * grad_norm[j])
            .collect();
        (val, grad)
    }

    /// Builds [`SurrogateDiagnostics`] from Rippa (1999) LOO metrics.
    pub fn loo_diagnostics(&self, output_name: &str) -> SurrogateDiagnostics {
        let warning = if self.q2_loo < 0.95 {
            Some(format!(
                "RBF ({:?}) LOO Q² = {:.3} < 0.95 for '{}' (n = {})",
                self.kernel, self.q2_loo, output_name, self.n_train
            ))
        } else {
            None
        };
        SurrogateDiagnostics {
            output_name: output_name.to_string(),
            kind: SurrogateKind::Rbf,
            q2_loo: self.q2_loo,
            nrmse: self.nrmse_loo,
            n_train: self.n_train,
            warning,
        }
    }
}

// -----------------------------------------------------------------------------------------
// Co-Kriging (Kennedy & O'Hagan 2000)
// -----------------------------------------------------------------------------------------

#[inline]
fn matern52_pair(a: &[f64], b: &[f64], ell: &[f64], sf2: f64) -> (f64, f64) {
    let mut r2 = 0.0f64;
    for k in 0..ell.len() {
        let s = (a[k] - b[k]) / ell[k];
        r2 += s * s;
    }
    let r = r2.max(0.0).sqrt();
    let s5r = SQRT_5 * r;
    let e = (-s5r).exp();
    let k_val = sf2 * (1.0 + s5r + (5.0 / 3.0) * r2) * e;
    let dk_dr2 = -(5.0 / 6.0) * sf2 * (1.0 + s5r) * e;
    (k_val, dk_dr2)
}

fn target_std_like_gp(y: &[f64]) -> f64 {
    let n = y.len();
    if n == 0 {
        return 1e-12;
    }
    let m = y.iter().sum::<f64>() / n as f64;
    if n == 1 {
        return m.abs().max(1e-12);
    }
    let s = (y.iter().map(|&v| (v - m).powi(2)).sum::<f64>() / n as f64).sqrt();
    if s <= 1e-15 {
        m.abs().max(1e-12)
    } else {
        s
    }
}

/// Kennedy & O'Hagan (2000) autoregressive multi-fidelity Gaussian Process `f_H(x) = rho * f_L(x) + delta(x)`
/// supporting both nested and non-nested multi-fidelity sample locations.
#[derive(Clone, Debug)]
pub struct CoKriging {
    pub dim: usize,
    x_low: Vec<Vec<f64>>,
    x_high: Vec<Vec<f64>>,
    pub rho: f64,
    pub f_low: GaussianProcess,
    pub f_delta: GaussianProcess,
    sf2_low: f64,
    sn2_low: f64,
    ell_low: Vec<f64>,
    sf2_delta: f64,
    ell_delta: Vec<f64>,
    /// Lower-triangular Cholesky factor `L` of joint covariance `C = L L^T` (`n_tot x n_tot`, column-major).
    l_mat: Vec<f64>,
    /// Whitened GLS block basis `F_blk = L^-1 H_blk` (`n_tot x 2`, column-major).
    f_blk: Vec<f64>,
    /// Upper-triangular QR factor `R_blk` satisfying `R_blk^T R_blk = F_blk^T F_blk + 1e-12 I_2` (`2 x 2`, column-major).
    r_blk: Vec<f64>,
    beta_blk: Vec<f64>,
    alpha_blk: Vec<f64>,
    pub q2_loo: f64,
    pub nrmse_loo: f64,
}

impl CoKriging {
    /// Fits a two-level Co-Kriging surrogate from low-fidelity `(x_low, y_low)` and
    /// high-fidelity `(x_high, y_high)` observations.
    pub fn fit(
        x_low: &[Vec<f64>],
        y_low: &[f64],
        x_high: &[Vec<f64>],
        y_high: &[f64],
        seed: u64,
    ) -> Result<Self, String> {
        if x_low.is_empty() || x_low.len() != y_low.len() {
            return Err("CoKriging requires non-empty matching x_low and y_low".into());
        }
        if x_high.is_empty() || x_high.len() != y_high.len() {
            return Err("CoKriging requires non-empty matching x_high and y_high".into());
        }
        let d = x_high[0].len();
        if d == 0
            || x_low.iter().any(|r| r.len() != d || r.iter().any(|v| !v.is_finite()))
            || x_high.iter().any(|r| r.len() != d || r.iter().any(|v| !v.is_finite()))
            || y_low.iter().any(|v| !v.is_finite())
            || y_high.iter().any(|v| !v.is_finite())
        {
            return Err("CoKriging received mismatched dimensions or non-finite inputs".into());
        }

        let n_low = x_low.len();
        let n_high = x_high.len();
        let y_std_low = target_std_like_gp(y_low);
        let f_low = GaussianProcess::fit(x_low, y_low, MeanKind::Universal, 4, seed)?;
        let mu_l_at_h: Vec<f64> = x_high.iter().map(|xh| f_low.predict(xh).0).collect();

        // Estimate OLS slope rho between LF predictions at X_H and y_H as an extra anchor
        let ml_mean = mu_l_at_h.iter().sum::<f64>() / n_high as f64;
        let yh_mean = y_high.iter().sum::<f64>() / n_high as f64;
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..n_high {
            let dl = mu_l_at_h[i] - ml_mean;
            let dh = y_high[i] - yh_mean;
            num += dl * dh;
            den += dl * dl;
        }
        let rho_ols = if den > 1e-24 { (num / den).clamp(-5.0, 5.0) } else { 1.0 };

        let eval_delta_lml = |rho_try: f64, restarts: usize| -> Result<(f64, GaussianProcess, Vec<f64>), String> {
            let d_vec: Vec<f64> = y_high
                .iter()
                .zip(mu_l_at_h.iter())
                .map(|(&yh, &ml)| yh - rho_try * ml)
                .collect();
            let d_mean = d_vec.iter().sum::<f64>() / n_high as f64;
            let d_var = if n_high > 1 {
                d_vec.iter().map(|&v| (v - d_mean).powi(2)).sum::<f64>() / n_high as f64
            } else {
                0.0
            };
            let d_std_raw = d_var.sqrt();
            let gp_d = GaussianProcess::fit(x_high, &d_vec, MeanKind::Ordinary, restarts, seed ^ 0x434f)?;
            // Jacobian of y_norm = (d - d_mean) / d_std_raw puts LML on a common physical scale across rho
            let raw_lml = gp_d.lml - (n_high as f64) * d_std_raw.max(1e-15).ln();
            Ok((raw_lml, gp_d, d_vec))
        };

        // Coarse profile search over rho (19 points in parallel) + golden-section refinement
        let mut rho_grid: Vec<f64> = (-6..=10).map(|k| k as f64 * 0.4).collect();
        rho_grid.push(1.0);
        rho_grid.push(rho_ols);
        let grid_scores: Vec<(f64, f64)> = crate::opt::opt_par_install(|| {
            rho_grid
                .par_iter()
                .map(|&r| {
                    let lml = eval_delta_lml(r, 2).map_or(f64::NEG_INFINITY, |(v, _, _)| v);
                    (r, lml)
                })
                .collect()
        });
        let mut best_rho = 1.0;
        let mut best_lml = f64::NEG_INFINITY;
        for (r, lml) in grid_scores {
            if lml.is_finite() && lml > best_lml {
                best_lml = lml;
                best_rho = r;
            }
        }

        // Golden-section search in [best_rho - 0.5, best_rho + 0.5]
        let mut a = best_rho - 0.5;
        let mut b = best_rho + 0.5;
        let phi_g = 0.5 * (5.0f64.sqrt() - 1.0);
        let mut c = b - phi_g * (b - a);
        let mut d_pt = a + phi_g * (b - a);
        let mut fc = eval_delta_lml(c, 2).map_or(f64::NEG_INFINITY, |(v, _, _)| v);
        let mut fd = eval_delta_lml(d_pt, 2).map_or(f64::NEG_INFINITY, |(v, _, _)| v);
        for _ in 0..8 {
            if fc > fd {
                b = d_pt;
                d_pt = c;
                fd = fc;
                c = b - phi_g * (b - a);
                fc = eval_delta_lml(c, 2).map_or(f64::NEG_INFINITY, |(v, _, _)| v);
            } else {
                a = c;
                c = d_pt;
                fc = fd;
                d_pt = a + phi_g * (b - a);
                fd = eval_delta_lml(d_pt, 2).map_or(f64::NEG_INFINITY, |(v, _, _)| v);
            }
        }
        let rho_cand = 0.5 * (a + b);
        let lml_cand = eval_delta_lml(rho_cand, 2).map_or(f64::NEG_INFINITY, |(v, _, _)| v);
        for &(r_pt, v_pt) in &[(c, fc), (d_pt, fd), (rho_cand, lml_cand)] {
            if v_pt.is_finite() && v_pt > best_lml {
                best_lml = v_pt;
                best_rho = r_pt;
            }
        }

        let (_, f_delta, d_vec) = eval_delta_lml(best_rho, 4)?;
        let y_std_delta = target_std_like_gp(&d_vec);

        let sf2_low = (y_std_low * f_low.sf).powi(2);
        let sn2_low = (y_std_low * f_low.sn).powi(2);
        let ell_low = f_low.ell.clone();
        let sf2_delta = (y_std_delta * f_delta.sf).powi(2);
        let sn2_delta = (y_std_delta * f_delta.sn).powi(2);
        let ell_delta = f_delta.ell.clone();

        // Assemble joint (n_low + n_high) Kennedy & O'Hagan (2000) block covariance C
        let n_tot = n_low + n_high;
        let mut c_base = Mat::<f64>::zeros(n_tot, n_tot);
        for i in 0..n_low {
            c_base[(i, i)] = sf2_low + sn2_low;
            for j in 0..i {
                let (kval, _) = matern52_pair(&x_low[i], &x_low[j], &ell_low, sf2_low);
                c_base[(i, j)] = kval;
                c_base[(j, i)] = kval;
            }
        }
        for i in 0..n_low {
            for j in 0..n_high {
                let (kval, _) = matern52_pair(&x_low[i], &x_high[j], &ell_low, sf2_low);
                let v = best_rho * kval;
                c_base[(i, n_low + j)] = v;
                c_base[(n_low + j, i)] = v;
            }
        }
        for i in 0..n_high {
            c_base[(n_low + i, n_low + i)] = best_rho * best_rho * sf2_low + sf2_delta + sn2_delta;
            for j in 0..i {
                let (kl, _) = matern52_pair(&x_high[i], &x_high[j], &ell_low, sf2_low);
                let (kd, _) = matern52_pair(&x_high[i], &x_high[j], &ell_delta, sf2_delta);
                let v = best_rho * best_rho * kl + kd;
                c_base[(n_low + i, n_low + j)] = v;
                c_base[(n_low + j, n_low + i)] = v;
            }
        }

        let scale_tot = (best_rho * best_rho * sf2_low + sf2_delta).max(1e-12);
        let mut chosen_llt = None;
        for &jit in &[1e-10f64, 1e-8, 1e-6, 1e-4, 1e-2] {
            let mut c_reg = c_base.clone();
            let add_l = jit * sf2_low.max(1e-12);
            let add_h = jit * scale_tot;
            for i in 0..n_low {
                c_reg[(i, i)] += add_l;
            }
            for i in n_low..n_tot {
                c_reg[(i, i)] += add_h;
            }
            if let Ok(llt) = c_reg.llt(Side::Lower) {
                chosen_llt = Some(llt);
                break;
            }
        }
        let c_llt = chosen_llt.ok_or_else(|| "CoKriging joint covariance factorization failed".to_string())?;
        let l_ref = c_llt.L();
        let mut l_mat = vec![0.0f64; n_tot * n_tot];
        let mut logdet = 0.0f64;
        for j in 0..n_tot {
            let col = &mut l_mat[j * n_tot..j * n_tot + n_tot];
            logdet += 2.0 * l_ref[(j, j)].ln();
            for i in j..n_tot {
                col[i] = l_ref[(i, j)];
            }
        }

        // GLS mean basis H_blk = [[1, 0]; [rho, 1]] -> whitened F_blk = L^-1 H_blk
        let mut f_blk = vec![0.0f64; n_tot * 2];
        for i in 0..n_low {
            f_blk[i] = 1.0;
        }
        for i in n_low..n_tot {
            f_blk[i] = best_rho;
            f_blk[n_tot + i] = 1.0;
        }
        solve_lower(&l_mat, n_tot, &mut f_blk[0..n_tot]);
        solve_lower(&l_mat, n_tot, &mut f_blk[n_tot..2 * n_tot]);

        let r_blk = build_r_from_f(&f_blk, n_tot, 2, 1e-12);
        let mut z_y: Vec<f64> = (0..n_tot)
            .map(|i| if i < n_low { y_low[i] } else { y_high[i - n_low] })
            .collect();
        solve_lower(&l_mat, n_tot, &mut z_y);

        let (beta_blk, alpha_blk, _) =
            solve_gls_and_lml(&l_mat, &f_blk, &r_blk, &z_y, logdet, n_tot, 2);

        // Exact Dubrule (1983) LOO on the n_high HF observations (diagonal-only)
        let bii = dubrule_bii_diag(&l_mat, &f_blk, &r_blk, n_tot, 2, n_low);
        let mut ss_err = 0.0;
        let mut ss_tot = 0.0;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        for k in 0..n_high {
            let row = n_low + k;
            let err = alpha_blk[row] / bii[k];
            ss_err += err * err;
            ss_tot += (y_high[k] - yh_mean).powi(2);
            y_min = y_min.min(y_high[k]);
            y_max = y_max.max(y_high[k]);
        }
        let q2_loo = if ss_tot > 1e-30 {
            1.0 - ss_err / ss_tot
        } else {
            1.0
        };
        let rmse = (ss_err / n_high as f64).sqrt();
        let span = (y_max - y_min).max(target_std_like_gp(y_high)).max(1e-12);
        let nrmse_loo = rmse / span;

        Ok(Self {
            dim: d,
            x_low: x_low.to_vec(),
            x_high: x_high.to_vec(),
            rho: best_rho,
            f_low,
            f_delta,
            sf2_low,
            sn2_low,
            ell_low,
            sf2_delta,
            ell_delta,
            l_mat,
            f_blk,
            r_blk,
            beta_blk,
            alpha_blk,
            q2_loo,
            nrmse_loo,
        })
    }

    /// Evaluates `(mean, std)` of the high-fidelity surrogate `f_H(x)` with Cholesky + QR
    /// non-negative variance.
    pub fn predict(&self, x: &[f64]) -> (f64, f64) {
        let n_low = self.x_low.len();
        let n_high = self.x_high.len();
        let n_tot = n_low + n_high;
        let rho = self.rho;
        let rho2 = rho * rho;
        let sf2_tot = rho2 * self.sf2_low + self.sf2_delta;

        let mut mu = rho * self.beta_blk[0] + self.beta_blk[1];
        let mut w = Vec::with_capacity(n_tot);
        for i in 0..n_low {
            let (k, _) = matern52_pair(x, &self.x_low[i], &self.ell_low, self.sf2_low);
            let c_i = rho * k;
            w.push(c_i);
            mu += c_i * self.alpha_blk[i];
        }
        for i in 0..n_high {
            let (kl, _) = matern52_pair(x, &self.x_high[i], &self.ell_low, self.sf2_low);
            let (kd, _) = matern52_pair(x, &self.x_high[i], &self.ell_delta, self.sf2_delta);
            let c_i = rho2 * kl + kd;
            w.push(c_i);
            mu += c_i * self.alpha_blk[n_low + i];
        }

        solve_lower(&self.l_mat, n_tot, &mut w);
        let w_norm2 = dot(&w, &w);

        let mut t = [
            rho - dot(&self.f_blk[0..n_tot], &w),
            1.0 - dot(&self.f_blk[n_tot..2 * n_tot], &w),
        ];
        solve_upper_t(&self.r_blk, 2, &mut t);
        let t_norm2 = t[0] * t[0] + t[1] * t[1];

        let var = ((sf2_tot - w_norm2).max(0.0) + t_norm2).max(1e-24 * sf2_tot.max(1e-12));
        (mu, var.sqrt())
    }

    /// Evaluates `(mean, std, d_mean_dx, d_std_dx)` of the high-fidelity surrogate in one pass
    /// via `L^T s = w + F_blk q`.
    pub fn predict_with_grad(&self, x: &[f64]) -> (f64, f64, Vec<f64>, Vec<f64>) {
        let d = self.dim;
        let n_low = self.x_low.len();
        let n_high = self.x_high.len();
        let n_tot = n_low + n_high;
        let rho = self.rho;
        let rho2 = rho * rho;
        let sf2_tot = rho2 * self.sf2_low + self.sf2_delta;

        let inv_el2: Vec<f64> = self.ell_low.iter().map(|&e| 1.0 / (e * e)).collect();
        let inv_ed2: Vec<f64> = self.ell_delta.iter().map(|&e| 1.0 / (e * e)).collect();

        let mut mu = rho * self.beta_blk[0] + self.beta_blk[1];
        let mut w = Vec::with_capacity(n_tot);
        let mut dc_dx = vec![0.0f64; n_tot * d];

        for i in 0..n_low {
            let (k, dk) = matern52_pair(x, &self.x_low[i], &self.ell_low, self.sf2_low);
            let c_i = rho * k;
            w.push(c_i);
            mu += c_i * self.alpha_blk[i];
            let xl = &self.x_low[i];
            let coeff = rho * 2.0 * dk;
            for m in 0..d {
                dc_dx[m * n_tot + i] = coeff * (x[m] - xl[m]) * inv_el2[m];
            }
        }
        for i in 0..n_high {
            let (kl, dkl) = matern52_pair(x, &self.x_high[i], &self.ell_low, self.sf2_low);
            let (kd, dkd) = matern52_pair(x, &self.x_high[i], &self.ell_delta, self.sf2_delta);
            let c_i = rho2 * kl + kd;
            let row = n_low + i;
            w.push(c_i);
            mu += c_i * self.alpha_blk[row];
            let xh = &self.x_high[i];
            let c_l = rho2 * 2.0 * dkl;
            let c_d = 2.0 * dkd;
            for m in 0..d {
                let dx = x[m] - xh[m];
                dc_dx[m * n_tot + row] = c_l * dx * inv_el2[m] + c_d * dx * inv_ed2[m];
            }
        }

        solve_lower(&self.l_mat, n_tot, &mut w);
        let w_norm2 = dot(&w, &w);

        let mut t = [
            rho - dot(&self.f_blk[0..n_tot], &w),
            1.0 - dot(&self.f_blk[n_tot..2 * n_tot], &w),
        ];
        solve_upper_t(&self.r_blk, 2, &mut t);
        let t_norm2 = t[0] * t[0] + t[1] * t[1];

        let var_floor = 1e-24 * sf2_tot.max(1e-12);
        let raw_var = (sf2_tot - w_norm2).max(0.0) + t_norm2;
        let var = raw_var.max(var_floor);
        let std = var.sqrt();

        // q = R_blk^-1 t, then L^T s = w + F_blk q (H_blk is constant so dh/dx = 0)
        let mut q = t;
        solve_upper(&self.r_blk, 2, &mut q);
        let mut s = w;
        let f0 = &self.f_blk[0..n_tot];
        let f1 = &self.f_blk[n_tot..2 * n_tot];
        for i in 0..n_tot {
            s[i] += q[0] * f0[i] + q[1] * f1[i];
        }
        solve_lower_t(&self.l_mat, n_tot, &mut s);

        let mut dmu = vec![0.0; d];
        let mut dstd = vec![0.0; d];
        let calc_dstd = raw_var > var_floor && std > 1e-15 * sf2_tot.sqrt().max(1e-12);
        for m in 0..d {
            let dc_col = &dc_dx[m * n_tot..(m + 1) * n_tot];
            dmu[m] = dot(dc_col, &self.alpha_blk);
            if calc_dstd {
                let dvar = -2.0 * dot(dc_col, &s);
                dstd[m] = dvar / (2.0 * std);
            }
        }
        (mu, std, dmu, dstd)
    }

    /// Evaluates exact `(d_mean_dx, d_std_dx)` of the high-fidelity surrogate.
    pub fn predict_grad(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (_, _, dmu, dstd) = self.predict_with_grad(x);
        (dmu, dstd)
    }

    /// Builds [`SurrogateDiagnostics`] from Dubrule (1983) HF leave-one-out metrics.
    pub fn loo_diagnostics(&self, output_name: &str) -> SurrogateDiagnostics {
        let warning = if self.q2_loo < 0.95 {
            Some(format!(
                "Co-Kriging HF LOO Q² = {:.3} < 0.95 for '{}' (n_H = {}, n_L = {}, rho = {:.2})",
                self.q2_loo, output_name, self.x_high.len(), self.x_low.len(), self.rho
            ))
        } else {
            None
        };
        SurrogateDiagnostics {
            output_name: output_name.to_string(),
            kind: SurrogateKind::GpMatern52,
            q2_loo: self.q2_loo,
            nrmse: self.nrmse_loo,
            n_train: self.x_high.len(),
            warning,
        }
    }

    /// Cost-weighted multi-fidelity infill selection returning `(x_next, query_high_fidelity)`
    /// (`true` = high fidelity, `false` = low fidelity).
    pub fn suggest_mf_next(
        &self,
        best_y: f64,
        cost_low: f64,
        cost_high: f64,
        seed: u64,
    ) -> (Vec<f64>, bool) {
        let d = self.dim;
        let c_l = cost_low.max(1e-12);
        let c_h = cost_high.max(1e-12);

        // Determine search box: [0, 1]^d when training samples lie inside unit hypercube,
        // else empirical bounding box across all LF and HF points.
        let mut min_b = vec![f64::INFINITY; d];
        let mut max_b = vec![f64::NEG_INFINITY; d];
        for r in self.x_low.iter().chain(self.x_high.iter()) {
            for j in 0..d {
                min_b[j] = min_b[j].min(r[j]);
                max_b[j] = max_b[j].max(r[j]);
            }
        }
        let all_in_unit = (0..d).all(|j| min_b[j] >= -1e-9 && max_b[j] <= 1.0 + 1e-9);
        let (lo, hi) = if all_in_unit {
            (vec![0.0; d], vec![1.0; d])
        } else {
            for j in 0..d {
                if (max_b[j] - min_b[j]).abs() < 1e-12 {
                    max_b[j] = min_b[j] + 1.0;
                }
            }
            (min_b, max_b)
        };

        let n_pool = (256 * d.min(4)).clamp(256, 1024);
        let mut sb = SobolSeq::new(d, true, seed ^ 0x4d46_424f);
        let mut pool: Vec<Vec<f64>> = sb
            .draw(n_pool)
            .into_iter()
            .map(|u| (0..d).map(|j| lo[j] + u[j] * (hi[j] - lo[j])).collect())
            .collect();

        // Polish top candidates for HF log-EI via L-BFGS-B
        let mut scored_ei: Vec<(usize, f64)> = crate::opt::opt_par_install(|| {
            pool.par_iter()
                .enumerate()
                .map(|(i, pt)| {
                    let (mu, std) = self.predict(pt);
                    (i, log_ei(mu, std, best_y))
                })
                .collect()
        });
        scored_ei.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let lcfg = LbfgsbConfig {
            max_iter: 30,
            m: 6,
            gtol: 1e-6,
            ftol: 1e-10,
            max_evals: 60,
        };
        let top_starts: Vec<Vec<f64>> = scored_ei
            .iter()
            .take(4)
            .map(|&(idx, _)| pool[idx].clone())
            .collect();
        let polished: Vec<LbfgsbResult> = crate::opt::opt_par_install(|| {
            top_starts
                .par_iter()
                .map(|start| {
                    minimize_box_split(
                        start,
                        &lo,
                        &hi,
                        &lcfg,
                        &mut |pt| {
                            let (mu, std) = self.predict(pt);
                            -log_ei(mu, std, best_y)
                        },
                        &mut |pt| {
                            let (mu, std, dmu, dstd) = self.predict_with_grad(pt);
                            let (lei, gei) = log_ei_and_grad(mu, std, &dmu, &dstd, best_y);
                            (-lei, gei.into_iter().map(|g| -g).collect())
                        },
                    )
                })
                .collect()
        });
        for res in polished {
            if res.x.iter().all(|v| v.is_finite()) {
                pool.push(res.x);
            }
        }

        let sn_l = self.sn2_low.sqrt();
        let rho2 = self.rho * self.rho;
        let scored_mf: Vec<(f64, bool, f64, bool)> = crate::opt::opt_par_install(|| {
            pool.par_iter()
                .map(|pt| {
                    let (mu_h, std_h) = self.predict(pt);
                    let (_, std_l) = self.f_low.predict(pt);
                    let lei = log_ei(mu_h, std_h, best_y);
                    let ei_val = if lei > -680.0 { lei.exp() } else { 0.0 };

                    let red_frac = (rho2 * std_l * std_l / (std_h * std_h).max(1e-36)).clamp(0.0, 1.0);
                    let alpha_noise = 1.0 - sn_l / (std_l * std_l + self.sn2_low + 1e-36).sqrt();

                    let dup_hf = self.x_high.iter().any(|xh| euclid_dist(pt, xh) < 1e-8);
                    let dup_lf = self.x_low.iter().any(|xl| euclid_dist(pt, xl) < 1e-8);

                    let mut u_best = f64::NEG_INFINITY;
                    let mut u_hf_flag = true;
                    if ei_val > 0.0 {
                        let u_hf = ei_val / c_h;
                        let u_lf = (ei_val / c_l) * red_frac * alpha_noise;
                        if !dup_hf && u_hf > u_best {
                            u_best = u_hf;
                            u_hf_flag = true;
                        }
                        if !dup_lf && u_lf > u_best {
                            u_best = u_lf;
                            u_hf_flag = false;
                        }
                    }

                    let mut log_best = f64::NEG_INFINITY;
                    let mut log_hf_flag = true;
                    let log_uhf = lei - c_h.ln();
                    let log_ulf = lei - c_l.ln() + (red_frac * alpha_noise).max(1e-18).ln();
                    if !dup_hf && log_uhf > log_best {
                        log_best = log_uhf;
                        log_hf_flag = true;
                    }
                    if !dup_lf && log_ulf > log_best {
                        log_best = log_ulf;
                        log_hf_flag = false;
                    }
                    (u_best, u_hf_flag, log_best, log_hf_flag)
                })
                .collect()
        });

        let mut best_util = f64::NEG_INFINITY;
        let mut best_pt = pool[0].clone();
        let mut best_is_hf = true;

        let mut best_log_fallback = f64::NEG_INFINITY;
        let mut fallback_pt = pool[0].clone();
        let mut fallback_hf = true;

        for (i, &(u_best, u_hf_flag, log_best, log_hf_flag)) in scored_mf.iter().enumerate() {
            if u_best > best_util {
                best_util = u_best;
                best_pt = pool[i].clone();
                best_is_hf = u_hf_flag;
            }
            if log_best > best_log_fallback {
                best_log_fallback = log_best;
                fallback_pt = pool[i].clone();
                fallback_hf = log_hf_flag;
            }
        }

        if best_util > f64::NEG_INFINITY {
            (best_pt, best_is_hf)
        } else {
            (fallback_pt, fallback_hf)
        }
    }
}

// -----------------------------------------------------------------------------------------
// Unified SurrogateModel + Surrogate Screening
// -----------------------------------------------------------------------------------------

/// Target output selector when training a [`SurrogateModel`] from evaluated [`Candidate`]s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurrogateTarget {
    Objective(usize),
    Constraint(usize),
}

/// Unified surrogate abstraction across GP, PCE, RBF, MLP-PINN, and Multi-Fidelity Co-Kriging.
#[derive(Clone, Debug)]
pub enum SurrogateModel {
    Gp(GaussianProcess),
    Pce(Pce),
    Rbf(RbfSurrogate),
    Pinn(MlpPinn),
    CoKriging(CoKriging),
}

impl SurrogateModel {
    /// Fits a [`SurrogateModel`] on `[0, 1]^d` normalized inputs `x_unit` and targets `y`.
    pub fn fit_unit(
        kind: SurrogateKind,
        x_unit: &[Vec<f64>],
        y: &[f64],
        cfg: &SurrogateConfig,
        seed: u64,
    ) -> Result<Self, String> {
        match kind {
            SurrogateKind::GpMatern52 => {
                Ok(Self::Gp(GaussianProcess::fit(x_unit, y, MeanKind::Universal, 4, seed)?))
            }
            SurrogateKind::ExternalOnnx => Err(
                "SurrogateKind::ExternalOnnx is not supported (no ONNX runtime linked); select GpMatern52, Pce, Rbf, or MlpPinn"
                    .into(),
            ),
            SurrogateKind::Pce => {
                Ok(Self::Pce(Pce::fit_unit(x_unit, y, cfg.pce_degree.max(1), 1.0)?))
            }
            SurrogateKind::Rbf => {
                let tps = RbfSurrogate::fit(x_unit, y, RbfKernel::ThinPlateSpline);
                let gau = RbfSurrogate::fit(x_unit, y, RbfKernel::Gaussian);
                match (tps, gau) {
                    (Ok(t), Ok(g)) => Ok(Self::Rbf(if g.q2_loo > t.q2_loo { g } else { t })),
                    (Ok(t), Err(_)) => Ok(Self::Rbf(t)),
                    (Err(_), Ok(g)) => Ok(Self::Rbf(g)),
                    (Err(e), Err(_)) => Err(e),
                }
            }
            SurrogateKind::MlpPinn => {
                let pcfg = PinnConfig {
                    lambda_pde: cfg.pinn_pde_weight,
                    lambda_bc: cfg.pinn_bc_weight,
                    seed,
                    ..PinnConfig::default()
                };
                let mut pinn = MlpPinn::fit_data(x_unit, y, &pcfg)?;
                pinn.set_inference_backend(cfg.inference_backend);
                Ok(Self::Pinn(pinn))
            }
        }
    }

    /// Fits a [`SurrogateModel`] from evaluated [`Candidate`]s encoded into `[0, 1]^d` via `codec`.
    pub fn fit_from_candidates(
        kind: SurrogateKind,
        candidates: &[Candidate],
        codec: &DomainCodec,
        target: SurrogateTarget,
        cfg: &SurrogateConfig,
        seed: u64,
    ) -> Result<Self, String> {
        let mut x_unit = Vec::new();
        let mut y = Vec::new();
        for c in candidates {
            if !matches!(c.status, EvalStatus::Ok) {
                continue;
            }
            let val = match target {
                SurrogateTarget::Objective(idx) => c.objectives.get(idx).copied(),
                SurrogateTarget::Constraint(idx) => c.constraints.get(idx).copied(),
            };
            if let Some(v) = val
                && v.is_finite()
            {
                x_unit.push(codec.encode(&c.params));
                y.push(v);
            }
        }
        if x_unit.len() < 2 {
            return Err("SurrogateModel::fit_from_candidates requires >= 2 valid samples".into());
        }
        Self::fit_unit(kind, &x_unit, &y, cfg, seed)
    }

    /// Predicts `(mean, std)` at point `x`. Deterministic surrogates return `std = 0.0`.
    pub fn predict(&self, x: &[f64]) -> (f64, f64) {
        match self {
            Self::Gp(gp) => gp.predict(x),
            Self::Pce(pce) => (pce.predict(x), 0.0),
            Self::Rbf(rbf) => (rbf.predict(x), 0.0),
            Self::Pinn(pinn) => (pinn.predict(x), 0.0),
            Self::CoKriging(ck) => ck.predict(x),
        }
    }

    /// Predicts `(mean, std)` for a batch of input points `xs`.
    ///
    /// For [`SurrogateModel::Pinn`], dispatches through the compiled NPU / ONNX Runtime /
    /// `faer::Mat` batched inference handle; other surrogate families evaluate in parallel
    /// via `rayon` for batches of 32 or more points.
    pub fn predict_batch(&self, xs: &[Vec<f64>]) -> Vec<(f64, f64)> {
        if xs.is_empty() {
            return Vec::new();
        }
        match self {
            Self::Pinn(pinn) => {
                let compiled = pinn.compiled_inference();
                let ys = compiled
                    .predict_batch(xs)
                    .unwrap_or_else(|_| pinn.predict_batch(xs));
                ys.into_iter().map(|y| (y, 0.0)).collect()
            }
            _ => {
                if xs.len() >= 32 {
                    crate::opt::opt_par_install(|| {
                        xs.par_iter().map(|x| self.predict(x)).collect()
                    })
                } else {
                    xs.iter().map(|x| self.predict(x)).collect()
                }
            }
        }
    }

    /// Evaluates `(mean, d_mean_dx)` at point `x` in a single pass where supported.
    pub fn predict_with_grad(&self, x: &[f64]) -> (f64, Vec<f64>) {
        match self {
            Self::Gp(gp) => {
                let (mu, _, g, _) = gp.predict_with_grad(x);
                (mu, g)
            }
            Self::Rbf(rbf) => rbf.predict_with_grad(x),
            Self::Pinn(pinn) => {
                let (mu, g, _) = pinn.predict_derivs(x);
                (mu, g)
            }
            Self::CoKriging(ck) => {
                let (mu, _, g, _) = ck.predict_with_grad(x);
                (mu, g)
            }
            Self::Pce(pce) => (pce.predict(x), Self::pce_grad_fd(pce, x)),
        }
    }

    fn pce_grad_fd(pce: &Pce, x: &[f64]) -> Vec<f64> {
        let d = pce.dim;
        let eps = 1e-6;
        let mut work = x.to_vec();
        let mut grad = vec![0.0; d];
        for j in 0..d {
            let orig = work[j];
            work[j] = orig + eps;
            let fp = pce.predict(&work);
            work[j] = orig - eps;
            let fm = pce.predict(&work);
            work[j] = orig;
            grad[j] = (fp - fm) / (2.0 * eps);
        }
        grad
    }

    /// Evaluates spatial gradient `d_mean / dx` at point `x`.
    pub fn predict_grad(&self, x: &[f64]) -> Vec<f64> {
        match self {
            Self::Gp(gp) => gp.predict_grad(x).0,
            Self::Rbf(rbf) => rbf.predict_grad(x),
            Self::Pinn(pinn) => pinn.predict_grad(x),
            Self::CoKriging(ck) => ck.predict_grad(x).0,
            Self::Pce(pce) => Self::pce_grad_fd(pce, x),
        }
    }

    /// Returns validation [`SurrogateDiagnostics`] for `output_name`.
    pub fn diagnostics(&self, output_name: &str) -> SurrogateDiagnostics {
        match self {
            Self::Gp(gp) => gp.loo_diagnostics(output_name),
            Self::Pce(pce) => pce.loo_diagnostics(output_name),
            Self::Rbf(rbf) => rbf.loo_diagnostics(output_name),
            Self::Pinn(pinn) => pinn.loo_diagnostics(output_name),
            Self::CoKriging(ck) => ck.loo_diagnostics(output_name),
        }
    }
}

/// Screens `n_candidates` Sobol QMC samples on fitted objective and constraint surrogates,
/// polishes with L-BFGS-B (single objective) or NSGA-II (multi-objective), and returns `top_k`
/// diverse [`Candidate`]s marked `verified: false` with `pred_std` populated.
pub fn screen_surrogate(
    codec: &DomainCodec,
    obj_surrogates: &[SurrogateModel],
    con_surrogates: &[SurrogateModel],
    objectives: &[Objective],
    constraints: &[Constraint],
    n_candidates: usize,
    top_k: usize,
    seed: u64,
) -> Vec<Candidate> {
    let d = codec.dim();
    if d == 0 || obj_surrogates.is_empty() || objectives.is_empty() || top_k == 0 {
        return Vec::new();
    }
    let k_obj = obj_surrogates.len().min(objectives.len());
    let k_con = con_surrogates.len().min(constraints.len());

    let n_qmc = n_candidates.max(top_k).max(64);
    let mut sb = SobolSeq::new(d, true, seed ^ 0x5343_524e);
    let pool_u = sb.draw(n_qmc);

    let eval_point = |u: &[f64]| -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut raw_objs = Vec::with_capacity(k_obj);
        let mut min_objs = Vec::with_capacity(k_obj);
        let mut stds = Vec::with_capacity(k_obj);
        for m in 0..k_obj {
            let (mu, std) = obj_surrogates[m].predict(u);
            raw_objs.push(mu);
            min_objs.push(objective_to_min(objectives[m].goal, mu));
            stds.push(std.max(0.0));
        }
        let mut cons = Vec::with_capacity(k_con);
        for m in 0..k_con {
            cons.push(con_surrogates[m].predict(u).0);
        }
        (raw_objs, min_objs, cons, stds)
    };

    struct ScreenRec {
        u: Vec<f64>,
        raw_objs: Vec<f64>,
        min_objs: Vec<f64>,
        cons: Vec<f64>,
        stds: Vec<f64>,
        feasible: bool,
        max_viol: f64,
        scalar: f64,
    }

    let make_rec = |u: Vec<f64>,
                    raw_objs: Vec<f64>,
                    min_objs: Vec<f64>,
                    cons: Vec<f64>,
                    stds: Vec<f64>|
     -> Option<ScreenRec> {
        if raw_objs.iter().any(|v| !v.is_finite()) || cons.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let max_viol = cons.iter().fold(0.0f64, |acc, &g| acc.max(g));
        let feasible = max_viol <= 0.0;
        let scalar: f64 = objectives[..k_obj]
            .iter()
            .zip(min_objs.iter())
            .map(|(o, &m)| o.weight * m)
            .sum();
        Some(ScreenRec {
            u,
            raw_objs,
            min_objs,
            cons,
            stds,
            feasible,
            max_viol,
            scalar,
        })
    };

    let build_rec = |u: Vec<f64>| -> Option<ScreenRec> {
        let (raw_objs, min_objs, cons, stds) = eval_point(&u);
        make_rec(u, raw_objs, min_objs, cons, stds)
    };

    let eval_batch = |pts: &[Vec<f64>]| -> Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
        let n = pts.len();
        let obj_preds: Vec<Vec<(f64, f64)>> = (0..k_obj)
            .map(|m| obj_surrogates[m].predict_batch(pts))
            .collect();
        let con_preds: Vec<Vec<(f64, f64)>> = (0..k_con)
            .map(|m| con_surrogates[m].predict_batch(pts))
            .collect();
        (0..n)
            .map(|i| {
                let mut raw_objs = Vec::with_capacity(k_obj);
                let mut min_objs = Vec::with_capacity(k_obj);
                let mut stds = Vec::with_capacity(k_obj);
                for m in 0..k_obj {
                    let (mu, std) = obj_preds[m][i];
                    raw_objs.push(mu);
                    min_objs.push(objective_to_min(objectives[m].goal, mu));
                    stds.push(std.max(0.0));
                }
                let mut cons = Vec::with_capacity(k_con);
                for m in 0..k_con {
                    cons.push(con_preds[m][i].0);
                }
                (raw_objs, min_objs, cons, stds)
            })
            .collect()
    };

    // Batched evaluation pass over the initial QMC pool (leverages NPU/ORT or faer GEMM for PINNs)
    let qmc_evals = eval_batch(&pool_u);
    let mut recs: Vec<ScreenRec> = pool_u
        .into_iter()
        .zip(qmc_evals)
        .filter_map(|(u, (raw_objs, min_objs, cons, stds))| {
            make_rec(u, raw_objs, min_objs, cons, stds)
        })
        .collect();

    if k_obj == 1 {
        let mut order: Vec<usize> = (0..recs.len()).collect();
        order.sort_by(|&a, &b| {
            recs[b]
                .feasible
                .cmp(&recs[a].feasible)
                .then_with(|| recs[a].max_viol.total_cmp(&recs[b].max_viol))
                .then_with(|| recs[a].scalar.total_cmp(&recs[b].scalar))
                .then_with(|| a.cmp(&b))
        });

        let lo = vec![0.0; d];
        let hi = vec![1.0; d];
        let cfg = LbfgsbConfig {
            max_iter: 40,
            m: 8,
            gtol: 1e-6,
            ftol: 1e-10,
            max_evals: 80,
        };
        let obj0 = &objectives[0];
        let surr0 = &obj_surrogates[0];
        let map_scalar_val = |raw: f64| -> f64 {
            match obj0.goal {
                OptGoal::Minimize => obj0.weight * raw,
                OptGoal::Maximize => -obj0.weight * raw,
                OptGoal::Target(t) => {
                    let diff = raw - t;
                    let eps = 1e-12;
                    obj0.weight * ((diff * diff + eps * eps).sqrt() - eps)
                }
            }
        };
        let map_scalar_val_grad = |raw: f64, g_raw: Vec<f64>| -> (f64, Vec<f64>) {
            match obj0.goal {
                OptGoal::Minimize => (
                    obj0.weight * raw,
                    g_raw.into_iter().map(|v| obj0.weight * v).collect(),
                ),
                OptGoal::Maximize => (
                    -obj0.weight * raw,
                    g_raw.into_iter().map(|v| -obj0.weight * v).collect(),
                ),
                OptGoal::Target(t) => {
                    let diff = raw - t;
                    let eps = 1e-12;
                    let norm = (diff * diff + eps * eps).sqrt();
                    let s = obj0.weight * (norm - eps);
                    let fac = obj0.weight * diff / norm;
                    (s, g_raw.into_iter().map(|v| fac * v).collect())
                }
            }
        };

        let starts: Vec<Vec<f64>> = order.iter().take(6).map(|&i| recs[i].u.clone()).collect();
        let polished_recs: Vec<Option<ScreenRec>> = crate::opt::opt_par_install(|| {
            starts
                .par_iter()
                .map(|start| {
                    let x_opt = if k_con == 0 {
                        minimize_box_split(
                            start,
                            &lo,
                            &hi,
                            &cfg,
                            &mut |u| map_scalar_val(surr0.predict(u).0),
                            &mut |u| {
                                let (raw, g_raw) = surr0.predict_with_grad(u);
                                map_scalar_val_grad(raw, g_raw)
                            },
                        )
                        .x
                    } else {
                        slsqp_penalty(start, &lo, &hi, 4, &cfg, &mut |u| {
                            let (raw, g_raw) = surr0.predict_with_grad(u);
                            let (fv, gf) = map_scalar_val_grad(raw, g_raw);
                            let mut gv = Vec::with_capacity(k_con);
                            let mut jg = Vec::with_capacity(k_con);
                            for cs in &con_surrogates[..k_con] {
                                let (g_val, j_row) = cs.predict_with_grad(u);
                                gv.push(g_val);
                                jg.push(j_row);
                            }
                            (fv, gf, gv, jg)
                        })
                        .0
                    };
                    if x_opt.iter().all(|v| v.is_finite()) {
                        build_rec(x_opt)
                    } else {
                        None
                    }
                })
                .collect()
        });
        for rec in polished_recs.into_iter().flatten() {
            recs.push(rec);
        }
    } else {
        let pop_size = (6 * d).clamp(24, 64);
        let mut solver = Nsga2Solver::new(d, pop_size, seed ^ 0x4e53_4741);
        for _ in 0..20 {
            let batch = solver.ask();
            let batch_evals = eval_batch(&batch);
            let mut objs = Vec::with_capacity(batch.len());
            let mut cons = Vec::with_capacity(batch.len());
            for (u, (raw_objs, min_objs, con_v, stds)) in batch.into_iter().zip(batch_evals) {
                let rec = make_rec(u, raw_objs, min_objs.clone(), con_v.clone(), stds);
                objs.push(min_objs);
                cons.push(con_v);
                if let Some(r) = rec {
                    recs.push(r);
                }
            }
            solver.tell(objs, cons);
        }
    }

    if recs.is_empty() {
        return Vec::new();
    }

    let ranked_order: Vec<usize> = if k_obj == 1 {
        let mut order: Vec<usize> = (0..recs.len()).collect();
        order.sort_by(|&a, &b| {
            recs[b]
                .feasible
                .cmp(&recs[a].feasible)
                .then_with(|| recs[a].max_viol.total_cmp(&recs[b].max_viol))
                .then_with(|| recs[a].scalar.total_cmp(&recs[b].scalar))
                .then_with(|| a.cmp(&b))
        });
        order
    } else {
        let mut inds: Vec<Individual> = recs
            .iter()
            .map(|r| Individual::new(r.u.clone(), r.min_objs.clone(), r.cons.clone()))
            .collect();
        let fronts = fast_nondominated_sort(&mut inds);
        let mut order = Vec::with_capacity(recs.len());
        for front in fronts {
            assign_crowding_distance(&mut inds, &front);
            let mut sorted_f = front;
            sorted_f.sort_by(|&a, &b| {
                inds[b]
                    .crowding
                    .total_cmp(&inds[a].crowding)
                    .then_with(|| a.cmp(&b))
            });
            order.extend(sorted_f);
        }
        order
    };

    // Select diverse top_k from top-ranked pool
    let keep = top_k.min(ranked_order.len());
    let mut selected: Vec<usize> = Vec::with_capacity(keep);
    selected.push(ranked_order[0]);
    let candidate_window = ranked_order.len().min((keep * 12).max(48));

    while selected.len() < keep {
        let mut best_pick = None;
        let mut best_score = f64::NEG_INFINITY;
        for (rank_pos, &idx) in ranked_order[..candidate_window].iter().enumerate() {
            if selected.contains(&idx) {
                continue;
            }
            let min_dist = selected
                .iter()
                .map(|&s| euclid_dist(&recs[idx].u, &recs[s].u))
                .fold(f64::INFINITY, f64::min);
            if min_dist < 1e-6 {
                continue;
            }
            // Balance rank quality with spatial diversity
            let score = min_dist / (1.0 + 0.15 * rank_pos as f64);
            if score > best_score {
                best_score = score;
                best_pick = Some(idx);
            }
        }
        if let Some(pick) = best_pick {
            selected.push(pick);
        } else {
            for &idx in &ranked_order {
                if !selected.contains(&idx) {
                    selected.push(idx);
                    break;
                }
            }
        }
    }

    selected
        .into_iter()
        .enumerate()
        .map(|(id, idx)| {
            let r = &recs[idx];
            Candidate {
                id,
                params: codec.decode(&r.u),
                objectives: r.raw_objs.clone(),
                constraints: r.cons.clone(),
                feasible: r.feasible,
                max_violation: r.max_viol,
                status: EvalStatus::Ok,
                verified: false,
                wall_time: 0.0,
                pred_std: r.stds.clone(),
            }
        })
        .collect()
}

//! Matérn-5/2 ARD Gaussian Process regressor with Ordinary/Universal GLS mean, analytical
//! log marginal likelihood & gradients, multi-start L-BFGS-B MLE, prediction gradients,
//! and exact closed-form Dubrule leave-one-out diagnostics.

use crate::opt::lbfgsb::{minimize_box_split, LbfgsbConfig, LbfgsbResult};
use crate::opt::schema::{SurrogateDiagnostics, SurrogateKind};
use faer::linalg::solvers::Solve;
use faer::{Mat, Side};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::f64::consts::TAU;

const SQRT_5: f64 = 2.236_067_977_499_79;

/// Prior mean trend type for the Gaussian Process.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MeanKind {
    Ordinary,
    #[default]
    Universal,
}

/// Fitted Matérn-5/2 ARD Gaussian Process model operating on normalized coordinates (typically `[0, 1]^d`).
#[derive(Clone, Debug)]
pub struct GaussianProcess {
    pub dim: usize,
    pub mean_kind: MeanKind,
    x_train: Vec<Vec<f64>>,
    y_raw: Vec<f64>,
    y_mean: f64,
    y_std: f64,
    pub ell: Vec<f64>,
    pub sf: f64,
    pub sn: f64,
    pub jitter: f64,
    beta: Vec<f64>,
    alpha: Vec<f64>,
    h_mat: Mat<f64>,
    /// Lower-triangular Cholesky factor `L` of `K_y = L L^T` (`n x n`, column-major).
    l_mat: Vec<f64>,
    /// Whitened mean basis `F = L^-1 H` (`n x p`, column-major).
    f_mat: Vec<f64>,
    /// Upper-triangular QR factor `R` satisfying `R^T R = F^T F + 1e-10 I_p` (`p x p`, column-major).
    r_mat: Vec<f64>,
    /// Whitened target vector `z_y = L^-1 y_norm` (`n`).
    z_y: Vec<f64>,
    pub lml: f64,
    pub q2_loo: f64,
    pub nrmse_loo: f64,
}

#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Solves `L x = b` in place for lower-triangular `n x n` `l_col` (column-major, stride-1).
pub(crate) fn solve_lower(l_col: &[f64], n: usize, rhs: &mut [f64]) {
    for j in 0..n {
        let col = &l_col[j * n..j * n + n];
        let xj = rhs[j] / col[j];
        rhs[j] = xj;
        for i in (j + 1)..n {
            rhs[i] -= col[i] * xj;
        }
    }
}

/// Solves `L^T x = b` in place for lower-triangular `n x n` `l_col` (column-major, stride-1).
pub(crate) fn solve_lower_t(l_col: &[f64], n: usize, rhs: &mut [f64]) {
    for j in (0..n).rev() {
        let col = &l_col[j * n..j * n + n];
        let mut sum = rhs[j];
        for i in (j + 1)..n {
            sum -= col[i] * rhs[i];
        }
        rhs[j] = sum / col[j];
    }
}

/// Solves `R x = b` in place for upper-triangular `p x p` `r_col` (column-major, stride-1).
pub(crate) fn solve_upper(r_col: &[f64], p: usize, rhs: &mut [f64]) {
    for j in (0..p).rev() {
        let col = &r_col[j * p..j * p + j + 1];
        let xj = rhs[j] / col[j];
        rhs[j] = xj;
        for i in 0..j {
            rhs[i] -= col[i] * xj;
        }
    }
}

/// Solves `R^T x = b` in place for upper-triangular `p x p` `r_col` (column-major, stride-1).
pub(crate) fn solve_upper_t(r_col: &[f64], p: usize, rhs: &mut [f64]) {
    for i in 0..p {
        let col = &r_col[i * p..i * p + i + 1];
        let mut sum = rhs[i];
        for j in 0..i {
            sum -= col[j] * rhs[j];
        }
        rhs[i] = sum / col[i];
    }
}

/// Computes upper-triangular `R` (`p x p`, column-major) from an `m x p` (`m >= p`) column-major
/// matrix `a` via in-place Householder reflections with scaling to prevent overflow/underflow.
pub(crate) fn qr_upper_r(a: &mut [f64], m: usize, p: usize) -> Vec<f64> {
    for k in 0..p {
        let col_k = k * m;
        let mut max_abs = 0.0f64;
        for i in k..m {
            max_abs = max_abs.max(a[col_k + i].abs());
        }
        if max_abs == 0.0 {
            continue;
        }
        let inv_m = 1.0 / max_abs;
        let mut tail_s_sq = 0.0f64;
        for i in (k + 1)..m {
            let s = a[col_k + i] * inv_m;
            tail_s_sq += s * s;
        }
        let x0_s = a[col_k + k] * inv_m;
        let norm_s = (x0_s * x0_s + tail_s_sq).sqrt();
        let alpha_s = if x0_s >= 0.0 { -norm_s } else { norm_s };
        let v0_s = x0_s - alpha_s;
        let v_norm_sq = v0_s * v0_s + tail_s_sq;
        if v_norm_sq == 0.0 {
            continue;
        }
        let two_over_v2 = 2.0 / v_norm_sq;
        a[col_k + k] = alpha_s * max_abs;

        for c in (k + 1)..p {
            let col_c = c * m;
            let mut dot_s = v0_s * a[col_c + k];
            for i in (k + 1)..m {
                dot_s += (a[col_k + i] * inv_m) * a[col_c + i];
            }
            let scale = two_over_v2 * dot_s;
            a[col_c + k] -= scale * v0_s;
            for i in (k + 1)..m {
                a[col_c + i] -= scale * (a[col_k + i] * inv_m);
            }
        }
    }

    let mut r = vec![0.0f64; p * p];
    for c in 0..p {
        for row in 0..=c {
            r[c * p + row] = a[c * m + row];
        }
    }
    for row in 0..p {
        if r[row * p + row] < 0.0 {
            for c in row..p {
                r[c * p + row] = -r[c * p + row];
            }
        }
    }
    r
}

/// Builds `F = L^-1 H` (`n x p`, column-major) from `H` (`Mat<f64>`) and Cholesky `L`.
fn build_f_from_h(l_mat: &[f64], h_mat: &Mat<f64>, n: usize, p: usize) -> Vec<f64> {
    let mut f_mat = vec![0.0f64; n * p];
    for c in 0..p {
        let col = &mut f_mat[c * n..c * n + n];
        for i in 0..n {
            col[i] = h_mat[(i, c)];
        }
        solve_lower(l_mat, n, col);
    }
    f_mat
}

/// Forms `R` (`p x p`) such that `R^T R = F^T F + reg I_p` via `(n + p) x p` Householder QR.
pub(crate) fn build_r_from_f(f_mat: &[f64], n: usize, p: usize, reg: f64) -> Vec<f64> {
    let m = n + p;
    let mut aug = vec![0.0f64; m * p];
    let sqrt_reg = reg.sqrt();
    for c in 0..p {
        aug[c * m..c * m + n].copy_from_slice(&f_mat[c * n..c * n + n]);
        aug[c * m + n + c] = sqrt_reg;
    }
    qr_upper_r(&mut aug, m, p)
}

/// Solves GLS mean `beta`, dual coefficients `alpha = K_y^-1 (y - H beta)`, and `lml`
/// from Cholesky/QR factors `(L, F = L^-1 H, R, z_y = L^-1 y)` in `O(n^2)`.
pub(crate) fn solve_gls_and_lml(
    l_mat: &[f64],
    f_mat: &[f64],
    r_mat: &[f64],
    z_y: &[f64],
    logdet: f64,
    n: usize,
    p: usize,
) -> (Vec<f64>, Vec<f64>, f64) {
    let mut beta = vec![0.0f64; p];
    for c in 0..p {
        beta[c] = dot(&f_mat[c * n..c * n + n], z_y);
    }
    solve_upper_t(r_mat, p, &mut beta);
    solve_upper(r_mat, p, &mut beta);

    let mut z_resid = z_y.to_vec();
    for c in 0..p {
        let bc = beta[c];
        let f_col = &f_mat[c * n..c * n + n];
        for i in 0..n {
            z_resid[i] -= bc * f_col[i];
        }
    }
    let quad = dot(&z_resid, &z_resid);
    let mut alpha = z_resid;
    solve_lower_t(l_mat, n, &mut alpha);
    let lml = -0.5 * quad - 0.5 * logdet - 0.5 * (n as f64) * TAU.ln();
    (beta, alpha, lml)
}

/// Computes diagonal entries `B_{ii} = (K^-1)_{ii} - (K^-1 H G^-1 H^T K^-1)_{ii}` for
/// rows `row_start..n` without allocating an `n x n` intermediate matrix.
/// Uses `(K^-1)_{ii} = ||L^-1 e_i||^2` and `middle_{ii} = sum_r Z[(r, i)]^2` with `R^T Z = (L^-T F)^T`.
pub(crate) fn dubrule_bii_diag(
    l_mat: &[f64],
    f_mat: &[f64],
    r_mat: &[f64],
    n: usize,
    p: usize,
    row_start: usize,
) -> Vec<f64> {
    let m_rows = n - row_start;
    let mut k_inv_diag = vec![0.0f64; m_rows];
    let mut inv_col = vec![0.0f64; n];
    for (idx, i) in (row_start..n).enumerate() {
        inv_col[i..n].fill(0.0);
        inv_col[i] = 1.0;
        for j in i..n {
            let col_j = &l_mat[j * n..j * n + n];
            let xj = inv_col[j] / col_j[j];
            inv_col[j] = xj;
            for r in (j + 1)..n {
                inv_col[r] -= col_j[r] * xj;
            }
        }
        k_inv_diag[idx] = dot(&inv_col[i..n], &inv_col[i..n]);
    }

    // U = L^-T F (n x p, column-major)
    let mut u_mat = f_mat.to_vec();
    for c in 0..p {
        solve_lower_t(l_mat, n, &mut u_mat[c * n..c * n + n]);
    }

    let mut bii = Vec::with_capacity(m_rows);
    let mut z_col = vec![0.0f64; p];
    for (idx, i) in (row_start..n).enumerate() {
        for r in 0..p {
            z_col[r] = u_mat[r * n + i];
        }
        solve_upper_t(r_mat, p, &mut z_col);
        let middle_ii = dot(&z_col, &z_col);
        bii.push((k_inv_diag[idx] - middle_ii).max(1e-14));
    }
    bii
}

#[inline]
fn matern52_pair(a: &[f64], b: &[f64], ell: &[f64], sf2: f64) -> (f64, f64, f64) {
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
    (k_val, dk_dr2, r2)
}

fn build_basis(x: &[Vec<f64>], d: usize, kind: MeanKind) -> Mat<f64> {
    let n = x.len();
    match kind {
        MeanKind::Universal if n >= d + 4 => Mat::<f64>::from_fn(n, d + 1, |i, j| {
            if j == 0 {
                1.0
            } else {
                x[i][j - 1]
            }
        }),
        _ => Mat::<f64>::from_fn(n, 1, |_, _| 1.0),
    }
}

struct FactorCache {
    lml: f64,
    beta: Vec<f64>,
    alpha: Vec<f64>,
    l_mat: Vec<f64>,
    f_mat: Vec<f64>,
    r_mat: Vec<f64>,
    z_y: Vec<f64>,
    jitter: f64,
}

fn evaluate_lml(
    x: &[Vec<f64>],
    y_norm: &[f64],
    h_mat: &Mat<f64>,
    theta: &[f64],
    compute_grad: bool,
) -> Result<(FactorCache, Vec<f64>), String> {
    let n = x.len();
    let d = x[0].len();
    let p = h_mat.ncols();
    let ell: Vec<f64> = theta[..d].iter().map(|&t| t.exp()).collect();
    let sf = theta[d].exp();
    let sf2 = sf * sf;
    let sn = theta[d + 1].exp();
    let sn2 = sn * sn;

    let mut k_base = Mat::<f64>::zeros(n, n);
    let mut dk_dr2_packed = if compute_grad {
        Vec::with_capacity(n * n.saturating_sub(1) / 2)
    } else {
        Vec::new()
    };
    for i in 0..n {
        k_base[(i, i)] = sf2;
        for j in 0..i {
            let (kval, dk_dr2, _) = matern52_pair(&x[i], &x[j], &ell, sf2);
            k_base[(i, j)] = kval;
            k_base[(j, i)] = kval;
            if compute_grad {
                dk_dr2_packed.push(dk_dr2);
            }
        }
    }

    let mut chosen = None;
    for &jit in &[1e-10f64, 1e-8, 1e-6, 1e-4] {
        let mut ky = k_base.clone();
        for i in 0..n {
            ky[(i, i)] += sn2 + jit;
        }
        if let Ok(llt) = ky.llt(Side::Lower) {
            chosen = Some((llt, jit));
            break;
        }
    }
    let (llt, jitter) =
        chosen.ok_or_else(|| "GP Cholesky factorization failed even at jitter 1e-4".to_string())?;

    let l_ref = llt.L();
    let mut l_mat = vec![0.0f64; n * n];
    let mut logdet = 0.0f64;
    for j in 0..n {
        let col = &mut l_mat[j * n..j * n + n];
        logdet += 2.0 * l_ref[(j, j)].ln();
        for i in j..n {
            col[i] = l_ref[(i, j)];
        }
    }

    let f_mat = build_f_from_h(&l_mat, h_mat, n, p);
    let r_mat = build_r_from_f(&f_mat, n, p, 1e-10);
    let mut z_y = y_norm.to_vec();
    solve_lower(&l_mat, n, &mut z_y);

    let (beta, alpha, lml) = solve_gls_and_lml(&l_mat, &f_mat, &r_mat, &z_y, logdet, n, p);

    let mut grad = vec![0.0f64; d + 2];
    if compute_grad {
        let eye_n = Mat::<f64>::from_fn(n, n, |i, j| if i == j { 1.0 } else { 0.0 });
        let ky_inv = llt.solve(&eye_n);
        // W = alpha * alpha^T - Ky^{-1}
        // dLML / dtheta = 0.5 * sum_{i,j} W_{ij} * (dKy / dtheta)_{ij}
        let mut tr_w = 0.0f64;
        let mut idx = 0usize;
        for i in 0..n {
            let wii = alpha[i] * alpha[i] - ky_inv[(i, i)];
            tr_w += wii;
            grad[d] += 0.5 * wii * (2.0 * sf2);
            for j in 0..i {
                let wij = alpha[i] * alpha[j] - ky_inv[(i, j)];
                let kval = k_base[(i, j)];
                let dk_dr2 = dk_dr2_packed[idx];
                idx += 1;
                // Upper + lower triangle symmetry contributes factor 2:
                grad[d] += wij * (2.0 * kval);
                for m in 0..d {
                    let s = (x[i][m] - x[j][m]) / ell[m];
                    let dk_dlogell = -2.0 * dk_dr2 * s * s;
                    grad[m] += wij * dk_dlogell;
                }
            }
        }
        grad[d + 1] = sn2 * tr_w;
    }

    Ok((
        FactorCache {
            lml,
            beta,
            alpha,
            l_mat,
            f_mat,
            r_mat,
            z_y,
            jitter,
        },
        grad,
    ))
}

impl GaussianProcess {
    /// Returns the fitted log-hyperparameters `[ln(ell_0), ..., ln(ell_{d-1}), ln(sf), ln(sn)]`
    /// suitable for warm-starting [`Self::fit_warm`].
    pub fn theta(&self) -> Vec<f64> {
        let mut th = Vec::with_capacity(self.dim + 2);
        for &e in &self.ell {
            th.push(e.max(1e-12).ln());
        }
        th.push(self.sf.max(1e-12).ln());
        th.push(self.sn.max(1e-12).ln());
        th
    }

    /// Fits a Matérn-5/2 ARD GP on normalized design points `x` and targets `y` using
    /// multi-start L-BFGS-B marginal likelihood optimization.
    pub fn fit(
        x: &[Vec<f64>],
        y: &[f64],
        mean_kind: MeanKind,
        n_restarts: usize,
        seed: u64,
    ) -> Result<Self, String> {
        Self::fit_warm(x, y, mean_kind, n_restarts, seed, None)
    }

    /// Fits a Matérn-5/2 ARD GP with an optional warm-start log-hyperparameter vector
    /// `[ln(ell_0..d), ln(sf), ln(sn)]`.
    pub fn fit_warm(
        x: &[Vec<f64>],
        y: &[f64],
        mean_kind: MeanKind,
        n_restarts: usize,
        seed: u64,
        warm_theta: Option<&[f64]>,
    ) -> Result<Self, String> {
        if x.is_empty() || x.len() != y.len() {
            return Err("GP fit requires non-empty matching X and y".into());
        }
        let n = x.len();
        let d = x[0].len();
        if d == 0 {
            return Err("GP fit requires dimension >= 1".into());
        }
        if x.iter().any(|row| row.len() != d || row.iter().any(|v| !v.is_finite()))
            || y.iter().any(|v| !v.is_finite())
        {
            return Err("GP fit received non-finite or mismatched input rows".into());
        }

        let y_mean = y.iter().sum::<f64>() / n as f64;
        let var = if n > 1 {
            y.iter().map(|&v| (v - y_mean).powi(2)).sum::<f64>() / n as f64
        } else {
            0.0
        };
        let y_std_raw = var.sqrt();
        let eff_kind = if matches!(mean_kind, MeanKind::Universal) && n >= d + 4 {
            MeanKind::Universal
        } else {
            MeanKind::Ordinary
        };
        let h_mat = build_basis(x, d, eff_kind);

        // Degenerate constant target safeguard with consistent Cholesky/QR factors
        if n == 1 || y_std_raw <= 1e-15 {
            let p = h_mat.ncols();
            let scale = y_mean.abs().max(1e-12);
            let ell = vec![0.5; d];
            let sf = 1e-9;
            let sn = 1e-9;
            let jitter = 1e-22;
            let sf2 = sf * sf;
            let sn2 = sn * sn;

            let mut ky = Mat::<f64>::zeros(n, n);
            for i in 0..n {
                ky[(i, i)] = sf2 + sn2 + jitter;
                for j in 0..i {
                    let (kval, _, _) = matern52_pair(&x[i], &x[j], &ell, sf2);
                    ky[(i, j)] = kval;
                    ky[(j, i)] = kval;
                }
            }
            let llt = ky
                .llt(Side::Lower)
                .map_err(|_| "Degenerate GP Cholesky factorization failed".to_string())?;
            let l_ref = llt.L();
            let mut l_mat = vec![0.0f64; n * n];
            let mut logdet = 0.0f64;
            for j in 0..n {
                let col = &mut l_mat[j * n..j * n + n];
                logdet += 2.0 * l_ref[(j, j)].ln();
                for i in j..n {
                    col[i] = l_ref[(i, j)];
                }
            }
            let f_mat = build_f_from_h(&l_mat, &h_mat, n, p);
            let r_mat = build_r_from_f(&f_mat, n, p, 1e-10);
            let z_y = vec![0.0; n];
            let beta = vec![0.0; p];
            let alpha = vec![0.0; n];
            let lml = -0.5 * logdet - 0.5 * (n as f64) * TAU.ln();

            return Ok(Self {
                dim: d,
                mean_kind: eff_kind,
                x_train: x.to_vec(),
                y_raw: y.to_vec(),
                y_mean,
                y_std: scale,
                ell,
                sf,
                sn,
                jitter,
                beta,
                alpha,
                h_mat,
                l_mat,
                f_mat,
                r_mat,
                z_y,
                lml,
                q2_loo: 1.0,
                nrmse_loo: 0.0,
            });
        }

        let y_norm: Vec<f64> = y.iter().map(|&v| (v - y_mean) / y_std_raw).collect();

        // Bounds on log-hyperparameters:
        // log(ell_j) in [ln(0.02), ln(10.0)], log(sf) in [ln(0.05), ln(5.0)], log(sn) in [ln(1e-5), ln(0.5)]
        let mut lo = vec![(0.02f64).ln(); d + 2];
        let mut hi = vec![(10.0f64).ln(); d + 2];
        lo[d] = (0.05f64).ln();
        hi[d] = (5.0f64).ln();
        lo[d + 1] = (1e-5f64).ln();
        hi[d + 1] = (0.5f64).ln();

        let total_restarts = n_restarts.max(1);
        let mut starts = Vec::with_capacity(total_restarts);
        let mut s0 = vec![(0.35f64).ln(); d + 2];
        s0[d] = 0.0;
        s0[d + 1] = (1e-3f64).ln();

        if let Some(wt) = warm_theta
            && wt.len() == d + 2
            && wt.iter().all(|v| v.is_finite())
        {
            let clamped: Vec<f64> = (0..d + 2)
                .map(|k| wt[k].clamp(lo[k], hi[k]))
                .collect();
            starts.push(clamped);
            if total_restarts > 1 {
                starts.push(s0);
            }
        } else {
            starts.push(s0);
        }

        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        while starts.len() < total_restarts {
            let mut st = Vec::with_capacity(d + 2);
            for k in 0..(d + 2) {
                let u: f64 = rng.random();
                st.push(lo[k] + u * (hi[k] - lo[k]));
            }
            starts.push(st);
        }

        let cfg = LbfgsbConfig {
            max_iter: 80,
            m: 8,
            gtol: 1e-5,
            ftol: 1e-9,
            max_evals: 150,
        };

        let run_start = |start: &Vec<f64>| -> LbfgsbResult {
            minimize_box_split(
                start,
                &lo,
                &hi,
                &cfg,
                &mut |th| match evaluate_lml(x, &y_norm, &h_mat, th, false) {
                    Ok((fc, _)) => -fc.lml,
                    Err(_) => 1e30,
                },
                &mut |th| match evaluate_lml(x, &y_norm, &h_mat, th, true) {
                    Ok((fc, grad)) => {
                        let neg_grad = grad.into_iter().map(|v| -v).collect();
                        (-fc.lml, neg_grad)
                    }
                    Err(_) => (1e30, vec![0.0; d + 2]),
                },
            )
        };

        let outcomes: Vec<LbfgsbResult> = if starts.len() == 1 {
            vec![run_start(&starts[0])]
        } else {
            crate::opt::opt_par_install(|| starts.par_iter().map(run_start).collect())
        };

        let mut best_theta = starts[0].clone();
        let mut best_nll = f64::INFINITY;
        for res in outcomes {
            if res.f.is_finite() && res.f < best_nll {
                best_nll = res.f;
                best_theta = res.x;
            }
        }

        let (fc, _) = evaluate_lml(x, &y_norm, &h_mat, &best_theta, false)?;
        let ell: Vec<f64> = best_theta[..d].iter().map(|&t| t.exp()).collect();
        let sf = best_theta[d].exp();
        let sn = best_theta[d + 1].exp();

        // Exact Dubrule (1983) LOO for Ordinary & Universal Kriging (diagonal-only, no n x n alloc)
        let p = h_mat.ncols();
        let bii = dubrule_bii_diag(&fc.l_mat, &fc.f_mat, &fc.r_mat, n, p, 0);
        let mut ss_err = 0.0f64;
        let mut ss_tot = 0.0f64;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        for i in 0..n {
            let err_norm = fc.alpha[i] / bii[i];
            let err_phys = err_norm * y_std_raw;
            ss_err += err_phys * err_phys;
            ss_tot += (y[i] - y_mean).powi(2);
            y_min = y_min.min(y[i]);
            y_max = y_max.max(y[i]);
        }
        let q2_loo = if ss_tot > 0.0 {
            1.0 - ss_err / ss_tot
        } else {
            1.0
        };
        let rmse_loo = (ss_err / n as f64).sqrt();
        let span = (y_max - y_min).max(y_std_raw).max(1e-12);
        let nrmse_loo = rmse_loo / span;

        Ok(Self {
            dim: d,
            mean_kind: eff_kind,
            x_train: x.to_vec(),
            y_raw: y.to_vec(),
            y_mean,
            y_std: y_std_raw,
            ell,
            sf,
            sn,
            jitter: fc.jitter,
            beta: fc.beta,
            alpha: fc.alpha,
            h_mat,
            l_mat: fc.l_mat,
            f_mat: fc.f_mat,
            r_mat: fc.r_mat,
            z_y: fc.z_y,
            lml: fc.lml,
            q2_loo,
            nrmse_loo,
        })
    }

    fn basis_at(&self, x: &[f64]) -> Vec<f64> {
        let p = self.h_mat.ncols();
        let mut h = Vec::with_capacity(p);
        h.push(1.0);
        if p > 1 {
            h.extend_from_slice(&x[..self.dim]);
        }
        h
    }

    /// Returns `(mean, std)` at `x` in original target units using Cholesky + QR factors
    /// for guaranteed non-negative predictive variance.
    pub fn predict(&self, x: &[f64]) -> (f64, f64) {
        let n = self.x_train.len();
        let p = self.h_mat.ncols();
        let sf2 = self.sf * self.sf;
        let hx = self.basis_at(x);

        let mut mu_norm = dot(&hx, &self.beta);
        let mut w = Vec::with_capacity(n);
        for i in 0..n {
            let (kval, _, _) = matern52_pair(x, &self.x_train[i], &self.ell, sf2);
            w.push(kval);
            mu_norm += kval * self.alpha[i];
        }

        // w = L^-1 ks
        solve_lower(&self.l_mat, n, &mut w);
        let w_norm2 = dot(&w, &w);

        // u = h(x) - F^T w, t = R^-T u
        let mut t = hx;
        for c in 0..p {
            t[c] -= dot(&self.f_mat[c * n..c * n + n], &w);
        }
        solve_upper_t(&self.r_mat, p, &mut t);
        let t_norm2 = dot(&t, &t);

        let var_norm = ((sf2 - w_norm2).max(0.0) + t_norm2).max(1e-24 * sf2.max(1e-12));
        let mean = self.y_mean + self.y_std * mu_norm;
        let std = self.y_std * var_norm.sqrt();
        (mean, std)
    }

    /// Evaluates `(mean, std, d_mean_dx, d_std_dx)` at `x` in original target units in a
    /// single pass via `L^T s = w + F q`, avoiding `K_y^-1 * dks_dx`.
    pub fn predict_with_grad(&self, x: &[f64]) -> (f64, f64, Vec<f64>, Vec<f64>) {
        let n = self.x_train.len();
        let d = self.dim;
        let p = self.h_mat.ncols();
        let sf2 = self.sf * self.sf;
        let hx = self.basis_at(x);

        let inv_ell2: Vec<f64> = self.ell.iter().map(|&e| 1.0 / (e * e)).collect();
        let mut mu_norm = dot(&hx, &self.beta);
        let mut w = Vec::with_capacity(n);
        let mut dks_dx = vec![0.0f64; n * d];
        for i in 0..n {
            let (kval, dk_dr2, _) = matern52_pair(x, &self.x_train[i], &self.ell, sf2);
            w.push(kval);
            mu_norm += kval * self.alpha[i];
            let xi = &self.x_train[i];
            let two_dk = 2.0 * dk_dr2;
            for m in 0..d {
                dks_dx[m * n + i] = two_dk * (x[m] - xi[m]) * inv_ell2[m];
            }
        }

        // w = L^-1 ks
        solve_lower(&self.l_mat, n, &mut w);
        let w_norm2 = dot(&w, &w);

        // u = h(x) - F^T w, t = R^-T u
        let mut t = hx;
        for c in 0..p {
            t[c] -= dot(&self.f_mat[c * n..c * n + n], &w);
        }
        solve_upper_t(&self.r_mat, p, &mut t);
        let t_norm2 = dot(&t, &t);

        let var_floor = 1e-24 * sf2.max(1e-12);
        let raw_var = (sf2 - w_norm2).max(0.0) + t_norm2;
        let var_norm = raw_var.max(var_floor);
        let std_norm = var_norm.sqrt();
        let mean = self.y_mean + self.y_std * mu_norm;
        let std = self.y_std * std_norm;

        // q = R^-1 t (= G^-1 u), then L^T s = w + F q
        let mut q = t;
        solve_upper(&self.r_mat, p, &mut q);
        let mut s = w;
        for c in 0..p {
            let qc = q[c];
            let f_col = &self.f_mat[c * n..c * n + n];
            for i in 0..n {
                s[i] += qc * f_col[i];
            }
        }
        solve_lower_t(&self.l_mat, n, &mut s);

        let mut dmu = vec![0.0f64; d];
        let mut dstd = vec![0.0f64; d];
        let calc_dstd = raw_var > var_floor && std_norm > 1e-15 * self.sf.max(1e-12);
        for m in 0..d {
            let dk_col = &dks_dx[m * n..(m + 1) * n];
            let g_mu = (if p > 1 { self.beta[m + 1] } else { 0.0 }) + dot(dk_col, &self.alpha);
            dmu[m] = self.y_std * g_mu;
            if calc_dstd {
                let dh_q = if p > 1 { q[m + 1] } else { 0.0 };
                let dvar_m = 2.0 * (dh_q - dot(dk_col, &s));
                dstd[m] = self.y_std * dvar_m / (2.0 * std_norm);
            }
        }

        (mean, std, dmu, dstd)
    }

    /// Returns `(d_mean_dx, d_std_dx)` at `x` in original target units.
    pub fn predict_grad(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (_, _, dmu, dstd) = self.predict_with_grad(x);
        (dmu, dstd)
    }

    /// Lightweight Kriging Believer update: appends `(x_new, y_believed)` keeping fitted
    /// hyperparameters fixed via O(n^2) rank-1 Cholesky extension and `(p+1) x p` QR update
    /// (falling back to full `evaluate_lml` if nearly collinear).
    pub fn update_believer(&self, x_new: &[f64], y_believed: f64) -> Result<Self, String> {
        let n = self.x_train.len();
        let p = self.h_mat.ncols();
        let n_new = n + 1;

        let mut x_train = self.x_train.clone();
        let mut y_raw = self.y_raw.clone();
        x_train.push(x_new.to_vec());
        y_raw.push(y_believed);

        let h_new = self.basis_at(x_new);
        let h_mat = Mat::<f64>::from_fn(n_new, p, |i, c| {
            if i < n {
                self.h_mat[(i, c)]
            } else {
                h_new[c]
            }
        });

        let sf2 = self.sf * self.sf;
        let sn2 = self.sn * self.sn;
        let k_nn = sf2 + sn2 + self.jitter;
        let mut l_row = Vec::with_capacity(n);
        for i in 0..n {
            l_row.push(matern52_pair(&self.x_train[i], x_new, &self.ell, sf2).0);
        }
        solve_lower(&self.l_mat, n, &mut l_row);
        let diag_sq = k_nn - dot(&l_row, &l_row);

        if !diag_sq.is_finite() || diag_sq <= 1e-14 * k_nn {
            let y_norm: Vec<f64> = y_raw
                .iter()
                .map(|&v| (v - self.y_mean) / self.y_std)
                .collect();
            let theta = self.theta();
            let (fc, _) = evaluate_lml(&x_train, &y_norm, &h_mat, &theta, false)?;
            return Ok(Self {
                dim: self.dim,
                mean_kind: self.mean_kind,
                x_train,
                y_raw,
                y_mean: self.y_mean,
                y_std: self.y_std,
                ell: self.ell.clone(),
                sf: self.sf,
                sn: self.sn,
                jitter: fc.jitter,
                beta: fc.beta,
                alpha: fc.alpha,
                h_mat,
                l_mat: fc.l_mat,
                f_mat: fc.f_mat,
                r_mat: fc.r_mat,
                z_y: fc.z_y,
                lml: fc.lml,
                q2_loo: self.q2_loo,
                nrmse_loo: self.nrmse_loo,
            });
        }

        let l_nn = diag_sq.sqrt();
        let mut l_mat = vec![0.0f64; n_new * n_new];
        let mut logdet = 0.0f64;
        for j in 0..n {
            let dst = &mut l_mat[j * n_new..j * n_new + n_new];
            dst[..n].copy_from_slice(&self.l_mat[j * n..j * n + n]);
            dst[n] = l_row[j];
            logdet += 2.0 * dst[j].ln();
        }
        l_mat[n * n_new + n] = l_nn;
        logdet += 2.0 * l_nn.ln();

        let y_norm_new = (y_believed - self.y_mean) / self.y_std;
        let mut z_y = Vec::with_capacity(n_new);
        z_y.extend_from_slice(&self.z_y);
        z_y.push((y_norm_new - dot(&l_row, &self.z_y)) / l_nn);

        let mut f_mat = vec![0.0f64; n_new * p];
        let mut f_new_row = vec![0.0f64; p];
        for c in 0..p {
            let f_old_col = &self.f_mat[c * n..c * n + n];
            let f_nc = (h_new[c] - dot(&l_row, f_old_col)) / l_nn;
            f_new_row[c] = f_nc;
            let dst = &mut f_mat[c * n_new..c * n_new + n_new];
            dst[..n].copy_from_slice(f_old_col);
            dst[n] = f_nc;
        }

        // Update R via (p + 1) x p Householder QR on [R; f_new_row^T]
        let mut aug = vec![0.0f64; (p + 1) * p];
        for c in 0..p {
            let dst = &mut aug[c * (p + 1)..c * (p + 1) + p + 1];
            dst[..=c].copy_from_slice(&self.r_mat[c * p..c * p + c + 1]);
            dst[p] = f_new_row[c];
        }
        let r_mat = qr_upper_r(&mut aug, p + 1, p);

        let (beta, alpha, lml) = solve_gls_and_lml(&l_mat, &f_mat, &r_mat, &z_y, logdet, n_new, p);

        Ok(Self {
            dim: self.dim,
            mean_kind: self.mean_kind,
            x_train,
            y_raw,
            y_mean: self.y_mean,
            y_std: self.y_std,
            ell: self.ell.clone(),
            sf: self.sf,
            sn: self.sn,
            jitter: self.jitter,
            beta,
            alpha,
            h_mat,
            l_mat,
            f_mat,
            r_mat,
            z_y,
            lml,
            q2_loo: self.q2_loo,
            nrmse_loo: self.nrmse_loo,
        })
    }

    /// Builds [`SurrogateDiagnostics`] from the leave-one-out metrics.
    pub fn loo_diagnostics(&self, output_name: &str) -> SurrogateDiagnostics {
        let warning = if self.q2_loo < 0.95 {
            Some(format!(
                "GP LOO Q² = {:.3} < 0.95 for '{}' (n = {})",
                self.q2_loo,
                output_name,
                self.x_train.len()
            ))
        } else {
            None
        };
        SurrogateDiagnostics {
            output_name: output_name.to_string(),
            kind: SurrogateKind::GpMatern52,
            q2_loo: self.q2_loo,
            nrmse: self.nrmse_loo,
            n_train: self.x_train.len(),
            warning,
        }
    }
}

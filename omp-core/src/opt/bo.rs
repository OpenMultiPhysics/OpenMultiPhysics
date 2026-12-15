//! Bayesian Optimization acquisitions (`log_ei` Ament et al. 2023, Phase-I/II `cEI`,
//! exact 2D & QMC `EHVI`) and parallel batch/async candidate selection via Kriging Believer +
//! fixed-radius Gaussian local penalization.

use crate::opt::copula::{log_norm_cdf, norm_cdf, norm_inv_cdf, norm_pdf};
use crate::opt::gp::GaussianProcess;
use crate::opt::lbfgsb::{minimize_box_split, LbfgsbConfig, LbfgsbResult};
use crate::opt::nsga2::{hypervolume, hypervolume_improvement_with_qmc};
use crate::opt::samplers::SobolSeq;
use rayon::prelude::*;
use std::f64::consts::LN_2;

const LOG_SQRT_2PI: f64 = 0.5 * (LN_2 + 1.144_729_885_849_400_2); // 0.5 * ln(2 * pi)

#[inline]
fn ei_std_tol(mu: f64, f_best: f64) -> f64 {
    1e-12 * mu.abs().max(f_best.abs()).max(1e-12)
}

#[inline]
fn pof_std_tol(mu: f64) -> f64 {
    1e-12 * mu.abs().max(1e-12)
}

/// Numerically stable `log(phi(z) + z * Phi(z))` (Ament et al. 2023) accurate to ~3e-11
/// across all `z in (-inf, +inf)` without underflow or cancellation.
pub fn log_h(z: f64) -> f64 {
    if z > -25.0 {
        let val = norm_pdf(z) + z * norm_cdf(z);
        if val > 0.0 {
            return val.ln();
        }
    }
    let inv_z2 = 1.0 / (z * z);
    let series = 1.0
        + inv_z2
            * (-3.0
                + inv_z2
                    * (15.0 + inv_z2 * (-105.0 + inv_z2 * (945.0 - 10_395.0 * inv_z2))));
    -0.5 * z * z - LOG_SQRT_2PI - 2.0 * (-z).ln() + series.max(1e-16).ln()
}

/// Logarithm of Expected Improvement `log(EI(x))` for minimization.
pub fn log_ei(mu: f64, std: f64, f_best: f64) -> f64 {
    if std <= ei_std_tol(mu, f_best) {
        let imp = f_best - mu;
        return if imp > 0.0 { imp.ln() } else { -1e12 };
    }
    let z = (f_best - mu) / std;
    std.ln() + log_h(z)
}

/// Computes `(log_ei, d_log_ei_dx)` analytically without underflow even in deep tails.
pub fn log_ei_and_grad(
    mu: f64,
    std: f64,
    dmu: &[f64],
    dstd: &[f64],
    f_best: f64,
) -> (f64, Vec<f64>) {
    let d = dmu.len();
    if std <= ei_std_tol(mu, f_best) {
        let imp = f_best - mu;
        if imp > 0.0 {
            let g = dmu.iter().map(|&v| -v / imp).collect();
            return (imp.ln(), g);
        }
        return (-1e12, vec![0.0; d]);
    }
    let z = (f_best - mu) / std;
    let lh = log_h(z);
    let val = std.ln() + lh;
    let d_mu = -(log_norm_cdf(z) - lh).exp() / std;
    let log_phi = -0.5 * z * z - LOG_SQRT_2PI;
    let d_std = (log_phi - lh).exp() / std;
    let grad: Vec<f64> = (0..d)
        .map(|i| d_mu * dmu[i] + d_std * dstd[i])
        .collect();
    (val, grad)
}

/// Product probability of constraint satisfaction `prod_m P(g_m(x) <= 0)`.
pub fn prob_feasible(con_gps: &[GaussianProcess], x: &[f64]) -> f64 {
    con_gps
        .iter()
        .map(|gp| {
            let (mu, std) = gp.predict(x);
            if std <= pof_std_tol(mu) {
                if mu <= 0.0 { 1.0 } else { 0.0 }
            } else {
                norm_cdf(-mu / std)
            }
        })
        .product()
}

/// Value-only sum of log constraint satisfaction probabilities `sum_m log P(g_m(x) <= 0)`
/// plus a soft violation penalty when deeply infeasible and predictive variance vanishes.
pub fn log_prob_feasible(con_gps: &[GaussianProcess], x: &[f64]) -> f64 {
    let mut log_p = 0.0;
    for gp in con_gps {
        let (mu, std) = gp.predict(x);
        if std <= pof_std_tol(mu) {
            if mu > 0.0 {
                log_p -= 1e4 * mu;
            }
            continue;
        }
        log_p += log_norm_cdf(-mu / std);
    }
    log_p
}

/// Returns `(sum_m log P(g_m(x) <= 0), gradient)` plus soft violation penalty when deep infeasible.
pub fn log_prob_feasible_and_grad(con_gps: &[GaussianProcess], x: &[f64]) -> (f64, Vec<f64>) {
    let d = x.len();
    let mut log_p = 0.0;
    let mut grad = vec![0.0; d];
    for gp in con_gps {
        let (mu, std, dmu, dstd) = gp.predict_with_grad(x);
        if std <= pof_std_tol(mu) {
            if mu > 0.0 {
                log_p -= 1e4 * mu;
                for j in 0..d {
                    grad[j] -= 1e4 * dmu[j];
                }
            }
            continue;
        }
        let z = -mu / std;
        let lphi_cdf = log_norm_cdf(z);
        log_p += lphi_cdf;
        let log_phi = -0.5 * z * z - LOG_SQRT_2PI;
        let ratio = (log_phi - lphi_cdf).exp();
        for j in 0..d {
            let dz = (-dmu[j] * std + mu * dstd[j]) / (std * std);
            grad[j] += ratio * dz;
        }
    }
    (log_p, grad)
}

/// Single-pass Phase-I value: `sum_m log P(g_m(x) <= 0) - 1e-3 * sum_m max(0, mu_m)`.
fn cei_phase1_val(con_gps: &[GaussianProcess], x: &[f64]) -> f64 {
    let mut val = 0.0;
    for gp in con_gps {
        let (mu, std) = gp.predict(x);
        if std <= pof_std_tol(mu) {
            if mu > 0.0 {
                val -= (1e4 + 1e-3) * mu;
            }
            continue;
        }
        val += log_norm_cdf(-mu / std);
        if mu > 0.0 {
            val -= 1e-3 * mu;
        }
    }
    val
}

/// Single-pass Phase-I `(val, grad)`: `sum_m log P(g_m(x) <= 0) - 1e-3 * sum_m max(0, mu_m)`.
fn cei_phase1_and_grad(con_gps: &[GaussianProcess], x: &[f64]) -> (f64, Vec<f64>) {
    let d = x.len();
    let mut val = 0.0;
    let mut grad = vec![0.0; d];
    for gp in con_gps {
        let (mu, std, dmu, dstd) = gp.predict_with_grad(x);
        if std <= pof_std_tol(mu) {
            if mu > 0.0 {
                val -= (1e4 + 1e-3) * mu;
                for j in 0..d {
                    grad[j] -= (1e4 + 1e-3) * dmu[j];
                }
            }
            continue;
        }
        let z = -mu / std;
        let lphi_cdf = log_norm_cdf(z);
        val += lphi_cdf;
        let log_phi = -0.5 * z * z - LOG_SQRT_2PI;
        let ratio = (log_phi - lphi_cdf).exp();
        for j in 0..d {
            let dz = (-dmu[j] * std + mu * dstd[j]) / (std * std);
            grad[j] += ratio * dz;
        }
        if mu > 0.0 {
            val -= 1e-3 * mu;
            for j in 0..d {
                grad[j] -= 1e-3 * dmu[j];
            }
        }
    }
    (val, grad)
}

/// Constrained log-EI acquisition:
/// - Phase II (`f_best_feas = Some(f*)`): `log(EI(x)) + sum_m log P(g_m(x) <= 0)`.
/// - Phase I (`f_best_feas = None`): `sum_m log P(g_m(x) <= 0) - 1e-3 * sum_m max(0, mu_m)`
///   to locate the feasible region first.
pub fn cei_log(
    obj_gp: &GaussianProcess,
    con_gps: &[GaussianProcess],
    x: &[f64],
    f_best_feas: Option<f64>,
) -> f64 {
    match f_best_feas {
        Some(f_best) => {
            let lpf = log_prob_feasible(con_gps, x);
            let (mu, std) = obj_gp.predict(x);
            log_ei(mu, std, f_best) + lpf
        }
        None => cei_phase1_val(con_gps, x),
    }
}

/// Computes `(cei_log, grad)` analytically for L-BFGS-B acquisition maximization.
pub fn cei_log_and_grad(
    obj_gp: &GaussianProcess,
    con_gps: &[GaussianProcess],
    x: &[f64],
    f_best_feas: Option<f64>,
) -> (f64, Vec<f64>) {
    let d = x.len();
    match f_best_feas {
        Some(f_best) => {
            let (mut val, mut grad) = log_prob_feasible_and_grad(con_gps, x);
            let (mu, std, dmu, dstd) = obj_gp.predict_with_grad(x);
            let (lei, gei) = log_ei_and_grad(mu, std, &dmu, &dstd, f_best);
            val += lei;
            for j in 0..d {
                grad[j] += gei[j];
            }
            (val, grad)
        }
        None => cei_phase1_and_grad(con_gps, x),
    }
}

#[inline]
fn psi_1d(a: f64, b: f64, mu: f64, s: f64) -> f64 {
    if s <= ei_std_tol(mu, b) {
        return if mu <= b { (a - mu).max(0.0) } else { 0.0 };
    }
    let z = (b - mu) / s;
    (a - mu) * norm_cdf(z) + s * norm_pdf(z)
}

#[inline]
fn psi_1d_and_grad(b: f64, mu: f64, s: f64) -> (f64, f64, f64) {
    if s <= ei_std_tol(mu, b) {
        return if mu <= b {
            ((b - mu).max(0.0), -1.0, 0.0)
        } else {
            (0.0, 0.0, 0.0)
        };
    }
    let z = (b - mu) / s;
    let cdf = norm_cdf(z);
    let pdf = norm_pdf(z);
    let val = (b - mu) * cdf + s * pdf;
    (val, -cdf, pdf)
}

fn nondominated_2d(pareto_pts: &[(f64, f64)], ref_pt: (f64, f64)) -> Vec<(f64, f64)> {
    let mut pts: Vec<(f64, f64)> = pareto_pts
        .iter()
        .copied()
        .filter(|&(x, y)| x < ref_pt.0 && y < ref_pt.1)
        .collect();
    pts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut nd: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    let mut best_y = f64::INFINITY;
    for (x, y) in pts {
        if y < best_y {
            nd.push((x, y));
            best_y = y;
        }
    }
    nd
}

fn ehvi_2d_sorted(
    nd: &[(f64, f64)],
    ref_pt: (f64, f64),
    mu: (f64, f64),
    std: (f64, f64),
) -> f64 {
    let k = nd.len();
    if k == 0 {
        return psi_1d(ref_pt.0, ref_pt.0, mu.0, std.0)
            * psi_1d(ref_pt.1, ref_pt.1, mu.1, std.1);
    }

    let mut ehvi = 0.0;
    for j in 0..=k {
        let x_r = if j == 0 { ref_pt.0 } else { nd[k - j].0 };
        let y_hi = if j < k { nd[k - 1 - j].1 } else { ref_pt.1 };
        let ex1 = psi_1d(x_r, x_r, mu.0, std.0);
        let ex2 = if j == 0 {
            psi_1d(y_hi, y_hi, mu.1, std.1)
        } else {
            let y_lo = nd[k - j].1;
            psi_1d(y_hi, y_hi, mu.1, std.1) - psi_1d(y_lo, y_lo, mu.1, std.1)
        };
        ehvi += ex1 * ex2;
    }
    ehvi.max(0.0)
}

fn ehvi_2d_sorted_and_grad(
    nd: &[(f64, f64)],
    ref_pt: (f64, f64),
    mu: (f64, f64),
    std: (f64, f64),
    dmu: (&[f64], &[f64]),
    dstd: (&[f64], &[f64]),
) -> (f64, Vec<f64>) {
    let d = dmu.0.len();
    let k = nd.len();
    if k == 0 {
        let (p0, dp0_m, dp0_s) = psi_1d_and_grad(ref_pt.0, mu.0, std.0);
        let (p1, dp1_m, dp1_s) = psi_1d_and_grad(ref_pt.1, mu.1, std.1);
        let val = (p0 * p1).max(0.0);
        if val <= 0.0 {
            return (0.0, vec![0.0; d]);
        }
        let grad = (0..d)
            .map(|i| {
                (dp0_m * dmu.0[i] + dp0_s * dstd.0[i]) * p1
                    + p0 * (dp1_m * dmu.1[i] + dp1_s * dstd.1[i])
            })
            .collect();
        return (val, grad);
    }

    let mut ehvi = 0.0;
    let mut d_mu0 = 0.0;
    let mut d_s0 = 0.0;
    let mut d_mu1 = 0.0;
    let mut d_s1 = 0.0;
    for j in 0..=k {
        let x_r = if j == 0 { ref_pt.0 } else { nd[k - j].0 };
        let y_hi = if j < k { nd[k - 1 - j].1 } else { ref_pt.1 };
        let (ex1, dex1_m, dex1_s) = psi_1d_and_grad(x_r, mu.0, std.0);
        let (py_hi, dpy_hi_m, dpy_hi_s) = psi_1d_and_grad(y_hi, mu.1, std.1);
        let (ex2, dex2_m, dex2_s) = if j == 0 {
            (py_hi, dpy_hi_m, dpy_hi_s)
        } else {
            let y_lo = nd[k - j].1;
            let (py_lo, dpy_lo_m, dpy_lo_s) = psi_1d_and_grad(y_lo, mu.1, std.1);
            (py_hi - py_lo, dpy_hi_m - dpy_lo_m, dpy_hi_s - dpy_lo_s)
        };
        ehvi += ex1 * ex2;
        d_mu0 += dex1_m * ex2;
        d_s0 += dex1_s * ex2;
        d_mu1 += ex1 * dex2_m;
        d_s1 += ex1 * dex2_s;
    }
    if ehvi <= 0.0 {
        return (0.0, vec![0.0; d]);
    }
    let grad = (0..d)
        .map(|i| d_mu0 * dmu.0[i] + d_s0 * dstd.0[i] + d_mu1 * dmu.1[i] + d_s1 * dstd.1[i])
        .collect();
    (ehvi, grad)
}

/// Exact analytical 2D Expected Hypervolume Improvement (Emmerich et al. 2011 / Yang et al. 2019).
pub fn ehvi_2d(
    pareto_pts: &[(f64, f64)],
    ref_pt: (f64, f64),
    mu: (f64, f64),
    std: (f64, f64),
) -> f64 {
    let nd = nondominated_2d(pareto_pts, ref_pt);
    ehvi_2d_sorted(&nd, ref_pt, mu, std)
}

/// Exact analytical 2D Expected Hypervolume Improvement and its spatial gradient
/// `(ehvi, d_ehvi_dx)`.
pub fn ehvi_2d_and_grad(
    pareto_pts: &[(f64, f64)],
    ref_pt: (f64, f64),
    mu: (f64, f64),
    std: (f64, f64),
    dmu: (&[f64], &[f64]),
    dstd: (&[f64], &[f64]),
) -> (f64, Vec<f64>) {
    let nd = nondominated_2d(pareto_pts, ref_pt);
    ehvi_2d_sorted_and_grad(&nd, ref_pt, mu, std, dmu, dstd)
}

fn ehvi_nd_cached(
    pareto_pts: &[Vec<f64>],
    ref_pt: &[f64],
    mu: &[f64],
    std: &[f64],
    qmc_normals: &[Vec<f64>],
    qmc_unit: &[Vec<f64>],
    base_hv_3d: f64,
) -> f64 {
    let k = ref_pt.len();
    if k == 0 {
        return 0.0;
    }
    if k == 1 {
        let f_best = pareto_pts
            .iter()
            .map(|p| p[0])
            .fold(ref_pt[0], f64::min);
        return log_ei(mu[0], std[0], f_best).exp();
    }
    if k == 2 {
        let p2: Vec<(f64, f64)> = pareto_pts.iter().map(|p| (p[0], p[1])).collect();
        return ehvi_2d(&p2, (ref_pt[0], ref_pt[1]), (mu[0], mu[1]), (std[0], std[1]));
    }

    if k == 3 {
        let mut sum_imp = 0.0;
        let mut work = pareto_pts.to_vec();
        for z in qmc_normals {
            let mut y = vec![0.0; k];
            let mut inside = true;
            for m in 0..k {
                y[m] = mu[m] + std[m] * z[m];
                if !(y[m] < ref_pt[m]) {
                    inside = false;
                    break;
                }
            }
            if !inside {
                continue;
            }
            work.push(y);
            let new_hv = hypervolume(&work, ref_pt);
            work.pop();
            if new_hv > base_hv_3d {
                sum_imp += new_hv - base_hv_3d;
            }
        }
        return sum_imp / qmc_normals.len().max(1) as f64;
    }

    // K >= 4: direct QMC integration of HVI(y) = Vol([y, ref]) - HV({max(p_i, y)}, ref)
    let mut sum_imp = 0.0;
    let mut y = vec![0.0; k];
    for z in qmc_normals {
        let mut inside = true;
        for m in 0..k {
            y[m] = mu[m] + std[m] * z[m];
            if !(y[m] < ref_pt[m]) {
                inside = false;
                break;
            }
        }
        if !inside {
            continue;
        }
        sum_imp += hypervolume_improvement_with_qmc(pareto_pts, &y, ref_pt, qmc_unit);
    }
    sum_imp / qmc_normals.len().max(1) as f64
}

/// Multi-objective Expected Hypervolume Improvement for `K >= 1` objectives:
/// - `K == 1`: exact EI,
/// - `K == 2`: exact analytical [`ehvi_2d`],
/// - `K == 3`: QMC expectation over exact 3D hypervolume improvement,
/// - `K >= 4`: bias-free QMC integration via [`hypervolume_improvement_with_qmc`].
pub fn ehvi_nd(
    pareto_pts: &[Vec<f64>],
    ref_pt: &[f64],
    mu: &[f64],
    std: &[f64],
    qmc_normals: &[Vec<f64>],
) -> f64 {
    let k = ref_pt.len();
    let base_hv_3d = if k == 3 {
        hypervolume(pareto_pts, ref_pt)
    } else {
        0.0
    };
    let qmc_unit: Vec<Vec<f64>> = if k >= 4 {
        let mut sb = SobolSeq::new(k, true, 0x4856_4951);
        sb.draw(512)
    } else {
        Vec::new()
    };
    ehvi_nd_cached(pareto_pts, ref_pt, mu, std, qmc_normals, &qmc_unit, base_hv_3d)
}

fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum()
}

/// Fixed-radius Gaussian exclusion factor providing smooth local penalization around
/// in-flight or already-selected batch points in `[0, 1]^d`.
fn local_penalization_log(x: &[f64], centers: &[Vec<f64>], radius: f64) -> f64 {
    if centers.is_empty() {
        return 0.0;
    }
    let inv_2r2 = 0.5 / (radius * radius).max(1e-12);
    let mut log_pen = 0.0;
    for c in centers {
        let d2 = sq_dist(x, c);
        // Smooth penalty: log(1 - exp(-d2 / (2 r^2)))
        let e = (-d2 * inv_2r2).exp();
        log_pen += (1.0 - e).max(1e-12).ln();
    }
    log_pen
}

/// Fixed-radius Gaussian local penalization value and gradient `(log_pen, d_log_pen_dx)`.
fn local_penalization_log_and_grad(
    x: &[f64],
    centers: &[Vec<f64>],
    radius: f64,
) -> (f64, Vec<f64>) {
    let d = x.len();
    if centers.is_empty() {
        return (0.0, vec![0.0; d]);
    }
    let inv_2r2 = 0.5 / (radius * radius).max(1e-12);
    let mut log_pen = 0.0;
    let mut grad = vec![0.0; d];
    for c in centers {
        let d2 = sq_dist(x, c);
        let e = (-d2 * inv_2r2).exp();
        let one_minus_e = 1.0 - e;
        if one_minus_e > 1e-12 {
            log_pen += one_minus_e.ln();
            let coeff = 2.0 * inv_2r2 * e / one_minus_e;
            for j in 0..d {
                grad[j] += coeff * (x[j] - c[j]);
            }
        } else {
            log_pen += (1e-12f64).ln();
        }
    }
    (log_pen, grad)
}

/// Selects a batch of `batch_size` candidate points in `[0, 1]^d` for single- or multi-objective
/// constrained BO, combining Kriging Believer (updating GPs with predicted means at `pending` and
/// prior batch picks) with fixed-radius Gaussian local penalization.
pub fn suggest_batch(
    obj_gps: &[GaussianProcess],
    con_gps: &[GaussianProcess],
    f_best_feas: Option<f64>,
    pareto_pts: &[Vec<f64>],
    ref_pt: &[f64],
    pending: &[Vec<f64>],
    batch_size: usize,
    d: usize,
    eval_count: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
    if obj_gps.is_empty() || batch_size == 0 || d == 0 {
        return Vec::new();
    }
    let k_obj = obj_gps.len();
    if k_obj >= 2 && ref_pt.len() < k_obj {
        return Vec::new();
    }
    let mut bel_objs = obj_gps.to_vec();
    let mut bel_cons = con_gps.to_vec();
    let mut exclude_centers = pending.to_vec();

    // Pre-apply Kriging Believer on already in-flight `pending` points
    for px in pending {
        for gp in &mut bel_objs {
            let (mu, _) = gp.predict(px);
            if let Ok(next_gp) = gp.update_believer(px, mu) {
                *gp = next_gp;
            }
        }
        for cgp in &mut bel_cons {
            let (mu, _) = cgp.predict(px);
            if let Ok(next_gp) = cgp.update_believer(px, mu) {
                *cgp = next_gp;
            }
        }
    }

    // Precompute 2D non-dominated staircase, 3D base HV, and QMC draws once per suggest_batch
    let nd_2d: Vec<(f64, f64)> = if k_obj == 2 {
        let p2: Vec<(f64, f64)> = pareto_pts.iter().map(|p| (p[0], p[1])).collect();
        nondominated_2d(&p2, (ref_pt[0], ref_pt[1]))
    } else {
        Vec::new()
    };
    let base_hv_3d = if k_obj == 3 {
        hypervolume(pareto_pts, ref_pt)
    } else {
        0.0
    };
    let qmc_normals: Vec<Vec<f64>> = if k_obj >= 3 {
        let mut sb = SobolSeq::new(k_obj, true, seed ^ 0x4548_5649);
        sb.draw(128)
            .into_iter()
            .map(|u| u.into_iter().map(norm_inv_cdf).collect())
            .collect()
    } else {
        Vec::new()
    };
    let qmc_unit: Vec<Vec<f64>> = if k_obj >= 4 {
        let mut sb = SobolSeq::new(k_obj, true, seed ^ 0x4856_4951);
        sb.draw(512)
    } else {
        Vec::new()
    };

    // Characteristic local-penalization radius from median GP lengthscale
    let median_ell = {
        let mut ells = bel_objs[0].ell.clone();
        ells.sort_by(|a, b| a.total_cmp(b));
        ells[ells.len() / 2].clamp(0.05, 0.35)
    };
    let pen_radius = (0.35 * median_ell * (d as f64).sqrt()).clamp(0.04, 0.45);
    let lo = vec![0.0; d];
    let hi = vec![1.0; d];
    let lbfgs_cfg = LbfgsbConfig {
        max_iter: 40,
        m: 6,
        gtol: 1e-6,
        ftol: 1e-10,
        max_evals: 80,
    };

    let mut chosen = Vec::with_capacity(batch_size);

    for b in 0..batch_size {
        // Dense Sobol candidate pool
        let mut sb = SobolSeq::new(d, true, seed ^ ((eval_count as u64 + 1) * 1_000_003 + b as u64));
        let mut pool = sb.draw((256 * d.min(4)).clamp(256, 1024));
        // Always include center & perturbed best if useful
        pool.push(vec![0.5; d]);

        let eval_acq = |pt: &[f64], objs: &[GaussianProcess], cons: &[GaussianProcess], excl: &[Vec<f64>]| -> f64 {
            let pen = local_penalization_log(pt, excl, pen_radius);
            if k_obj == 1 {
                cei_log(&objs[0], cons, pt, f_best_feas) + pen
            } else {
                if f_best_feas.is_none() && !cons.is_empty() {
                    return cei_phase1_val(cons, pt) + pen;
                }
                let lpf = log_prob_feasible(cons, pt);
                if k_obj == 2 {
                    let (m0, s0) = objs[0].predict(pt);
                    let (m1, s1) = objs[1].predict(pt);
                    let hv_imp = ehvi_2d_sorted(&nd_2d, (ref_pt[0], ref_pt[1]), (m0, m1), (s0, s1));
                    (hv_imp.max(1e-300)).ln() + lpf + pen
                } else {
                    let mut mu = Vec::with_capacity(k_obj);
                    let mut std = Vec::with_capacity(k_obj);
                    for gp in objs {
                        let (m, s) = gp.predict(pt);
                        mu.push(m);
                        std.push(s);
                    }
                    let hv_imp = ehvi_nd_cached(
                        pareto_pts,
                        ref_pt,
                        &mu,
                        &std,
                        &qmc_normals,
                        &qmc_unit,
                        base_hv_3d,
                    );
                    (hv_imp.max(1e-300)).ln() + lpf + pen
                }
            }
        };

        let mut scored: Vec<(usize, f64)> = crate::opt::opt_par_install(|| {
            pool.par_iter()
                .enumerate()
                .map(|(i, p)| (i, eval_acq(p, &bel_objs, &bel_cons, &exclude_centers)))
                .collect()
        });
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut best_x = pool[scored[0].0].clone();
        let mut best_val = scored[0].1;

        let top_starts: Vec<&[f64]> = scored.iter().take(6).map(|&(idx, _)| pool[idx].as_slice()).collect();
        let refined: Vec<LbfgsbResult> = crate::opt::opt_par_install(|| {
            top_starts
                .par_iter()
                .map(|&start| {
                    if k_obj == 1 || k_obj == 2 {
                        minimize_box_split(
                            start,
                            &lo,
                            &hi,
                            &lbfgs_cfg,
                            &mut |pt| -eval_acq(pt, &bel_objs, &bel_cons, &exclude_centers),
                            &mut |pt| {
                                let (val, mut grad) = if k_obj == 1 {
                                    cei_log_and_grad(&bel_objs[0], &bel_cons, pt, f_best_feas)
                                } else if f_best_feas.is_none() && !bel_cons.is_empty() {
                                    cei_phase1_and_grad(&bel_cons, pt)
                                } else {
                                    let (lpf, mut g) = log_prob_feasible_and_grad(&bel_cons, pt);
                                    let (m0, s0, dm0, ds0) = bel_objs[0].predict_with_grad(pt);
                                    let (m1, s1, dm1, ds1) = bel_objs[1].predict_with_grad(pt);
                                    let (hv_imp, ghv) = ehvi_2d_sorted_and_grad(
                                        &nd_2d,
                                        (ref_pt[0], ref_pt[1]),
                                        (m0, m1),
                                        (s0, s1),
                                        (&dm0, &dm1),
                                        (&ds0, &ds1),
                                    );
                                    let log_hv = if hv_imp > 1e-300 {
                                        for j in 0..d {
                                            g[j] += ghv[j] / hv_imp;
                                        }
                                        hv_imp.ln()
                                    } else {
                                        (1e-300f64).ln()
                                    };
                                    (log_hv + lpf, g)
                                };
                                let (pen, gpen) =
                                    local_penalization_log_and_grad(pt, &exclude_centers, pen_radius);
                                for j in 0..d {
                                    grad[j] += gpen[j];
                                }
                                (-(val + pen), grad.into_iter().map(|g| -g).collect())
                            },
                        )
                    } else {
                        // Central finite-difference gradient for K >= 3 EHVI; line search evaluates f only
                        minimize_box_split(
                            start,
                            &lo,
                            &hi,
                            &lbfgs_cfg,
                            &mut |pt| -eval_acq(pt, &bel_objs, &bel_cons, &exclude_centers),
                            &mut |pt| {
                                let f0 = eval_acq(pt, &bel_objs, &bel_cons, &exclude_centers);
                                let eps = 1e-5;
                                let mut g = vec![0.0; d];
                                let mut work = pt.to_vec();
                                for j in 0..d {
                                    let old = work[j];
                                    let xp = (old + eps).min(1.0);
                                    let xm = (old - eps).max(0.0);
                                    work[j] = xp;
                                    let fp = eval_acq(&work, &bel_objs, &bel_cons, &exclude_centers);
                                    work[j] = xm;
                                    let fm = eval_acq(&work, &bel_objs, &bel_cons, &exclude_centers);
                                    work[j] = old;
                                    if xp > xm {
                                        g[j] = -(fp - fm) / (xp - xm);
                                    }
                                }
                                (-f0, g)
                            },
                        )
                    }
                })
                .collect()
        });

        for res in refined {
            let neg_val = -res.f;
            if neg_val.is_finite() && neg_val > best_val {
                best_val = neg_val;
                best_x = res.x;
            }
        }

        // Clamp away from exact duplicates of already-excluded points if identical
        if exclude_centers.iter().any(|c| sq_dist(&best_x, c) < 1e-12)
            && let Some(&(idx, _)) = scored
                .iter()
                .find(|&&(i, _)| exclude_centers.iter().all(|c| sq_dist(&pool[i], c) >= 1e-8))
        {
            best_x = pool[idx].clone();
        }

        // Update Kriging Believer + exclusion centers for remaining batch slots
        if b + 1 < batch_size {
            exclude_centers.push(best_x.clone());
            for gp in &mut bel_objs {
                let (mu, _) = gp.predict(&best_x);
                if let Ok(next_gp) = gp.update_believer(&best_x, mu) {
                    *gp = next_gp;
                }
            }
            for cgp in &mut bel_cons {
                let (mu, _) = cgp.predict(&best_x);
                if let Ok(next_gp) = cgp.update_believer(&best_x, mu) {
                    *cgp = next_gp;
                }
            }
        }
        chosen.push(best_x);
    }

    chosen
}

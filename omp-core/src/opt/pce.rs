//! Polynomial Chaos Expansion (PCE) surrogate with orthonormal Hermite, Legendre, Jacobi, and
//! discrete Stieltjes (for empirical distributions) bases, hyperbolic/total-degree truncation,
//! best-LOO `Q^2` degree selection via `faer` thin QR / augmented ridge QR, and Mara–Tarantola
//! (2012) correlated + Sudret (2008) analytical Sobol sensitivity indices.

use crate::opt::copula::{norm_inv_cdf, GaussianCopula, PreparedMarginal};
use crate::opt::samplers::SobolSeq;
use crate::opt::schema::{Distribution, SurrogateDiagnostics, SurrogateKind, UncertainVar};
use faer::linalg::solvers::SolveLstsq;
use faer::{Mat, Side};

/// Univariate orthonormal polynomial family on its standardized coordinate.
#[derive(Clone, Debug)]
pub enum PolyFamily {
    /// Probabilists' normalized Hermite polynomials on `z ~ N(0, 1)`.
    Hermite,
    /// Normalized Legendre polynomials on `u ~ Uniform(-1, 1)`.
    Legendre,
    /// Normalized Jacobi polynomials on `u = 2*(x - lo)/(hi - lo) - 1` for `Beta(alpha, beta)`.
    Jacobi { alpha: f64, beta: f64 },
    /// Discrete orthonormal polynomials constructed via the Stieltjes procedure (Gautschi 2004,
    /// §2.2.3) on standardized empirical atoms `t = (x - mean) / std`:
    /// `beta[k] * psi_{k+1}(t) = (t - alpha[k]) * psi_k(t) - beta[k-1] * psi_{k-1}(t)`
    /// (`beta[-1] = 0`, `psi_0(t) = 1`), guaranteeing exact discrete orthonormality
    /// `sum_i w_i psi_a(t_i) psi_b(t_i) = delta_{ab}` and unbiased PCE moments `c_0 = E[Y]`.
    DiscreteStieltjes { alpha: Vec<f64>, beta: Vec<f64> },
}

#[derive(Clone, Debug)]
enum InputMap {
    UnitLegendre,
    Normal { mean: f64, std: f64 },
    LogNormal { mu_ln: f64, sigma_ln: f64 },
    Uniform { lo: f64, hi: f64 },
    Beta { lo: f64, hi: f64 },
    Empirical { mean: f64, std: f64 },
    MarginCdfToStdNormal(PreparedMarginal),
    CopulaNataf,
}

/// Builds the exact discrete orthonormal polynomial recurrence `(alpha, beta)` via the Stieltjes
/// procedure on empirical support atoms `xs` with cumulative weights `cum`, returning
/// `(PolyFamily::DiscreteStieltjes, InputMap::Empirical, max_valid_degree)`.
fn build_empirical_stieltjes(
    xs: &[f64],
    cum: &[f64],
    max_deg: usize,
) -> (PolyFamily, InputMap, usize) {
    let m = xs.len();
    if m == 0 {
        return (
            PolyFamily::DiscreteStieltjes {
                alpha: Vec::new(),
                beta: Vec::new(),
            },
            InputMap::Empirical {
                mean: 0.0,
                std: 1.0,
            },
            0,
        );
    }
    let mut ws = Vec::with_capacity(m);
    let mut w_sum = 0.0;
    for i in 0..m {
        let prev = if i == 0 { 0.0 } else { cum[i - 1] };
        let w = (cum[i] - prev).max(0.0);
        ws.push(w);
        w_sum += w;
    }
    if w_sum <= 0.0 {
        let w = 1.0 / m as f64;
        ws.fill(w);
    } else {
        for w in &mut ws {
            *w /= w_sum;
        }
    }

    let mean: f64 = xs.iter().zip(&ws).map(|(&x, &w)| w * x).sum();
    let var: f64 = xs
        .iter()
        .zip(&ws)
        .map(|(&x, &w)| w * (x - mean).powi(2))
        .sum();
    if m <= 1 || var <= 1e-30 {
        return (
            PolyFamily::DiscreteStieltjes {
                alpha: Vec::new(),
                beta: Vec::new(),
            },
            InputMap::Empirical { mean, std: 1.0 },
            0,
        );
    }

    let std = var.sqrt();
    let ts: Vec<f64> = xs.iter().map(|&x| (x - mean) / std).collect();
    let deg = max_deg.min(m - 1);
    let mut alpha = Vec::with_capacity(deg);
    let mut beta = Vec::with_capacity(deg);
    let mut v_prev = vec![0.0; m];
    let mut v_cur = vec![1.0; m];
    let mut beta_prev = 0.0;

    for _ in 0..deg {
        let a_k: f64 = ws
            .iter()
            .zip(&ts)
            .zip(&v_cur)
            .map(|((&w, &t), &vc)| w * t * vc * vc)
            .sum();
        let mut r = Vec::with_capacity(m);
        let mut norm_sq = 0.0;
        for i in 0..m {
            let ri = (ts[i] - a_k) * v_cur[i] - beta_prev * v_prev[i];
            norm_sq += ws[i] * ri * ri;
            r.push(ri);
        }
        let b_k = norm_sq.max(0.0).sqrt();
        if !b_k.is_finite() || b_k <= 1e-14 {
            break;
        }
        alpha.push(a_k);
        beta.push(b_k);
        v_prev = v_cur;
        v_cur = r.into_iter().map(|ri| ri / b_k).collect();
        beta_prev = b_k;
    }

    let eff_deg = alpha.len();
    (
        PolyFamily::DiscreteStieltjes { alpha, beta },
        InputMap::Empirical { mean, std },
        eff_deg,
    )
}

fn jacobi_inv_norms(alpha: f64, beta: f64, deg: usize) -> Vec<f64> {
    let a = beta - 1.0;
    let b = alpha - 1.0;
    let ab = a + b;
    let mut inv = vec![1.0; deg + 1];
    if deg == 0 {
        return inv;
    }
    // Explicit k = 1 norm h_1 = (a + 1)(b + 1)/(a + b + 3) avoids 0/0 when a + b = -1 (e.g. Beta(0.5, 0.5))
    let mut h = (a + 1.0) * (b + 1.0) / (ab + 3.0);
    inv[1] = 1.0 / h.sqrt();
    for k in 1..deg {
        let kf = k as f64;
        h *= (kf + a + 1.0) * (kf + b + 1.0) * (2.0 * kf + ab + 1.0)
            / ((kf + 1.0) * (kf + ab + 1.0) * (2.0 * kf + ab + 3.0));
        inv[k + 1] = 1.0 / h.sqrt();
    }
    inv
}

fn eval_1d_basis_with_norms(
    family: &PolyFamily,
    inv_norms: Option<&[f64]>,
    t: f64,
    deg: usize,
) -> Vec<f64> {
    let mut out = vec![0.0; deg + 1];
    out[0] = 1.0;
    if deg == 0 {
        return out;
    }
    match family {
        PolyFamily::Hermite => {
            out[1] = t;
            for k in 1..deg {
                let kf = k as f64;
                out[k + 1] = (t * out[k] - kf.sqrt() * out[k - 1]) / (kf + 1.0).sqrt();
            }
        }
        PolyFamily::Legendre => {
            let mut p = vec![0.0; deg + 1];
            p[0] = 1.0;
            p[1] = t;
            for k in 1..deg {
                let kf = k as f64;
                p[k + 1] = ((2.0 * kf + 1.0) * t * p[k] - kf * p[k - 1]) / (kf + 1.0);
            }
            for k in 0..=deg {
                out[k] = (2.0 * k as f64 + 1.0).sqrt() * p[k];
            }
        }
        PolyFamily::Jacobi { alpha, beta } => {
            // Weight proportional to (1 - t)^a (1 + t)^b where a = beta - 1, b = alpha - 1
            let a = beta - 1.0;
            let b = alpha - 1.0;
            let mut p = vec![0.0; deg + 1];
            p[0] = 1.0;
            p[1] = 0.5 * (a - b) + 0.5 * (a + b + 2.0) * t;
            for k in 1..deg {
                let kf = k as f64;
                let ab = a + b;
                let c0 = 2.0 * (kf + 1.0) * (kf + ab + 1.0) * (2.0 * kf + ab);
                let c1 = (2.0 * kf + ab + 1.0) * (2.0 * kf + ab + 2.0) * (2.0 * kf + ab);
                let c2 = (2.0 * kf + ab + 1.0) * (a * a - b * b);
                let c3 = 2.0 * (kf + a) * (kf + b) * (2.0 * kf + ab + 2.0);
                p[k + 1] = ((c1 * t + c2) * p[k] - c3 * p[k - 1]) / c0;
            }
            let owned;
            let inv = match inv_norms {
                Some(pre) if pre.len() > deg => pre,
                _ => {
                    owned = jacobi_inv_norms(*alpha, *beta, deg);
                    &owned
                }
            };
            for k in 1..=deg {
                out[k] = p[k] * inv[k];
            }
        }
        PolyFamily::DiscreteStieltjes { alpha, beta } => {
            let n_rec = deg.min(alpha.len()).min(beta.len());
            for k in 0..n_rec {
                let prev = if k > 0 { out[k - 1] } else { 0.0 };
                let b_prev = if k > 0 { beta[k - 1] } else { 0.0 };
                out[k + 1] = ((t - alpha[k]) * out[k] - b_prev * prev) / beta[k];
            }
        }
    }
    out
}

/// Evaluates orthonormal univariate polynomials `psi_0(t) .. psi_deg(t)`.
pub fn eval_1d_basis(family: &PolyFamily, t: f64, deg: usize) -> Vec<f64> {
    eval_1d_basis_with_norms(family, None, t, deg)
}

/// Generates multi-indices `alpha` in `N_0^d` with hyperbolic norm `||alpha||_q <= p`.
pub fn multi_indices(d: usize, p: usize, q: f64) -> Vec<Vec<usize>> {
    let q = q.clamp(0.1, 1.0);
    let rhs = (p as f64).powf(q) + 1e-12;
    let mut out = Vec::new();
    let mut cur = vec![0usize; d];

    fn rec(
        idx: usize,
        d: usize,
        p: usize,
        q: f64,
        rhs: f64,
        acc_q: f64,
        cur: &mut [usize],
        out: &mut Vec<Vec<usize>>,
    ) {
        if idx == d {
            out.push(cur.to_vec());
            return;
        }
        for v in 0..=p {
            let term = if v == 0 { 0.0 } else { (v as f64).powf(q) };
            let next_q = acc_q + term;
            if next_q > rhs {
                break;
            }
            cur[idx] = v;
            rec(idx + 1, d, p, q, rhs, next_q, cur, out);
        }
        cur[idx] = 0;
    }

    rec(0, d, p, q, rhs, 0.0, &mut cur, &mut out);
    // Put constant term [0, ..., 0] first and sort by total degree ascending
    out.sort_by(|a, b| {
        let sa: usize = a.iter().sum();
        let sb: usize = b.iter().sum();
        sa.cmp(&sb).then_with(|| a.cmp(b))
    });
    out
}

/// Mara & Tarantola (2012) correlated Sobol sensitivity indices for one input variable.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CorrelatedSobol {
    /// Full first-order effect `V(E[Y | X_i]) / V(Y)` including dependence on correlated inputs.
    pub full_first: f64,
    /// Full total effect `1 - V(E[Y | Z_{\sim i | i}]) / V(Y)` in the `X_i`-first orthogonalized basis.
    pub full_total: f64,
    /// Independent first-order effect `V(E[Y | Z_{i | \sim i}]) / V(Y)` after conditioning out `X_{\sim i}`.
    pub ind_first: f64,
    /// Independent total effect `E[V(Y | X_{\sim i})] / V(Y)` (residual variance unexplained by `X_{\sim i}`).
    pub ind_total: f64,
}

/// Fitted Polynomial Chaos Expansion surrogate.
#[derive(Clone, Debug)]
pub struct Pce {
    pub dim: usize,
    pub degree: usize,
    pub q_norm: f64,
    pub basis: Vec<PolyFamily>,
    jacobi_inv_norms: Vec<Vec<f64>>,
    maps: Vec<InputMap>,
    copula: Option<GaussianCopula>,
    pub indices: Vec<Vec<usize>>,
    pub coeffs: Vec<f64>,
    pub q2_loo: f64,
    pub nrmse_loo: f64,
    pub n_train: usize,
    pub ridge: f64,
}

impl Pce {
    /// Fits a Legendre PCE directly on normalized `[0, 1]^d` inputs (mapped to `[-1, 1]^d`).
    pub fn fit_unit(
        x_unit: &[Vec<f64>],
        y: &[f64],
        max_degree: usize,
        q_norm: f64,
    ) -> Result<Self, String> {
        Self::fit(x_unit, y, None, None, max_degree, q_norm)
    }

    /// Fits a PCE surrogate on physical samples `x` and outputs `y`.
    /// When `vars` and/or `copula` are provided, selects matching Askey/Wiener orthonormal bases
    /// (Hermite, Legendre, Jacobi) or Nataf-mapped Hermite polynomials for correlated/general inputs.
    pub fn fit(
        x: &[Vec<f64>],
        y: &[f64],
        vars: Option<&[UncertainVar]>,
        copula: Option<&GaussianCopula>,
        max_degree: usize,
        q_norm: f64,
    ) -> Result<Self, String> {
        if x.is_empty() || x.len() != y.len() {
            return Err("PCE fit requires non-empty matching X and y".into());
        }
        let n = x.len();
        let d = x[0].len();
        if d == 0 {
            return Err("PCE fit requires dimension >= 1".into());
        }
        if x.iter().any(|r| r.len() != d || r.iter().any(|v| !v.is_finite()))
            || y.iter().any(|v| !v.is_finite())
        {
            return Err("PCE fit received non-finite or mismatched rows".into());
        }

        let has_corr = copula.is_some_and(|c| {
            let mut any = false;
            for i in 0..d {
                for j in 0..i {
                    if c.corr_matrix[(i, j)].abs() > 1e-12 {
                        any = true;
                    }
                }
            }
            any
        });

        let req_deg = max_degree.max(1);
        let (basis, maps, dim_max_deg): (Vec<PolyFamily>, Vec<InputMap>, Vec<usize>) = match vars {
            None => (
                vec![PolyFamily::Legendre; d],
                vec![InputMap::UnitLegendre; d],
                vec![req_deg; d],
            ),
            Some(vs) => {
                if vs.len() != d {
                    return Err("PCE vars length mismatch".into());
                }
                if has_corr && copula.is_some() {
                    (
                        vec![PolyFamily::Hermite; d],
                        vec![InputMap::CopulaNataf; d],
                        vec![req_deg; d],
                    )
                } else {
                    let mut bs = Vec::with_capacity(d);
                    let mut ms = Vec::with_capacity(d);
                    let mut dm = Vec::with_capacity(d);
                    for v in vs {
                        match &v.dist {
                            Distribution::Normal { mean, std } => {
                                bs.push(PolyFamily::Hermite);
                                ms.push(InputMap::Normal {
                                    mean: *mean,
                                    std: *std,
                                });
                                dm.push(req_deg);
                            }
                            Distribution::LogNormal { mu_ln, sigma_ln } => {
                                bs.push(PolyFamily::Hermite);
                                ms.push(InputMap::LogNormal {
                                    mu_ln: *mu_ln,
                                    sigma_ln: *sigma_ln,
                                });
                                dm.push(req_deg);
                            }
                            Distribution::Uniform { lo, hi } => {
                                bs.push(PolyFamily::Legendre);
                                ms.push(InputMap::Uniform { lo: *lo, hi: *hi });
                                dm.push(req_deg);
                            }
                            Distribution::Beta { alpha, beta, lo, hi } => {
                                bs.push(PolyFamily::Jacobi {
                                    alpha: *alpha,
                                    beta: *beta,
                                });
                                ms.push(InputMap::Beta { lo: *lo, hi: *hi });
                                dm.push(req_deg);
                            }
                            Distribution::Empirical { .. } => {
                                let pm = PreparedMarginal::from_dist(&v.dist)?;
                                if let PreparedMarginal::Empirical { xs, cum } = pm {
                                    let (fam, map, eff_deg) =
                                        build_empirical_stieltjes(&xs, &cum, req_deg);
                                    bs.push(fam);
                                    ms.push(map);
                                    dm.push(eff_deg);
                                } else {
                                    bs.push(PolyFamily::Hermite);
                                    ms.push(InputMap::MarginCdfToStdNormal(pm));
                                    dm.push(req_deg);
                                }
                            }
                            other => {
                                bs.push(PolyFamily::Hermite);
                                ms.push(InputMap::MarginCdfToStdNormal(
                                    PreparedMarginal::from_dist(other)?,
                                ));
                                dm.push(req_deg);
                            }
                        }
                    }
                    (bs, ms, dm)
                }
            }
        };

        let filtered_indices = |deg: usize| -> Vec<Vec<usize>> {
            multi_indices(d, deg, q_norm)
                .into_iter()
                .filter(|alpha| alpha.iter().enumerate().all(|(j, &a)| a <= dim_max_deg[j]))
                .collect()
        };

        // Feasible maximum degree under 0.85 * n ceiling, then select degree maximizing LOO Q^2
        let global_dim_cap: usize = dim_max_deg.iter().copied().sum();
        let mut deg_max = req_deg.min(global_dim_cap);
        let max_p = ((n as f64 * 0.85).floor() as usize).max(2);
        while deg_max > 1 && filtered_indices(deg_max).len() > max_p {
            deg_max -= 1;
        }

        // Standardize inputs and precompute 1D basis values once up to deg_max
        let cop_clone = copula.cloned();
        let mut t_coords = vec![vec![0.0; d]; n];
        for i in 0..n {
            if matches!(maps[0], InputMap::CopulaNataf)
                && let Some(c) = &cop_clone
            {
                t_coords[i] = c.to_std_normal_from_physical(&x[i]);
            } else {
                for j in 0..d {
                    t_coords[i][j] = map_scalar(&maps[j], x[i][j]);
                }
            }
        }

        let jacobi_norms_all: Vec<Vec<f64>> = basis
            .iter()
            .map(|fam| match fam {
                PolyFamily::Jacobi { alpha, beta } => jacobi_inv_norms(*alpha, *beta, deg_max),
                _ => Vec::new(),
            })
            .collect();
        let polys_all: Vec<Vec<Vec<f64>>> = (0..n)
            .map(|i| {
                (0..d)
                    .map(|j| {
                        let inv_opt = if jacobi_norms_all[j].is_empty() {
                            None
                        } else {
                            Some(jacobi_norms_all[j].as_slice())
                        };
                        eval_1d_basis_with_norms(&basis[j], inv_opt, t_coords[i][j], deg_max)
                    })
                    .collect()
            })
            .collect();

        let y_mean = y.iter().sum::<f64>() / n as f64;
        let ss_tot: f64 = y.iter().map(|&yi| (yi - y_mean).powi(2)).sum();
        let y_min = y.iter().copied().fold(f64::INFINITY, f64::min);
        let y_max = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let y_col = Mat::<f64>::from_fn(n, 1, |i, _| y[i]);

        struct FitCand {
            deg: usize,
            indices: Vec<Vec<usize>>,
            coeffs: Vec<f64>,
            q2_loo: f64,
            nrmse_loo: f64,
            ridge: f64,
        }
        let mut best: Option<FitCand> = None;

        let deg_start_cand = if deg_max == 0 { 0 } else { 1 };
        for cand_deg in deg_start_cand..=deg_max {
            let indices = filtered_indices(cand_deg);
            let p_terms = indices.len();
            let mut psi = Mat::<f64>::zeros(n, p_terms);
            for i in 0..n {
                let polys_i = &polys_all[i];
                for (m, alpha) in indices.iter().enumerate() {
                    let mut val = 1.0;
                    for j in 0..d {
                        val *= polys_i[j][alpha[j]];
                    }
                    psi[(i, m)] = val;
                }
            }

            let cond_ok = |r_mat: faer::MatRef<'_, f64>| -> bool {
                let mut r_min = f64::INFINITY;
                let mut r_max = 0.0f64;
                for k in 0..p_terms {
                    let v = r_mat[(k, k)].abs();
                    if !v.is_finite() {
                        return false;
                    }
                    r_min = r_min.min(v);
                    r_max = r_max.max(v);
                }
                r_max > 0.0 && (r_min / r_max) > 1e-12
            };

            let mut solved: Option<(Mat<f64>, Mat<f64>, f64)> = None;
            if n > p_terms {
                let qr = psi.col_piv_qr();
                if cond_ok(qr.R()) {
                    let coeffs_col = qr.solve_lstsq(&y_col);
                    let q_thin = qr.compute_thin_Q();
                    solved = Some((coeffs_col, q_thin, 0.0));
                }
            }
            if solved.is_none() {
                let lambdas = [1e-10f64, 1e-8, 1e-6, 1e-4, 1e-2];
                for &lam in &lambdas {
                    let s_lam = lam.sqrt();
                    let a_mat = Mat::<f64>::from_fn(n + p_terms, p_terms, |r, c| {
                        if r < n {
                            psi[(r, c)]
                        } else if r - n == c {
                            s_lam
                        } else {
                            0.0
                        }
                    });
                    let qr_aug = a_mat.col_piv_qr();
                    if cond_ok(qr_aug.R()) || lam == 1e-2 {
                        let y_aug = Mat::<f64>::from_fn(n + p_terms, 1, |r, _| {
                            if r < n { y[r] } else { 0.0 }
                        });
                        let coeffs_col = qr_aug.solve_lstsq(&y_aug);
                        let q_aug = qr_aug.compute_thin_Q();
                        solved = Some((coeffs_col, q_aug, lam));
                        break;
                    }
                }
            }

            let (coeffs_col, q_thin, ridge) =
                solved.ok_or_else(|| "PCE QR factorization failed".to_string())?;
            let coeffs: Vec<f64> = (0..p_terms).map(|m| coeffs_col[(m, 0)]).collect();
            let yhat = &psi * &coeffs_col;

            let mut ss_err = 0.0;
            for i in 0..n {
                let mut h_ii = 0.0;
                for k in 0..p_terms {
                    let qik = q_thin[(i, k)];
                    h_ii += qik * qik;
                }
                let denom = (1.0 - h_ii).max(1e-6);
                let e_loo = (y[i] - yhat[(i, 0)]) / denom;
                ss_err += e_loo * e_loo;
            }
            let q2_loo = if ss_tot > 0.0 {
                1.0 - ss_err / ss_tot
            } else {
                1.0
            };
            let rmse = (ss_err / n as f64).sqrt();
            let nrmse_loo = rmse / (y_max - y_min).max(1e-12);

            let take = match &best {
                None => true,
                Some(b) => {
                    (!b.q2_loo.is_finite() && q2_loo.is_finite())
                        || (q2_loo.is_finite() && q2_loo > b.q2_loo + 1e-12)
                }
            };
            if take {
                best = Some(FitCand {
                    deg: cand_deg,
                    indices,
                    coeffs,
                    q2_loo,
                    nrmse_loo,
                    ridge,
                });
            }
        }

        let best = best.ok_or_else(|| "PCE degree selection failed".to_string())?;
        let jacobi_inv_norms = jacobi_norms_all
            .into_iter()
            .map(|mut v| {
                if v.len() > best.deg + 1 {
                    v.truncate(best.deg + 1);
                }
                v
            })
            .collect();

        Ok(Self {
            dim: d,
            degree: best.deg,
            q_norm,
            basis,
            jacobi_inv_norms,
            maps,
            copula: cop_clone,
            indices: best.indices,
            coeffs: best.coeffs,
            q2_loo: best.q2_loo,
            nrmse_loo: best.nrmse_loo,
            n_train: n,
            ridge: best.ridge,
        })
    }

    /// Returns `true` when the PCE uses a copula with nonzero off-diagonal input correlations.
    pub fn is_correlated(&self) -> bool {
        let Some(c) = &self.copula else {
            return false;
        };
        let d = self.dim.min(c.dim());
        for i in 0..d {
            for j in 0..i {
                if c.corr_matrix[(i, j)].abs() > 1e-12 {
                    return true;
                }
            }
        }
        false
    }

    /// Evaluates the fitted PCE at point `x`.
    pub fn predict(&self, x: &[f64]) -> f64 {
        let d = self.dim;
        let t = if matches!(self.maps[0], InputMap::CopulaNataf)
            && let Some(c) = &self.copula
        {
            c.to_std_normal_from_physical(x)
        } else {
            (0..d)
                .map(|j| map_scalar(&self.maps[j], x.get(j).copied().unwrap_or(0.0)))
                .collect()
        };
        let polys: Vec<Vec<f64>> = (0..d)
            .map(|j| {
                let inv_opt = if self.jacobi_inv_norms.get(j).is_some_and(|v| !v.is_empty()) {
                    Some(self.jacobi_inv_norms[j].as_slice())
                } else {
                    None
                };
                eval_1d_basis_with_norms(&self.basis[j], inv_opt, t[j], self.degree)
            })
            .collect();
        let mut sum = 0.0;
        for (m, alpha) in self.indices.iter().enumerate() {
            let mut term = self.coeffs[m];
            for j in 0..d {
                term *= polys[j][alpha[j]];
            }
            sum += term;
        }
        sum
    }

    /// Analytical PCE mean (`c_0`) and variance (`sum_{m >= 1} c_m^2`).
    pub fn moments(&self) -> (f64, f64) {
        let mean = self.coeffs.first().copied().unwrap_or(0.0);
        let var: f64 = self.coeffs.iter().skip(1).map(|&c| c * c).sum();
        (mean, var)
    }

    fn sudret_independent(&self) -> Vec<(f64, f64)> {
        let d = self.dim;
        let var: f64 = self.coeffs.iter().skip(1).map(|&c| c * c).sum();
        if var <= 1e-30 {
            return vec![(0.0, 0.0); d];
        }
        let mut s_first = vec![0.0; d];
        let mut s_total = vec![0.0; d];
        for (m, alpha) in self.indices.iter().enumerate().skip(1) {
            let c2 = self.coeffs[m] * self.coeffs[m];
            let mut active_count = 0usize;
            let mut first_active = 0usize;
            for (j, &deg_j) in alpha.iter().enumerate() {
                if deg_j > 0 {
                    s_total[j] += c2;
                    first_active = j;
                    active_count += 1;
                }
            }
            if active_count == 1 {
                s_first[first_active] += c2;
            }
        }
        (0..d)
            .map(|j| ((s_first[j] / var).clamp(0.0, 1.0), (s_total[j] / var).clamp(0.0, 1.0)))
            .collect()
    }

    fn eval_hermite_z(&self, z: &[f64]) -> f64 {
        let d = self.dim;
        let polys: Vec<Vec<f64>> = (0..d)
            .map(|j| eval_1d_basis_with_norms(&PolyFamily::Hermite, None, z[j], self.degree))
            .collect();
        let mut sum = 0.0;
        for (m, alpha) in self.indices.iter().enumerate() {
            let mut term = self.coeffs[m];
            for j in 0..d {
                term *= polys[j][alpha[j]];
            }
            sum += term;
        }
        sum
    }

    fn cyclic_rotation_matrix(copula: &GaussianCopula, d: usize, k: usize) -> Option<Mat<f64>> {
        if k == 0 {
            return Some(Mat::<f64>::from_fn(d, d, |r, c| if r == c { 1.0 } else { 0.0 }));
        }
        let perm = |r: usize| (r + k) % d;
        let mut r_k = Mat::<f64>::from_fn(d, d, |r, c| {
            copula.corr_matrix[(perm(r), perm(c))]
        });
        let llt_k = match r_k.llt(Side::Lower) {
            Ok(l) => l,
            Err(_) => {
                for i in 0..d {
                    r_k[(i, i)] += 1e-8;
                }
                r_k.llt(Side::Lower).ok()?
            }
        };
        let l_k = llt_k.L();
        let l_0 = copula.l_factor();
        // Forward solve L_k * Q_k = P_k * L_0
        let mut q_k = Mat::<f64>::zeros(d, d);
        for col in 0..d {
            for r in 0..d {
                let mut sum = l_0[(perm(r), col)];
                for s in 0..r {
                    sum -= l_k[(r, s)] * q_k[(s, col)];
                }
                q_k[(r, col)] = sum / l_k[(r, r)].max(1e-12);
            }
        }
        Some(q_k)
    }

    /// Computes Mara & Tarantola (2012) correlated Sobol indices (`full_first`, `full_total`,
    /// `ind_first`, `ind_total`) for every variable via `d` cyclic orthogonal Cholesky rotations
    /// `Q_k = L_k^{-1} P_k L_0`. Uses exact Hermite basis rotation for total-degree basis size
    /// `<= 400`, falling back to QMC Saltelli/Jansen on the rotated PCE when `P > 400`.
    pub fn sobol_indices_correlated(&self) -> Vec<CorrelatedSobol> {
        let d = self.dim;
        if !self.is_correlated() {
            return self
                .sudret_independent()
                .into_iter()
                .map(|(s1, st)| CorrelatedSobol {
                    full_first: s1,
                    full_total: st,
                    ind_first: s1,
                    ind_total: st,
                })
                .collect();
        }
        let var: f64 = self.coeffs.iter().skip(1).map(|&c| c * c).sum();
        if var <= 1e-30 || d == 0 || self.degree == 0 {
            return vec![
                CorrelatedSobol {
                    full_first: 0.0,
                    full_total: 0.0,
                    ind_first: 0.0,
                    ind_total: 0.0,
                };
                d
            ];
        }
        let Some(copula) = &self.copula else {
            return self
                .sudret_independent()
                .into_iter()
                .map(|(s1, st)| CorrelatedSobol {
                    full_first: s1,
                    full_total: st,
                    ind_first: s1,
                    ind_total: st,
                })
                .collect();
        };

        let mut full_first = vec![0.0; d];
        let mut full_total = vec![0.0; d];
        let mut ind_first = vec![0.0; d];
        let mut ind_total = vec![0.0; d];

        let can_exact_rotate = self.indices.len() <= 400 && binom_le_cap(d + self.degree, self.degree, 400);
        if can_exact_rotate {
            let full = multi_indices(d, self.degree, 1.0);
            let total_p = full.len();
            let mut deg_start = vec![0usize; self.degree + 1];
            let mut deg_end = vec![0usize; self.degree + 1];
            let mut cur_s = 0usize;
            for (pos, alpha) in full.iter().enumerate() {
                let s: usize = alpha.iter().sum();
                while cur_s < s {
                    deg_end[cur_s] = pos;
                    cur_s += 1;
                    deg_start[cur_s] = pos;
                }
            }
            deg_end[cur_s] = total_p;

            let mut c0 = vec![0.0; total_p];
            for (m, alpha) in self.indices.iter().enumerate() {
                let s: usize = alpha.iter().sum();
                if let Ok(rel) = full[deg_start[s]..deg_end[s]].binary_search(alpha) {
                    c0[deg_start[s] + rel] = self.coeffs[m];
                }
            }

            let record_rot = |c_rot: &[f64],
                              k: usize,
                              ff: &mut [f64],
                              ft: &mut [f64],
                              ind_f: &mut [f64],
                              ind_t: &mut [f64]| {
                let prev = (k + d - 1) % d;
                for (m, alpha) in full.iter().enumerate().skip(1) {
                    let c2 = c_rot[m] * c_rot[m];
                    if alpha[0] > 0 {
                        ft[k] += c2;
                        if (1..d).all(|j| alpha[j] == 0) {
                            ff[k] += c2;
                        }
                    }
                    if alpha[d - 1] > 0 {
                        ind_t[prev] += c2;
                        if (0..(d - 1)).all(|j| alpha[j] == 0) {
                            ind_f[prev] += c2;
                        }
                    }
                }
            };

            // k = 0 uses c0 directly
            record_rot(
                &c0,
                0,
                &mut full_first,
                &mut full_total,
                &mut ind_first,
                &mut ind_total,
            );

            let mut tmp_a = vec![0usize; d];
            let mut tmp_b = vec![0usize; d];
            for k in 1..d {
                let Some(q_k) = Self::cyclic_rotation_matrix(copula, d, k) else {
                    continue;
                };
                // A = Q_k^T so Z^{(0)} = A * Z^{(k)}
                let mut a_mat = vec![vec![0.0; d]; d];
                for j in 0..d {
                    for r in 0..d {
                        a_mat[j][r] = q_k[(r, j)];
                    }
                }
                let mut c_rot = vec![0.0; total_p];
                c_rot[0] = c0[0];
                let mut u_prev = vec![1.0f64];
                for s in 1..=self.degree {
                    let n_prev = deg_end[s - 1] - deg_start[s - 1];
                    let n_cur = deg_end[s] - deg_start[s];
                    let prev_slice = &full[deg_start[s - 1]..deg_end[s - 1]];
                    let cur_slice = &full[deg_start[s]..deg_end[s]];
                    let mut u_cur = vec![0.0f64; n_cur * n_cur];
                    for row in 0..n_cur {
                        let alpha = &cur_slice[row];
                        let j = (0..d).find(|&idx| alpha[idx] > 0).unwrap();
                        let inv_sqrt = 1.0 / (alpha[j] as f64).sqrt();
                        tmp_a.copy_from_slice(alpha);
                        tmp_a[j] -= 1;
                        let p_row = prev_slice.binary_search(&tmp_a).unwrap();
                        for p_col in 0..n_prev {
                            let u_val = u_prev[p_row * n_prev + p_col];
                            if u_val == 0.0 {
                                continue;
                            }
                            let beta = &prev_slice[p_col];
                            tmp_b.copy_from_slice(beta);
                            for r in 0..d {
                                let ajr = a_mat[j][r];
                                if ajr.abs() <= 1e-16 {
                                    continue;
                                }
                                tmp_b[r] += 1;
                                let c_col = cur_slice.binary_search(&tmp_b).unwrap();
                                tmp_b[r] -= 1;
                                u_cur[row * n_cur + c_col] +=
                                    ajr * inv_sqrt * ((beta[r] + 1) as f64).sqrt() * u_val;
                            }
                        }
                    }
                    for c_col in 0..n_cur {
                        let mut acc = 0.0;
                        for row in 0..n_cur {
                            acc += c0[deg_start[s] + row] * u_cur[row * n_cur + c_col];
                        }
                        c_rot[deg_start[s] + c_col] = acc;
                    }
                    u_prev = u_cur;
                }
                record_rot(
                    &c_rot,
                    k,
                    &mut full_first,
                    &mut full_total,
                    &mut ind_first,
                    &mut ind_total,
                );
            }

            return (0..d)
                .map(|j| CorrelatedSobol {
                    full_first: (full_first[j] / var).clamp(0.0, 1.0),
                    full_total: (full_total[j] / var).clamp(0.0, 1.0),
                    ind_first: (ind_first[j] / var).clamp(0.0, 1.0),
                    ind_total: (ind_total[j] / var).clamp(0.0, 1.0),
                })
                .collect();
        }

        // Guarded fallback for P > 400: QMC Saltelli/Jansen on the rotated PCE in N(0, I_d)
        let nb = 1024usize;
        let mean_y = self.coeffs[0];
        let mut sb = SobolSeq::new(2 * d, true, 0x5043_4553);
        let raw = sb.draw(nb);
        let z_a: Vec<Vec<f64>> = raw
            .iter()
            .map(|r| r[..d].iter().map(|&u| norm_inv_cdf(u)).collect())
            .collect();
        let z_b: Vec<Vec<f64>> = raw
            .iter()
            .map(|r| r[d..].iter().map(|&u| norm_inv_cdf(u)).collect())
            .collect();

        let mut z0 = vec![0.0; d];
        let mut z_ab_first = vec![0.0; d];
        let mut z_ab_last = vec![0.0; d];
        for k in 0..d {
            let Some(q_k) = Self::cyclic_rotation_matrix(copula, d, k) else {
                continue;
            };
            let prev = (k + d - 1) % d;
            let mut eval_rot = |zr: &[f64]| -> f64 {
                for j in 0..d {
                    let mut acc = 0.0;
                    for r in 0..d {
                        acc += q_k[(r, j)] * zr[r];
                    }
                    z0[j] = acc;
                }
                self.eval_hermite_z(&z0)
            };
            let mut ff_acc = 0.0;
            let mut ft_acc = 0.0;
            let mut if_acc = 0.0;
            let mut it_acc = 0.0;
            for m in 0..nb {
                let ya = eval_rot(&z_a[m]);
                let yb = eval_rot(&z_b[m]);
                z_ab_first.copy_from_slice(&z_a[m]);
                z_ab_first[0] = z_b[m][0];
                let y_abf = eval_rot(&z_ab_first);
                ff_acc += (yb - mean_y) * (y_abf - ya);
                ft_acc += (ya - y_abf) * (ya - y_abf);

                z_ab_last.copy_from_slice(&z_a[m]);
                z_ab_last[d - 1] = z_b[m][d - 1];
                let y_abl = eval_rot(&z_ab_last);
                if_acc += (yb - mean_y) * (y_abl - ya);
                it_acc += (ya - y_abl) * (ya - y_abl);
            }
            let nf = nb as f64;
            let ff = (ff_acc / nf / var).clamp(0.0, 1.0);
            let ft = (0.5 * ft_acc / nf / var).clamp(0.0, 1.0).max(ff);
            let inf = (if_acc / nf / var).clamp(0.0, 1.0);
            let int = (0.5 * it_acc / nf / var).clamp(0.0, 1.0).max(inf);
            full_first[k] = ff;
            full_total[k] = ft;
            ind_first[prev] = inf;
            ind_total[prev] = int;
        }

        (0..d)
            .map(|j| CorrelatedSobol {
                full_first: full_first[j],
                full_total: full_total[j],
                ind_first: ind_first[j],
                ind_total: ind_total[j],
            })
            .collect()
    }

    /// Analytical Sudret (2008) Sobol first-order and total-effect indices `(S_i, S_{Ti})`
    /// for independent inputs, or order-invariant Mara & Tarantola (2012) `(full_first, full_total)`
    /// when inputs are correlated (preserving `0 <= S_i <= S_{Ti} <= 1`).
    pub fn sobol_indices(&self) -> Vec<(f64, f64)> {
        if self.is_correlated() {
            self.sobol_indices_correlated()
                .into_iter()
                .map(|s| (s.full_first, s.full_total))
                .collect()
        } else {
            self.sudret_independent()
        }
    }

    /// Builds [`SurrogateDiagnostics`] from analytical hat-matrix LOO metrics.
    pub fn loo_diagnostics(&self, output_name: &str) -> SurrogateDiagnostics {
        let mut notes = Vec::new();
        if self.q2_loo < 0.95 {
            notes.push(format!(
                "PCE LOO Q² = {:.3} < 0.95 for '{}' (n = {}, deg = {})",
                self.q2_loo, output_name, self.n_train, self.degree
            ));
        }
        if self.is_correlated() {
            notes.push(
                "Correlated inputs: Sobol indices use Mara–Tarantola (2012) full-effect Cholesky rotations (call sobol_indices_correlated for independent components)"
                    .to_string(),
            );
        }
        let warning = if notes.is_empty() {
            None
        } else {
            Some(notes.join("; "))
        };
        SurrogateDiagnostics {
            output_name: output_name.to_string(),
            kind: SurrogateKind::Pce,
            q2_loo: self.q2_loo,
            nrmse: self.nrmse_loo,
            n_train: self.n_train,
            warning,
        }
    }
}

fn binom_le_cap(n: usize, k: usize, cap: usize) -> bool {
    let k = k.min(n - k);
    let mut num = 1u128;
    for i in 1..=k {
        num = num.saturating_mul((n - k + i) as u128) / (i as u128);
        if num > cap as u128 {
            return false;
        }
    }
    true
}

fn map_scalar(map: &InputMap, x: f64) -> f64 {
    match map {
        InputMap::UnitLegendre => 2.0 * x.clamp(0.0, 1.0) - 1.0,
        InputMap::Normal { mean, std } => (x - mean) / std.max(1e-15),
        InputMap::LogNormal { mu_ln, sigma_ln } => (x.max(1e-300).ln() - mu_ln) / sigma_ln.max(1e-15),
        InputMap::Uniform { lo, hi } | InputMap::Beta { lo, hi } => {
            2.0 * ((x - lo) / (hi - lo).max(1e-15)) - 1.0
        }
        InputMap::Empirical { mean, std } => (x - mean) / std.max(1e-15),
        InputMap::MarginCdfToStdNormal(pm) => {
            let u = pm.cdf_midstep(x);
            norm_inv_cdf(u)
        }
        InputMap::CopulaNataf => x,
    }
}

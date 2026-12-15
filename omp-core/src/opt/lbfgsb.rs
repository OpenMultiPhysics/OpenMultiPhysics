//! Box-constrained L-BFGS-B optimizer (Byrd, Lu, Nocedal & Zhu 1995) and Augmented
//! Lagrangian constrained wrapper (`slsqp_penalty`).

use faer::linalg::solvers::SolveLstsq;
use faer::Mat;
use std::cell::RefCell;

/// Configuration for [`minimize_box`].
#[derive(Clone, Debug)]
pub struct LbfgsbConfig {
    pub max_iter: usize,
    pub m: usize,
    pub gtol: f64,
    pub ftol: f64,
    pub max_evals: usize,
}

impl Default for LbfgsbConfig {
    fn default() -> Self {
        Self {
            max_iter: 200,
            m: 10,
            gtol: 1e-8,
            ftol: 1e-12,
            max_evals: 500,
        }
    }
}

/// Output of [`minimize_box`].
#[derive(Clone, Debug)]
pub struct LbfgsbResult {
    pub x: Vec<f64>,
    pub f: f64,
    pub evals: usize,
    pub converged: bool,
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn clamp_box(x: &[f64], lo: &[f64], hi: &[f64]) -> Vec<f64> {
    x.iter()
        .enumerate()
        .map(|(i, &v)| v.clamp(lo[i], hi[i]))
        .collect()
}

fn proj_grad_inf_scaled(x: &[f64], f: f64, g: &[f64], lo: &[f64], hi: &[f64]) -> f64 {
    let scale = f.abs().max(1.0);
    let mut m = 0.0f64;
    for i in 0..x.len() {
        let gi = g[i] / scale;
        let p = (x[i] - gi).clamp(lo[i], hi[i]) - x[i];
        m = m.max(p.abs());
    }
    m
}

enum LineSearchOutcome {
    Accepted { x: Vec<f64>, f: f64, g: Vec<f64> },
    AcceptedBudgetExhausted { x: Vec<f64>, f: f64 },
    Failed,
}

fn next_backtrack_step(
    alpha: f64,
    f: f64,
    gd: f64,
    f_try: f64,
    prev: Option<(f64, f64)>,
) -> f64 {
    let lo_step = 0.1 * alpha;
    let hi_step = 0.5 * alpha;
    if !f_try.is_finite() {
        return (0.25 * alpha).clamp(lo_step, hi_step);
    }
    let raw = match prev {
        None => {
            let denom = 2.0 * (f_try - f - gd * alpha);
            if denom > 1e-30 {
                -(gd * alpha * alpha) / denom
            } else {
                0.5 * alpha
            }
        }
        Some((a1, f1)) => {
            let a2 = alpha;
            let da = a2 - a1;
            let denom = a1 * a1 * a2 * a2 * da;
            if denom.abs() > 1e-30 {
                let r1 = f1 - f - gd * a1;
                let r2 = f_try - f - gd * a2;
                let a = (a1 * a1 * r2 - a2 * a2 * r1) / denom;
                let b = (-a1 * a1 * a1 * r2 + a2 * a2 * a2 * r1) / denom;
                let disc = b * b - 3.0 * a * gd;
                if disc >= 0.0 {
                    let sq = disc.sqrt();
                    if b >= 0.0 {
                        let d_q = b + sq;
                        if d_q > 1e-30 {
                            -gd / d_q
                        } else {
                            0.5 * alpha
                        }
                    } else if a.abs() > 1e-30 {
                        (-b + sq) / (3.0 * a)
                    } else {
                        0.5 * alpha
                    }
                } else {
                    0.5 * alpha
                }
            } else {
                0.5 * alpha
            }
        }
    };
    if raw.is_finite() {
        raw.clamp(lo_step, hi_step)
    } else {
        0.5 * alpha
    }
}

#[allow(clippy::too_many_arguments)]
fn backtracking_line_search(
    x: &[f64],
    f: f64,
    d_search: &[f64],
    gd: f64,
    lo: &[f64],
    hi: &[f64],
    max_evals: usize,
    evals: &mut usize,
    eval_f_only: &mut Option<&mut dyn FnMut(&[f64]) -> f64>,
    eval_fg: &mut dyn FnMut(&[f64]) -> (f64, Vec<f64>),
) -> LineSearchOutcome {
    let d = x.len();
    let mut alpha = 1.0f64;
    let mut prev: Option<(f64, f64)> = None;

    for _ in 0..10 {
        if *evals >= max_evals {
            break;
        }
        let x_try: Vec<f64> = (0..d)
            .map(|i| (x[i] + alpha * d_search[i]).clamp(lo[i], hi[i]))
            .collect();
        if x_try.iter().any(|v| !v.is_finite()) {
            alpha *= 0.25;
            continue;
        }

        if let Some(ref mut ef) = *eval_f_only {
            let f_try = ef(&x_try);
            *evals += 1;
            if f_try.is_finite() && f_try <= f + 1e-4 * alpha * gd {
                if *evals >= max_evals {
                    return LineSearchOutcome::AcceptedBudgetExhausted { x: x_try, f: f_try };
                }
                let (f_full, g_try) = eval_fg(&x_try);
                *evals += 1;
                if f_full.is_finite() && g_try.iter().all(|v| v.is_finite()) {
                    return LineSearchOutcome::Accepted {
                        x: x_try,
                        f: f_full,
                        g: g_try,
                    };
                }
                return LineSearchOutcome::AcceptedBudgetExhausted { x: x_try, f: f_try };
            }
            let alpha_next = next_backtrack_step(alpha, f, gd, f_try, prev);
            if f_try.is_finite() {
                prev = Some((alpha, f_try));
            }
            alpha = alpha_next;
        } else {
            let (f_try, g_try) = eval_fg(&x_try);
            *evals += 1;
            if f_try.is_finite()
                && g_try.iter().all(|v| v.is_finite())
                && f_try <= f + 1e-4 * alpha * gd
            {
                return LineSearchOutcome::Accepted {
                    x: x_try,
                    f: f_try,
                    g: g_try,
                };
            }
            let alpha_next = next_backtrack_step(alpha, f, gd, f_try, prev);
            if f_try.is_finite() {
                prev = Some((alpha, f_try));
            }
            alpha = alpha_next;
        }
    }
    LineSearchOutcome::Failed
}

/// Minimizes `f(x)` subject to box bounds `lo <= x <= hi` using compact L-BFGS-B.
pub fn minimize_box(
    x0: &[f64],
    lo: &[f64],
    hi: &[f64],
    cfg: &LbfgsbConfig,
    eval: &mut dyn FnMut(&[f64]) -> (f64, Vec<f64>),
) -> LbfgsbResult {
    minimize_box_core(x0, lo, hi, cfg, None, eval)
}

/// Minimizes `f(x)` subject to box bounds `lo <= x <= hi` using compact L-BFGS-B,
/// calling `eval_f` (value-only) during line search and `eval_fg` only at accepted points.
pub fn minimize_box_split(
    x0: &[f64],
    lo: &[f64],
    hi: &[f64],
    cfg: &LbfgsbConfig,
    eval_f: &mut dyn FnMut(&[f64]) -> f64,
    eval_fg: &mut dyn FnMut(&[f64]) -> (f64, Vec<f64>),
) -> LbfgsbResult {
    minimize_box_core(x0, lo, hi, cfg, Some(eval_f), eval_fg)
}

fn minimize_box_core(
    x0: &[f64],
    lo: &[f64],
    hi: &[f64],
    cfg: &LbfgsbConfig,
    mut eval_f_only: Option<&mut dyn FnMut(&[f64]) -> f64>,
    eval_fg: &mut dyn FnMut(&[f64]) -> (f64, Vec<f64>),
) -> LbfgsbResult {
    let d = x0.len();
    if d == 0 {
        let (f, _) = eval_fg(x0);
        return LbfgsbResult {
            x: Vec::new(),
            f,
            evals: 1,
            converged: true,
        };
    }

    let mut x = clamp_box(x0, lo, hi);
    if x.iter().any(|v| !v.is_finite()) {
        return LbfgsbResult {
            x,
            f: f64::NAN,
            evals: 0,
            converged: false,
        };
    }
    let (mut f, mut g) = eval_fg(&x);
    let mut evals = 1usize;
    if !f.is_finite() || g.iter().any(|v| !v.is_finite()) {
        return LbfgsbResult {
            x,
            f,
            evals,
            converged: false,
        };
    }

    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(cfg.m);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(cfg.m);
    let mut theta = 1.0f64;
    let mut converged = false;

    for _it in 0..cfg.max_iter {
        if evals >= cfg.max_evals {
            break;
        }
        if proj_grad_inf_scaled(&x, f, &g, lo, hi) <= cfg.gtol {
            converged = true;
            break;
        }

        let mut k = s_hist.len();
        // Compact representation: B = theta * I - W * M * W^T
        // W = [Y, theta * S] (d x 2k), M^{-1} = [[-D, L^T], [L, theta * S^T S]] (2k x 2k)
        let mut w_mat = Mat::<f64>::zeros(d, 2 * k);
        let mut minv_mat = Mat::<f64>::zeros(2 * k, 2 * k);
        let mut m_mat = Mat::<f64>::zeros(2 * k, 2 * k);
        if k > 0 {
            for col in 0..k {
                for row in 0..d {
                    w_mat[(row, col)] = y_hist[col][row];
                    w_mat[(row, k + col)] = theta * s_hist[col][row];
                }
            }
            for i in 0..k {
                for j in 0..k {
                    let sty = dot(&s_hist[i], &y_hist[j]);
                    if i == j {
                        minv_mat[(i, i)] = -sty;
                    } else if i > j {
                        minv_mat[(k + i, j)] = sty;
                        minv_mat[(j, k + i)] = sty;
                    }
                    let sts = theta * dot(&s_hist[i], &s_hist[j]);
                    minv_mat[(k + i, k + j)] = sts;
                }
            }
            let eye = Mat::<f64>::from_fn(2 * k, 2 * k, |i, j| if i == j { 1.0 } else { 0.0 });
            m_mat = minv_mat.col_piv_qr().solve_lstsq(&eye);
            let mut m_ok = true;
            for r in 0..(2 * k) {
                for c in 0..=r {
                    let sym = 0.5 * (m_mat[(r, c)] + m_mat[(c, r)]);
                    if !sym.is_finite() {
                        m_ok = false;
                        break;
                    }
                    m_mat[(r, c)] = sym;
                    m_mat[(c, r)] = sym;
                }
                if !m_ok {
                    break;
                }
            }
            if !m_ok {
                s_hist.clear();
                y_hist.clear();
                theta = 1.0;
                k = 0;
            }
        }

        // --- Algorithm CP: Incremental Generalized Cauchy Point (Byrd, Lu, Nocedal & Zhu 1995) ---
        let mut t_break = vec![f64::INFINITY; d];
        let mut dir_d = vec![0.0f64; d];
        let mut n_free = 0usize;
        for i in 0..d {
            if g[i] < 0.0 && x[i] < hi[i] {
                t_break[i] = (x[i] - hi[i]) / g[i];
                dir_d[i] = -g[i];
                n_free += 1;
            } else if g[i] > 0.0 && x[i] > lo[i] {
                t_break[i] = (x[i] - lo[i]) / g[i];
                dir_d[i] = -g[i];
                n_free += 1;
            }
        }

        let mut order: Vec<usize> = (0..d).collect();
        order.sort_by(|&a, &b| t_break[a].total_cmp(&t_break[b]));

        let mut xc = x.clone();
        let k2 = 2 * k;
        let wt_v = |vec: &[f64]| -> Vec<f64> {
            let mut res = vec![0.0; k2];
            for c in 0..k2 {
                let mut acc = 0.0;
                for r in 0..d {
                    acc += w_mat[(r, c)] * vec[r];
                }
                res[c] = acc;
            }
            res
        };
        let quad_m = |p: &[f64]| -> f64 {
            let mut acc = 0.0;
            for r in 0..k2 {
                let mut row_dot = 0.0;
                for c in 0..k2 {
                    row_dot += m_mat[(r, c)] * p[c];
                }
                acc += p[r] * row_dot;
            }
            acc
        };

        let mut p = if k > 0 { wt_v(&dir_d) } else { Vec::new() };
        let mut c_vec = vec![0.0f64; k2];
        let mut fp = -dot(&dir_d, &dir_d);
        let mut fpp = -theta * fp - if k > 0 { quad_m(&p) } else { 0.0 };

        let mut t_old = 0.0f64;
        let mut t_final = 0.0f64;
        let mut idx = 0usize;
        let mut w_j = vec![0.0f64; k2];
        let mut m_wj = vec![0.0f64; k2];

        while idx < d && n_free > 0 {
            let tb = t_break[order[idx]];
            if !tb.is_finite() {
                if fp < 0.0 {
                    let dt_min = if fpp > 1e-16 * fp.abs() {
                        (-fp / fpp).max(0.0)
                    } else {
                        1.0
                    };
                    t_final = t_old + dt_min;
                    for q in 0..k2 {
                        c_vec[q] += dt_min * p[q];
                    }
                } else {
                    t_final = t_old;
                }
                break;
            }
            let dt_step = (tb - t_old).max(0.0);
            let dt_min = if fpp > 1e-16 * fp.abs() {
                (-fp / fpp).max(0.0)
            } else {
                f64::INFINITY
            };
            if dt_min < dt_step {
                t_final = t_old + dt_min;
                for q in 0..k2 {
                    c_vec[q] += dt_min * p[q];
                }
                break;
            }

            for q in 0..k2 {
                c_vec[q] += dt_step * p[q];
            }
            fp += dt_step * fpp;
            t_old = tb;
            t_final = tb;

            let tie_lim = if tb > 0.0 { tb * (1.0 + 1e-14) } else { 0.0 };
            while idx < d && t_break[order[idx]] <= tie_lim {
                let j = order[idx];
                idx += 1;
                if dir_d[j] == 0.0 {
                    continue;
                }
                let bound = if g[j] < 0.0 { hi[j] } else { lo[j] };
                xc[j] = bound;
                let z_j = bound - x[j];
                let g_j = g[j];
                dir_d[j] = 0.0;
                n_free -= 1;

                if k > 0 {
                    for q in 0..k2 {
                        w_j[q] = w_mat[(j, q)];
                    }
                    for r in 0..k2 {
                        let mut acc = 0.0;
                        for col in 0..k2 {
                            acc += m_mat[(r, col)] * w_j[col];
                        }
                        m_wj[r] = acc;
                    }
                    let c_mw: f64 = c_vec.iter().zip(m_wj.iter()).map(|(a, b)| a * b).sum();
                    let p_mw: f64 = p.iter().zip(m_wj.iter()).map(|(a, b)| a * b).sum();
                    let w_mw: f64 = w_j.iter().zip(m_wj.iter()).map(|(a, b)| a * b).sum();

                    fp += g_j * (g_j + theta * z_j - c_mw);
                    fpp += -theta * g_j * g_j - 2.0 * g_j * p_mw - g_j * g_j * w_mw;
                    for q in 0..k2 {
                        p[q] += g_j * w_j[q];
                    }
                } else {
                    fp += g_j * (g_j + theta * z_j);
                    fpp -= theta * g_j * g_j;
                }
            }

            if n_free == 0 || fp >= 0.0 {
                break;
            }
        }

        for i in 0..d {
            if dir_d[i] != 0.0 {
                xc[i] = (x[i] + t_final * dir_d[i]).clamp(lo[i], hi[i]);
            } else {
                xc[i] = xc[i].clamp(lo[i], hi[i]);
            }
        }

        // --- Subspace minimization on free variables ---
        let free: Vec<usize> = (0..d)
            .filter(|&i| xc[i] > lo[i] + 1e-14 && xc[i] < hi[i] - 1e-14)
            .collect();
        let mut x_bar = xc.clone();
        if !free.is_empty() && xc.iter().all(|v| v.is_finite()) {
            let mc: Vec<f64> = if k > 0 {
                (0..k2)
                    .map(|r| (0..k2).map(|c_idx| m_mat[(r, c_idx)] * c_vec[c_idx]).sum())
                    .collect()
            } else {
                Vec::new()
            };
            let r_c: Vec<f64> = free
                .iter()
                .map(|&i| {
                    let w_mc = if k > 0 {
                        (0..k2).map(|c_idx| w_mat[(i, c_idx)] * mc[c_idx]).sum::<f64>()
                    } else {
                        0.0
                    };
                    g[i] + theta * (xc[i] - x[i]) - w_mc
                })
                .collect();

            let mut d_free = if k > 0 {
                let nf = free.len();
                let wf = Mat::<f64>::from_fn(nf, k2, |r, c| w_mat[(free[r], c)]);
                let wft_wf = wf.transpose() * wf.as_ref();
                let ksub = Mat::<f64>::from_fn(k2, k2, |r, c| {
                    minv_mat[(r, c)] - (1.0 / theta) * wft_wf[(r, c)]
                });
                let rc_col = Mat::<f64>::from_fn(nf, 1, |r, _| r_c[r]);
                let rhs = wf.transpose() * rc_col.as_ref();
                let sol = ksub.col_piv_qr().solve_lstsq(&rhs);
                let corr = &wf * &sol;
                (0..nf)
                    .map(|r| -(1.0 / theta) * r_c[r] - (1.0 / (theta * theta)) * corr[(r, 0)])
                    .collect::<Vec<f64>>()
            } else {
                r_c.iter().map(|&v| -v / theta).collect()
            };

            if dot(&r_c, &d_free) >= 0.0 || d_free.iter().any(|v| !v.is_finite()) {
                d_free = r_c.iter().map(|&v| -v).collect();
            }

            let mut alpha_max = 1.0f64;
            for (idx_f, &j) in free.iter().enumerate() {
                let df = d_free[idx_f];
                if df > 1e-16 {
                    alpha_max = alpha_max.min((hi[j] - xc[j]) / df);
                } else if df < -1e-16 {
                    alpha_max = alpha_max.min((lo[j] - xc[j]) / df);
                }
            }
            alpha_max = alpha_max.clamp(0.0, 1.0);
            for (idx_f, &j) in free.iter().enumerate() {
                x_bar[j] = (xc[j] + alpha_max * d_free[idx_f]).clamp(lo[j], hi[j]);
            }
        }

        // --- Feasible safeguarded cubic-backtracking Armijo line search ---
        let mut d_search: Vec<f64> = (0..d).map(|i| x_bar[i] - x[i]).collect();
        let mut gd = if d_search.iter().all(|v| v.is_finite()) {
            dot(&g, &d_search)
        } else {
            0.0
        };
        if gd >= 0.0 || !gd.is_finite() {
            let g_inf = g.iter().fold(0.0f64, |m, &v| m.max(v.abs())).max(1.0);
            for i in 0..d {
                d_search[i] = (x[i] - g[i] / g_inf).clamp(lo[i], hi[i]) - x[i];
            }
            gd = dot(&g, &d_search);
            if gd >= 0.0 || !gd.is_finite() {
                converged = true;
                break;
            }
        }

        let mut outcome = backtracking_line_search(
            &x,
            f,
            &d_search,
            gd,
            lo,
            hi,
            cfg.max_evals,
            &mut evals,
            &mut eval_f_only,
            eval_fg,
        );

        if matches!(outcome, LineSearchOutcome::Failed)
            && evals < cfg.max_evals
            && !s_hist.is_empty()
        {
            s_hist.clear();
            y_hist.clear();
            theta = 1.0;
            let g_inf = g.iter().fold(0.0f64, |m, &v| m.max(v.abs())).max(1.0);
            for i in 0..d {
                d_search[i] = (x[i] - g[i] / g_inf).clamp(lo[i], hi[i]) - x[i];
            }
            gd = dot(&g, &d_search);
            if gd < 0.0 && gd.is_finite() {
                outcome = backtracking_line_search(
                    &x,
                    f,
                    &d_search,
                    gd,
                    lo,
                    hi,
                    cfg.max_evals,
                    &mut evals,
                    &mut eval_f_only,
                    eval_fg,
                );
            }
        }

        let (x_try, f_try, g_try) = match outcome {
            LineSearchOutcome::Accepted { x, f, g } => (x, f, g),
            LineSearchOutcome::AcceptedBudgetExhausted { x: xb, f: fb } => {
                x = xb;
                f = fb;
                break;
            }
            LineSearchOutcome::Failed => break,
        };

        let s_vec: Vec<f64> = (0..d).map(|i| x_try[i] - x[i]).collect();
        let y_vec: Vec<f64> = (0..d).map(|i| g_try[i] - g[i]).collect();
        let sy = dot(&s_vec, &y_vec);
        let ss = dot(&s_vec, &s_vec);
        let yy = dot(&y_vec, &y_vec);
        if sy > 1e-12 * (ss * yy + 1e-30).sqrt() {
            if s_hist.len() == cfg.m {
                s_hist.remove(0);
                y_hist.remove(0);
            }
            s_hist.push(s_vec);
            y_hist.push(y_vec);
            theta = (yy / sy).clamp(1e-10, 1e10);
        }

        let rel_df = (f - f_try).abs() / f.abs().max(f_try.abs()).max(1.0);
        x = x_try;
        f = f_try;
        g = g_try;
        if rel_df <= cfg.ftol {
            converged = true;
            break;
        }
    }

    LbfgsbResult {
        x,
        f,
        evals,
        converged,
    }
}

struct PenaltyCache {
    evals: usize,
    last_fg: Option<(Vec<u64>, f64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>)>,
    last_f: Option<(Vec<u64>, f64, Vec<f64>)>,
}

fn to_bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

fn eval_fg_cached(
    pt: &[f64],
    cache: &RefCell<PenaltyCache>,
    eval_fg: &mut dyn FnMut(&[f64]) -> (f64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>),
) -> (f64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
    let bits = to_bits(pt);
    {
        let c = cache.borrow();
        if let Some((ref cb, f, ref gf, ref gv, ref jg)) = c.last_fg
            && *cb == bits
        {
            return (f, gf.clone(), gv.clone(), jg.clone());
        }
    }
    let (f, gf, gv, jg) = eval_fg(pt);
    let mut c = cache.borrow_mut();
    c.evals += 1;
    c.last_f = Some((bits.clone(), f, gv.clone()));
    c.last_fg = Some((bits, f, gf.clone(), gv.clone(), jg.clone()));
    (f, gf, gv, jg)
}

fn eval_f_cached(
    pt: &[f64],
    cache: &RefCell<PenaltyCache>,
    eval_f: &mut dyn FnMut(&[f64]) -> (f64, Vec<f64>),
) -> (f64, Vec<f64>) {
    let bits = to_bits(pt);
    {
        let c = cache.borrow();
        if let Some((ref cb, f, _, ref gv, _)) = c.last_fg
            && *cb == bits
        {
            return (f, gv.clone());
        }
        if let Some((ref cb, f, ref gv)) = c.last_f
            && *cb == bits
        {
            return (f, gv.clone());
        }
    }
    let (f, gv) = eval_f(pt);
    let mut c = cache.borrow_mut();
    c.evals += 1;
    c.last_f = Some((bits, f, gv.clone()));
    (f, gv)
}

/// Smooth Augmented Lagrangian / penalty wrapper over [`minimize_box`] for problems with
/// inequality constraints `g_m(x) <= 0` (SLSQP-style smooth penalty solver).
/// `eval` returns `(f, grad_f, g_vals, jac_g)` where `jac_g[m]` has length `d`.
pub fn slsqp_penalty(
    x0: &[f64],
    lo: &[f64],
    hi: &[f64],
    max_outer: usize,
    inner_cfg: &LbfgsbConfig,
    eval: &mut dyn FnMut(&[f64]) -> (f64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>),
) -> (Vec<f64>, f64, Vec<f64>, usize) {
    slsqp_penalty_core(x0, lo, hi, max_outer, inner_cfg, None, eval)
}

/// Smooth Augmented Lagrangian / penalty wrapper over [`minimize_box_split`] using `eval_f`
/// (value-only `(f, g_vals)`) during line search and `eval_fg` only at accepted points.
pub fn slsqp_penalty_split(
    x0: &[f64],
    lo: &[f64],
    hi: &[f64],
    max_outer: usize,
    inner_cfg: &LbfgsbConfig,
    eval_f: &mut dyn FnMut(&[f64]) -> (f64, Vec<f64>),
    eval_fg: &mut dyn FnMut(&[f64]) -> (f64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>),
) -> (Vec<f64>, f64, Vec<f64>, usize) {
    slsqp_penalty_core(x0, lo, hi, max_outer, inner_cfg, Some(eval_f), eval_fg)
}

fn slsqp_penalty_core(
    x0: &[f64],
    lo: &[f64],
    hi: &[f64],
    max_outer: usize,
    inner_cfg: &LbfgsbConfig,
    mut eval_f_only: Option<&mut dyn FnMut(&[f64]) -> (f64, Vec<f64>)>,
    eval_fg: &mut dyn FnMut(&[f64]) -> (f64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>),
) -> (Vec<f64>, f64, Vec<f64>, usize) {
    let d = x0.len();
    let mut x = clamp_box(x0, lo, hi);
    let cache = RefCell::new(PenaltyCache {
        evals: 0,
        last_fg: None,
        last_f: None,
    });

    let (mut f_cur, _, mut g_cur, _) = eval_fg_cached(&x, &cache, &mut *eval_fg);
    let m_con = g_cur.len();
    if m_con == 0 {
        let res = if let Some(ef) = eval_f_only.as_mut() {
            let mut f_wrap = |pt: &[f64]| eval_f_cached(pt, &cache, &mut **ef).0;
            let mut fg_wrap = |pt: &[f64]| {
                let (fv, gf, _, _) = eval_fg_cached(pt, &cache, &mut *eval_fg);
                (fv, gf)
            };
            minimize_box_core(&x, lo, hi, inner_cfg, Some(&mut f_wrap), &mut fg_wrap)
        } else {
            let mut fg_wrap = |pt: &[f64]| {
                let (fv, gf, _, _) = eval_fg_cached(pt, &cache, &mut *eval_fg);
                (fv, gf)
            };
            minimize_box_core(&x, lo, hi, inner_cfg, None, &mut fg_wrap)
        };
        let total_evals = cache.borrow().evals;
        return (res.x, res.f, Vec::new(), total_evals);
    }

    let mut lambda = vec![0.0f64; m_con];
    let mut rho = 10.0f64;
    let mut prev_viol = g_cur.iter().fold(0.0f64, |acc, &v| acc.max(v));
    let budget = inner_cfg.max_evals.saturating_mul(max_outer.max(1));

    for _outer in 0..max_outer {
        let cur_evals = cache.borrow().evals;
        if cur_evals >= budget {
            break;
        }
        let x_bits = to_bits(&x);
        let is_cached = cache
            .borrow()
            .last_fg
            .as_ref()
            .is_some_and(|c| c.0 == x_bits);
        let rem = budget.saturating_sub(cur_evals);
        let mut sub_cfg = inner_cfg.clone();
        sub_cfg.max_evals = sub_cfg
            .max_evals
            .min(rem)
            .saturating_add(usize::from(is_cached))
            .max(1);

        let res = if let Some(ef) = eval_f_only.as_mut() {
            let mut f_wrap = |pt: &[f64]| -> f64 {
                let (fv, gv) = eval_f_cached(pt, &cache, &mut **ef);
                let mut aug = fv;
                for (m, &gm) in gv.iter().enumerate() {
                    let s = lambda[m] + rho * gm;
                    if s > 0.0 {
                        aug += 0.5 * (s * s - lambda[m] * lambda[m]) / rho;
                    } else {
                        aug -= 0.5 * lambda[m] * lambda[m] / rho;
                    }
                }
                aug
            };
            let mut fg_wrap = |pt: &[f64]| -> (f64, Vec<f64>) {
                let (fv, gf, gv, jg) = eval_fg_cached(pt, &cache, &mut *eval_fg);
                let mut aug = fv;
                let mut g_aug = gf;
                for (m, &gm) in gv.iter().enumerate() {
                    let s = lambda[m] + rho * gm;
                    if s > 0.0 {
                        aug += 0.5 * (s * s - lambda[m] * lambda[m]) / rho;
                        for j in 0..d {
                            g_aug[j] += s * jg[m][j];
                        }
                    } else {
                        aug -= 0.5 * lambda[m] * lambda[m] / rho;
                    }
                }
                (aug, g_aug)
            };
            minimize_box_core(&x, lo, hi, &sub_cfg, Some(&mut f_wrap), &mut fg_wrap)
        } else {
            let mut fg_wrap = |pt: &[f64]| -> (f64, Vec<f64>) {
                let (fv, gf, gv, jg) = eval_fg_cached(pt, &cache, &mut *eval_fg);
                let mut aug = fv;
                let mut g_aug = gf;
                for (m, &gm) in gv.iter().enumerate() {
                    let s = lambda[m] + rho * gm;
                    if s > 0.0 {
                        aug += 0.5 * (s * s - lambda[m] * lambda[m]) / rho;
                        for j in 0..d {
                            g_aug[j] += s * jg[m][j];
                        }
                    } else {
                        aug -= 0.5 * lambda[m] * lambda[m] / rho;
                    }
                }
                (aug, g_aug)
            };
            minimize_box_core(&x, lo, hi, &sub_cfg, None, &mut fg_wrap)
        };

        let mut x_next = res.x;
        if !x_next.iter().all(|v| v.is_finite()) {
            break;
        }
        let x_new_bits = to_bits(&x_next);
        let cached_val = {
            let c = cache.borrow();
            if let Some((ref cb, fv, _, ref gv, _)) = c.last_fg
                && *cb == x_new_bits
            {
                Some((fv, gv.clone()))
            } else if let Some((ref cb, fv, ref gv)) = c.last_f
                && *cb == x_new_bits
            {
                Some((fv, gv.clone()))
            } else {
                None
            }
        };
        let (fv, gv) = match cached_val {
            Some(pair) => pair,
            None => {
                if let Some(ef) = eval_f_only.as_mut() {
                    eval_f_cached(&x_next, &cache, &mut **ef)
                } else {
                    let (fv, _, gv, _) = eval_fg_cached(&x_next, &cache, &mut *eval_fg);
                    (fv, gv)
                }
            }
        };
        if !fv.is_finite() || gv.iter().any(|v| !v.is_finite()) {
            break;
        }
        x = std::mem::take(&mut x_next);
        f_cur = fv;
        g_cur = gv;

        let max_viol = g_cur.iter().fold(0.0f64, |acc, &v| acc.max(v));
        for (m, &gm) in g_cur.iter().enumerate() {
            lambda[m] = (lambda[m] + rho * gm).max(0.0);
        }
        if max_viol <= 1e-7 && res.converged {
            break;
        }
        if cache.borrow().evals >= budget {
            break;
        }
        if max_viol > 0.25 * prev_viol && rho < 1e8 {
            rho *= 4.0;
        }
        prev_viol = max_viol;
    }

    let total_evals = cache.borrow().evals;
    (x, f_cur, g_cur, total_evals)
}

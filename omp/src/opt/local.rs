//! Derivative-free bounded local optimizers: boxed Nelder–Mead simplex and Powell BOBYQA-style
//! minimum-Frobenius-norm quadratic trust-region optimization on `2d + 1` points (`faer`).

use faer::linalg::solvers::Solve;
use faer::{Mat, Side};

/// Result of a derivative-free local optimization run.
#[derive(Clone, Debug)]
pub struct LocalOptResult {
    pub x: Vec<f64>,
    pub f: f64,
    pub evals: usize,
}

fn clamp_vec(x: &[f64], lo: &[f64], hi: &[f64]) -> Vec<f64> {
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            if v.is_finite() {
                v.clamp(lo[i], hi[i])
            } else {
                0.5 * (lo[i] + hi[i])
            }
        })
        .collect()
}

fn norm2_sq(a: &[f64]) -> f64 {
    a.iter().map(|&v| v * v).sum()
}

/// Bounded Nelder–Mead simplex optimizer with box projection.
pub fn nelder_mead_box(
    x0: &[f64],
    lo: &[f64],
    hi: &[f64],
    max_evals: usize,
    tol: f64,
    eval: &mut dyn FnMut(&[f64]) -> f64,
) -> LocalOptResult {
    let d = x0.len();
    if d == 0 {
        let f = eval(x0);
        return LocalOptResult {
            x: Vec::new(),
            f,
            evals: 1,
        };
    }

    let mut simplex: Vec<Vec<f64>> = Vec::with_capacity(d + 1);
    let base = clamp_vec(x0, lo, hi);
    simplex.push(base.clone());
    for j in 0..d {
        let mut p = base.clone();
        let span = (hi[j] - lo[j]).max(1e-12);
        let step = 0.08 * span;
        p[j] = if p[j] + step <= hi[j] {
            p[j] + step
        } else {
            (p[j] - step).max(lo[j])
        };
        simplex.push(p);
    }

    let mut fvals: Vec<f64> = Vec::with_capacity(d + 1);
    let mut evals = 0usize;
    for v in &simplex {
        if evals >= max_evals {
            break;
        }
        let fv = eval(v);
        evals += 1;
        fvals.push(if fv.is_finite() { fv } else { 1e30 });
    }
    simplex.truncate(fvals.len());
    if fvals.is_empty() {
        return LocalOptResult {
            x: base,
            f: f64::INFINITY,
            evals: 0,
        };
    }

    let n_v = simplex.len();
    let mut order: Vec<usize> = (0..n_v).collect();
    let alpha = 1.0;
    let gamma = 2.0;
    let rho = 0.5;
    let sigma = 0.5;

    while evals < max_evals {
        order.sort_by(|&a, &b| fvals[a].total_cmp(&fvals[b]));
        let best = order[0];
        let worst = order[n_v - 1];
        let second_worst = order[n_v.saturating_sub(2)];

        // Convergence check: simplex diameter + value spread
        let f_spread = (fvals[worst] - fvals[best]).abs();
        let mut max_diam = 0.0f64;
        for &idx in &order[1..] {
            let diam = (0..d)
                .map(|j| ((simplex[idx][j] - simplex[best][j]) / (hi[j] - lo[j]).max(1e-12)).abs())
                .fold(0.0f64, f64::max);
            max_diam = max_diam.max(diam);
        }
        if max_diam <= tol && f_spread <= tol * fvals[best].abs().max(1.0) {
            break;
        }

        // Centroid of all except worst
        let mut centroid = vec![0.0; d];
        for &idx in &order[..(n_v - 1)] {
            for j in 0..d {
                centroid[j] += simplex[idx][j];
            }
        }
        let inv_m = 1.0 / (n_v - 1).max(1) as f64;
        for c in &mut centroid {
            *c *= inv_m;
        }

        // Reflection
        let xr = clamp_vec(
            &(0..d)
                .map(|j| centroid[j] + alpha * (centroid[j] - simplex[worst][j]))
                .collect::<Vec<_>>(),
            lo,
            hi,
        );
        let fr = {
            let v = eval(&xr);
            evals += 1;
            if v.is_finite() { v } else { 1e30 }
        };

        if fr < fvals[second_worst] && fr >= fvals[best] {
            simplex[worst] = xr;
            fvals[worst] = fr;
            continue;
        }

        if fr < fvals[best] {
            if evals < max_evals {
                let xe = clamp_vec(
                    &(0..d)
                        .map(|j| centroid[j] + gamma * (xr[j] - centroid[j]))
                        .collect::<Vec<_>>(),
                    lo,
                    hi,
                );
                let fe = {
                    let v = eval(&xe);
                    evals += 1;
                    if v.is_finite() { v } else { 1e30 }
                };
                if fe < fr {
                    simplex[worst] = xe;
                    fvals[worst] = fe;
                    continue;
                }
            }
            simplex[worst] = xr;
            fvals[worst] = fr;
            continue;
        }

        // Contraction
        if evals < max_evals {
            let xc = if fr < fvals[worst] {
                clamp_vec(
                    &(0..d)
                        .map(|j| centroid[j] + rho * (xr[j] - centroid[j]))
                        .collect::<Vec<_>>(),
                    lo,
                    hi,
                )
            } else {
                clamp_vec(
                    &(0..d)
                        .map(|j| centroid[j] + rho * (simplex[worst][j] - centroid[j]))
                        .collect::<Vec<_>>(),
                    lo,
                    hi,
                )
            };
            let fc = {
                let v = eval(&xc);
                evals += 1;
                if v.is_finite() { v } else { 1e30 }
            };
            if fc < fvals[worst].min(fr) {
                simplex[worst] = xc;
                fvals[worst] = fc;
                continue;
            }
        }

        // Shrink toward best
        let xb = simplex[best].clone();
        for &idx in &order[1..] {
            if evals >= max_evals {
                break;
            }
            for j in 0..d {
                simplex[idx][j] = (xb[j] + sigma * (simplex[idx][j] - xb[j])).clamp(lo[j], hi[j]);
            }
            let fv = eval(&simplex[idx]);
            evals += 1;
            fvals[idx] = if fv.is_finite() { fv } else { 1e30 };
        }
    }

    order.sort_by(|&a, &b| fvals[a].total_cmp(&fvals[b]));
    let best = order[0];
    LocalOptResult {
        x: simplex[best].clone(),
        f: fvals[best],
        evals,
    }
}

struct KktSolution {
    g: Vec<f64>,
    h_new: Mat<f64>,
    w_inv: Mat<f64>,
    s_hat: Vec<Vec<f64>>,
    scale: f64,
}

fn fit_quadratic_kkt(
    y: &[Vec<f64>],
    f_vals: &[f64],
    kopt: usize,
    h_prev: &Mat<f64>,
) -> Result<KktSolution, ()> {
    let m = y.len();
    let d = y[0].len();
    let xk = &y[kopt];
    if xk.iter().any(|v| !v.is_finite()) {
        return Err(());
    }

    let mut s_vecs: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut max_norm = 0.0f64;
    for row in y {
        if row.len() != d || row.iter().any(|v| !v.is_finite()) {
            return Err(());
        }
        let sv: Vec<f64> = (0..d).map(|j| row[j] - xk[j]).collect();
        let norm = norm2_sq(&sv).sqrt();
        if !norm.is_finite() {
            return Err(());
        }
        max_norm = max_norm.max(norm);
        s_vecs.push(sv);
    }

    let scale = max_norm.max(1e-12);
    let inv_scale = 1.0 / scale;
    let s_hat: Vec<Vec<f64>> = s_vecs
        .iter()
        .map(|sv| sv.iter().map(|&v| v * inv_scale).collect())
        .collect();

    let dim_kkt = m + 1 + d;
    let mut w_scaled = Mat::<f64>::zeros(dim_kkt, dim_kkt);
    let mut rhs = vec![0.0f64; dim_kkt];
    let f_kopt = f_vals[kopt];
    if !f_kopt.is_finite() {
        return Err(());
    }

    for i in 0..m {
        if !f_vals[i].is_finite() {
            return Err(());
        }
        for j in 0..=i {
            let dot_ij: f64 = (0..d).map(|c| s_hat[i][c] * s_hat[j][c]).sum();
            let a_ij = 0.5 * dot_ij * dot_ij;
            w_scaled[(i, j)] = a_ij;
            w_scaled[(j, i)] = a_ij;
        }
        w_scaled[(i, m)] = 1.0;
        w_scaled[(m, i)] = 1.0;
        for c in 0..d {
            w_scaled[(i, m + 1 + c)] = s_hat[i][c];
            w_scaled[(m + 1 + c, i)] = s_hat[i][c];
        }
        // Shift by f_kopt to cancel constant offset without altering (g, lambda);
        // 0.5 * s_i^T H_prev s_i in unscaled coordinates.
        let mut quad = 0.0;
        for r in 0..d {
            let mut hr = 0.0;
            for c in 0..d {
                hr += h_prev[(r, c)] * s_vecs[i][c];
            }
            quad += s_vecs[i][r] * hr;
        }
        let rhs_i = (f_vals[i] - f_kopt) - 0.5 * quad;
        if !rhs_i.is_finite() {
            return Err(());
        }
        rhs[i] = rhs_i;
    }

    // Symmetric indefinite eigendecomposition of scaled KKT matrix for rank/conditioning check
    // and exact inverse W_scaled^{-1} needed by Lagrange replacement & ALTMOV.
    let evd = w_scaled.self_adjoint_eigen(Side::Lower).map_err(|_| ())?;
    let evals = evd.S().column_vector();
    let u_mat = evd.U();

    let mut max_ev = 0.0f64;
    let mut min_ev = f64::INFINITY;
    for k in 0..dim_kkt {
        let ev_abs = evals[k].abs();
        if !ev_abs.is_finite() {
            return Err(());
        }
        max_ev = max_ev.max(ev_abs);
        min_ev = min_ev.min(ev_abs);
    }
    if max_ev <= 1e-30 || min_ev / max_ev < 1e-12 {
        return Err(());
    }

    let mut inv_evals = vec![0.0f64; dim_kkt];
    for k in 0..dim_kkt {
        let inv = 1.0 / evals[k];
        if !inv.is_finite() {
            return Err(());
        }
        inv_evals[k] = inv;
    }

    // sol = U * diag(1/lambda) * U^T * rhs
    let mut ut_rhs = vec![0.0f64; dim_kkt];
    for k in 0..dim_kkt {
        let mut acc = 0.0;
        for i in 0..dim_kkt {
            acc += u_mat[(i, k)] * rhs[i];
        }
        ut_rhs[k] = acc * inv_evals[k];
    }
    let mut sol = vec![0.0f64; dim_kkt];
    for i in 0..dim_kkt {
        let mut acc = 0.0;
        for k in 0..dim_kkt {
            acc += u_mat[(i, k)] * ut_rhs[k];
        }
        if !acc.is_finite() {
            return Err(());
        }
        sol[i] = acc;
    }

    // w_inv = U * diag(1/lambda) * U^T
    let mut w_inv = Mat::<f64>::zeros(dim_kkt, dim_kkt);
    for i in 0..dim_kkt {
        for j in 0..=i {
            let mut acc = 0.0;
            for k in 0..dim_kkt {
                acc += u_mat[(i, k)] * inv_evals[k] * u_mat[(j, k)];
            }
            if !acc.is_finite() {
                return Err(());
            }
            w_inv[(i, j)] = acc;
            w_inv[(j, i)] = acc;
        }
    }

    // Unscale g by 1/scale and dH by 1/scale^2 (using normalized s_hat).
    let inv_scale2 = inv_scale * inv_scale;
    let g: Vec<f64> = (0..d)
        .map(|c| sol[m + 1 + c] * inv_scale)
        .collect();
    if g.iter().any(|v| !v.is_finite()) {
        return Err(());
    }
    let mut h_new = h_prev.clone();
    for i in 0..m {
        let lam_hat = sol[i] * inv_scale2;
        for r in 0..d {
            for c in 0..=r {
                let d_rc = lam_hat * s_hat[i][r] * s_hat[i][c];
                h_new[(r, c)] += d_rc;
                if r != c {
                    h_new[(c, r)] += d_rc;
                }
            }
        }
    }
    for r in 0..d {
        for c in 0..d {
            if !h_new[(r, c)].is_finite() {
                return Err(());
            }
        }
    }

    Ok(KktSolution {
        g,
        h_new,
        w_inv,
        s_hat,
        scale,
    })
}

fn trsbox(xk: &[f64], g: &[f64], h: &Mat<f64>, delta: f64) -> (Vec<f64>, f64) {
    let d = xk.len();
    if d == 0
        || !delta.is_finite()
        || delta <= 0.0
        || xk.iter().any(|v| !v.is_finite())
        || g.iter().any(|v| !v.is_finite())
        || (0..d).any(|r| (0..d).any(|c| !h[(r, c)].is_finite()))
    {
        return (vec![0.0; d], 0.0);
    }

    let mut s = vec![0.0; d];
    let lo_s: Vec<f64> = (0..d).map(|i| (-delta).max(-xk[i])).collect();
    let hi_s: Vec<f64> = (0..d).map(|i| delta.min(1.0 - xk[i])).collect();

    let eval_q = |sv: &[f64]| -> f64 {
        let mut q = 0.0;
        for r in 0..d {
            let mut hs = 0.0;
            for c in 0..d {
                hs += h[(r, c)] * sv[c];
            }
            q += sv[r] * (g[r] + 0.5 * hs);
        }
        q
    };

    for _ in 0..(3 * d + 5) {
        let mut r_grad = vec![0.0; d];
        for i in 0..d {
            let mut hs = 0.0;
            for j in 0..d {
                hs += h[(i, j)] * s[j];
            }
            r_grad[i] = g[i] + hs;
        }
        let mut free = vec![true; d];
        for i in 0..d {
            if (s[i] <= lo_s[i] + 1e-14 && r_grad[i] >= 0.0)
                || (s[i] >= hi_s[i] - 1e-14 && r_grad[i] <= 0.0)
            {
                free[i] = false;
                r_grad[i] = 0.0;
            }
        }
        let rg_norm = norm2_sq(&r_grad).sqrt();
        if !rg_norm.is_finite() || rg_norm < 1e-12 {
            break;
        }

        let p: Vec<f64> = r_grad.iter().map(|&v| -v).collect();
        let gp: f64 = r_grad.iter().zip(p.iter()).map(|(a, b)| a * b).sum();
        let mut php = 0.0;
        for r in 0..d {
            let mut hp = 0.0;
            for c in 0..d {
                hp += h[(r, c)] * p[c];
            }
            php += p[r] * hp;
        }

        let ss = norm2_sq(&s);
        let sp: f64 = s.iter().zip(p.iter()).map(|(a, b)| a * b).sum();
        let pp = norm2_sq(&p);

        let mut alpha_ball = f64::INFINITY;
        if pp > 1e-30 {
            let diff_ball = ss - delta * delta;
            let disc = sp * sp - pp * diff_ball;
            if diff_ball >= 0.0 {
                alpha_ball = if sp >= 0.0 || disc < 0.0 {
                    0.0
                } else {
                    ((-sp + disc.sqrt()) / pp).max(0.0)
                };
            } else if disc >= 0.0 {
                alpha_ball = ((-sp + disc.sqrt()) / pp).max(0.0);
            }
        }
        let mut alpha_box = f64::INFINITY;
        for i in 0..d {
            if p[i] > 1e-16 {
                alpha_box = alpha_box.min((hi_s[i] - s[i]) / p[i]);
            } else if p[i] < -1e-16 {
                alpha_box = alpha_box.min((lo_s[i] - s[i]) / p[i]);
            }
        }
        let alpha_max = alpha_ball.min(alpha_box).max(0.0);
        let alpha_opt = if php > 1e-16 * pp {
            alpha_max.min((-gp / php).max(0.0))
        } else {
            alpha_max
        };

        let s_new: Vec<f64> = (0..d)
            .map(|i| (s[i] + alpha_opt * p[i]).clamp(lo_s[i], hi_s[i]))
            .collect();
        if s_new.iter().any(|v| !v.is_finite()) {
            break;
        }
        let diff_norm = (0..d)
            .map(|i| (s_new[i] - s[i]).powi(2))
            .sum::<f64>()
            .sqrt();
        s = s_new;
        if !diff_norm.is_finite() {
            break;
        }
        if diff_norm < 1e-13 {
            // Slide along trust-region sphere tangent if Cauchy direction pointed outward at ball boundary
            if ss > 1e-30 && ss >= (1.0 - 1e-12) * delta * delta && sp > 0.0 {
                let coeff = sp / ss;
                let mut p_tan: Vec<f64> = (0..d)
                    .map(|i| if free[i] { p[i] - coeff * s[i] } else { 0.0 })
                    .collect();
                let pt_norm = norm2_sq(&p_tan).sqrt();
                if pt_norm.is_finite() && pt_norm > 1e-12 {
                    for v in &mut p_tan {
                        *v /= pt_norm;
                    }
                    let q_cur = eval_q(&s);
                    let mut best_s = s.clone();
                    let mut best_q = q_cur;
                    for &frac in &[0.5, 0.25, 0.1, 0.02] {
                        let step = frac * delta;
                        let mut cand: Vec<f64> = (0..d)
                            .map(|i| (s[i] + step * p_tan[i]).clamp(lo_s[i], hi_s[i]))
                            .collect();
                        let cn = norm2_sq(&cand).sqrt();
                        if cn > delta && cn > 1e-30 {
                            let scale = delta / cn;
                            for v in &mut cand {
                                *v *= scale;
                            }
                        }
                        if cand.iter().all(|v| v.is_finite()) {
                            let qc = eval_q(&cand);
                            if qc.is_finite() && qc < best_q {
                                best_q = qc;
                                best_s = cand;
                            }
                        }
                    }
                    if best_q < q_cur {
                        s = best_s;
                        continue;
                    }
                }
            }
            break;
        }

        // Free-subspace truncated Newton attempt using faer Llt
        let f_idx: Vec<usize> = (0..d).filter(|&i| free[i]).collect();
        if !f_idx.is_empty() {
            let nf = f_idx.len();
            let hf = Mat::<f64>::from_fn(nf, nf, |r, c| {
                let val = h[(f_idx[r], f_idx[c])];
                if r == c { val + 1e-14 } else { val }
            });
            if let Ok(llt) = hf.llt(Side::Lower) {
                let mut neg_rf = Mat::<f64>::zeros(nf, 1);
                for (r, &idx_v) in f_idx.iter().enumerate() {
                    let mut hs = 0.0;
                    for c in 0..d {
                        hs += h[(idx_v, c)] * s[c];
                    }
                    neg_rf[(r, 0)] = -(g[idx_v] + hs);
                }
                let dn_col = llt.solve(&neg_rf);
                if (0..nf).all(|r| dn_col[(r, 0)].is_finite()) {
                    let mut a_max = 1.0f64;
                    let mut dd = 0.0f64;
                    let mut sd = 0.0f64;
                    for (r, &idx_v) in f_idx.iter().enumerate() {
                        let dv = dn_col[(r, 0)];
                        dd += dv * dv;
                        sd += s[idx_v] * dv;
                        if dv > 1e-16 {
                            a_max = a_max.min((hi_s[idx_v] - s[idx_v]) / dv);
                        } else if dv < -1e-16 {
                            a_max = a_max.min((lo_s[idx_v] - s[idx_v]) / dv);
                        }
                    }
                    if dd > 1e-30 {
                        let diff_ball = norm2_sq(&s) - delta * delta;
                        let disc = sd * sd - dd * diff_ball;
                        let a_ball = if diff_ball >= 0.0 {
                            if sd >= 0.0 || disc < 0.0 {
                                0.0
                            } else {
                                ((-sd + disc.sqrt()) / dd).max(0.0)
                            }
                        } else if disc >= 0.0 {
                            ((-sd + disc.sqrt()) / dd).max(0.0)
                        } else {
                            0.0
                        };
                        a_max = a_max.min(a_ball);
                    }
                    a_max = a_max.max(0.0);
                    let mut s_cand = s.clone();
                    for (r, &idx_v) in f_idx.iter().enumerate() {
                        s_cand[idx_v] =
                            (s[idx_v] + a_max * dn_col[(r, 0)]).clamp(lo_s[idx_v], hi_s[idx_v]);
                    }
                    if s_cand.iter().all(|v| v.is_finite())
                        && norm2_sq(&s_cand).sqrt() <= delta + 1e-12
                    {
                        let qc = eval_q(&s_cand);
                        let qs = eval_q(&s);
                        if qc.is_finite() && qs.is_finite() && qc < qs {
                            s = s_cand;
                        }
                    }
                }
            }
        }
    }

    let q_s = eval_q(&s);
    let q_red = if q_s.is_finite() { (-q_s).max(0.0) } else { 0.0 };
    (s, q_red)
}

fn build_poised_points(center: &[f64], step: f64) -> Vec<Vec<f64>> {
    let d = center.len();
    let npt = 2 * d + 1;
    let step = step.clamp(1e-6, 0.25);
    let base: Vec<f64> = center
        .iter()
        .map(|&v| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.5 })
        .collect();

    let mut y = Vec::with_capacity(npt);
    y.push(base.clone());
    for j in 0..d {
        let mut yp = base.clone();
        let mut ym = base.clone();
        if base[j] + step <= 1.0 && base[j] - step >= 0.0 {
            yp[j] += step;
            ym[j] -= step;
        } else if base[j] + 2.0 * step <= 1.0 {
            yp[j] += step;
            ym[j] += 2.0 * step;
        } else if base[j] - 2.0 * step >= 0.0 {
            yp[j] -= step;
            ym[j] -= 2.0 * step;
        } else {
            yp[j] = (base[j] + 0.5 * (1.0 - base[j])).min(1.0);
            ym[j] = (base[j] - 0.5 * base[j]).max(0.0);
        }
        for v in &mut yp {
            *v = v.clamp(0.0, 1.0);
        }
        for v in &mut ym {
            *v = v.clamp(0.0, 1.0);
        }
        y.push(yp);
        y.push(ym);
    }
    y
}

fn altmov_step(
    y: &[Vec<f64>],
    kopt: usize,
    far: usize,
    adelt: f64,
    kkt: &KktSolution,
) -> Option<Vec<f64>> {
    let m = y.len();
    let d = y[0].len();
    if !adelt.is_finite() || adelt <= 0.0 {
        return None;
    }
    let inv_scale = 1.0 / kkt.scale;
    let inv_scale2 = inv_scale * inv_scale;
    let g_l: Vec<f64> = (0..d)
        .map(|c| kkt.w_inv[(m + 1 + c, far)] * inv_scale)
        .collect();
    if g_l.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let mut h_l = Mat::<f64>::zeros(d, d);
    for i in 0..m {
        let lam_hat = kkt.w_inv[(i, far)] * inv_scale2;
        if !lam_hat.is_finite() {
            return None;
        }
        for r in 0..d {
            for c in 0..=r {
                let d_rc = lam_hat * kkt.s_hat[i][r] * kkt.s_hat[i][c];
                h_l[(r, c)] += d_rc;
                if r != c {
                    h_l[(c, r)] += d_rc;
                }
            }
        }
    }
    if (0..d).any(|r| (0..d).any(|c| !h_l[(r, c)].is_finite())) {
        return None;
    }

    let eval_ell = |sv: &[f64]| -> f64 {
        let mut val = 0.0;
        for r in 0..d {
            let mut hs = 0.0;
            for c in 0..d {
                hs += h_l[(r, c)] * sv[c];
            }
            val += sv[r] * (g_l[r] + 0.5 * hs);
        }
        val
    };

    let mut candidates: Vec<Vec<f64>> = Vec::new();
    let (s_pos, _) = trsbox(&y[kopt], &g_l, &h_l, adelt);
    candidates.push(s_pos);
    let neg_g_l: Vec<f64> = g_l.iter().map(|&v| -v).collect();
    let neg_h_l = Mat::<f64>::from_fn(d, d, |r, c| -h_l[(r, c)]);
    let (s_neg, _) = trsbox(&y[kopt], &neg_g_l, &neg_h_l, adelt);
    candidates.push(s_neg);

    let mut push_segment_candidates = |dir: &[f64]| {
        let dd = norm2_sq(dir);
        if !dd.is_finite() || dd <= 1e-30 {
            return;
        }
        let d_norm = dd.sqrt();
        let mut a_hi = adelt / d_norm;
        let mut a_lo = -a_hi;
        for i in 0..d {
            if dir[i] > 1e-16 {
                a_hi = a_hi.min((1.0 - y[kopt][i]) / dir[i]);
                a_lo = a_lo.max(-y[kopt][i] / dir[i]);
            } else if dir[i] < -1e-16 {
                a_hi = a_hi.min(-y[kopt][i] / dir[i]);
                a_lo = a_lo.max((1.0 - y[kopt][i]) / dir[i]);
            }
        }
        if a_lo > a_hi {
            return;
        }
        let mut alphas = vec![a_lo, a_hi];
        let a_lin: f64 = (0..d).map(|r| g_l[r] * dir[r]).sum();
        let mut b_quad = 0.0;
        for r in 0..d {
            let mut hd = 0.0;
            for c in 0..d {
                hd += h_l[(r, c)] * dir[c];
            }
            b_quad += dir[r] * hd;
        }
        if b_quad.abs() > 1e-24 {
            let a_stat = -a_lin / b_quad;
            if a_stat.is_finite() && a_stat > a_lo && a_stat < a_hi {
                alphas.push(a_stat);
            }
        }
        for alpha in alphas {
            if alpha.is_finite() && alpha.abs() > 0.0 {
                candidates.push((0..d).map(|i| alpha * dir[i]).collect());
            }
        }
    };

    push_segment_candidates(&g_l);
    for (j, yj) in y.iter().enumerate() {
        if j == kopt {
            continue;
        }
        let dj: Vec<f64> = (0..d).map(|i| yj[i] - y[kopt][i]).collect();
        push_segment_candidates(&dj);
    }

    let min_sep = 1e-12 * adelt.max(1e-12);
    let mut best_u: Option<Vec<f64>> = None;
    let mut best_ell = 1e-12f64;
    for s_cand in candidates {
        if s_cand.len() != d || s_cand.iter().any(|v| !v.is_finite()) {
            continue;
        }
        let u_cand: Vec<f64> = (0..d).map(|i| (y[kopt][i] + s_cand[i]).clamp(0.0, 1.0)).collect();
        if u_cand.iter().any(|v| !v.is_finite()) {
            continue;
        }
        let s_eff: Vec<f64> = (0..d).map(|i| u_cand[i] - y[kopt][i]).collect();
        if norm2_sq(&s_eff).sqrt() > adelt + 1e-10 {
            continue;
        }
        let too_close = y
            .iter()
            .enumerate()
            .any(|(j, yj)| j != far && (0..d).map(|c| (u_cand[c] - yj[c]).powi(2)).sum::<f64>().sqrt() <= min_sep);
        if too_close {
            continue;
        }
        let ell_val = eval_ell(&s_eff).abs();
        if ell_val.is_finite() && ell_val > best_ell {
            best_ell = ell_val;
            best_u = Some(u_cand);
        }
    }
    best_u
}

/// Powell BOBYQA-style bounded quadratic trust-region derivative-free optimizer on `2d + 1`
/// interpolation points using `faer` KKT linear solves.
pub fn bobyqa(
    x0: &[f64],
    lo: &[f64],
    hi: &[f64],
    max_evals: usize,
    rho_beg: f64,
    rho_end: f64,
    eval: &mut dyn FnMut(&[f64]) -> f64,
) -> LocalOptResult {
    let d = x0.len();
    if d == 0 {
        let f = eval(x0);
        return LocalOptResult {
            x: Vec::new(),
            f,
            evals: 1,
        };
    }
    let npt = 2 * d + 1;
    if max_evals <= npt + 2 {
        return nelder_mead_box(x0, lo, hi, max_evals, rho_end, eval);
    }

    let span: Vec<f64> = (0..d).map(|i| (hi[i] - lo[i]).max(1e-12)).collect();
    let to_phys = |u: &[f64]| -> Option<Vec<f64>> {
        if u.len() != d || u.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let phys: Vec<f64> = (0..d)
            .map(|i| (lo[i] + u[i].clamp(0.0, 1.0) * span[i]).clamp(lo[i], hi[i]))
            .collect();
        if phys.iter().all(|v| v.is_finite()) {
            Some(phys)
        } else {
            None
        }
    };
    let u0: Vec<f64> = (0..d)
        .map(|i| {
            let x_clamped = if x0[i].is_finite() {
                x0[i].clamp(lo[i], hi[i])
            } else {
                0.5 * (lo[i] + hi[i])
            };
            ((x_clamped - lo[i]) / span[i]).clamp(0.0, 1.0)
        })
        .collect();

    let rho_end = rho_end.clamp(1e-14, 0.25);
    let mut rho = rho_beg.clamp(1e-4, 0.25).max(rho_end);
    let mut y = build_poised_points(&u0, rho);
    let mut f_vals: Vec<f64> = Vec::with_capacity(npt);
    let mut evals = 0usize;
    for pt in &y {
        let fv = if let Some(phys) = to_phys(pt) {
            let v = eval(&phys);
            evals += 1;
            if v.is_finite() { v } else { 1e30 }
        } else {
            1e30
        };
        f_vals.push(fv);
    }

    let mut kopt = (0..npt)
        .min_by(|&a, &b| f_vals[a].total_cmp(&f_vals[b]))
        .unwrap_or(0);
    let mut h_mat = Mat::<f64>::zeros(d, d);
    let mut delta = rho;
    let mut repairs_at_rho = 0usize;
    let mut consecutive_rebuilds = 0usize;

    let rebuild_set = |center: &[f64],
                       f_center: f64,
                       step_rho: f64,
                       evals: &mut usize,
                       y: &mut Vec<Vec<f64>>,
                       f_vals: &mut Vec<f64>,
                       kopt: &mut usize,
                       h_mat: &mut Mat<f64>,
                       repairs_at_rho: &mut usize,
                       eval: &mut dyn FnMut(&[f64]) -> f64| {
        let pts = build_poised_points(center, step_rho);
        let mut new_y = Vec::with_capacity(npt);
        let mut new_f = Vec::with_capacity(npt);
        new_y.push(pts[0].clone());
        new_f.push(f_center);
        for pt in pts.into_iter().skip(1) {
            if *evals >= max_evals {
                break;
            }
            if pt.len() == d && pt.iter().all(|v| v.is_finite()) {
                let phys: Vec<f64> = (0..d)
                    .map(|i| (lo[i] + pt[i].clamp(0.0, 1.0) * span[i]).clamp(lo[i], hi[i]))
                    .collect();
                if phys.iter().all(|v| v.is_finite()) {
                    let fv = eval(&phys);
                    *evals += 1;
                    new_y.push(pt);
                    new_f.push(if fv.is_finite() { fv } else { 1e30 });
                }
            }
        }
        *kopt = (0..new_f.len())
            .min_by(|&a, &b| new_f[a].total_cmp(&new_f[b]))
            .unwrap_or(0);
        *y = new_y;
        *f_vals = new_f;
        *h_mat = Mat::<f64>::zeros(d, d);
        *repairs_at_rho = 0;
    };

    while evals < max_evals {
        if y.len() < npt {
            break;
        }
        let Ok(kkt) = fit_quadratic_kkt(&y, &f_vals, kopt, &h_mat) else {
            if consecutive_rebuilds >= 2 {
                break;
            }
            let center = y[kopt].clone();
            let f_center = f_vals[kopt];
            rebuild_set(
                &center,
                f_center,
                rho,
                &mut evals,
                &mut y,
                &mut f_vals,
                &mut kopt,
                &mut h_mat,
                &mut repairs_at_rho,
                &mut *eval,
            );
            delta = delta.max(rho);
            consecutive_rebuilds += 1;
            continue;
        };
        h_mat = kkt.h_new.clone();

        let (s, q_red) = trsbox(&y[kopt], &kkt.g, &h_mat, delta);
        if s.iter().any(|v| !v.is_finite()) || !q_red.is_finite() {
            if consecutive_rebuilds >= 2 {
                break;
            }
            let center = y[kopt].clone();
            let f_center = f_vals[kopt];
            rebuild_set(
                &center,
                f_center,
                rho,
                &mut evals,
                &mut y,
                &mut f_vals,
                &mut kopt,
                &mut h_mat,
                &mut repairs_at_rho,
                &mut *eval,
            );
            delta = delta.max(rho);
            consecutive_rebuilds += 1;
            continue;
        }
        consecutive_rebuilds = 0;

        let snorm = norm2_sq(&s).sqrt();
        let mut need_rho_check = snorm < 0.5 * rho;

        if !need_rho_check {
            let u_new: Vec<f64> = (0..d)
                .map(|i| (y[kopt][i] + s[i]).clamp(0.0, 1.0))
                .collect();
            let Some(f_new) = ({
                if u_new.iter().all(|v| v.is_finite()) {
                    to_phys(&u_new).map(|phys| {
                        let fv = eval(&phys);
                        evals += 1;
                        if fv.is_finite() { fv } else { 1e30 }
                    })
                } else {
                    None
                }
            }) else {
                let center = y[kopt].clone();
                let f_center = f_vals[kopt];
                rebuild_set(
                    &center,
                    f_center,
                    rho,
                    &mut evals,
                    &mut y,
                    &mut f_vals,
                    &mut kopt,
                    &mut h_mat,
                    &mut repairs_at_rho,
                    &mut *eval,
                );
                delta = delta.max(rho);
                continue;
            };

            let actual_red = f_vals[kopt] - f_new;
            let ratio = if q_red > 1e-30 {
                actual_red / q_red
            } else if actual_red > 0.0 {
                1.0
            } else {
                -1.0
            };

            // Lagrange-based interpolation point replacement (Powell 2009)
            let inv_scale = 1.0 / kkt.scale;
            let s_new_hat: Vec<f64> = (0..d).map(|c| (u_new[c] - y[kopt][c]) * inv_scale).collect();
            let s_hat_norm2 = norm2_sq(&s_new_hat);
            let dim_kkt = npt + 1 + d;
            let mut v_hat = vec![0.0f64; dim_kkt];
            for i in 0..npt {
                let dot_i: f64 = (0..d).map(|c| kkt.s_hat[i][c] * s_new_hat[c]).sum();
                v_hat[i] = 0.5 * dot_i * dot_i;
            }
            v_hat[npt] = 1.0;
            for c in 0..d {
                v_hat[npt + 1 + c] = s_new_hat[c];
            }
            let mut h_v = vec![0.0f64; dim_kkt];
            for r in 0..dim_kkt {
                let mut acc = 0.0;
                for c in 0..dim_kkt {
                    acc += kkt.w_inv[(r, c)] * v_hat[c];
                }
                h_v[r] = acc;
            }
            let v_hv: f64 = v_hat.iter().zip(h_v.iter()).map(|(a, b)| a * b).sum();
            let beta = 0.5 * s_hat_norm2 * s_hat_norm2 - v_hv;

            let center_new = if f_new < f_vals[kopt] { &u_new } else { &y[kopt] };
            let delta2 = (delta * delta).max(1e-24);
            let mut best_knew: Option<(usize, f64)> = None;
            for t in 0..npt {
                if t == kopt {
                    continue;
                }
                let tau_t = h_v[t];
                let alpha_t = kkt.w_inv[(t, t)];
                let denom_t = tau_t * tau_t + alpha_t * beta;
                let denom_abs = denom_t.abs();
                if !denom_abs.is_finite() || denom_abs <= 1e-12 {
                    continue;
                }
                let d2: f64 = (0..d).map(|c| (y[t][c] - center_new[c]).powi(2)).sum();
                let w_t = (d2 / delta2).max(1.0).powi(2);
                let score = w_t * denom_abs;
                if score.is_finite() && best_knew.is_none_or(|(_, bs)| score > bs) {
                    best_knew = Some((t, score));
                }
            }

            if f_new < f_vals[kopt] {
                if let Some((knew, _)) = best_knew {
                    y[knew] = u_new;
                    f_vals[knew] = f_new;
                    kopt = knew;
                } else {
                    rebuild_set(
                        &u_new,
                        f_new,
                        rho,
                        &mut evals,
                        &mut y,
                        &mut f_vals,
                        &mut kopt,
                        &mut h_mat,
                        &mut repairs_at_rho,
                        &mut *eval,
                    );
                    delta = delta.max(rho);
                    continue;
                }
            } else if let Some((knew, score)) = best_knew
                && score > 1.0
            {
                y[knew] = u_new;
                f_vals[knew] = f_new;
            }

            if ratio < 0.1 {
                delta = delta.min(snorm) * 0.5;
            } else if ratio <= 0.7 {
                delta = (0.5 * delta).max(snorm);
            } else {
                delta = (0.5 * delta).max(2.0 * snorm);
            }

            if delta < rho {
                need_rho_check = true;
            } else if delta <= 1.5 * rho {
                delta = rho;
            }
        }

        if need_rho_check {
            if evals >= max_evals {
                break;
            }
            let mut far = if kopt == 0 { 1 } else { 0 };
            let mut max_d2 = -1.0f64;
            for (i, yi) in y.iter().enumerate() {
                if i == kopt {
                    continue;
                }
                let d2: f64 = (0..d).map(|c| (yi[c] - y[kopt][c]).powi(2)).sum();
                if d2 > max_d2 {
                    max_d2 = d2;
                    far = i;
                }
            }
            let dist_far = max_d2.sqrt();
            if dist_far > 2.0 * rho * (1.0 + 1e-9) && repairs_at_rho < 2 * d {
                let adelt = delta.max(rho).min(0.5 * dist_far);
                if let Some(u_alt) = altmov_step(&y, kopt, far, adelt, &kkt) {
                    if let Some(phys) = to_phys(&u_alt) {
                        let fa_raw = eval(&phys);
                        evals += 1;
                        let f_alt = if fa_raw.is_finite() { fa_raw } else { 1e30 };
                        y[far] = u_alt;
                        f_vals[far] = f_alt;
                        if f_alt < f_vals[kopt] {
                            kopt = far;
                        }
                        repairs_at_rho += 1;
                        delta = delta.max(rho);
                        if delta <= 1.5 * rho {
                            delta = rho;
                        }
                        continue;
                    }
                }
                // ALTMOV could not find a poised candidate: rebuild poised 2d+1 set around y[kopt]
                if consecutive_rebuilds >= 2 {
                    break;
                }
                let center = y[kopt].clone();
                let f_center = f_vals[kopt];
                rebuild_set(
                    &center,
                    f_center,
                    rho,
                    &mut evals,
                    &mut y,
                    &mut f_vals,
                    &mut kopt,
                    &mut h_mat,
                    &mut repairs_at_rho,
                    &mut *eval,
                );
                delta = delta.max(rho);
                consecutive_rebuilds += 1;
            } else {
                if rho <= rho_end {
                    break;
                }
                let old_rho = rho;
                let r = rho / rho_end;
                let rho_next = if r <= 16.0 {
                    rho_end
                } else if r <= 250.0 {
                    r.sqrt() * rho_end
                } else {
                    0.1 * rho
                };
                rho = rho_next;
                delta = (0.5 * old_rho).max(rho_next);
                repairs_at_rho = 0;
            }
        }
    }

    let x_best = to_phys(&y[kopt]).unwrap_or_else(|| {
        (0..d)
            .map(|i| (lo[i] + u0[i] * span[i]).clamp(lo[i], hi[i]))
            .collect()
    });
    LocalOptResult {
        x: x_best,
        f: f_vals[kopt],
        evals,
    }
}

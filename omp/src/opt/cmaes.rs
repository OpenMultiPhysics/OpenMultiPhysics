//! Active `(mu/mu_w, lambda)`-CMA-ES (Hansen 2016) with CSA step-size control,
//! `faer` symmetric eigendecomposition, Hansen (2009) box-boundary penalty,
//! Deb constrained ranking, and IPOP population restarts.

use faer::{Mat, Side};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;

/// Stateful active CMA-ES optimizer operating on `[0, 1]^d` with IPOP restart support.
#[derive(Clone, Debug)]
pub struct CmaEsState {
    pub dim: usize,
    pub lambda: usize,
    pub mu: usize,
    pub sigma: f64,
    pub mean: Vec<f64>,
    pub generation: usize,
    pub restart_count: usize,
    weights: Vec<f64>,
    mu_eff: f64,
    cc: f64,
    cs: f64,
    c1: f64,
    cmu: f64,
    damps: f64,
    chi_n: f64,
    pc: Vec<f64>,
    ps: Vec<f64>,
    b_mat: Mat<f64>,
    d_diag: Vec<f64>,
    c_mat: Mat<f64>,
    inv_sqrt_c: Mat<f64>,
    last_eigen_eval: usize,
    eigen_eval_gap: usize,
    gamma_bound: f64,
    sigma0: f64,
    min_std: Vec<f64>,
    hist_best: Vec<f64>,
    last_gen_f_range: Option<f64>,
    hist_is_feas: bool,
    base_seed: u64,
    rng: ChaCha8Rng,
    pending_raw: Vec<Vec<f64>>,
    pending_feas: Vec<Vec<f64>>,
}

impl CmaEsState {
    pub fn new(dim: usize, x0: Option<&[f64]>, sigma0: f64, pop_override: Option<usize>, seed: u64) -> Self {
        let d = dim.max(1);
        let lambda = pop_override
            .unwrap_or_else(|| 4 + (3.0 * (d as f64).ln()).floor() as usize)
            .max(4);
        let mean = match x0 {
            Some(x) if x.len() == d => x.iter().map(|&v| v.clamp(0.0, 1.0)).collect(),
            _ => vec![0.5; d],
        };
        Self::init_with_lambda(d, lambda, mean, sigma0.clamp(1e-4, 0.5), 0, seed, vec![0.0; d])
    }

    /// Sets per-coordinate minimum standard deviations (e.g. for integer/discrete variables),
    /// preserved across IPOP restarts.
    pub fn set_min_std(&mut self, min_std: Vec<f64>) {
        self.min_std = min_std;
    }

    fn init_with_lambda(
        d: usize,
        lambda: usize,
        mean: Vec<f64>,
        sigma: f64,
        restart_count: usize,
        seed: u64,
        min_std: Vec<f64>,
    ) -> Self {
        let mu = (lambda / 2).max(1);
        let raw_w: Vec<f64> = (0..lambda)
            .map(|i| (((lambda as f64 + 1.0) * 0.5).ln()) - ((i + 1) as f64).ln())
            .collect();
        let sum_pos: f64 = raw_w[..mu].iter().sum();
        let sum_pos_sq: f64 = raw_w[..mu].iter().map(|&w| (w / sum_pos).powi(2)).sum();
        let mu_eff = 1.0 / sum_pos_sq;

        let df = d as f64;
        let cc = (4.0 + mu_eff / df) / (df + 4.0 + 2.0 * mu_eff / df);
        let cs = (mu_eff + 2.0) / (df + mu_eff + 5.0);
        let c1 = 2.0 / ((df + 1.3).powi(2) + mu_eff);
        let cmu = (1.0 - c1)
            .min(2.0 * (0.25 + mu_eff - 2.0 + 1.0 / mu_eff) / ((df + 2.0).powi(2) + mu_eff))
            .max(0.0);
        let damps = 1.0 + 2.0 * (((mu_eff - 1.0) / (df + 1.0)).max(0.0).sqrt() - 1.0).max(0.0) + cs;

        // Active negative weights for i >= mu (Hansen 2016)
        let mut weights = vec![0.0; lambda];
        for i in 0..mu {
            weights[i] = raw_w[i] / sum_pos;
        }
        let sum_neg_raw: f64 = raw_w[mu..].iter().sum();
        let sum_neg_sq: f64 = raw_w[mu..].iter().map(|&w| w * w).sum();
        if sum_neg_raw.abs() > 1e-12 && sum_neg_sq > 1e-18 && cmu > 1e-18 {
            let mu_eff_neg = (sum_neg_raw * sum_neg_raw) / sum_neg_sq;
            let alpha_mu_neg = 1.0 + c1 / cmu;
            let alpha_mueff_neg = 1.0 + 2.0 * mu_eff_neg / (mu_eff + 2.0);
            let alpha_pd_neg = (1.0 - c1 - cmu) / (df * cmu);
            let neg_scale = alpha_mu_neg.min(alpha_mueff_neg).min(alpha_pd_neg).max(0.0);
            let abs_sum_neg: f64 = raw_w[mu..].iter().map(|&w| w.abs()).sum();
            for i in mu..lambda {
                weights[i] = raw_w[i] * (neg_scale / abs_sum_neg);
            }
        }

        let chi_n = df.sqrt() * (1.0 - 1.0 / (4.0 * df) + 1.0 / (21.0 * df * df));
        let eye = Mat::<f64>::from_fn(d, d, |i, j| if i == j { 1.0 } else { 0.0 });
        let eigen_eval_gap = ((1.0 / (10.0 * df * (c1 + cmu).max(1e-12))).floor() as usize).max(1);

        Self {
            dim: d,
            lambda,
            mu,
            sigma,
            mean,
            generation: 0,
            restart_count,
            weights,
            mu_eff,
            cc,
            cs,
            c1,
            cmu,
            damps,
            chi_n,
            pc: vec![0.0; d],
            ps: vec![0.0; d],
            b_mat: eye.clone(),
            d_diag: vec![1.0; d],
            c_mat: eye.clone(),
            inv_sqrt_c: eye,
            last_eigen_eval: 0,
            eigen_eval_gap,
            gamma_bound: 0.0,
            sigma0: sigma,
            min_std,
            hist_best: Vec::new(),
            last_gen_f_range: None,
            hist_is_feas: false,
            base_seed: seed,
            rng: ChaCha8Rng::seed_from_u64(seed ^ ((restart_count as u64 + 1) * 0x9e37_79b9_7f4a_7c15)),
            pending_raw: Vec::new(),
            pending_feas: Vec::new(),
        }
    }

    /// Samples a batch of `lambda` feasible candidate vectors in `[0, 1]^d`.
    pub fn ask(&mut self) -> Vec<Vec<f64>> {
        let d = self.dim;
        self.pending_raw.clear();
        self.pending_feas.clear();
        for _ in 0..self.lambda {
            let z: Vec<f64> = (0..d)
                .map(|_| self.rng.sample::<f64, _>(StandardNormal))
                .collect();
            let dz: Vec<f64> = (0..d).map(|i| self.d_diag[i] * z[i]).collect();
            let mut x_raw = vec![0.0; d];
            let mut x_feas = vec![0.0; d];
            for i in 0..d {
                let mut acc = 0.0;
                for j in 0..d {
                    acc += self.b_mat[(i, j)] * dz[j];
                }
                let val = self.mean[i] + self.sigma * acc;
                x_raw[i] = val;
                // Box projection into [0, 1], keeping raw coordinates for Hansen (2009) boundary penalty
                x_feas[i] = val.clamp(0.0, 1.0);
            }
            self.pending_raw.push(x_raw);
            self.pending_feas.push(x_feas);
        }
        self.pending_feas.clone()
    }

    /// Updates CMA-ES state from evaluated objectives `f_vals` and constraint margin vectors `con_vals`.
    pub fn tell(&mut self, f_vals: &[f64], con_vals: &[Vec<f64>]) {
        let d = self.dim;
        let lam = self.pending_raw.len();
        if lam == 0 || f_vals.len() != lam {
            return;
        }
        self.generation += 1;

        let viols: Vec<f64> = (0..lam)
            .map(|k| {
                con_vals
                    .get(k)
                    .map(|cv| {
                        cv.iter()
                            .map(|&g| if g.is_finite() { g.max(0.0) } else { 1e6 })
                            .sum()
                    })
                    .unwrap_or(0.0)
            })
            .collect();
        let ok_f: Vec<bool> = (0..lam)
            .map(|k| f_vals[k].is_finite() && f_vals[k] < 1e29)
            .collect();

        // Estimate fitness IQR for adaptive Hansen (2009) boundary penalty scale,
        // excluding failed/sentinel (>= 1e29) runs and preferring feasible samples.
        let mut finite_f: Vec<f64> = (0..lam)
            .filter(|&k| ok_f[k] && viols[k] <= 0.0)
            .map(|k| f_vals[k])
            .collect();
        if finite_f.len() < 4 {
            finite_f = (0..lam).filter(|&k| ok_f[k]).map(|k| f_vals[k]).collect();
        }
        finite_f.sort_by(|a, b| a.total_cmp(b));
        if finite_f.len() >= 4 {
            let q25 = finite_f[finite_f.len() / 4];
            let q75 = finite_f[(3 * finite_f.len()) / 4];
            let iqr = (q75 - q25).max(1e-12);
            if self.gamma_bound <= 0.0 {
                self.gamma_bound = 2.0 * iqr / self.sigma.powi(2).max(1e-12);
            } else {
                self.gamma_bound =
                    0.8 * self.gamma_bound + 0.2 * (2.0 * iqr / self.sigma.powi(2).max(1e-12));
            }
        } else if self.gamma_bound <= 0.0 {
            self.gamma_bound = 100.0;
        }

        let mut records: Vec<(usize, bool, f64, f64)> = Vec::with_capacity(lam);
        for k in 0..lam {
            let fv = if ok_f[k] { f_vals[k] } else { 1e30 };
            let viol = viols[k];
            let b_pen: f64 = (0..d)
                .map(|i| {
                    let diff = self.pending_raw[k][i] - self.pending_feas[k][i];
                    let ci = self.c_mat[(i, i)].max(1e-12);
                    (diff * diff) / ci
                })
                .sum::<f64>()
                * self.gamma_bound;
            let feas = viol <= 0.0 && ok_f[k];
            records.push((k, feas, viol + b_pen, fv + b_pen));
        }

        // Rank: feasible first ordered by penalized objective, then infeasible ordered by (violation, f)
        records.sort_by(|a, b| {
            b.1.cmp(&a.1).then_with(|| {
                if a.1 {
                    a.3.total_cmp(&b.3)
                } else {
                    a.2.total_cmp(&b.2).then_with(|| a.3.total_cmp(&b.3))
                }
            })
        });

        let hist_cap = 20 + (30 * d / lam).max(10);
        if records[0].1 {
            if !self.hist_is_feas {
                self.hist_best.clear();
                self.hist_is_feas = true;
            }
            self.hist_best.push(f_vals[records[0].0]);
            if self.hist_best.len() > hist_cap {
                self.hist_best.remove(0);
            }
            let mut fmin_g = f64::INFINITY;
            let mut fmax_g = f64::NEG_INFINITY;
            let mut n_feas = 0usize;
            for k in 0..lam {
                if ok_f[k] && viols[k] <= 0.0 {
                    fmin_g = fmin_g.min(f_vals[k]);
                    fmax_g = fmax_g.max(f_vals[k]);
                    n_feas += 1;
                }
            }
            self.last_gen_f_range = if n_feas >= 2 {
                Some(fmax_g - fmin_g)
            } else {
                None
            };
        } else if !self.hist_is_feas {
            let best_idx = records[0].0;
            let best_viol = viols[best_idx];
            if ok_f[best_idx] || best_viol > 0.0 {
                self.hist_best.push(best_viol);
                if self.hist_best.len() > hist_cap {
                    self.hist_best.remove(0);
                }
            }
            let vmin_g = viols.iter().copied().fold(f64::INFINITY, f64::min);
            let vmax_g = viols.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            self.last_gen_f_range = if lam >= 2 && vmax_g > 0.0 {
                Some(vmax_g - vmin_g)
            } else {
                None
            };
        } else {
            self.last_gen_f_range = None;
        }

        // Recombine mean over top mu individuals
        let old_mean = self.mean.clone();
        let mut new_mean = vec![0.0; d];
        for i in 0..self.mu {
            let idx = records[i].0;
            for j in 0..d {
                new_mean[j] += self.weights[i] * self.pending_raw[idx][j];
            }
        }
        // Keep mean gently inside a small margin around [0, 1] so boundary penalties remain informative
        for j in 0..d {
            new_mean[j] = new_mean[j].clamp(-0.5, 1.5);
        }

        let inv_sig = 1.0 / self.sigma.max(1e-20);
        let y_mean: Vec<f64> = (0..d).map(|j| (new_mean[j] - old_mean[j]) * inv_sig).collect();
        self.mean = new_mean;

        // Isotropic evolution path ps (CSA)
        let c_s_factor = (self.cs * (2.0 - self.cs) * self.mu_eff).sqrt();
        for i in 0..d {
            let mut inv_sqrt_y = 0.0;
            for j in 0..d {
                inv_sqrt_y += self.inv_sqrt_c[(i, j)] * y_mean[j];
            }
            self.ps[i] = (1.0 - self.cs) * self.ps[i] + c_s_factor * inv_sqrt_y;
        }

        let ps_norm_sq: f64 = self.ps.iter().map(|&v| v * v).sum();
        let ps_norm = ps_norm_sq.sqrt();
        let gen_f = self.generation as f64;
        let h_sig_thresh = (1.4 + 2.0 / (d as f64 + 1.0))
            * self.chi_n
            * (1.0 - (1.0 - self.cs).powf(2.0 * gen_f)).sqrt();
        let h_sig = if ps_norm < h_sig_thresh { 1.0 } else { 0.0 };

        // Anisotropic evolution path pc
        let c_c_factor = h_sig * (self.cc * (2.0 - self.cc) * self.mu_eff).sqrt();
        for i in 0..d {
            self.pc[i] = (1.0 - self.cc) * self.pc[i] + c_c_factor * y_mean[i];
        }

        // Active covariance update (Hansen 2016 eq. 47)
        let old_factor = 1.0 + self.c1 * (1.0 - h_sig) * self.cc * (2.0 - self.cc) - self.c1
            - self.cmu * self.weights.iter().sum::<f64>();
        let mut yk_vecs: Vec<Vec<f64>> = Vec::with_capacity(lam);
        let mut eff_weights = Vec::with_capacity(lam);
        for k in 0..lam {
            let idx = records[k].0;
            let yk: Vec<f64> = (0..d)
                .map(|c| (self.pending_raw[idx][c] - old_mean[c]) * inv_sig)
                .collect();
            let wk = if self.weights[k] >= 0.0 {
                self.weights[k]
            } else {
                // Scale negative weights by d / ||C^{-1/2} y_k||^2
                let mut c_inv_yk_sq = 0.0;
                for r in 0..d {
                    let mut acc = 0.0;
                    for c in 0..d {
                        acc += self.inv_sqrt_c[(r, c)] * yk[c];
                    }
                    c_inv_yk_sq += acc * acc;
                }
                self.weights[k] * (d as f64 / c_inv_yk_sq.max(1e-12))
            };
            yk_vecs.push(yk);
            eff_weights.push(wk);
        }

        let mut new_c = Mat::<f64>::zeros(d, d);
        for i in 0..d {
            for j in 0..=i {
                let mut val = old_factor * self.c_mat[(i, j)] + self.c1 * self.pc[i] * self.pc[j];
                for k in 0..lam {
                    val += self.cmu * eff_weights[k] * yk_vecs[k][i] * yk_vecs[k][j];
                }
                new_c[(i, j)] = val;
                new_c[(j, i)] = val;
            }
        }
        self.c_mat = new_c;

        // Step-size adaptation (CSA)
        self.sigma *= ((self.cs / self.damps) * (ps_norm / self.chi_n - 1.0)).clamp(-1.0, 1.0).exp();
        self.sigma = self.sigma.clamp(1e-14, 2.0);

        // Enforce per-coordinate minimum standard deviation floor (e.g. for integer variables)
        let sig_safe = self.sigma.max(1e-12);
        for i in 0..d {
            let ms = self.min_std.get(i).copied().unwrap_or(0.0);
            if ms > 0.0 {
                let floor_c = (ms / sig_safe).powi(2);
                if self.c_mat[(i, i)] < floor_c {
                    self.c_mat[(i, i)] = floor_c;
                }
            }
        }

        // Eigendecomposition via faer
        if self.generation - self.last_eigen_eval >= self.eigen_eval_gap || d <= 20 {
            self.last_eigen_eval = self.generation;
            if let Ok(evd) = self.c_mat.self_adjoint_eigen(Side::Lower) {
                let evals = evd.S().column_vector();
                let u = evd.U();
                for i in 0..d {
                    let ev = evals[i].max(1e-24);
                    self.d_diag[i] = ev.sqrt();
                    for r in 0..d {
                        self.b_mat[(r, i)] = u[(r, i)];
                    }
                }
                for i in 0..d {
                    for j in 0..=i {
                        let mut acc = 0.0;
                        for k in 0..d {
                            acc += self.b_mat[(i, k)] * (1.0 / self.d_diag[k]) * self.b_mat[(j, k)];
                        }
                        self.inv_sqrt_c[(i, j)] = acc;
                        self.inv_sqrt_c[(j, i)] = acc;
                    }
                }
            }
        }
    }

    /// Checks standard Hansen stopping criteria (`TolX`, `ConditionCov`, `TolFun`,
    /// `NoEffectAxis`, `NoEffectCoord`) for IPOP restart.
    pub fn should_restart(&self) -> bool {
        let d = self.dim;
        // TolX: step collapse relative to sigma0 and small std + evolution path across continuous coords
        if self.sigma < 1e-11 * self.sigma0 {
            return true;
        }
        let tol_x = 1e-9 * self.sigma0;
        let has_cont = (0..d).any(|i| self.min_std.get(i).copied().unwrap_or(0.0) <= 0.0);
        if has_cont {
            let tol_x_met = (0..d)
                .filter(|&i| self.min_std.get(i).copied().unwrap_or(0.0) <= 0.0)
                .all(|i| {
                    let std_i = self.sigma * self.c_mat[(i, i)].max(0.0).sqrt();
                    let pc_i = self.sigma * self.pc[i].abs();
                    std_i < tol_x && pc_i < tol_x
                });
            if tol_x_met {
                return true;
            }
        }

        // ConditionCov: sqrt(cond(C)) > 1e7
        let d_min = self.d_diag.iter().copied().fold(f64::INFINITY, f64::min);
        let d_max = self.d_diag.iter().copied().fold(0.0f64, f64::max);
        if d_max > 1e7 * d_min.max(1e-16) {
            return true;
        }

        // TolFun: stagnation in both recent best history and current generation spread
        if self.hist_best.len() >= 20
            && let Some(gen_range) = self.last_gen_f_range
        {
            let fmin = self.hist_best.iter().copied().fold(f64::INFINITY, f64::min);
            let fmax = self.hist_best.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let tol_f = 1e-9 * fmin.abs().max(1.0);
            if (fmax - fmin) <= tol_f && gen_range <= tol_f {
                return true;
            }
        }

        if self.generation > 0 {
            // NoEffectAxis: adding 0.1 * sigma * D[k] * B[:, k] to mean causes no float change
            let no_effect_axis = (0..d).any(|k| {
                (0..d).all(|i| {
                    (self.mean[i] + 0.1 * self.sigma * self.d_diag[k] * self.b_mat[(i, k)])
                        == self.mean[i]
                })
            });
            if no_effect_axis {
                return true;
            }

            // NoEffectCoord: adding 0.2 * sigma * sqrt(C[i, i]) to mean[i] causes no float change
            let no_effect_coord = (0..d).any(|i| {
                (self.mean[i] + 0.2 * self.sigma * self.c_mat[(i, i)].max(0.0).sqrt())
                    == self.mean[i]
            });
            if no_effect_coord {
                return true;
            }
        }

        false
    }

    /// Performs an IPOP restart doubling population size and re-centering in `[0, 1]^d`.
    pub fn restart_ipop(&mut self, seed_offset: u64) {
        let next_restart = self.restart_count + 1;
        let next_lambda = (self.lambda * 2).min(512);
        let mut rng = ChaCha8Rng::seed_from_u64(self.base_seed ^ (seed_offset + next_restart as u64 * 97));
        let mean: Vec<f64> = (0..self.dim).map(|_| rng.random_range(0.1..=0.9)).collect();
        *self = Self::init_with_lambda(
            self.dim,
            next_lambda,
            mean,
            0.3,
            next_restart,
            self.base_seed,
            self.min_std.clone(),
        );
    }
}

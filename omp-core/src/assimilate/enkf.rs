//! Ensemble Kalman filters.
//!
//! Forecast: every member is stepped by the model and receives a process noise sample `L_Q ξ`
//! (`Q = L_Q L_Qᵀ`). Before the analysis the anomalies are inflated, `A ← ρ A` (Anderson & Anderson
//! 1999).
//!
//! **Stochastic EnKF** (Burgers, van Leeuwen & Evensen 1998, *Mon. Wea. Rev.* 126, 1719–1724):
//! `K = P_xy (P_yy + R)⁻¹`, `P_xy = A (HA)ᵀ/(N−1)`, `P_yy = HA (HA)ᵀ/(N−1)`, members updated with perturbed
//! observations `y_j = y + ε_j`, `ε_j ~ N(0, R)` (perturbations re-centered to zero mean). Localization:
//! Schur products `ρ_xy ∘ P_xy`, `ρ_yy ∘ P_yy` with the Gaspari–Cohn function (Houtekamer & Mitchell 2001,
//! *Mon. Wea. Rev.* 129, 123–137).
//!
//! **ETKF** (Bishop, Etherton & Majumdar 2001; symmetric square root of Hunt, Kostelich & Szunyogh 2007,
//! *Physica D* 230, 112–126, eqs. 20–24): `C = (HA)ᵀ R⁻¹`, `P̃ = [(N−1) I + C HA]⁻¹`,
//! `w̄ = P̃ C (y − ȳ)`, `W = [(N−1) P̃]^{1/2}`, `x_j = x̄ + A (w̄ + W_{:,j})`. With localization the analysis is
//! done per state component with the inverse measurement variances weighted by the Gaspari–Cohn function of
//! the distance (R-localization, LETKF; requires a diagonal `R`).
//!
//! Gaspari & Cohn 1999, *Q. J. R. Meteorol. Soc.* 125, 723–757, eq. 4.10 (support `2c`).

use super::{DMat, Filter, StateModel, innovation, meas_cov};
use crate::rom::linalg::{chol_solve_mat, cholesky, sym_eig};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use rayon::prelude::*;

/// Analysis scheme.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EnKfVariant {
    /// perturbed observations
    #[default]
    Stochastic,
    /// deterministic square-root ensemble transform
    Etkf,
}

/// Distance-based localization: positions [m] of the state components and of the measurements and the
/// Gaspari–Cohn half-width `c` [m] (correlations vanish beyond `2c`).
#[derive(Clone, Debug, PartialEq)]
pub struct Localization {
    pub state_pos: Vec<[f64; 3]>,
    pub obs_pos: Vec<[f64; 3]>,
    pub half_width: f64,
}

/// Gaspari–Cohn fifth-order compactly supported correlation of distance `d` with half-width `c`.
pub fn gaspari_cohn(d: f64, c: f64) -> f64 {
    if !(c > 0.0) {
        return if d == 0.0 { 1.0 } else { 0.0 };
    }
    let z = d.abs() / c;
    if z <= 1.0 {
        -0.25 * z.powi(5) + 0.5 * z.powi(4) + 0.625 * z.powi(3) - 5.0 / 3.0 * z * z + 1.0
    } else if z <= 2.0 {
        z.powi(5) / 12.0 - 0.5 * z.powi(4) + 0.625 * z.powi(3) + 5.0 / 3.0 * z * z - 5.0 * z + 4.0 - 2.0 / (3.0 * z)
    } else {
        0.0
    }
}

fn dist(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Options of [`EnKf`].
#[derive(Clone, Debug, PartialEq)]
pub struct EnKfOptions {
    pub n_ens: usize,
    pub variant: EnKfVariant,
    /// multiplicative anomaly inflation `ρ ≥ 1`
    pub inflation: f64,
    pub seed: u64,
    pub localization: Option<Localization>,
}

impl Default for EnKfOptions {
    fn default() -> Self {
        EnKfOptions { n_ens: 64, variant: EnKfVariant::Etkf, inflation: 1.0, seed: 1, localization: None }
    }
}

/// Ensemble Kalman filter.
pub struct EnKf {
    model: Box<dyn StateModel>,
    /// members, `ens[j]` = state of member `j`
    ens: Vec<Vec<f64>>,
    mean: Vec<f64>,
    u: Vec<f64>,
    t: f64,
    rng: ChaCha8Rng,
    pub opts: EnKfOptions,
}

impl EnKf {
    /// Ensemble drawn from `N(x0, P0)`.
    pub fn new(model: Box<dyn StateModel>, x0: &[f64], p0: &DMat, opts: EnKfOptions) -> Result<EnKf, String> {
        let n = model.nx();
        if x0.len() != n || p0.rows != n || p0.cols != n {
            return Err(format!("EnKF: state has dimension {n}, x0 {}, P0 {}×{}", x0.len(), p0.rows, p0.cols));
        }
        if opts.n_ens < 2 {
            return Err("EnKF needs at least 2 members".into());
        }
        if let Some(loc) = &opts.localization
            && (loc.state_pos.len() != n || loc.obs_pos.len() != model.ny())
        {
            return Err(format!(
                "localization: {} state and {} measurement positions, expected {n} and {}",
                loc.state_pos.len(),
                loc.obs_pos.len(),
                model.ny()
            ));
        }
        let mut rng = ChaCha8Rng::seed_from_u64(opts.seed);
        let l = cholesky(p0)?;
        let mut ens = Vec::with_capacity(opts.n_ens);
        for _ in 0..opts.n_ens {
            ens.push(sample(&mut rng, x0, &l));
        }
        let mut f = EnKf { model, ens, mean: x0.to_vec(), u: vec![], t: 0.0, rng, opts };
        f.recompute_mean();
        Ok(f)
    }

    /// Filter from a given ensemble.
    pub fn from_ensemble(model: Box<dyn StateModel>, ens: Vec<Vec<f64>>, opts: EnKfOptions) -> Result<EnKf, String> {
        let n = model.nx();
        if ens.len() < 2 || ens.iter().any(|m| m.len() != n) {
            return Err(format!("EnKF: need at least 2 members of dimension {n}"));
        }
        let rng = ChaCha8Rng::seed_from_u64(opts.seed);
        let mut f = EnKf { model, ens, mean: vec![0.0; n], u: vec![], t: 0.0, rng, opts };
        f.recompute_mean();
        Ok(f)
    }

    pub fn ensemble(&self) -> &[Vec<f64>] {
        &self.ens
    }

    fn recompute_mean(&mut self) {
        let n = self.model.nx();
        let inv = 1.0 / self.ens.len() as f64;
        let mut m = vec![0.0; n];
        for x in &self.ens {
            for (mi, xi) in m.iter_mut().zip(x) {
                *mi += xi * inv;
            }
        }
        self.mean = m;
    }

    /// Anomalies `A` (`n × N`) after inflation; the inflated ensemble is written back.
    fn inflated_anomalies(&mut self) -> DMat {
        let n = self.model.nx();
        let ne = self.ens.len();
        let rho = self.opts.inflation.max(1.0);
        let mut a = DMat::zeros(n, ne);
        for (j, x) in self.ens.iter_mut().enumerate() {
            for i in 0..n {
                let d = rho * (x[i] - self.mean[i]);
                x[i] = self.mean[i] + d;
                a.set(i, j, d);
            }
        }
        a
    }

    fn analysis_stochastic(
        &mut self,
        y: &[f64],
        r: &DMat,
        a: &DMat,
        hx: &[Vec<f64>],
        ybar: &[f64],
    ) -> Result<(), String> {
        let ne = self.ens.len();
        let ny = y.len();
        let n = self.model.nx();
        let s = 1.0 / (ne as f64 - 1.0);
        let ha = DMat::from_fn(ny, ne, |o, j| hx[j][o] - ybar[o]);
        let mut pxy = a.matmul_t(&ha).scale(s);
        let mut pyy = ha.matmul_t(&ha).scale(s);
        if let Some(loc) = &self.opts.localization {
            for i in 0..n {
                for o in 0..ny {
                    let v = pxy.at(i, o) * gaspari_cohn(dist(&loc.state_pos[i], &loc.obs_pos[o]), loc.half_width);
                    pxy.set(i, o, v);
                }
            }
            for o in 0..ny {
                for q in 0..ny {
                    let v = pyy.at(o, q) * gaspari_cohn(dist(&loc.obs_pos[o], &loc.obs_pos[q]), loc.half_width);
                    pyy.set(o, q, v);
                }
            }
        }
        let l_s = cholesky(&pyy.add(r))?;
        let kt = chol_solve_mat(&l_s, &pxy.transpose()); // ny × n
        // perturbed observations, re-centered to zero mean
        let l_r = cholesky(r)?;
        let zero = vec![0.0; ny];
        let mut eps: Vec<Vec<f64>> = (0..ne).map(|_| sample(&mut self.rng, &zero, &l_r)).collect();
        let mut em = vec![0.0; ny];
        for e in &eps {
            for (m, v) in em.iter_mut().zip(e) {
                *m += v / ne as f64;
            }
        }
        for e in eps.iter_mut() {
            for (v, m) in e.iter_mut().zip(&em) {
                *v -= m;
            }
        }
        let ang = self.model.angular_measurements().to_vec();
        for j in 0..ne {
            let mut d = innovation(y, &hx[j], &ang);
            for (dv, ev) in d.iter_mut().zip(&eps[j]) {
                *dv += ev;
            }
            let dx = kt.t_matvec(&d);
            for (xi, di) in self.ens[j].iter_mut().zip(&dx) {
                *xi += di;
            }
        }
        Ok(())
    }

    /// Ensemble-space ETKF weights for inverse measurement variances `rinv_diag` (diagonal) or the full
    /// inverse `rinv`: returns (w̄, W) with `W` symmetric `N × N`.
    fn etkf_weights(ha: &DMat, rinv: &DMat, d: &[f64]) -> Result<(Vec<f64>, DMat), String> {
        let ne = ha.cols;
        let nm1 = ne as f64 - 1.0;
        let c = ha.t_matmul(rinv); // N × ny
        let mut m = c.matmul(ha); // N × N
        for j in 0..ne {
            m.add_at(j, j, nm1);
        }
        let (lam, v) = sym_eig(&m)?;
        if lam.iter().any(|l| !(*l > 0.0)) {
            return Err("ETKF: ensemble-space matrix is not positive definite".into());
        }
        // P̃ = V Λ⁻¹ Vᵀ, W = V √((N−1)/Λ) Vᵀ
        let cd = c.matvec(d);
        let vtcd = v.t_matvec(&cd);
        let scaled: Vec<f64> = vtcd.iter().zip(&lam).map(|(a, l)| a / l).collect();
        let wbar = v.matvec(&scaled);
        let mut w = DMat::zeros(ne, ne);
        for k in 0..ne {
            let s = (nm1 / lam[k]).sqrt();
            for i in 0..ne {
                let vik = v.at(i, k) * s;
                if vik == 0.0 {
                    continue;
                }
                for j in 0..ne {
                    w.add_at(i, j, vik * v.at(j, k));
                }
            }
        }
        Ok((wbar, w))
    }

    fn analysis_etkf(&mut self, y: &[f64], r: &DMat, a: &DMat, hx: &[Vec<f64>], ybar: &[f64]) -> Result<(), String> {
        let ne = self.ens.len();
        let ny = y.len();
        let n = self.model.nx();
        let ha = DMat::from_fn(ny, ne, |o, j| hx[j][o] - ybar[o]);
        let d = innovation(y, ybar, self.model.angular_measurements());
        match &self.opts.localization {
            None => {
                let l_r = cholesky(r)?;
                let rinv = chol_solve_mat(&l_r, &DMat::identity(ny));
                let (wbar, w) = Self::etkf_weights(&ha, &rinv, &d)?;
                for j in 0..ne {
                    let wj: Vec<f64> = (0..ne).map(|k| wbar[k] + w.at(k, j)).collect();
                    let dx = a.matvec(&wj);
                    for i in 0..n {
                        self.ens[j][i] = self.mean[i] + dx[i];
                    }
                }
            }
            Some(loc) => {
                for o in 0..ny {
                    for q in 0..ny {
                        if o != q && r.at(o, q) != 0.0 {
                            return Err("LETKF localization needs a diagonal measurement covariance".into());
                        }
                    }
                }
                let loc = loc.clone();
                let mean = self.mean.clone();
                let rows: Vec<Result<Vec<f64>, String>> = (0..n)
                    .into_par_iter()
                    .map(|i| {
                        let rho: Vec<f64> = (0..ny)
                            .map(|o| gaspari_cohn(dist(&loc.state_pos[i], &loc.obs_pos[o]), loc.half_width))
                            .collect();
                        let ai = a.row(i);
                        if rho.iter().all(|v| *v <= 0.0) {
                            return Ok(ai.iter().map(|v| mean[i] + v).collect());
                        }
                        let rinv = DMat::diag(&(0..ny).map(|o| rho[o] / r.at(o, o)).collect::<Vec<f64>>());
                        let (wbar, w) = Self::etkf_weights(&ha, &rinv, &d)?;
                        Ok((0..ne)
                            .map(|j| mean[i] + (0..ne).map(|k| ai[k] * (wbar[k] + w.at(k, j))).sum::<f64>())
                            .collect())
                    })
                    .collect();
                for (i, row) in rows.into_iter().enumerate() {
                    let row = row?;
                    for j in 0..ne {
                        self.ens[j][i] = row[j];
                    }
                }
            }
        }
        Ok(())
    }
}

/// `x0 + L ξ`, `ξ ~ N(0, I)`.
fn sample(rng: &mut ChaCha8Rng, x0: &[f64], l: &DMat) -> Vec<f64> {
    let n = x0.len();
    let z: Vec<f64> = (0..n).map(|_| rng.sample::<f64, _>(StandardNormal)).collect();
    let mut x = x0.to_vec();
    for i in 0..n {
        let mut s = 0.0;
        for k in 0..=i {
            s += l.at(i, k) * z[k];
        }
        x[i] += s;
    }
    x
}

impl Filter for EnKf {
    fn predict(&mut self, dt: f64) {
        let model = &*self.model;
        let u = self.u.clone();
        let t = self.t;
        self.ens.par_iter_mut().for_each(|x| model.step(x, &u, t, dt));
        let q = self.model.process_noise(dt);
        if q.rows == self.mean.len()
            && q.max_abs() > 0.0
            && let Ok(l) = cholesky(&q)
        {
            let zero = vec![0.0; q.rows];
            for j in 0..self.ens.len() {
                let w = sample(&mut self.rng, &zero, &l);
                for (xi, wi) in self.ens[j].iter_mut().zip(&w) {
                    *xi += wi;
                }
            }
        }
        self.t += dt;
        self.recompute_mean();
    }

    fn update(&mut self, y: &[f64], r: &[f64]) -> Result<(), String> {
        let ny = self.model.ny();
        if y.len() != ny {
            return Err(format!("measurement has {} values, the model {ny}", y.len()));
        }
        let rm = meas_cov(r, ny)?;
        let a = self.inflated_anomalies();
        let model = &*self.model;
        let hx: Vec<Vec<f64>> = self
            .ens
            .par_iter()
            .map(|x| {
                let mut yv = vec![0.0; ny];
                model.observe(x, &mut yv);
                yv
            })
            .collect();
        let mut ybar = vec![0.0; ny];
        for h in &hx {
            for (m, v) in ybar.iter_mut().zip(h) {
                *m += v / hx.len() as f64;
            }
        }
        match self.opts.variant {
            EnKfVariant::Stochastic => self.analysis_stochastic(y, &rm, &a, &hx, &ybar)?,
            EnKfVariant::Etkf => self.analysis_etkf(y, &rm, &a, &hx, &ybar)?,
        }
        self.recompute_mean();
        Ok(())
    }

    fn mean(&self) -> &[f64] {
        &self.mean
    }

    fn covariance(&self) -> DMat {
        let n = self.mean.len();
        let ne = self.ens.len();
        let a = DMat::from_fn(n, ne, |i, j| self.ens[j][i] - self.mean[i]);
        a.matmul_t(&a).scale(1.0 / (ne as f64 - 1.0))
    }

    fn time(&self) -> f64 {
        self.t
    }

    fn set_input(&mut self, u: &[f64]) {
        self.u = u.to_vec();
    }
}

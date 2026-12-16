//! Unscented Kalman filter with additive noise and the scaled sigma points of van der Merwe
//! (Wan & van der Merwe 2000, *Proc. IEEE AS-SPCC*, 153–158, eqs. 15–19; Julier 2002, *Proc. ACC*):
//!
//! `λ = α²(n + κ) − n`, sigma points `χ₀ = x̄`, `χ_{±i} = x̄ ± (√((n + λ) P))_i`,
//! weights `W₀ᵐ = λ/(n + λ)`, `W₀ᶜ = W₀ᵐ + 1 − α² + β`, `W_iᵐ = W_iᶜ = 1/(2(n + λ))`.
//!
//! Predict: propagate every sigma point with the model, `x̄⁻ = Σ Wᵐ χ`, `P⁻ = Σ Wᶜ (χ − x̄⁻)(χ − x̄⁻)ᵀ + Q`.
//! Update: redraw sigma points from `(x̄⁻, P⁻)`, `ŷ = Σ Wᵐ h(χ)`, `S = Σ Wᶜ ΔyΔyᵀ + R`,
//! `C = Σ Wᶜ ΔxΔyᵀ`, `K = C S⁻¹`, `x̄ = x̄⁻ + K(y − ŷ)`, `P = P⁻ − K S Kᵀ`.
//! For a linear model the UKF equals the Kalman filter exactly.

use super::{DMat, Filter, StateModel, innovation, meas_cov};
use crate::rom::linalg::{chol_solve_mat, cholesky, sym_eig};

/// Sigma point scaling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UkfOptions {
    pub alpha: f64,
    pub beta: f64,
    pub kappa: f64,
}

impl Default for UkfOptions {
    fn default() -> Self {
        UkfOptions { alpha: 1e-3, beta: 2.0, kappa: 0.0 }
    }
}

/// Unscented Kalman filter.
pub struct Ukf {
    model: Box<dyn StateModel>,
    x: Vec<f64>,
    p: DMat,
    u: Vec<f64>,
    t: f64,
    lambda: f64,
    wm: Vec<f64>,
    wc: Vec<f64>,
}

/// A square root `S` with `S Sᵀ = P` (Cholesky, or the eigen square root with negative eigenvalues
/// clipped when `P` lost definiteness).
fn sqrt_factor(p: &DMat) -> DMat {
    if let Ok(l) = cholesky(p) {
        return l;
    }
    match sym_eig(p) {
        Ok((lam, v)) => {
            let n = lam.len();
            DMat::from_fn(n, n, |i, k| v.at(i, k) * lam[k].max(0.0).sqrt())
        }
        Err(_) => DMat::zeros(p.rows, p.cols),
    }
}

impl Ukf {
    pub fn new(model: Box<dyn StateModel>, x0: Vec<f64>, p0: DMat, opts: UkfOptions) -> Result<Ukf, String> {
        let n = model.nx();
        if x0.len() != n || p0.rows != n || p0.cols != n {
            return Err(format!("UKF: state has dimension {n}, x0 {}, P0 {}×{}", x0.len(), p0.rows, p0.cols));
        }
        let nf = n as f64;
        let lambda = opts.alpha * opts.alpha * (nf + opts.kappa) - nf;
        if !(nf + lambda > 0.0) {
            return Err(format!("UKF: n + λ = {} must be positive (raise α or κ)", nf + lambda));
        }
        let wi = 1.0 / (2.0 * (nf + lambda));
        let mut wm = vec![wi; 2 * n + 1];
        let mut wc = wm.clone();
        wm[0] = lambda / (nf + lambda);
        wc[0] = wm[0] + 1.0 - opts.alpha * opts.alpha + opts.beta;
        Ok(Ukf { model, x: x0, p: p0, u: vec![], t: 0.0, lambda, wm, wc })
    }

    fn sigma_points(&self) -> Vec<Vec<f64>> {
        let n = self.x.len();
        let s = sqrt_factor(&self.p.scale(n as f64 + self.lambda));
        let mut pts = Vec::with_capacity(2 * n + 1);
        pts.push(self.x.clone());
        for sign in [1.0, -1.0] {
            for i in 0..n {
                pts.push((0..n).map(|r| self.x[r] + sign * s.at(r, i)).collect());
            }
        }
        pts
    }

    fn weighted_mean(&self, pts: &[Vec<f64>]) -> Vec<f64> {
        let d = pts[0].len();
        let mut m = vec![0.0; d];
        for (w, p) in self.wm.iter().zip(pts) {
            for (mi, pi) in m.iter_mut().zip(p) {
                *mi += w * pi;
            }
        }
        m
    }
}

impl Filter for Ukf {
    fn predict(&mut self, dt: f64) {
        let mut pts = self.sigma_points();
        for x in pts.iter_mut() {
            self.model.step(x, &self.u, self.t, dt);
        }
        let m = self.weighted_mean(&pts);
        let n = m.len();
        let mut p = self.model.process_noise(dt);
        if p.rows != n || p.cols != n {
            p = DMat::zeros(n, n);
        }
        for (w, x) in self.wc.iter().zip(&pts) {
            for i in 0..n {
                let di = x[i] - m[i];
                for j in 0..n {
                    p.add_at(i, j, w * di * (x[j] - m[j]));
                }
            }
        }
        self.x = m;
        self.p = p.symmetrized();
        self.t += dt;
    }

    fn update(&mut self, y: &[f64], r: &[f64]) -> Result<(), String> {
        let ny = self.model.ny();
        if y.len() != ny {
            return Err(format!("measurement has {} values, the model {ny}", y.len()));
        }
        let rm = meas_cov(r, ny)?;
        let pts = self.sigma_points();
        let ys: Vec<Vec<f64>> = pts
            .iter()
            .map(|x| {
                let mut v = vec![0.0; ny];
                self.model.observe(x, &mut v);
                v
            })
            .collect();
        let ang = self.model.angular_measurements().to_vec();
        let yhat = self.weighted_mean(&ys);
        let n = self.x.len();
        let mut s = rm;
        let mut c = DMat::zeros(n, ny);
        for k in 0..pts.len() {
            let w = self.wc[k];
            let dy = innovation(&ys[k], &yhat, &ang);
            for i in 0..ny {
                for j in 0..ny {
                    s.add_at(i, j, w * dy[i] * dy[j]);
                }
            }
            for i in 0..n {
                let dx = pts[k][i] - self.x[i];
                for j in 0..ny {
                    c.add_at(i, j, w * dx * dy[j]);
                }
            }
        }
        let s = s.symmetrized();
        let ls = cholesky(&s)?;
        let kt = chol_solve_mat(&ls, &c.transpose()); // ny × n = (C S⁻¹)ᵀ
        let k = kt.transpose();
        let d = innovation(y, &yhat, &ang);
        let dx = k.matvec(&d);
        for (xi, di) in self.x.iter_mut().zip(&dx) {
            *xi += di;
        }
        self.p = self.p.sub(&k.matmul(&s).matmul_t(&k)).symmetrized();
        Ok(())
    }

    fn mean(&self) -> &[f64] {
        &self.x
    }

    fn covariance(&self) -> DMat {
        self.p.clone()
    }

    fn time(&self) -> f64 {
        self.t
    }

    fn set_input(&mut self, u: &[f64]) {
        self.u = u.to_vec();
    }
}

//! Linear Kalman filter (Kalman 1960) on a [`LinearModel`], with the Joseph-form covariance update
//! `P⁺ = (I − K H) P (I − K H)ᵀ + K R Kᵀ` (Bucy & Joseph 1968), which stays symmetric positive
//! semidefinite in floating point.

use super::{Filter, LinearModel, StateModel, meas_cov};
use crate::rom::linalg::{DMat, chol_solve_mat, cholesky};

/// Linear Kalman filter.
#[derive(Clone, Debug)]
pub struct Kalman {
    pub model: LinearModel,
    x: Vec<f64>,
    p: DMat,
    u: Vec<f64>,
    t: f64,
}

impl Kalman {
    pub fn new(model: LinearModel, x0: Vec<f64>, p0: DMat) -> Result<Kalman, String> {
        let n = model.f.rows;
        if x0.len() != n || p0.rows != n || p0.cols != n {
            return Err(format!("Kalman filter: state has dimension {n}, x0 {}, P0 {}×{}", x0.len(), p0.rows, p0.cols));
        }
        Ok(Kalman { u: vec![0.0; model.g.cols], model, x: x0, p: p0, t: 0.0 })
    }
}

impl Filter for Kalman {
    fn predict(&mut self, dt: f64) {
        let n = self.model.n_steps(dt);
        for _ in 0..n {
            let mut x = self.x.clone();
            self.model.step(&mut x, &self.u, self.t, self.model.dt_model);
            self.x = x;
            self.p = self.model.f.matmul(&self.p).matmul_t(&self.model.f).add(&self.model.q).symmetrized();
        }
        self.t += dt;
    }

    fn update(&mut self, y: &[f64], r: &[f64]) -> Result<(), String> {
        let h = &self.model.h;
        let ny = h.rows;
        if y.len() != ny {
            return Err(format!("measurement has {} values, the model {ny}", y.len()));
        }
        let rm = meas_cov(r, ny)?;
        let ph_t = self.p.matmul_t(h); // n × ny
        let s = h.matmul(&ph_t).add(&rm); // ny × ny
        let ls = cholesky(&s)?;
        // K = P Hᵀ S⁻¹  ->  Kᵀ = S⁻¹ H P
        let kt = chol_solve_mat(&ls, &ph_t.transpose());
        let k = kt.transpose();
        let yhat = h.matvec(&self.x);
        let d: Vec<f64> = y.iter().zip(&yhat).map(|(a, b)| a - b).collect();
        let dx = k.matvec(&d);
        for (xi, di) in self.x.iter_mut().zip(&dx) {
            *xi += di;
        }
        let n = self.x.len();
        let ikh = DMat::identity(n).sub(&k.matmul(h));
        self.p = ikh.matmul(&self.p).matmul_t(&ikh).add(&k.matmul(&rm).matmul_t(&k)).symmetrized();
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

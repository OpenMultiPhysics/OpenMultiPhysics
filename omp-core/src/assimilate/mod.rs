//! Sequential data assimilation for digital twins and HIL streaming: a model step function plus noisy
//! sensor data → state estimate with covariance.
//!
//! * [`Kalman`]: linear Kalman filter (reference and linear models), Joseph-form update.
//! * [`EnKf`]: ensemble Kalman filter, stochastic (perturbed observations; Burgers, van Leeuwen &
//!   Evensen 1998) or deterministic square-root ETKF (Bishop, Etherton & Majumdar 2001; symmetric form
//!   of Hunt, Kostelich & Szunyogh 2007), multiplicative inflation, Gaspari–Cohn localization
//!   (covariance localization for the stochastic filter, R-localization / LETKF for the ETKF).
//! * [`Ukf`]: unscented Kalman filter with the scaled sigma points of van der Merwe (Wan & van der
//!   Merwe 2000; Julier 2002), additive process and measurement noise.
//!
//! Every filter implements [`Filter`]: `predict(dt)` propagates with the model, `update(y, R)` assimilates
//! one measurement vector. The model is a [`StateModel`]: a step function `x ← f(x, u, t, dt)`, an
//! observation function `y = h(x)` and the process noise covariance of a step. [`FnModel`] builds one from
//! closures; [`LinearModel`] is `x ← F x + G u`, `y = H x`.
//!
//! Measurement covariance `r` in [`Filter::update`]: `ny` values (diagonal variances) or `ny²` values
//! (full matrix, row-major), in the squared units of the measurements.

pub mod config;
pub mod enkf;
pub mod kf;
pub mod ukf;

pub use crate::rom::linalg::DMat;
pub use enkf::{EnKf, EnKfOptions, EnKfVariant, Localization};
pub use kf::Kalman;
pub use ukf::{Ukf, UkfOptions};

/// A dynamical model for state estimation.
pub trait StateModel: Send + Sync {
    /// State dimension.
    fn nx(&self) -> usize;
    /// Measurement dimension.
    fn ny(&self) -> usize;
    /// Advances `x` from `t` to `t + dt` [s] with input `u` held.
    fn step(&self, x: &mut [f64], u: &[f64], t: f64, dt: f64);
    /// Predicted measurement `y = h(x)` (length [`StateModel::ny`]).
    fn observe(&self, x: &[f64], y: &mut [f64]);
    /// Process noise covariance `Q` (`nx × nx`) added over a step of `dt` [s].
    fn process_noise(&self, dt: f64) -> DMat;
    /// Indices of measurement components that are angles (wrapped to (−π, π] in innovations).
    fn angular_measurements(&self) -> &[usize] {
        &[]
    }
}

/// Step function type of [`FnModel`]: `(x, u, t, dt)`.
pub type StepFn = Box<dyn Fn(&mut [f64], &[f64], f64, f64) + Send + Sync>;
/// Observation function type of [`FnModel`].
pub type ObsFn = Box<dyn Fn(&[f64], &mut [f64]) + Send + Sync>;
/// Process noise function type of [`FnModel`].
pub type NoiseFn = Box<dyn Fn(f64) -> DMat + Send + Sync>;

/// A [`StateModel`] made of closures.
pub struct FnModel {
    pub nx: usize,
    pub ny: usize,
    pub step: StepFn,
    pub observe: ObsFn,
    pub noise: NoiseFn,
}

impl FnModel {
    /// Model with a constant diagonal process noise density `q` (variance per second, `Q = diag(q) dt`).
    pub fn new(
        nx: usize,
        ny: usize,
        step: impl Fn(&mut [f64], &[f64], f64, f64) + Send + Sync + 'static,
        observe: impl Fn(&[f64], &mut [f64]) + Send + Sync + 'static,
        q: Vec<f64>,
    ) -> FnModel {
        FnModel {
            nx,
            ny,
            step: Box::new(step),
            observe: Box::new(observe),
            noise: Box::new(move |dt: f64| DMat::diag(&q.iter().map(|v| v * dt).collect::<Vec<f64>>())),
        }
    }
}

impl StateModel for FnModel {
    fn nx(&self) -> usize {
        self.nx
    }
    fn ny(&self) -> usize {
        self.ny
    }
    fn step(&self, x: &mut [f64], u: &[f64], t: f64, dt: f64) {
        (self.step)(x, u, t, dt)
    }
    fn observe(&self, x: &[f64], y: &mut [f64]) {
        (self.observe)(x, y)
    }
    fn process_noise(&self, dt: f64) -> DMat {
        (self.noise)(dt)
    }
}

/// Linear time-invariant model with a fixed step: `x ← F x + G u` over every `dt_model` (the step is
/// applied `round(dt / dt_model)` times), `y = H x`, process noise `Q` per model step.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearModel {
    pub f: DMat,
    pub g: DMat,
    pub h: DMat,
    pub q: DMat,
    pub dt_model: f64,
}

impl LinearModel {
    /// Number of model steps in an interval `dt` [s].
    pub fn n_steps(&self, dt: f64) -> usize {
        if self.dt_model > 0.0 { ((dt / self.dt_model).round() as usize).max(1) } else { 1 }
    }
}

impl StateModel for LinearModel {
    fn nx(&self) -> usize {
        self.f.rows
    }
    fn ny(&self) -> usize {
        self.h.rows
    }
    fn step(&self, x: &mut [f64], u: &[f64], _t: f64, dt: f64) {
        for _ in 0..self.n_steps(dt) {
            let mut xn = self.f.matvec(x);
            if self.g.cols > 0 {
                for (i, v) in xn.iter_mut().enumerate() {
                    for k in 0..self.g.cols.min(u.len()) {
                        *v += self.g.at(i, k) * u[k];
                    }
                }
            }
            x.copy_from_slice(&xn);
        }
    }
    fn observe(&self, x: &[f64], y: &mut [f64]) {
        self.h.matvec_into(x, y);
    }
    fn process_noise(&self, dt: f64) -> DMat {
        // Q accumulated over n steps: Σ_k F^k Q F^kᵀ
        let n = self.n_steps(dt);
        let mut acc = self.q.clone();
        for _ in 1..n {
            acc = self.f.matmul(&acc).matmul_t(&self.f).add(&self.q);
        }
        acc
    }
}

/// A sequential state estimator.
pub trait Filter: Send {
    /// Propagates the estimate over `dt` [s] with the model and the current input.
    fn predict(&mut self, dt: f64);
    /// Assimilates the measurement `y` with covariance `r` (`ny` variances or an `ny × ny` row-major matrix).
    fn update(&mut self, y: &[f64], r: &[f64]) -> Result<(), String>;
    /// State estimate (mean).
    fn mean(&self) -> &[f64];
    /// State covariance (`nx × nx`).
    fn covariance(&self) -> DMat;
    /// Filter time [s] (sum of the `predict` intervals).
    fn time(&self) -> f64;
    /// Sets the input `u` held by the following `predict` calls.
    fn set_input(&mut self, u: &[f64]);
    /// Standard deviation of every state component.
    fn std(&self) -> Vec<f64> {
        let p = self.covariance();
        (0..p.rows).map(|i| p.at(i, i).max(0.0).sqrt()).collect()
    }
}

/// Measurement covariance from `ny` variances or `ny²` entries.
pub fn meas_cov(r: &[f64], ny: usize) -> Result<DMat, String> {
    if r.len() == ny {
        if r.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err("measurement variances must be positive".into());
        }
        Ok(DMat::diag(r))
    } else if r.len() == ny * ny {
        let m = DMat { rows: ny, cols: ny, data: r.to_vec() }.symmetrized();
        Ok(m)
    } else {
        Err(format!("measurement covariance has {} values, expected {ny} (variances) or {} (matrix)", r.len(), ny * ny))
    }
}

/// Wraps an angle to (−π, π].
pub fn wrap_angle(a: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    let mut w = (a + std::f64::consts::PI).rem_euclid(tau) - std::f64::consts::PI;
    if w <= -std::f64::consts::PI {
        w += tau;
    }
    w
}

/// Innovation `y − ŷ` with angular components wrapped.
pub(crate) fn innovation(y: &[f64], yhat: &[f64], angular: &[usize]) -> Vec<f64> {
    let mut d: Vec<f64> = y.iter().zip(yhat).map(|(a, b)| a - b).collect();
    for &i in angular {
        if i < d.len() {
            d[i] = wrap_angle(d[i]);
        }
    }
    d
}

/// A boxed filter is a filter (filters chosen at run time, e.g. from an [`config::AssimConfig`]).
impl Filter for Box<dyn Filter> {
    fn predict(&mut self, dt: f64) {
        (**self).predict(dt)
    }
    fn update(&mut self, y: &[f64], r: &[f64]) -> Result<(), String> {
        (**self).update(y, r)
    }
    fn mean(&self) -> &[f64] {
        (**self).mean()
    }
    fn covariance(&self) -> DMat {
        (**self).covariance()
    }
    fn time(&self) -> f64 {
        (**self).time()
    }
    fn set_input(&mut self, u: &[f64]) {
        (**self).set_input(u)
    }
    fn std(&self) -> Vec<f64> {
        (**self).std()
    }
}

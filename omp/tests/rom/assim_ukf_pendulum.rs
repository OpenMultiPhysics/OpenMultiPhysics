//! Nonlinear benchmark: pendulum θ'' = −(g/L) sin θ (g = 9.81 m/s², L = 1 m, RK4 with Δt = 0.01 s, small
//! process noise), released from θ₀ = 1.5 rad; the bob position (L sin θ, −L cos θ) is measured with
//! σ = 0.05 m (a camera). Filters start 0.3 rad and 0.5 rad/s off. Over the second half of 500 steps the UKF
//! tracks θ with an RMS error well below the measurement noise (numpy prototype, three noise seeds:
//! 0.007–0.012 rad), and an ETKF of 50 members does too (0.010–0.015 rad). With sin θ alone the measurement
//! does not distinguish θ from π − θ and ensemble filters can lock onto the wrong branch at this amplitude.

use crate::common::measure;
use omp::assimilate::{DMat, EnKf, EnKfOptions, EnKfVariant, Filter, FnModel, Ukf, UkfOptions};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;

const G: f64 = 9.81;
const LEN: f64 = 1.0;
const DT: f64 = 0.01;

fn rk4(x: &mut [f64], dt: f64) {
    let d = |s: [f64; 2]| [s[1], -G / LEN * s[0].sin()];
    let s = [x[0], x[1]];
    let k1 = d(s);
    let k2 = d([s[0] + 0.5 * dt * k1[0], s[1] + 0.5 * dt * k1[1]]);
    let k3 = d([s[0] + 0.5 * dt * k2[0], s[1] + 0.5 * dt * k2[1]]);
    let k4 = d([s[0] + dt * k3[0], s[1] + dt * k3[1]]);
    x[0] += dt / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]);
    x[1] += dt / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]);
}

fn pendulum() -> FnModel {
    // process noise per step: diag(1e-6, 1e-5) = density · dt
    FnModel::new(
        2,
        2,
        |x: &mut [f64], _u: &[f64], _t: f64, dt: f64| rk4(x, dt),
        |x: &[f64], y: &mut [f64]| {
            y[0] = LEN * x[0].sin();
            y[1] = -LEN * x[0].cos();
        },
        vec![1e-6 / DT, 1e-5 / DT],
    )
}

fn truth() -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let mut rng = ChaCha8Rng::seed_from_u64(11);
    let mut x = [1.5, 0.0];
    let mut xs = vec![];
    let mut ys = vec![];
    for _ in 0..500 {
        rk4(&mut x, DT);
        x[0] += 1e-3 * rng.sample::<f64, _>(StandardNormal);
        x[1] += 1e-5_f64.sqrt() * rng.sample::<f64, _>(StandardNormal);
        xs.push(x);
        let e: [f64; 2] = [rng.sample::<f64, _>(StandardNormal), rng.sample::<f64, _>(StandardNormal)];
        ys.push([LEN * x[0].sin() + 0.05 * e[0], -LEN * x[0].cos() + 0.05 * e[1]]);
    }
    (xs, ys)
}

fn rms_theta(f: &mut dyn Filter, xs: &[[f64; 2]], ys: &[[f64; 2]]) -> f64 {
    let mut se = 0.0;
    let mut n = 0;
    for (k, y) in ys.iter().enumerate() {
        f.predict(DT);
        f.update(y, &[0.05 * 0.05, 0.05 * 0.05]).unwrap();
        if k >= ys.len() / 2 {
            se += (f.mean()[0] - xs[k][0]).powi(2);
            n += 1;
        }
    }
    (se / n as f64).sqrt()
}

#[test]
fn ukf_tracks_nonlinear_pendulum() {
    let (xs, ys) = truth();
    let mut ukf =
        Ukf::new(Box::new(pendulum()), vec![1.2, 0.5], DMat::diag(&[0.2, 0.5]), UkfOptions::default()).unwrap();
    let e = rms_theta(&mut ukf, &xs, &ys);
    println!(
        "UKF pendulum: RMS theta error over the second half {e:.4} rad (initial error 0.3 rad, measurement noise 0.05)"
    );
    measure("ukf_pendulum_rms_theta_rad", e, 0.012);
    measure("ukf_pendulum_std_theta_rad", ukf.std()[0], 0.0);
    // Observed 0.0112 rad against a posterior std of 0.0097 rad: a calibrated filter errs by about its posterior std,
    // so the error is bounded by 2 posterior stds and by 0.02 rad, and the std by 0.02 rad.
    assert!(e < 0.02 && e < 2.0 * ukf.std()[0], "RMS theta error {e} rad, posterior std {}", ukf.std()[0]);
    assert!(ukf.std()[0] < 0.02, "posterior std of theta {}", ukf.std()[0]);
}

#[test]
fn etkf_tracks_nonlinear_pendulum() {
    let (xs, ys) = truth();
    let opts = EnKfOptions { n_ens: 50, variant: EnKfVariant::Etkf, inflation: 1.02, seed: 5, localization: None };
    let mut en = EnKf::new(Box::new(pendulum()), &[1.2, 0.5], &DMat::diag(&[0.2, 0.5]), opts).unwrap();
    let e = rms_theta(&mut en, &xs, &ys);
    println!("ETKF (50 members) pendulum: RMS theta error over the second half {e:.4} rad");
    measure("etkf_pendulum_rms_theta_rad", e, 0.015);
    // observed 0.0147 rad (50 members, sampling noise of the ensemble): the bound is 1.7 times that
    assert!(e < 0.025, "ETKF RMS theta error {e} rad");
}

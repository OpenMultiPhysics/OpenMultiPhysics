//! `rf_cantilever_random_modulus`: the Hermite beam FE of eight segments with a random modulus field reproduces the unit-load
//! closed form `delta = sum c_i / E_i` for every Monte Carlo sample, and the sample statistics follow the analytic ones.
//! Needs the Chrono bridge (one static run per sample).

use crate::common::*;
use omp::opt::run_monte_carlo;
use std::sync::atomic::AtomicBool;

#[test]
fn fe_tip_deflection_matches_closed_form_per_sample() {
    let mut p = demo_id("rf_cantilever_random_modulus");
    p.mc.as_mut().unwrap().settings.n_samples = 64;
    let res = run_monte_carlo(&p, &AtomicBool::new(false), None).expect("monte carlo");
    assert_eq!(res.output_names.len(), 2);
    assert_eq!(res.n_failed, 0);
    let (fe, cf) = (&res.samples_y[0], &res.samples_y[1]);
    assert_eq!(fe.len(), 64);
    let max_dev = fe.iter().zip(cf.iter()).map(|(a, b)| (a / b - 1.0).abs()).fold(0.0_f64, f64::max);
    measure("fe_vs_closed_form_max_rel", max_dev, 0.0);
    for (a, b) in fe.iter().zip(cf.iter()) {
        assert!((a / b - 1.0).abs() < 1e-3, "FE {a} mm vs closed form {b} mm");
    }
    // sample statistics: mean near delta_0 (1 + v^2) ~ 3.06 mm with ~12 % scatter (64 Sobol points, loose band)
    let mean = fe.iter().sum::<f64>() / fe.len() as f64;
    let std = (fe.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (fe.len() as f64 - 1.0)).sqrt();
    measure("sample_mean_mm", mean, 3.06);
    measure("sample_std_mm", std, 0.37);
    assert!((mean - 3.06).abs() < 0.12, "mean {mean} mm");
    assert!((std - 0.37).abs() < 0.08, "std {std} mm");
}

#[test]
fn nominal_case_is_the_median_field() {
    let p = demo_id("rf_cantilever_random_modulus");
    let r = run(&p, 0);
    // xi = 0: every E_i = E0 exp(-s^2 / 2), so delta = 3.000 mm * exp(s^2 / 2) = 3.000 mm * sqrt(1.0225) = 3.0336 mm
    let tip = last(&r, "Seg8", "end B displacement |u|") * 1000.0;
    assert!((tip - 3.0336).abs() < 3e-3, "nominal tip deflection {tip} mm");
}

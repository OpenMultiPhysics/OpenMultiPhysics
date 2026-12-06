//! Ishigami sensitivity benchmark comparing Legendre PCE (Sudret 2008) and Saltelli-Jansen
//! quasi-Monte Carlo Sobol estimators against exact analytical Sobol indices.
//!
//! Model: f(x) = sin(x1) + a * sin^2(x2) + b * x3^4 * sin(x1), with a = 7, b = 0.1,
//! x_i ~ Uniform(-pi, pi) independent (Ishigami & Homma 1990; Sobol & Levitan 1999).
//!
//! Analytical moments & variance decomposition:
//! - E[f] = a / 2 = 3.5
//! - V1 = (1/2) * (1 + b * pi^4 / 5)^2 = 4.3458880217
//! - V2 = a^2 / 8 = 6.125
//! - V3 = 0
//! - V13 = (8 * b^2 * pi^8) / 225 = 3.3736999168
//! - V = V1 + V2 + V13 = 13.8445879385
//! - Exact indices:
//!   S1  = 0.313905, S2  = 0.442411, S3  = 0.000000
//!   ST1 = 0.557589, ST2 = 0.442411, ST3 = 0.243684

use omp::opt::engine::sobol_saltelli;
use omp::opt::mc::sample_unit;
use omp::opt::pce::Pce;
use omp::opt::schema::{Distribution, McSampler, UncertainVar};
use std::f64::consts::PI;

fn ishigami(x: &[f64]) -> f64 {
    let (x1, x2, x3) = (x[0], x[1], x[2]);
    x1.sin() + 7.0 * x2.sin().powi(2) + 0.1 * x3.powi(4) * x1.sin()
}

fn exact_ishigami_sobol() -> [(f64, f64); 3] {
    let a = 7.0;
    let b = 0.1;
    let pi4 = PI.powi(4);
    let pi8 = pi4 * pi4;
    let v1 = 0.5 * (1.0 + b * pi4 / 5.0).powi(2);
    let v2 = a * a / 8.0;
    let v13 = 8.0 * b * b * pi8 / 225.0;
    let v = v1 + v2 + v13;
    [(v1 / v, (v1 + v13) / v), (v2 / v, v2 / v), (0.0, v13 / v)]
}

#[test]
fn ishigami_pce_degree9_sobol_and_loo() {
    // 1024 scrambled Sobol points ensure n * 0.85 = 870 >= C(11+3, 3) = 364 so degree 11 fits
    // the x3^4 * sin(x1) cross-term accurately.
    let vars = vec![
        UncertainVar { param: "x1".into(), unit: String::new(), dist: Distribution::Uniform { lo: -PI, hi: PI } },
        UncertainVar { param: "x2".into(), unit: String::new(), dist: Distribution::Uniform { lo: -PI, hi: PI } },
        UncertainVar { param: "x3".into(), unit: String::new(), dist: Distribution::Uniform { lo: -PI, hi: PI } },
    ];
    let unit = sample_unit(McSampler::Sobol, 1024, 3, 42);
    let xs: Vec<Vec<f64>> = unit.iter().map(|u| u.iter().map(|&uj| -PI + 2.0 * PI * uj).collect()).collect();
    let ys: Vec<f64> = xs.iter().map(|x| ishigami(x)).collect();

    let pce = Pce::fit(&xs, &ys, Some(&vars), None, 11, 1.0).unwrap();
    assert!((9..=11).contains(&pce.degree), "expected degree 9..=11 PCE, got {}", pce.degree);
    assert!(pce.q2_loo > 0.99, "Ishigami degree-9 PCE q2_loo = {}, expected > 0.99", pce.q2_loo);

    let (mean, var) = pce.moments();
    let pi4 = PI.powi(4);
    let exact_var = 0.5 * (1.0 + 0.1 * pi4 / 5.0).powi(2) + 49.0 / 8.0 + 8.0 * 0.01 * pi4 * pi4 / 225.0;
    assert!((mean - 3.5).abs() < 1e-3, "PCE mean = {mean}, expected 3.5");
    assert!((var - exact_var).abs() < 0.02, "PCE variance = {var}, expected {exact_var}");

    let sobol = pce.sobol_indices();
    let exact = exact_ishigami_sobol();
    for j in 0..3 {
        let (s1, st) = sobol[j];
        let (e1, et) = exact[j];
        assert!((s1 - e1).abs() < 1e-3, "PCE S_{}: {s1:.6} vs exact {e1:.6}", j + 1);
        assert!((st - et).abs() < 1e-3, "PCE S_T{}: {st:.6} vs exact {et:.6}", j + 1);
    }
}

#[test]
fn ishigami_saltelli_sobol() {
    let exact = exact_ishigami_sobol();
    let sobol = sobol_saltelli(3, 4096, 42, |u| {
        let x = [-PI + 2.0 * PI * u[0], -PI + 2.0 * PI * u[1], -PI + 2.0 * PI * u[2]];
        ishigami(&x)
    });
    // Saltelli/Jansen QMC error at N_b = 4096 on smooth Ishigami integrand is < 0.02 (O(N_b^{-1/2}) ~ 0.015)
    for j in 0..3 {
        let (s1, st) = sobol[j];
        let (e1, et) = exact[j];
        assert!((s1 - e1).abs() < 0.02, "Saltelli S_{}: {s1:.6} vs exact {e1:.6}", j + 1);
        assert!((st - et).abs() < 0.02, "Saltelli S_T{}: {st:.6} vs exact {et:.6}", j + 1);
    }
}

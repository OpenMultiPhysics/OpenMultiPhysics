//! Cantilever with a spatially random Young's modulus: response statistics by Monte Carlo over the KL amplitudes
//! against the closed forms of the flexibility integral.
//!
//! Tip deflection by the unit-load method: `delta = (F / I) * sum_i [ (L - x_{i-1})^3 - (L - x_i)^3 ] / 3 * (1 / E_i) = sum_i c_i / E_i`
//! (exact for a piecewise-constant `E`). For a lognormal field with mean `E0`, coefficient of variation `v` and latent correlation
//! `rho_G`, `s^2 = ln(1 + v^2)`:
//!   `E[1 / E] = (1 + v^2) / E0`,  `Cov(1/E_i, 1/E_j) = (E[1/E])^2 (exp(s^2 rho_G(i,j)) - 1)`,
//! so `E[delta] = delta_0 (1 + v^2)` with `delta_0 = F L^3 / (3 E0 I)` and `Var[delta] = sum c_i c_j Cov(1/E_i, 1/E_j)`.
//! F = 750 N, L = 1 m, b = 40 mm, h = 50 mm, E0 = 200 GPa, v = 0.15, l = 0.4 m, 40 cells:
//! `delta_0 = 3.0000 mm`, mean 3.0675 mm, std 0.3658 mm (python, same discretization).

use crate::common::measure;
use omp::opt::random_field::{
    CovKernel, FieldDomain, FieldMarginal, KlSettings, RandomField, RandomFieldSpec, lognormal_from_mean_cov,
    response_sensitivity,
};

const L: f64 = 1.0;
const N: usize = 40;
const E0: f64 = 200.0e9;
const COV: f64 = 0.15;
const ELL: f64 = 0.4;
const FORCE: f64 = 750.0;

fn flexibility_coefficients() -> Vec<f64> {
    let inertia = 0.04 * 0.05f64.powi(3) / 12.0;
    let h = L / N as f64;
    (0..N)
        .map(|i| {
            let (a, b) = (i as f64 * h, (i + 1) as f64 * h);
            FORCE / inertia * ((L - a).powi(3) - (L - b).powi(3)) / 3.0
        })
        .collect()
}

fn build_field() -> RandomField {
    let dom = FieldDomain::line(L, N).unwrap();
    let mut spec =
        RandomFieldSpec::new(CovKernel::Exponential, ELL, FieldMarginal::Translated(lognormal_from_mean_cov(E0, COV)));
    spec.kl = KlSettings { max_modes: N, variance_fraction: 1.0, max_cells: 4000 };
    RandomField::build(&dom, &spec).unwrap()
}

#[test]
fn deterministic_flexibility_is_the_closed_form() {
    let c = flexibility_coefficients();
    let d0: f64 = c.iter().map(|ci| ci / E0).sum();
    assert!((d0 - 3.0e-3).abs() < 1e-12, "delta_0 = {d0}");
}

#[test]
fn tip_deflection_mean_std_and_sensitivity() {
    let rf = build_field();
    assert!(rf.n_modes() >= 30, "{} modes", rf.n_modes());
    let c = flexibility_coefficients();
    let n = 8000;
    let (xi, fields) = rf.sample_fields(n, 2024);
    let y: Vec<f64> = fields.iter().map(|f| c.iter().zip(f.iter()).map(|(ci, e)| ci / e).sum()).collect();
    let mean = y.iter().sum::<f64>() / n as f64;
    let var = y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0);

    let s2 = (1.0 + COV * COV).ln();
    let m_inv = (1.0 + COV * COV) / E0;
    let d0 = 3.0e-3;
    let mean_exact = d0 * (1.0 + COV * COV);
    let dom = rf.domain();
    let mut var_exact = 0.0;
    for i in 0..N {
        for j in 0..N {
            let rho = (-(dom.points[i][0] - dom.points[j][0]).abs() / ELL).exp();
            var_exact += c[i] * c[j] * m_inv * m_inv * ((s2 * rho).exp() - 1.0);
        }
    }
    // Sampling error of 8000 samples (the KL basis keeps all 40 modes, so there is no truncation bias): relative sd of
    // the mean = (std / mean) / sqrt(n) = 0.0013 -> 3 sd = 0.4 %; relative sd of the sample std ~ sqrt((kurtosis - 1) / (4 n))
    // = 0.008 for the mildly skewed response -> 3 sd = 2.5 %.
    measure("beam_mean_rel", mean / mean_exact - 1.0, 0.0);
    measure("beam_std_rel", var.sqrt() / var_exact.sqrt() - 1.0, 0.0);
    assert!((mean / mean_exact - 1.0).abs() < 0.005, "mean {mean} vs {mean_exact}");
    assert!((var.sqrt() / var_exact.sqrt() - 1.0).abs() < 0.03, "std {} vs {}", var.sqrt(), var_exact.sqrt());

    // the response is nearly linear in the amplitudes and dominated by the first, smooth mode (python: 0.75 of the variance)
    let sens = response_sensitivity(&xi, &fields, &y).unwrap();
    assert!(sens.r2_linear > 0.95, "linear share {}", sens.r2_linear);
    assert!(sens.mode_r2[0] > 0.6, "first mode share {}", sens.mode_r2[0]);
    assert!(sens.mode_r2[0] > sens.mode_r2[1] && sens.mode_r2[1] > sens.mode_r2[3]);
    // a stiffer field near the clamped root lowers the deflection more than one at the tip
    assert!(sens.cell_correlation[0] < sens.cell_correlation[N - 1] && sens.cell_correlation[0] < -0.3);
}

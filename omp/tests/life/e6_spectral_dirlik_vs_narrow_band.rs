//! Spectral fatigue closed forms. For a Gaussian stress with spectral moments m_n the narrow-band (Rayleigh) range moment
//! E[S^k] = (2 sqrt(2 m0))^k Gamma(1 + k/2) and the Dirlik range moment must equal the numerical integral of their
//! densities (Rayleigh amplitude density a/m0 exp(-a^2/2 m0) with S = 2a; Dirlik density in Z = S/(2 sqrt(m0))), the
//! Dirlik density is normalized, and for a narrow-band PSD (flat between 0.95 f0 and 1.05 f0, f0 = 100 Hz) Dirlik
//! approaches the narrow-band damage (ratio 0.99854 at 5 % bandwidth, 0.99432 at 10 %, 0.97935 at 20 %, 0.93815 at 40 %,
//! k = 11.1). For a pure narrow band Tovo-Benasciutti is the narrow-band value; for a flat 20 ... 2000 Hz PSD
//! (alpha2 = 0.7491) Dirlik / narrow band = 0.6053 (k = 3), 0.5631 (k = 5), Tovo-Benasciutti 0.6083, 0.5293.

use crate::common::*;
use omp::life::spectral::*;

fn flat_psd(f1: f64, f2: f64, n: usize, g0: f64) -> Moments {
    let f: Vec<f64> = (0..n).map(|i| f1 + (f2 - f1) * i as f64 / (n - 1) as f64).collect();
    let g = vec![g0; n];
    psd_moments(&f, &g, 0.0, 0.0)
}

fn trapz(n: usize, x1: f64, fun: impl Fn(f64) -> f64) -> f64 {
    let h = x1 / n as f64;
    (0..=n).map(|i| fun(i as f64 * h) * if i == 0 || i == n { 0.5 } else { 1.0 }).sum::<f64>() * h
}

#[test]
fn gamma_function_values() {
    assert!(rel(gamma(5.0), 24.0) < 1e-12);
    assert!(rel(gamma(0.5), std::f64::consts::PI.sqrt()) < 1e-12);
    assert!(rel(gamma(1.5), 0.5 * std::f64::consts::PI.sqrt()) < 1e-12);
}

#[test]
fn narrow_band_moment_equals_rayleigh_integral() {
    let m = flat_psd(95.0, 105.0, 4001, 1e6);
    let s2 = m.m0;
    for k in [3.0, 1.0 / 0.09] {
        let num = trapz(400_000, 12.0 * s2.sqrt(), |a| (2.0 * a).powf(k) * a / s2 * (-a * a / (2.0 * s2)).exp());
        let cf = narrow_band_range_moment(&m, k);
        assert!(rel(num, cf) < 1e-6, "k = {k}: {num} vs {cf}");
    }
}

#[test]
fn dirlik_density_is_normalized_and_moment_matches_quadrature() {
    for (f1, f2) in [(95.0, 105.0), (80.0, 120.0), (20.0, 2000.0)] {
        let m = flat_psd(f1, f2, 40001, 1e6);
        let c = dirlik_coef(&m).expect("Dirlik coefficients");
        assert!((c.d1 + c.d2 + c.d3 - 1.0).abs() < 1e-12);
        let norm = trapz(600_000, 60.0, |z| dirlik_pdf_z(&c, z));
        assert!((norm - 1.0).abs() < 1e-5, "{f1}-{f2}: normalization {norm}");
        for k in [3.0, 1.0 / 0.09] {
            let num = trapz(1_200_000, 60.0, |z| dirlik_pdf_z(&c, z) * (2.0 * m.sigma() * z).powf(k));
            let cf = dirlik_range_moment(&m, &c, k);
            assert!(rel(num, cf) < 1e-4, "{f1}-{f2}, k = {k}: {num} vs {cf}");
        }
    }
}

#[test]
fn dirlik_approaches_narrow_band_for_a_narrow_psd() {
    let k = 1.0 / 0.09;
    let (kc, t) = (1.0e30, 10.0);
    for (bw, expect, tol) in [(0.05, 0.9985428783349427, 5e-4), (0.1, 0.9943193727370921, 5e-4), (0.2, 0.9793473608130949, 1e-3), (0.4, 0.9381515662950813, 2e-3)] {
        let m = flat_psd(100.0 * (1.0 - bw / 2.0), 100.0 * (1.0 + bw / 2.0), 20001, 1e6);
        let r = damage_dirlik(&m, k, kc, t) / damage_narrow_band(&m, k, kc, t);
        assert!((r - expect).abs() < tol, "bandwidth {bw}: Dirlik/NB = {r}, expected {expect}");
    }
    // peak rate equals the zero crossing rate for a narrow band: 100 Hz
    let m = flat_psd(97.5, 102.5, 20001, 1e6);
    assert!((m.e0() - 100.0).abs() < 0.1 && (m.ep() - 100.0).abs() < 0.1);
    assert!((m.alpha2() - 1.0).abs() < 1e-3);
    // Tovo-Benasciutti: narrow band -> the narrow-band damage
    let tb = damage_tovo_benasciutti(&m, k, kc, t) / damage_narrow_band(&m, k, kc, t);
    assert!((tb - 1.0).abs() < 1e-2, "TB/NB = {tb}");
}

#[test]
fn wide_band_damage_is_below_narrow_band() {
    // flat PSD 20 ... 2000 Hz: alpha2 = 0.749, Dirlik / NB = 0.605 (k = 3) and 0.563 (k = 5);
    // Tovo-Benasciutti 0.6083 and 0.5293 (Monte-Carlo rainflow: 0.567, 0.510)
    let m = flat_psd(20.0, 2000.0, 40001, 1e6);
    assert!((m.alpha2() - 0.7491).abs() < 2e-3);
    let ratio = |f: fn(&Moments, f64, f64, f64) -> f64, k: f64| f(&m, k, 1e20, 1.0) / damage_narrow_band(&m, k, 1e20, 1.0);
    assert!((ratio(damage_dirlik, 3.0) - 0.6053).abs() < 3e-3, "{}", ratio(damage_dirlik, 3.0));
    assert!((ratio(damage_dirlik, 5.0) - 0.5631).abs() < 3e-3, "{}", ratio(damage_dirlik, 5.0));
    assert!((ratio(damage_tovo_benasciutti, 3.0) - 0.6083).abs() < 3e-3, "{}", ratio(damage_tovo_benasciutti, 3.0));
    assert!((ratio(damage_tovo_benasciutti, 5.0) - 0.5293).abs() < 3e-3, "{}", ratio(damage_tovo_benasciutti, 5.0));
}

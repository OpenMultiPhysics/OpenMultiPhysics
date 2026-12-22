//! Spectral fatigue closed forms. For a Gaussian stress with spectral moments m_n the narrow-band (Rayleigh) range moment
//! E[S^k] = (2 sqrt(2 m0))^k Gamma(1 + k/2) and the Dirlik range moment must equal the numerical integral of their
//! densities (Rayleigh amplitude density a/m0 exp(-a^2/2 m0) with S = 2a; Dirlik density in Z = S/(2 sqrt(m0))), the
//! Dirlik density is normalized, and for a narrow-band PSD (flat between 0.95 f0 and 1.05 f0, f0 = 100 Hz) Dirlik
//! approaches Bendat's E[0+] narrow-band damage (ratio 0.998959 at 5 % bandwidth, 0.995973 at 10 %, 0.985816 at 20 %,
//! 0.962270 at 40 %, k = 1/0.09 = 11.11). For a pure narrow band Tovo-Benasciutti equals `damage_narrow_band`; for a
//! flat 20 ... 2000 Hz PSD (alpha2 = 0.7491) Dirlik / narrow band = 0.8080 (k = 3), 0.7516 (k = 5), and
//! Tovo-Benasciutti / narrow band = 0.8121 (k = 3), 0.7066 (k = 5).
//!
//! The Dirlik density normalization, the range moments and the narrow-band identity are closed forms (integrals evaluated
//! here). The listed damage ratios are numbers from an independent re-evaluation of the same published formulas (Dirlik 1985;
//! Tovo-Benasciutti 2005; Bendat 1964), not published values: they pin the implementation (regression guard) and are not
//! a validation against measured fatigue data. The Dirlik ratios are in addition recomputed in
//! `dirlik_damage_ratio_matches_closed_form_evaluation` from the published formulas (Dirlik 1985: `x_m`, `D1..D3`, `Q`,
//! `R`, the exponential, Rayleigh and Gaussian terms; their Gamma-function moments; the rate factor `E[P] / E[0+]`) with the
//! spectral moments of the flat PSD written out analytically, which is independent of the implementation's quadrature.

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
    for (bw, expect, tol) in
        [(0.05, 0.998959, 5e-4), (0.1, 0.995973, 5e-4), (0.2, 0.985816, 1e-3), (0.4, 0.962270, 2e-3)]
    {
        let m = flat_psd(100.0 * (1.0 - bw / 2.0), 100.0 * (1.0 + bw / 2.0), 20001, 1e6);
        let r = damage_dirlik(&m, k, kc, t) / damage_narrow_band(&m, k, kc, t);
        assert!((r - expect).abs() < tol, "bandwidth {bw}: Dirlik/NB = {r}, expected {expect}");
    }
    // peak rate equals the zero crossing rate for a narrow band: 100 Hz
    let m = flat_psd(97.5, 102.5, 20001, 1e6);
    assert!((m.e0() - 100.0).abs() < 0.1 && (m.ep() - 100.0).abs() < 0.1);
    assert!((m.alpha2() - 1.0).abs() < 1e-3);
    // Tovo-Benasciutti approaches Bendat's narrow-band damage as alpha2 -> 1
    let tb = damage_tovo_benasciutti(&m, k, kc, t) / damage_narrow_band(&m, k, kc, t);
    assert!((tb - 1.0).abs() < 3e-3, "TB/NB = {tb}");
    let m_pure = flat_psd(99.99, 100.01, 2001, 1e6);
    let d_nb_pure = damage_narrow_band(&m_pure, k, kc, t);
    let d_tb_pure = damage_tovo_benasciutti(&m_pure, k, kc, t);
    assert!(rel(d_nb_pure, d_tb_pure) < 1e-6, "narrow-band limit: NB {d_nb_pure} vs TB {d_tb_pure}");
}

#[test]
fn wide_band_damage_is_below_narrow_band() {
    // flat PSD 20 ... 2000 Hz: alpha2 = 0.7491, Bendat E[0+] narrow-band reference:
    // Dirlik / NB = 0.8080 (k = 3) and 0.7516 (k = 5); Tovo-Benasciutti / NB = 0.8121 (k = 3) and 0.7066 (k = 5)
    let m = flat_psd(20.0, 2000.0, 40001, 1e6);
    assert!((m.alpha2() - 0.7491).abs() < 2e-3);
    let ratio =
        |f: fn(&Moments, f64, f64, f64) -> f64, k: f64| f(&m, k, 1e20, 1.0) / damage_narrow_band(&m, k, 1e20, 1.0);
    assert!((ratio(damage_dirlik, 3.0) - 0.8080).abs() < 2e-3, "{}", ratio(damage_dirlik, 3.0));
    assert!((ratio(damage_dirlik, 5.0) - 0.7516).abs() < 2e-3, "{}", ratio(damage_dirlik, 5.0));
    assert!((ratio(damage_tovo_benasciutti, 3.0) - 0.8121).abs() < 2e-3, "{}", ratio(damage_tovo_benasciutti, 3.0));
    assert!((ratio(damage_tovo_benasciutti, 5.0) - 0.7066).abs() < 2e-3, "{}", ratio(damage_tovo_benasciutti, 5.0));
}

/// Dirlik / narrow-band damage ratio of a flat PSD between `f1` and `f2` for S-N exponent `k`, from the published
/// formulas with analytic moments `m_n = (f2^(n+1) - f1^(n+1)) / (n + 1)` (unit level):
/// `x_m = m1/m0 sqrt(m2/m4)`, `a2 = m2 / sqrt(m0 m4)`, `D1 = 2 (x_m - a2^2) / (1 + a2^2)`,
/// `R = (a2 - x_m - D1^2) / (1 - a2 - D1 + D1^2)`, `D2 = (1 - a2 - D1 + D1^2) / (1 - R)`, `D3 = 1 - D1 - D2`,
/// `Q = 1.25 (a2 - D3 - D2 R) / D1`; the range moment `E[S^k] = (2 sqrt(m0))^k [D1 Q^k Gamma(1 + k)
/// + 2^(k/2) Gamma(1 + k/2) (D2 |R|^k + D3)]` is divided by the Rayleigh one `(2 sqrt(2 m0))^k Gamma(1 + k/2)` and
/// multiplied by the cycle-rate ratio `E[P] / E[0+] = sqrt(m4 / m2) / sqrt(m2 / m0)`.
fn dirlik_ratio_closed_form(f1: f64, f2: f64, k: f64) -> f64 {
    let mn = |n: i32| (f2.powi(n + 1) - f1.powi(n + 1)) / (n as f64 + 1.0);
    let (m0, m1, m2, m4) = (mn(0), mn(1), mn(2), mn(4));
    let a2 = m2 / (m0 * m4).sqrt();
    let xm = m1 / m0 * (m2 / m4).sqrt();
    let d1 = 2.0 * (xm - a2 * a2) / (1.0 + a2 * a2);
    let r = (a2 - xm - d1 * d1) / (1.0 - a2 - d1 + d1 * d1);
    let d2 = (1.0 - a2 - d1 + d1 * d1) / (1.0 - r);
    let d3 = 1.0 - d1 - d2;
    let q = 1.25 * (a2 - d3 - d2 * r) / d1;
    let e_s = (2.0 * m0.sqrt()).powf(k)
        * (d1 * q.powf(k) * gamma(1.0 + k) + 2.0_f64.powf(0.5 * k) * gamma(1.0 + 0.5 * k) * (d2 * r.abs().powf(k) + d3));
    let e_s_nb = (2.0 * (2.0 * m0).sqrt()).powf(k) * gamma(1.0 + 0.5 * k);
    (m4 / m2).sqrt() / (m2 / m0).sqrt() * e_s / e_s_nb
}

#[test]
fn dirlik_damage_ratio_matches_closed_form_evaluation() {
    // 1e-9: measured deviations 6e-12 to 3.3e-10 (the PSD moments of the implementation are trapezoid sums over
    // 40001 points of a polynomial integrand, the Gamma function is exact to 1e-12).
    let (kc, t) = (1.0e30, 1.0);
    for (f1, f2, k) in [(20.0, 2000.0, 3.0), (20.0, 2000.0, 5.0), (95.0, 105.0, 1.0 / 0.09), (80.0, 120.0, 1.0 / 0.09)] {
        let m = flat_psd(f1, f2, 40001, 1e6);
        let got = damage_dirlik(&m, k, kc, t) / damage_narrow_band(&m, k, kc, t);
        let want = dirlik_ratio_closed_form(f1, f2, k);
        crate::common::measure(&format!("dirlik_ratio_{f1}_{f2}_k{k:.1}"), got, want);
        assert!(rel(got, want) < 1e-9, "{f1}-{f2} Hz, k = {k}: Dirlik/NB = {got} vs closed form {want}");
    }
}

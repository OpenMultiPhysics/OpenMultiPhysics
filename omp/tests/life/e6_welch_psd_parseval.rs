//! Welch PSD: a sine of amplitude 2 at 64 Hz (an exact bin of the 4096-point segments sampled at 1024 Hz, 16384 samples, 7 segments)
//! has variance A^2/2 = 2, so the PSD integrates to 2.0 (window energy normalized) and peaks in the 64 Hz bin
//! (bin width 0.25 Hz). White noise of an LCG generator integrates to its variance within 5 %.

use crate::common::*;
use omp::life::spectral::*;

#[test]
fn psd_integral_is_the_variance() {
    let (dt, n) = (1.0 / 1024.0, 16384usize);
    let x: Vec<f64> = (0..n).map(|i| 2.0 * (2.0 * std::f64::consts::PI * 64.0 * i as f64 * dt).sin()).collect();
    let psd = welch_psd(&x, dt, 7).unwrap();
    assert!((psd.df - 0.25).abs() < 1e-12);
    let total: f64 = psd.g.iter().sum::<f64>() * psd.df;
    assert!(rel(total, 2.0) < 1e-6, "integral {total}");
    let (k, _) = psd.g.iter().enumerate().fold((0, 0.0), |(kb, gb), (k, g)| if *g > gb { (k, *g) } else { (kb, gb) });
    assert!((psd.f[k] - 64.0).abs() < 1e-9);
    let m = psd_moments(&psd.f, &psd.g, 0.0, 0.0);
    assert!((m.e0() - 64.0).abs() < 0.5, "{}", m.e0());
    // band selection keeps the line
    let m_band = psd_moments(&psd.f, &psd.g, 60.0, 70.0);
    assert!(rel(m_band.m0, 2.0) < 1e-3);
    assert!(psd_moments(&psd.f, &psd.g, 100.0, 200.0).m0 < 1e-6);

    // white noise
    let mut s = 99u64;
    let noise: Vec<f64> = (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 12f64.sqrt()
        })
        .collect();
    let mean = noise.iter().sum::<f64>() / n as f64;
    let var = noise.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n as f64;
    let p2 = welch_psd(&noise, dt, 8).unwrap();
    let tot = p2.g.iter().sum::<f64>() * p2.df;
    assert!(rel(tot, var) < 0.05, "{tot} vs {var}");
    assert!(welch_psd(&noise[..10], dt, 8).is_err());
}

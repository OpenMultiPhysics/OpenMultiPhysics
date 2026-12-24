//! FW-H far field of a Gaussian monopole pulse `Q(t) = Q0 exp(−((t − t_c)/σ)²)` on a permeable sphere (`a = 0.5 m`,
//! `σ = 2 ms`, `t_c = 10 ms`, `c0 = 340 m/s`, `ρ0 = 1.2`): `p'(x, t) = ρ0 Q̇(t − r/c0)/(4π r)`.
//!
//! * Retarded time: the positive pressure peak occurs at `τ_pk = t_c − σ/√2` at the source, so at the observer at
//!   `t = τ_pk + r/c0` (r = 30 m: 88.2 ms later, r = 60 m: 176.5 ms later). Measured by a parabola through the
//!   sampled maximum (`dt = σ/50 = 40 µs`) to 0.15 `dt`.
//! * Amplitude: `p'_pk = ρ0 Q0 (2/σ) x e^{−x²}|_{x = 1/√2}/(4π r) = ρ0 Q0 · 0.85776/(σ 4π r)` to 0.5 %.
//! * 1/r decay: the ratio of the peaks at 30 m and 60 m is 2 (to 0.3 %); the waveform keeps its shape (the pulse is
//!   not distorted by the surface integration: relative rms difference of the two normalized series below 1e-2).

use crate::common::assert_abs_below;
use omp::cfd::fwh::*;
use std::f64::consts::PI;

fn pulse(r: f64, t: f64, q0: f64, sigma: f64, tc: f64, rho0: f64, c0: f64) -> (f64, f64) {
    let tau = t - r / c0;
    let x = (tau - tc) / sigma;
    let q = q0 * (-x * x).exp();
    let qd = -2.0 * x / sigma * q;
    (rho0 * qd / (4.0 * PI * r), q / (4.0 * PI * r * r) + qd / (4.0 * PI * c0 * r))
}

fn peak(t: &[f64], p: &[f64], lo: usize, hi: usize) -> (f64, f64) {
    let mut k = lo + 1;
    for j in lo + 1..hi {
        if p[j] > p[k] {
            k = j;
        }
    }
    // parabola through the maximum and its neighbours
    let (a, b, c) = (p[k - 1], p[k], p[k + 1]);
    let denom = a - 2.0 * b + c;
    let off = 0.5 * (a - c) / denom;
    (t[k] + off * (t[1] - t[0]), b - 0.25 * (a - c) * off)
}

#[test]
fn fwh_pulse_retarded_time_amplitude_and_decay() {
    let (rho0, c0, a) = (1.2, 340.0, 0.5);
    let (sigma, tc) = (2.0e-3, 10.0e-3);
    let q0 = 1.0e-6 * a * a * c0;
    let dt: f64 = sigma / 50.0;
    let nt = (30.0e-3 / dt).round() as usize;
    let surf = FwhSurface { panels: sphere_panels([0.0; 3], a, 16, 32), velocity: [0.0; 3] };
    let data = FwhData::from_fn(&surf, 0.0, dt, nt, |x, t| {
        let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
        let (p, ur) = pulse(r, t, q0, sigma, tc, rho0, c0);
        (p, p / (c0 * c0), [x[0] / r * ur, x[1] / r * ur, x[2] / r * ur])
    });
    let obs = [[0.0, 30.0, 0.0], [0.0, 60.0, 0.0]];
    let res = fwh_pressure(&surf, &data, &FwhMedium { rho0, c0 }, &obs).unwrap();
    let t = res.times();
    let tau_pk = tc - sigma / 2f64.sqrt();
    let mut peaks = vec![];
    for (i, r) in [30.0, 60.0].iter().enumerate() {
        let (lo, hi) = res.valid[i];
        let (tp, pp) = peak(&t, &res.p[i], lo, hi);
        let t_exact = tau_pk + r / c0;
        assert_abs_below(tp, t_exact, 0.15 * dt, &format!("r = {r}: peak arrival time [s] (dt = {dt})"));
        let p_exact = rho0 * q0 * 0.857_763_884_960_707 / (sigma * 4.0 * PI * r);
        assert!((pp - p_exact).abs() < 5e-3 * p_exact, "r = {r}: peak {pp} Pa vs {p_exact} Pa");
        peaks.push((pp, i, lo, hi));
    }
    let ratio = peaks[0].0 / peaks[1].0;
    assert_abs_below(ratio, 2.0, 6e-3, "amplitude ratio 30 m / 60 m");
    // waveform shape: compare the normalized series at the common retarded time (fractional sample shift, linear interpolation)
    let (s0, s1) = (res.valid_series(0), res.valid_series(1));
    let shift = (60.0 - 30.0) / c0 / dt;
    let (lo0, lo1) = (res.valid[0].0 as f64, res.valid[1].0 as f64);
    let (mut num, mut den) = (0.0, 0.0);
    for (j, v0) in s0.iter().enumerate() {
        let x = lo0 + j as f64 + shift - lo1;
        if x >= 0.0 && x < (s1.len() - 1) as f64 {
            let (i0, w) = (x.floor() as usize, x - x.floor());
            let v1 = (1.0 - w) * s1[i0] + w * s1[i0 + 1];
            let d = v0 / peaks[0].0 - v1 / peaks[1].0;
            num += d * d;
            den += (v0 / peaks[0].0).powi(2);
        }
    }
    assert!((num / den).sqrt() < 1e-2, "pulse shape changed between 30 m and 60 m: {}", (num / den).sqrt());
}

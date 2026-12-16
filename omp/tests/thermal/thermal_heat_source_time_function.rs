//! Heat Flow Source with a time function on a first-order node: source P(t) → node with capacity C → resistance R →
//! fixed temperature T_a (C = 50 J/K, R = 2 K/W, T_a = 300 K, τ = R·C = 100 s).
//! * Ramp P(t) = s·t, s = 0.1 W/s: x = T − T_a solves C·x' = s·t − x/R, x(0) = 0, so
//!   x(t) = R·s·(t − τ + τ·e^(−t/τ)) (a ramp response lags the input by τ, x → R·s·(t − τ)).
//!   Backward Euler follows the same asymptote exactly and differs only in the decay of the start-up term
//!   R·s·τ·e^(−t/τ) = 20 K·e^(−t/τ), whose rate is ln(1 + dt/τ)/dt instead of 1/τ: relative error t·dt/(2τ²),
//!   at most 20 K·e^−1·(dt/(2τ)) = 0.018 K for dt = 0.5 s at t = τ. Tolerance 0.05 K at every sample (0.06 % of the
//!   80 K rise at t = 500 s); the source channel returns s·t.
//! * Sine P(t) = P0 + P1·sin(ω·t), P0 = P1 = 10 W, period 600 s: the steady oscillation of the node temperature has the
//!   amplitude A = R·P1/sqrt(1 + (ω·τ)²) = 13.81 K (ω·τ = 1.047) and lags the source by φ = atan(ω·τ) = 46.3° around
//!   the mean T_a + R·P0 = 320 K (first-order low-pass, Incropera-type lumped capacitance with a harmonic load). The test
//!   projects three whole periods (1200 … 3000 s, after 12 τ) on sin and cos. Backward Euler at dt = 0.1 s lowers the
//!   amplitude by about ω²·τ·dt/2/(1 + (ω·τ)²) = 2.6e-4 (relative), so the tolerances are 0.5 % on the amplitude,
//!   0.01 rad on the phase and 0.05 K on the mean.

use crate::common::*;

fn node(p_fn: FnSpec, dt: f64, t_end: f64, out_dt: f64) -> Project {
    let (c, r, ta) = (50.0, 2.0, 300.0);
    let mut b = B::new("source function", "");
    let q = b.add("th_heat_source", "Q", 0.0, 0.0, &[("P", f(p_fn))]);
    let m = b.add("th_mass", "M", 150.0, 0.0, &[("c", n(c)), ("T0", n(ta))]);
    let k = b.add("th_conduction", "R", 300.0, 0.0, &[("r", n(r))]);
    let a = b.add("th_temperature", "Amb", 450.0, 0.0, &[("T", f(FnSpec::Const { v: ta }))]);
    b.con(q, "node", m, "node");
    b.con(k, "a", m, "node");
    b.con(k, "b", a, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = t_end;
    p.study.dt = dt;
    p.study.out_dt = out_dt;
    p
}

#[test]
fn heat_source_ramp_response() {
    let (c, r, ta, s) = (50.0, 2.0, 300.0, 0.1);
    let tau = r * c;
    let p = node(FnSpec::Ramp { y0: 0.0, slope: s }, 0.5, 500.0, 0.5);
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    let res = run(&p, 0);
    let temp = channel(&res, "M", "temperature");
    for i in 0..res.time.len() {
        let t = res.time[i];
        let exact = ta + r * s * (t - tau + tau * (-t / tau).exp());
        assert!((temp[i] - exact).abs() < 0.05, "t = {t}: T = {} K vs {exact} K", temp[i]);
    }
    let q_end = last(&res, "Q", "heat flow");
    assert!(rel(q_end, s * 500.0) < 1e-9, "source channel {q_end} W vs {} W", s * 500.0);
}

#[test]
fn heat_source_sine_frequency_response() {
    let (c, r, ta, p0, p1) = (50.0, 2.0, 300.0, 10.0, 10.0);
    let tau = r * c;
    let period = 600.0;
    let w = 2.0 * std::f64::consts::PI / period;
    let p = node(FnSpec::Sine { amp: p1, freq: 1.0 / period, phase: 0.0, offset: p0 }, 0.1, 3000.0, 0.5);
    let res = run(&p, 0);
    let temp = channel(&res, "M", "temperature");
    // three whole periods after 12 τ
    let idx: Vec<usize> =
        (0..res.time.len()).filter(|i| res.time[*i] > 1200.0 + 1e-6 && res.time[*i] <= 3000.0 + 1e-6).collect();
    assert_eq!(idx.len(), 3600, "samples in the window");
    let nn = idx.len() as f64;
    let mean = idx.iter().map(|i| temp[*i]).sum::<f64>() / nn;
    let sc = 2.0 / nn * idx.iter().map(|i| (temp[*i] - mean) * (w * res.time[*i]).sin()).sum::<f64>();
    let cc = 2.0 / nn * idx.iter().map(|i| (temp[*i] - mean) * (w * res.time[*i]).cos()).sum::<f64>();
    // x = A·sin(ω t − φ) = A·cos φ·sin ω t − A·sin φ·cos ω t
    let amp = sc.hypot(cc);
    let phase = (-cc).atan2(sc);
    let a_exact = r * p1 / (1.0 + (w * tau).powi(2)).sqrt();
    let phi_exact = (w * tau).atan();
    assert!((mean - (ta + r * p0)).abs() < 0.05, "mean {mean} K vs {} K", ta + r * p0);
    assert!(rel(amp, a_exact) < 5e-3, "amplitude {amp} K vs {a_exact} K");
    assert!((phase - phi_exact).abs() < 0.01, "lag {phase} rad vs {phi_exact} rad");
}

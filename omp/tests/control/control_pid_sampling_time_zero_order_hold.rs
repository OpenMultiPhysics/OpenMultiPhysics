//! PID Controller with a sampling time ts of 100 Run Setup steps: the output is sampled every ts and held in between
//! (zero-order hold), so the closed loop is the exact discrete map of the plant under a constant torque.
//! Plant: J = 1 kg·m², viscous drag b = 0.5 N·m·s (shaft with a torque source), P-control T = K_p·(r − ω), K_p = 2, r = 10 rad/s,
//! ts = 0.1 s, dt = 1 ms. Under a constant torque u the shaft obeys ω(ts) = u/b + (ω₀ − u/b)·exp(−b·ts/J), so from the speed ω_k
//! at the sample k·ts (the controller samples the state at the end of the previous step):
//! ω_(k+1) = u_k/b + (ω_k − u_k/b)·a, u_k = K_p·(r − ω_k), a = exp(−b·ts/J) = 0.9512, which converges to
//! ω_ss = K_p·r/(K_p + b) = 8 rad/s with the discrete pole a − (1 − a)·K_p/b = 0.756.
//! Also: the controller output changes only at the sampling instants, 14 or 15 times in 1.5 s (a controller sampling every
//! 1 ms step would change it ≈ 1500 times).
//! Tolerance: 0.01 rad/s (0.12 % of ω_ss) on every one-step prediction from the measured sample (the shaft integrator is
//! at least first order at dt/τ_plant = 5·10⁻⁴; its error over one 0.1 s hold is below 10⁻⁴ rad/s), 1·10⁻³ relative on the
//! final speed against the fixed point of the map.

use crate::common::*;

#[test]
fn sampling_time_holds_the_output_between_samples() {
    let (j, bd, r, kp, ts, dt) = (1.0, 0.5, 10.0, 2.0, 0.1, 1e-3);
    let mut p = pid_shaft_plant(j, bd, r, kp, 0.0, 100.0);
    set_attr(&mut p, "ctl_pid", "ts", n(ts));
    p.study.t_end = 1.5;
    p.study.dt = dt;
    p.study.out_dt = dt;
    let res = run(&p, 0);
    let w = channel(&res, "Wheel", "speed");
    let u = channel(&res, "Cruise", "output");
    let steps = (ts / dt).round() as usize;
    let a = (-bd * ts / j).exp();
    let mut k = 0;
    while (k + 1) * steps < w.len() {
        let wk = w[k * steps];
        let uk = kp * (r - wk);
        let pred = uk / bd + (wk - uk / bd) * a;
        let got = w[(k + 1) * steps];
        assert!(
            (got - pred).abs() < 0.01,
            "sample {k} (t = {} s): speed {got} rad/s vs the ZOH map {pred} rad/s from {wk} rad/s",
            res.time[k * steps]
        );
        k += 1;
    }
    assert!(k >= 14, "only {k} sampling intervals checked");
    // the output is held between samples
    let changes = (1..u.len()).filter(|q| (u[*q] - u[*q - 1]).abs() > 1e-12).count();
    assert!((13..=15).contains(&changes), "the controller output changed {changes} times in 1.5 s with ts = 0.1 s");
    // the fixed point of the map
    let w_ss = kp * r / (kp + bd);
    let w_end = w[w.len() - 1];
    let w_map = {
        let mut x = 0.0;
        for _ in 0..15 {
            let uk = kp * (r - x);
            x = uk / bd + (x - uk / bd) * a;
        }
        x
    };
    assert!(
        rel(w_end, w_map) < 1e-3,
        "final speed {w_end} rad/s vs the discrete map {w_map} rad/s (fixed point {w_ss} rad/s)"
    );
}

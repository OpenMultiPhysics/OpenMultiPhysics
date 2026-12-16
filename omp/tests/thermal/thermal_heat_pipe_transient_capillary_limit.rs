//! Heat pipe in a transient network: the capillary limit holds inside the nonlinear iteration at every step.
//!
//! A Thermal Mass (C = 300 J/K, 330 K) is cooled through a heat pipe (G = 5 W/K, Q_max = 30 W, operating range
//! 278–523 K) to a fixed 300 K sink. While G·ΔT > Q_max, i.e. ΔT > 6 K, the pipe carries exactly Q_max and the mass
//! cools linearly, T = 330 − (Q_max/C)·t = 330 − 0.1·t K, down to 306 K at t = 240 s. After that the pipe is linear,
//! T − 300 = 6·exp(−(t − 240)·G/C) = 6·exp(−(t − 240)/60) K.
//! Tolerances: the capillary phase is exact for the implicit step (1e-6 K, |Q| ≤ Q_max(1 + 1e-9) at every sample);
//! the exponential phase has the first order error of the implicit Euler step, about (dt/(2τ))·(t − 240)/τ = 2.5 % at
//! t = 600 s for dt = 0.5 s (0.4 % at 300 s), so 3 % is used there.

use crate::common::*;

#[test]
fn heat_pipe_flow_never_exceeds_the_capillary_limit() {
    let (c, g, q_max) = (300.0, 5.0, 30.0);
    let mut b = B::new("heat pipe cooldown", "");
    let m = b.add("th_mass", "Hot", 0.0, 0.0, &[("c", n(c)), ("T0", n(330.0))]);
    let s = b.add("th_temperature", "Sink", 300.0, 0.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let hp = b.add(
        "th_heat_pipe",
        "Pipe",
        150.0,
        0.0,
        &[("g", n(g)), ("q_max", n(q_max)), ("g_off", n(0.05)), ("T_min", n(278.15)), ("T_max", n(523.15))],
    );
    b.con(hp, "evap", m, "node");
    b.con(hp, "cond", s, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 600.0;
    p.study.dt = 0.5;
    p.study.out_dt = 0.5;
    let r = run(&p, 0);
    let (t, temp, q) = (&r.time, channel(&r, "Hot", "temperature"), channel(&r, "Pipe", "heat flow"));
    for i in 0..t.len() {
        assert!(q[i] <= q_max * (1.0 + 1e-9), "t = {}: pipe carries {} W above the limit {q_max} W", t[i], q[i]);
        if t[i] > 0.0 && t[i] <= 230.0 {
            assert!((q[i] - q_max).abs() < 1e-6, "t = {}: {} W instead of the limit {q_max} W", t[i], q[i]);
        }
        if t[i] <= 240.0 {
            let exact = 330.0 - q_max / c * t[i];
            assert!((temp[i] - exact).abs() < 1e-6, "t = {}: T = {} vs {exact}", t[i], temp[i]);
        } else if t[i] >= 300.0 {
            let exact = 300.0 + 6.0 * (-(t[i] - 240.0) * g / c).exp();
            assert!(
                (temp[i] - 300.0) < 1.03 * (exact - 300.0) + 1e-6 && (temp[i] - 300.0) > 0.97 * (exact - 300.0) - 1e-6,
                "t = {}: T = {} vs {exact}",
                t[i],
                temp[i]
            );
        }
    }
}

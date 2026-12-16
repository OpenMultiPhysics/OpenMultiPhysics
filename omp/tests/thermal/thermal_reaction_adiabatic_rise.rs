//! Exothermic reaction on an adiabatic thermal mass: the temperature follows the conversion without lag.
//!
//! Energy: C·dT = Q_total·dX, so T = T0 + (Q_total/C)·X at every output instant, whatever the rate law and the step.
//! * Constant rate constant (E_a = 0, first order, k = A): X(t) = 1 − exp(−k·t), the closed form of dX/dt = k·(1 − X).
//!   The reaction is integrated exactly, so the closed form holds to round-off even for a step of 2/k (dt = 50 s,
//!   k = 0.01 1/s, C = 1000 J/K, Q = 5000 J: ΔT_ad = 5 K).
//! * Arrhenius kinetics (E_a = 100 kJ/mol, k(500 K) = 1e-4 1/s, C = 10 J/K, Q = 2000 J: ΔT_ad = 200 K) with a step of
//!   10 s, longer than the runaway time scale: the conversion stays within [0, 1] and increases monotonically, the
//!   heat released equals Q·X, and T = T0 + ΔT_ad·X holds to the tolerance of the network Newton iteration (1e-3 K).
//! A reaction heat that lagged the conversion by a step (the old behaviour on a surface end) or an explicit rate
//! evaluation would break both relations.

use crate::common::*;

fn model(c: f64, q: f64, a: f64, ea: f64, t0: f64, t_end: f64, dt: f64) -> Project {
    let mut b = B::new("adiabatic reaction", "");
    let m = b.add("th_mass", "Mass", 0.0, 0.0, &[("c", n(c)), ("T0", n(t0))]);
    let rx =
        b.add("th_reaction", "Rx", 150.0, 0.0, &[("q_total", n(q)), ("a", n(a)), ("ea", n(ea)), ("order", n(1.0))]);
    b.con(rx, "node", m, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = t_end;
    p.study.dt = dt;
    p.study.out_dt = dt;
    p
}

#[test]
fn constant_rate_follows_the_closed_form_at_a_coarse_step() {
    let (c, q, k) = (1000.0, 5000.0, 0.01);
    let r = run(&model(c, q, k, 0.0, 300.0, 1000.0, 50.0), 0);
    let (t, x, temp) = (&r.time, channel(&r, "Rx", "conversion"), channel(&r, "Mass", "temperature"));
    for i in 0..t.len() {
        let exact = 1.0 - (-k * t[i]).exp();
        assert!((x[i] - exact).abs() < 1e-9, "t = {}: X = {} vs {exact}", t[i], x[i]);
        assert!(
            (temp[i] - (300.0 + q / c * exact)).abs() < 1e-6,
            "t = {}: T = {} vs {}",
            t[i],
            temp[i],
            300.0 + q / c * exact
        );
    }
}

#[test]
fn arrhenius_runaway_keeps_energy_balance_at_a_long_step() {
    let ta: f64 = 100.0e3 / 8.314462618;
    let a = 1e-4 / (-ta / 500.0).exp();
    let (c, q) = (10.0, 2000.0);
    let r = run(&model(c, q, a, 100.0, 500.0, 3000.0, 10.0), 0);
    let (x, h, temp) =
        (channel(&r, "Rx", "conversion"), channel(&r, "Rx", "heat released"), channel(&r, "Mass", "temperature"));
    for i in 0..x.len() {
        assert!((0.0..=1.0).contains(&x[i]), "conversion {} outside [0, 1] at t = {}", x[i], r.time[i]);
        if i > 0 {
            assert!(x[i] >= x[i - 1], "conversion decreases at t = {}", r.time[i]);
        }
        assert!(
            (h[i] - q * x[i]).abs() < 1e-6 * q,
            "t = {}: heat released {} J vs Q·X = {} J",
            r.time[i],
            h[i],
            q * x[i]
        );
        assert!(
            (temp[i] - (500.0 + q / c * x[i])).abs() < 1e-3,
            "t = {}: T = {} vs {}",
            r.time[i],
            temp[i],
            500.0 + q / c * x[i]
        );
    }
    assert!(*x.last().unwrap() > 0.999, "reactant not burnt out: X = {}", x.last().unwrap());
}

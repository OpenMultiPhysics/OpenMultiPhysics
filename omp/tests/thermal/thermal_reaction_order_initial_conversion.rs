//! Exothermic reaction kinetics beyond first order, with an initial conversion, on an adiabatic Thermal Mass
//! (C = 1000 J/K, Q_total = 5000 J, T0 = 300 K; E_a = 0 so the rate constant k is constant and the closed forms apply):
//! dX/dt = k·(1 − X)ⁿ, heat Q_total·dX/dt, so T = T0 + (Q_total/C)·(X − X0) (adiabatic energy balance).
//! * n = 2, X0 = 0.3, k = 0.02 1/s: 1/(1 − X) = 1/(1 − X0) + k·t, so X(t) = 1 − 0.7/(1 + 0.7·k·t), the conversion never
//!   reaches 1 (X(600 s) = 0.9255).
//! * n = 0.5, X0 = 0.3, k = 0.01 1/s: sqrt(1 − X) = sqrt(1 − X0) − k·t/2, the reactant is used up at the finite time
//!   t* = 2·sqrt(0.7)/k = 167.3 s and stays at X = 1 (T = 303.5 K) afterwards.
//! The network integrates the conversion exactly for a constant k (step 10 s, 6 % of the n = 0.5 burn-out time), so the
//! tolerance is 1e-9 on X and 1e-6 K on T (the network iteration stops at 1e-7 K).

use crate::common::*;

fn model(order: f64, k: f64, x0: f64) -> Project {
    let mut b = B::new("reaction order", "");
    let m = b.add("th_mass", "Mass", 0.0, 0.0, &[("c", n(1000.0)), ("T0", n(300.0))]);
    let rx = b.add(
        "th_reaction",
        "Rx",
        150.0,
        0.0,
        &[("q_total", n(5000.0)), ("a", n(k)), ("ea", n(0.0)), ("order", n(order)), ("x0", n(x0))],
    );
    b.con(rx, "node", m, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 600.0;
    p.study.dt = 10.0;
    p.study.out_dt = 10.0;
    p
}

#[test]
fn reaction_order_two_closed_form() {
    let (k, x0) = (0.02, 0.3);
    let p = model(2.0, k, x0);
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    let r = run(&p, 0);
    let (x, temp) = (channel(&r, "Rx", "conversion"), channel(&r, "Mass", "temperature"));
    for i in 0..r.time.len() {
        let exact = 1.0 - (1.0 - x0) / (1.0 + (1.0 - x0) * k * r.time[i]);
        assert!((x[i] - exact).abs() < 1e-9, "t = {}: X = {} vs {exact}", r.time[i], x[i]);
        assert!(
            (temp[i] - (300.0 + 5.0 * (exact - x0))).abs() < 1e-6,
            "t = {}: T = {} K vs {} K",
            r.time[i],
            temp[i],
            300.0 + 5.0 * (exact - x0)
        );
    }
    assert!(*x.last().unwrap() < 1.0, "second order never burns out: X = {}", x.last().unwrap());
}

#[test]
fn reaction_order_half_burns_out_in_finite_time() {
    let (k, x0) = (0.01, 0.3);
    let r = run(&model(0.5, k, x0), 0);
    let (x, temp) = (channel(&r, "Rx", "conversion"), channel(&r, "Mass", "temperature"));
    let t_star = 2.0 * (1.0f64 - x0).sqrt() / k;
    for i in 0..r.time.len() {
        let t = r.time[i];
        let exact = if t >= t_star { 1.0 } else { 1.0 - ((1.0f64 - x0).sqrt() - 0.5 * k * t).powi(2) };
        assert!((x[i] - exact).abs() < 1e-9, "t = {t}: X = {} vs {exact} (burn-out at {t_star} s)", x[i]);
        assert!(
            (temp[i] - (300.0 + 5.0 * (exact - x0))).abs() < 1e-6,
            "t = {t}: T = {} K vs {} K",
            temp[i],
            300.0 + 5.0 * (exact - x0)
        );
    }
    assert!((last(&r, "Mass", "temperature") - 303.5).abs() < 1e-6);
}

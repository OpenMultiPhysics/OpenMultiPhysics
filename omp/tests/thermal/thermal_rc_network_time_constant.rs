//! Lumped heat transfer network (th_* components), source P → node with capacity C → resistance R → fixed temperature
//! T_a (P = 10 W, C = 50 J/K, R = 2 K/W, T_a = 300 K): first-order response T(t) = T_a + P·R·(1 − e^(−t/τ)) with
//! τ = R·C = 100 s, steady state T_a + P·R = 320 K; at steady state the path carries the source power and the fixed
//! temperature absorbs it (heat flow P); a Static study gives the steady state directly. Run for 10 τ at dt = τ/200.
//! Tolerances: 1 % of P·R (0.2 K) at t = τ (time step τ/200), 0.01 K at the end (10 τ), 1e-3 on the heat flows,
//! 1e-6 K for the static solve (exact).

use crate::common::*;

/// Source P → node with capacity C → resistance R → fixed temperature T_a.
fn rc(p_w: f64, c: f64, r: f64, ta: f64, kind: StudyKind) -> Project {
    let mut b = B::new("rc", "");
    let q = b.add("th_heat_source", "Q", 0.0, 0.0, &[("P", f(FnSpec::Const { v: p_w }))]);
    let m = b.add("th_mass", "M", 150.0, 0.0, &[("c", n(c)), ("T0", n(ta))]);
    let k = b.add("th_conduction", "R", 300.0, 0.0, &[("r", n(r))]);
    let a = b.add("th_temperature", "Amb", 450.0, 0.0, &[("T", f(FnSpec::Const { v: ta }))]);
    b.con(q, "node", m, "node");
    b.con(k, "a", m, "node");
    b.con(k, "b", a, "node");
    let mut p = b.p;
    p.study.kind = kind;
    p.study.t_end = 10.0 * r * c;
    p.study.dt = r * c / 200.0;
    p.study.out_dt = r * c / 20.0;
    p
}

#[test]
fn thermal_rc_network_time_constant() {
    let (pw, c, r, ta) = (10.0, 50.0, 2.0, 300.0);
    let p = rc(pw, c, r, ta, StudyKind::Transient);
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    let res = run(&p, 0);
    let t = channel(&res, "M", "temperature");
    let tau = r * c;
    let k = res.time.iter().position(|x| *x >= tau - 1e-9).unwrap();
    let exact = ta + pw * r * (1.0 - (-res.time[k] / tau).exp());
    assert_abs_below(t[k], exact, 0.01 * pw * r, "T(τ)");
    assert_abs_below(*t.last().unwrap(), ta + pw * r, 0.01, "t.last().unwrap() vs ta + pw * r");
    // the path carries the source power at steady state, the fixed temperature absorbs it
    assert_rel_below(last(&res, "R", "heat flow"), pw, 1e-3, "steady heat flow through R vs source power");
    assert_rel_below(last(&res, "Amb", "heat flow out"), pw, 1e-3, "steady heat flow into Amb vs source power");
    // static study: steady state directly
    let s = run(&rc(pw, c, r, ta, StudyKind::Static), 0);
    assert_abs_below(last(&s, "M", "temperature"), ta + pw * r, 1e-6, "M temperature vs ta + pw * r");
}

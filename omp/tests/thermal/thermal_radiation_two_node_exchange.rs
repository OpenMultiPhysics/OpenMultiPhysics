//! Radiative exchange between two lumped surfaces (the 'env' interface of the Radiation wired to a Thermal Mass instead
//! of a prescribed temperature): Q = ε·F·σ·A·(T_s⁴ − T_e⁴) with σ = 5.670374419e-8 W/(m²·K⁴).
//!
//! A source P = 50 W heats S (C = 50 J/K); S radiates (ε = 0.8, F = 0.5, A = 0.1 m², K = ε·F·σ·A = 2.268e-9 W/K⁴) to E
//! (C = 100 J/K), which convects to 300 K air (h·A = 20 · 0.1 = 2 W/K). At steady state all the power goes through both
//! paths, so the temperatures follow in closed form: T_e = 300 + P/(h·A) = 325 K, T_s = (T_e⁴ + P/K)^(1/4) = 427.2 K.
//! * Static study: both temperatures to 1e-3 K (Newton iteration stops at a change below 1e-7 K, the 1e-9 W/K anchor
//!   to the start temperature moves T by ≈ 1e-7 K), both heat flows equal P (1e-6 relative).
//! * Only the product ε·F enters: ε = 0.4, F = 1 gives the same temperatures (1e-9 K, identical conductance K).
//! * Transient run from 300 K (dt = 10 s, 3000 s: the slowest linearized mode has a time constant of about 70 s) ends
//!   at the static solution to 1e-3 K: static and transient end states agree for the nonlinear network.

use crate::common::*;

const SIGMA: f64 = 5.670_374_419e-8;

fn model(eps: f64, view: f64, kind: StudyKind) -> Project {
    let mut b = B::new("radiating pair", "");
    let q = b.add("th_heat_source", "Q", 0.0, 0.0, &[("P", f(FnSpec::Const { v: 50.0 }))]);
    let s = b.add("th_mass", "S", 150.0, 0.0, &[("c", n(50.0)), ("T0", n(300.0))]);
    let rd = b.add("th_radiation", "Rad", 300.0, 0.0, &[("emissivity", n(eps)), ("view", n(view)), ("area", n(0.1))]);
    let e = b.add("th_mass", "E", 450.0, 0.0, &[("c", n(100.0)), ("T0", n(300.0))]);
    let cv = b.add(
        "th_convection",
        "Air",
        450.0,
        120.0,
        &[("h", n(20.0)), ("area", n(0.1)), ("Tf", f(FnSpec::Const { v: 300.0 }))],
    );
    b.con(q, "node", s, "node");
    b.con(rd, "surface", s, "node");
    b.con(rd, "env", e, "node");
    b.con(cv, "surface", e, "node");
    let mut p = b.p;
    if kind == StudyKind::Static {
        static_study(&mut p);
    } else {
        p.study.kind = StudyKind::Transient;
        p.study.t_end = 3000.0;
        p.study.dt = 10.0;
        p.study.out_dt = 100.0;
    }
    p
}

#[test]
fn thermal_radiation_two_node_exchange() {
    let (pw, ha) = (50.0, 2.0);
    let k = 0.8 * 0.5 * SIGMA * 0.1;
    let te: f64 = 300.0 + pw / ha;
    let ts = (te.powi(4) + pw / k).powf(0.25);
    let p = model(0.8, 0.5, StudyKind::Static);
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    let r = run(&p, 0);
    let (s, e) = (last(&r, "S", "temperature"), last(&r, "E", "temperature"));
    assert!((s - ts).abs() < 1e-3 && (e - te).abs() < 1e-3, "T_s = {s} K, T_e = {e} K vs {ts} K, {te} K");
    assert!(rel(last(&r, "Rad", "heat flow"), pw) < 1e-6, "radiation carries {} W", last(&r, "Rad", "heat flow"));
    assert!(rel(last(&r, "Air", "heat flow"), pw) < 1e-6, "convection carries {} W", last(&r, "Air", "heat flow"));
    // only ε·F matters
    let r2 = run(&model(0.4, 1.0, StudyKind::Static), 0);
    assert!(
        (last(&r2, "S", "temperature") - s).abs() < 1e-9 && (last(&r2, "E", "temperature") - e).abs() < 1e-9,
        "ε·F product: {} K vs {s} K",
        last(&r2, "S", "temperature")
    );
    // transient end state
    let rt = run(&model(0.8, 0.5, StudyKind::Transient), 0);
    let (st, et) = (last(&rt, "S", "temperature"), last(&rt, "E", "temperature"));
    assert!((st - ts).abs() < 1e-3 && (et - te).abs() < 1e-3, "transient end state {st} K, {et} K vs {ts} K, {te} K");
}

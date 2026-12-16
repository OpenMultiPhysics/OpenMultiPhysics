//! T⁴ radiation with a large temperature difference: the network Newton iteration converges without silent
//! clamping, and a hopeless case is an error.
//!
//! A heat source P into a Thermal Mass radiating (ε = 1, F = 1, A = 1 m²) to a 300 K environment settles where
//! P = σ·A·(T⁴ − T_env⁴). For T = 6000 K (above the old silent 5000 K clamp), P = σ·(6000⁴ − 300⁴) = 7.35e7 W, and
//! the steady state is T = 6000 K, σ = 5.670374419e-8 W/(m²·K⁴).
//! * Static study: T = 6000 K to 1e-6 relative (the Newton iteration stops at a change below 1e-3 K).
//! * Transient run from 300 K with steps of 0.5 s (C = 1000 J/K; radiative time constant C/(4σT³) = 0.02 s at the end,
//!   so a stiff step): the implicit step ends at 6000 K to 1e-6 relative after 10 steps (the first step jumps by
//!   5700 K: a full Newton step would overshoot, the line search keeps it).
//! * P = σ·1.2e5⁴ would need 1.2e5 K, above the 1e5 K limit of the iteration: the run ends with an error instead of
//!   returning a clamped temperature.

use crate::common::*;

const SIGMA: f64 = 5.670_374_419e-8;

fn model(kind: StudyKind, p_w: f64) -> Project {
    let mut b = B::new("radiating mass", "");
    let m = b.add("th_mass", "Plate", 0.0, 0.0, &[("c", n(1000.0)), ("T0", n(300.0))]);
    let q = b.add("th_heat_source", "Heater", 150.0, 0.0, &[("P", f(FnSpec::Const { v: p_w }))]);
    let r = b.add(
        "th_radiation",
        "Rad",
        300.0,
        0.0,
        &[("emissivity", n(1.0)), ("view", n(1.0)), ("area", n(1.0)), ("Tenv", f(FnSpec::Const { v: 300.0 }))],
    );
    b.con(q, "node", m, "node");
    b.con(r, "surface", m, "node");
    let mut p = b.p;
    p.study.kind = kind;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 5.0;
    p.study.dt = 0.5;
    p.study.out_dt = 0.5;
    p
}

#[test]
fn radiation_balance_above_the_old_clamp() {
    let p_w = SIGMA * (6000f64.powi(4) - 300f64.powi(4));
    let rs = run(&model(StudyKind::Static, p_w), 0);
    let ts = last(&rs, "Plate", "temperature");
    assert!(rel(ts, 6000.0) < 1e-6, "static T = {ts} K vs 6000 K");
    let rt = run(&model(StudyKind::Transient, p_w), 0);
    let tt = last(&rt, "Plate", "temperature");
    assert!(rel(tt, 6000.0) < 1e-6, "transient T = {tt} K vs 6000 K");
    // never above the steady state (implicit Euler of a monotone heating)
    assert!(channel(&rt, "Plate", "temperature").iter().all(|t| *t <= 6000.0 * (1.0 + 1e-6)));
}

#[test]
fn unreachable_temperature_is_an_error() {
    let r = run_case(&model(StudyKind::Static, SIGMA * 1.2e5f64.powi(4)), 0, &AtomicBool::new(false), &mut |_| {});
    assert!(
        r.error.is_some(),
        "a 1.2e5 K steady state returned T = {:?} K without an error",
        r.data.first().and_then(|d| d.last())
    );
}

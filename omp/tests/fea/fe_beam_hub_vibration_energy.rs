//! Free vibration of an FE beam carrying a rigid hub: energy conservation of Newmark and the analytic numerical damping of
//! the default integrator (implicit Euler, linearized).
//!
//! Euler beam L = 1 m, 0.02 × 0.02 m section, E = 2e11 Pa (EI = 2666.7 N·m², tip stiffness k = 3·EI/L³ = 8000 N/m),
//! ρ = 7800 kg/m³ (beam mass 3.12 kg), no damping and no gravity, a rigid hub of 20 kg welded to the tip (a 0.05 m cube of
//! density 160000 kg/m³, so its rotary inertia is negligible) and a force F = 100 N suddenly applied to the hub along -z.
//! With the hub much heavier than the beam the structure is a single-degree-of-freedom oscillator of effective mass
//! m_eff = m_hub + (33/140)·m_beam = 20.735 kg (Rayleigh quotient with the static deflection shape), stiffness k, so
//!   x(t) = x_s·(1 - cos ωt),   x_s = F/k = 0.0125 m,   ω = sqrt(k/m_eff) = 19.642 rad/s,   T = 0.3199 s,
//! and the energy ½·m_eff·v² + ½·k·(x - x_s)² = ½·k·x_s² stays constant. Source: Rayleigh's method (the 33/140 beam mass
//! factor of a cantilever with a tip mass, Clough & Penzien, Dynamics of Structures; Meirovitch, Fundamentals of Vibrations).
//!   1. Newmark (average acceleration, dt = 0.5 ms), 3.2 s (10 periods), amplitude conserved: the largest displacement is
//!      2·x_s (dynamic factor 2), the period is T and the peak speed of the last period equals that of the first one,
//!      which in turn equals ω·x_s. Tolerances: 1 % on 2·x_s and on T (the effective-mass estimate is a Rayleigh-quotient
//!      upper bound for ω: the run gave a 0.4 % lower ω and 2·x_s to 0.09 %), 1.5 % on the peak speed (first versus last
//!      period: the run gave < 0.3 %; versus ω·x_s the run gave 0.2 %; second-mode content of a tip load is about 2 %
//!      of the amplitude, the speed sampling every 5 ms adds 0.1 %).
//!   2. Default integrator (implicit Euler, linearized), dt = 1 ms: for a linear oscillator it multiplies the amplitude of
//!      the oscillation about the static state by (1 + (ω·dt)²)^(-1/2) per step, i.e. exp(-ω²·dt·t/2). The peaks of the
//!      displacement are x_s·(1 + exp(-ω²·dt·t_p/2)): t_p ≈ T/2 = 0.16 s (run: 0.02462 m against 0.02462 m) and the peak
//!      near 1.44 s. Tolerances: 0.5 % on the first peak, 1 % on the late peak (the 0.4 % error of ω enters the exponent).

use crate::common::*;

const K: f64 = 8000.0;
const F: f64 = 100.0;

fn hub_on_beam(integrator: Integrator, dt: f64, t_end: f64) -> CaseResult {
    let mut bld = B::new("beam with a heavy hub", "");
    let bm = bld.add("fe_line", "Beam", 300.0, 100.0, &[("element", ch("Euler beam")), ("size", n(0.1)), ("min_size", n(0.1)), ("wy", n(0.02)), ("wz", n(0.02)), ("E", n(2e11)), ("nu", n(0.0)), ("rho", n(7800.0)), ("beta", n(0.0)), ("gravity", b(false))]);
    bld.set_fe(bm, line(vec![[0.0; 3], [1.0, 0.0, 0.0]], vec![]));
    bld.fix(bm, "end A", 100.0, 100.0);
    let hub = bld.add("body", "Hub", 500.0, 100.0, &[("density", n(160000.0)), ("pos", v3(1.0, 0.0, 0.0))]);
    bld.set_geom(hub, box_asset("Hub", [0.0; 3], [0.05, 0.05, 0.05], [0.0; 3]));
    bld.con(bm, "end B", hub, "frame");
    // the application point is the hub centre, so the force makes no moment about it
    let ld = bld.add("force", "Load", 500.0, 250.0, &[("point", v3(1.0, 0.0, 0.0)), ("dir", v3(0.0, 0.0, -F)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(ld, "to", hub, "frame");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = dt;
    p.study.out_dt = 5e-3;
    p.study.integrator = integrator;
    p.study.solver_qr = false;
    run(&p, 0)
}

/// Largest value of `y` over the samples with `t0 <= t <= t1`, and its time.
fn peak(t: &[f64], y: &[f64], t0: f64, t1: f64) -> (f64, f64) {
    t.iter().zip(y).filter(|(t, _)| **t >= t0 && **t <= t1).fold((f64::MIN, 0.0), |a, (t, y)| if *y > a.0 { (*y, *t) } else { a })
}

#[test]
fn newmark_beam_hub_conserves_energy() {
    let (m_hub, m_beam) = (20.0f64, 3.12f64);
    let m_eff = m_hub + 33.0 / 140.0 * m_beam;
    let (xs, w) = (F / K, (K / m_eff).sqrt());
    let t_period = 2.0 * std::f64::consts::PI / w;
    let r = hub_on_beam(Integrator::Newmark, 5e-4, 3.2);
    let x: Vec<f64> = channel(&r, "Hub", "position z").iter().map(|z| -z).collect();
    let v: Vec<f64> = channel(&r, "Hub", "velocity z").iter().map(|v| v.abs()).collect();
    let t_end = *r.time.last().unwrap();
    let xmax = x.iter().cloned().fold(0.0, f64::max);
    assert!(rel(xmax, 2.0 * xs) < 0.01, "largest displacement {xmax} m vs 2·F/k = {} m", 2.0 * xs);
    let t_sim = period(&r.time, &x, 0.0);
    assert!(rel(t_sim, t_period) < 0.01, "period {t_sim} s vs 2π·sqrt(m_eff/k) = {t_period} s");
    let first = peak(&r.time, &v, 0.0, t_period).0;
    let late = peak(&r.time, &v, t_end - t_period, t_end).0;
    assert!(rel(late, first) < 0.015, "peak speed of the last period {late} m/s vs the first {first} m/s (energy drift)");
    assert!(rel(first, w * xs) < 0.015, "peak speed {first} m/s vs ω·x_s = {} m/s", w * xs);
}

#[test]
fn default_integrator_numerical_damping_matches_backward_euler() {
    let (m_hub, m_beam) = (20.0f64, 3.12f64);
    let m_eff = m_hub + 33.0 / 140.0 * m_beam;
    let (xs, w2) = (F / K, K / m_eff);
    let dt = 1e-3;
    let defaults = Project::default().study.integrator;
    assert_eq!(defaults, Integrator::EulerImplicitLinearized, "the default integrator changed: update this test");
    let r = hub_on_beam(defaults, dt, 1.6);
    let x: Vec<f64> = channel(&r, "Hub", "position z").iter().map(|z| -z).collect();
    for (t0, t1, tol) in [(0.10, 0.22, 0.005), (1.30, 1.60, 0.01)] {
        let (xp, tp) = peak(&r.time, &x, t0, t1);
        let exact = xs * (1.0 + (-0.5 * w2 * dt * tp).exp());
        assert!(rel(xp, exact) < tol, "peak {xp} m at t = {tp} s vs x_s·(1 + exp(-ω²·dt·t/2)) = {exact} m");
    }
}

//! Variable air-gap reluctance coupled to a 3D rigid body through the `mech` interface (`stroke_scale` in m/m).
//! One gap g(x) = g0 - x carries the whole flux of N*I = 100 A turns, so Phi = mu0 A N I / g and the
//! virtual-work force is F = (1/2) mu0 A (N I)^2 / g^2. A plunger of mass m on a damped spring k settles where
//! k*x = F(x), found here by bisection, with the current back at V/r. Checked: the force at x = 0, the
//! equilibrium displacement and force, the energy balance across the magnetic-mechanical interface
//!   (E_in - E_copper) = W_mag + E_kinetic + E_spring + E_damper,
//! with dt and dt/2 (the co-simulation exchange is staggered, so the residual falls about 2x), and reversed
//! polarity (supply and current sign flipped: the force depends on Phi^2, the response is identical).
//!
//! Tolerances: the equilibrium is a fixed point of the exchange and agrees with the closed form to 1e-4 (the
//! implicit-Euler time stepping only affects the transient). The energy residual of a first-order exchange is
//! below 1.5% of the energy that left the supply at dt = 1e-4 s and shrinks by a factor of 1.6..2.4 at dt/2.

use crate::common::*;
use omp::mag::MU0;

const V: f64 = 10.0;
const R: f64 = 10.0;
const N: f64 = 100.0;
const AREA: f64 = 4e-4;
const G0: f64 = 1e-3;
const S: f64 = 1.0;
const M: f64 = 0.1;
const K: f64 = 2e4;
const C: f64 = 60.0;

/// Force of the gap at displacement `x` for mmf `ni`.
fn gap_force(ni: f64, x: f64) -> f64 {
    0.5 * MU0 * AREA * ni * ni * S / (G0 - S * x).powi(2)
}

/// Equilibrium of k*x = F(x) on the stable branch (smallest root).
fn equilibrium(ni: f64) -> f64 {
    let f = |x: f64| K * x - gap_force(ni, x);
    let (mut lo, mut hi) = (0.0, 0.0);
    let n = 20000;
    let th_max = 0.99 * G0 / S;
    for k in 1..=n {
        let th = th_max * k as f64 / n as f64;
        if f(th) >= 0.0 {
            lo = th_max * (k - 1) as f64 / n as f64;
            hi = th;
            break;
        }
    }
    assert!(hi > 0.0, "no equilibrium below the closed gap");
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

fn cumulative(t: &[f64], y: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0];
    for k in 1..t.len() {
        out.push(out[k - 1] + 0.5 * (y[k] + y[k - 1]) * (t[k] - t[k - 1]));
    }
    out
}

/// Energy balance residual (E_in - E_cu - W_mag - KE - PE - E_damper) / (E_in - E_cu) at the end of the run.
fn energy_residual(r: &CaseResult) -> f64 {
    let t = &r.time;
    let n = t.len();
    let (v, i) = (channel(r, "Supply", "voltage"), channel(r, "Supply", "current"));
    let p_in: Vec<f64> = v.iter().zip(&i).map(|(v, i)| v * i).collect();
    let e_in = cumulative(t, &p_in)[n - 1];
    let e_cu = cumulative(t, &channel(r, "Coil", "copper loss"))[n - 1];
    let twist = channel(r, "Spring", "length rate");
    let e_damp = cumulative(t, &twist.iter().map(|w| C * w * w).collect::<Vec<_>>())[n - 1];
    let wm = channel(r, "Gap", "energy");
    let w_mag = wm[n - 1] - wm[0];
    let ke = 0.5 * M * last(r, "Plunger", "velocity z").powi(2);
    let pe = 0.5 * K * last(r, "Spring", "deflection").powi(2);
    (e_in - e_cu - (w_mag + ke + pe + e_damp)) / (e_in - e_cu)
}

fn with_dt(p: &Project, dt: f64) -> Project {
    let mut q = p.clone();
    q.study.dt = dt;
    q.study.out_dt = dt;
    q
}

#[test]
fn reluctance_force_on_body_matches_closed_form_and_balances_energy() {
    let p = demo_id("mag_reluctance_plunger_on_body");
    let ni = N * V / R;
    let r = run(&p, 0);
    let ns = r.time.len();

    // Force of the initial gap and equilibrium of the spring-loaded plunger.
    let f0 = channel(&r, "Gap", "force")[0];
    assert_rel_close(f0, gap_force(ni, 0.0), 1e-3, "force at x = 0");
    let th_eq = equilibrium(ni);
    let th = last(&r, "Plunger", "position z");
    assert_rel_close(th, th_eq, 1e-4, "equilibrium displacement");
    assert_rel_close(last(&r, "Gap", "force"), K * th_eq, 1e-3, "equilibrium force k*x");
    assert_rel_close(last(&r, "Gap", "gap"), G0 - S * th_eq, 1e-4, "equilibrium air gap");
    assert_rel_close(last(&r, "Coil", "current"), V / R, 1e-3, "steady current V/r");
    assert!(last(&r, "Plunger", "velocity z").abs() < 1e-3, "plunger at rest at the end of {} samples", ns);

    // Energy across the interface shrinks cleanly with dt (1st-order ~2x or 2nd-order ~4x with HHT rest-start).
    let res1 = energy_residual(&r).abs();
    let res2 = energy_residual(&run(&with_dt(&p, 0.5e-4), 0)).abs();
    assert!(res1 < 0.015, "energy residual at dt = 1e-4: {res1}");
    assert!(res1 / res2 > 1.6 && res1 / res2 < 5.0, "residual must fall at least ~2x with dt/2: {res1} -> {res2}");

    // Reversed polarity + unrelated i_src: electrical pins p/n are wired so i_src must be ignored,
    // and flux/current reverse purely from the circuit DC operating point (-V / R).
    let mut rev = p.clone();
    let id_of = |name: &str| rev.components.iter().find(|c| c.name == name).unwrap().id;
    let (sup, coil) = (id_of("Supply"), id_of("Coil"));
    rev.set(sup, "dc", n(-V));
    rev.set(coil, "i_src", f(FnSpec::Const { v: 42.0 }));
    let rr = run(&rev, 0);
    assert_rel_close(
        channel(&rr, "Coil", "current")[0],
        -V / R,
        1e-3,
        "t = 0 current from circuit DC OP ignoring i_src",
    );
    assert_rel_close(last(&rr, "Plunger", "position z"), th, 1e-6, "displacement with reversed polarity");
    assert_rel_close(last(&rr, "Coil", "current"), -V / R, 1e-3, "reversed steady current");
    assert!(last(&rr, "Gap", "flux") < 0.0 && last(&r, "Gap", "flux") > 0.0, "flux follows the sign of the current");
}

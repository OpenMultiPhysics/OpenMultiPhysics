//! Variable air-gap reluctance coupled to a rotating shaft through the `shaft` interface (`stroke_scale` in m/rad).
//! One gap g(theta) = g0 - s*theta carries the whole flux of N*I = 100 A turns, so Phi = mu0 A N I / g and the
//! virtual-work torque is tau = (1/2) mu0 A (N I)^2 s / g^2. A rotor of inertia J on a damped torsion spring k
//! settles where k*theta = tau(theta), found here by bisection, with the current back at V/r. Checked: the torque
//! at theta = 0, the equilibrium angle and torque, the energy balance across the magnetic-mechanical interface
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
const S: f64 = 0.05;
const J: f64 = 2.5e-4;
const K: f64 = 50.0;
const C: f64 = 0.15;

/// Torque of the gap at angle `th` for mmf `ni`.
fn torque(ni: f64, th: f64) -> f64 {
    0.5 * MU0 * AREA * ni * ni * S / (G0 - S * th).powi(2)
}

/// Equilibrium of k*theta = tau(theta) on the stable branch (smallest root).
fn equilibrium(ni: f64) -> f64 {
    let f = |th: f64| K * th - torque(ni, th);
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
    let twist = channel(r, "Spring", "twist rate");
    let e_damp = cumulative(t, &twist.iter().map(|w| C * w * w).collect::<Vec<_>>())[n - 1];
    let wm = channel(r, "Gap", "energy");
    let w_mag = wm[n - 1] - wm[0];
    let ke = 0.5 * J * last(r, "Rotor", "speed").powi(2);
    let pe = last(r, "Spring", "elastic energy");
    (e_in - e_cu - (w_mag + ke + pe + e_damp)) / (e_in - e_cu)
}

fn with_dt(p: &Project, dt: f64) -> Project {
    let mut q = p.clone();
    q.study.dt = dt;
    q.study.out_dt = dt;
    q
}

#[test]
fn reluctance_torque_on_shaft_matches_closed_form_and_balances_energy() {
    let p = demo_id("mag_reluctance_rotary_on_shaft");
    let ni = N * V / R;
    let r = run(&p, 0);
    let ns = r.time.len();

    // Torque of the initial gap and equilibrium of the spring-loaded rotor.
    let tau0 = channel(&r, "Gap", "torque")[0];
    assert_rel_close(tau0, torque(ni, 0.0), 1e-3, "torque at theta = 0");
    let th_eq = equilibrium(ni);
    let th = last(&r, "Rotor", "angle");
    assert_rel_close(th, th_eq, 1e-4, "equilibrium angle");
    assert_rel_close(last(&r, "Gap", "torque"), K * th_eq, 1e-3, "equilibrium torque k*theta");
    assert_rel_close(last(&r, "Gap", "gap"), G0 - S * th_eq, 1e-4, "equilibrium air gap");
    assert_rel_close(last(&r, "Coil", "current"), V / R, 1e-3, "steady current V/r");
    assert!(last(&r, "Rotor", "speed").abs() < 1e-3, "rotor at rest at the end of {} samples", ns);

    // Energy across the interface, first-order in dt.
    let res1 = energy_residual(&r).abs();
    let res2 = energy_residual(&run(&with_dt(&p, 0.5e-4), 0)).abs();
    assert!(res1 < 0.015, "energy residual at dt = 1e-4: {res1}");
    assert!(res1 / res2 > 1.6 && res1 / res2 < 2.4, "residual must fall about 2x with dt/2: {res1} -> {res2}");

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
    assert_rel_close(last(&rr, "Rotor", "angle"), th, 1e-6, "angle with reversed polarity");
    assert_rel_close(last(&rr, "Coil", "current"), -V / R, 1e-3, "reversed steady current");
    assert!(last(&rr, "Gap", "flux") < 0.0 && last(&r, "Gap", "flux") > 0.0, "flux follows the sign of the current");
}

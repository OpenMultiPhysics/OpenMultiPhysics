//! Copper loss of a finite-element winding through its `heat` interface into a thermal mass, with the winding
//! resistance following the temperature it is wired to (the 2D domain is solved magnetostatically at every step). A current
//! I = 4 A through r0 = 0.5 Ohm (alpha = 0.00393 1/K, reference 25 C) dissipates P(T) = I^2 r0 (1 + alpha dT); the mass
//! C = 2 J/K leaks G = 0.25 W/K to a 25 C ambient:
//!   C d(dT)/dt = P0 + alpha P0 dT - G dT   =>   dT = dT_ss (1 - exp(-t/tau)),
//!   dT_ss = P0 / (G - alpha P0) = 36.60 K,   tau = C / (G - alpha P0) = 9.151 s.
//! Checked: the temperature history, the loss rising with temperature, the balance across the interface
//!   E_copper = C dT + E_leaked,   with dt and dt/2, the heat node of the domain (a magnetostatic field with copper of
//!   sigma = 0 has no eddy or core loss, so it receives nothing), and reversed current (the loss depends on I^2).
//!
//! Tolerances: implicit Euler (dt = 0.1 s, tau = 9.15 s) stretches the time constant by dt/2 (9.20 s) and deviates
//! from the exponential by 0.26% of dT_ss at worst (measured), so the history is compared to 1% of dT_ss; 60 s is 6.6 tau,
//! so the final value is 99.85% of dT_ss. The interface carries the loss of a step into the mass
//! of the same step (a thermal exchange with a one-step lag that is paid back as a debt), so the energy
//! residual is first order: below 0.05% of the heat produced (0.01% measured), and smaller by a factor of 1.5..2.5 at dt/2.

use crate::common::*;

const I: f64 = 4.0;
const R0: f64 = 0.5;
const ALPHA: f64 = 0.00393;
const C: f64 = 2.0;
const G: f64 = 0.25;
const T_AMB: f64 = 298.15;

fn closed_form(t: f64) -> f64 {
    let p0 = I * I * R0;
    let dt_ss = p0 / (G - ALPHA * p0);
    let tau = C / (G - ALPHA * p0);
    dt_ss * (1.0 - (-t / tau).exp())
}

fn cumulative(t: &[f64], y: &[f64]) -> f64 {
    (1..t.len()).map(|k| 0.5 * (y[k] + y[k - 1]) * (t[k] - t[k - 1])).sum()
}

/// (E_copper - C dT - E_leaked) / E_copper at the end of the run.
fn balance_residual(r: &CaseResult) -> f64 {
    let e_cu = cumulative(&r.time, &channel(r, "Coax", "copper loss"));
    let stored = C * (last(r, "Body", "temperature") - T_AMB);
    let leaked = last(r, "Leak", "heat transferred");
    (e_cu - stored - leaked) / e_cu
}

#[test]
fn fe_winding_copper_loss_heats_mass_with_temperature_dependent_resistance() {
    let p = demo_id("mag_winding_heat_2d");
    let r = run(&p, 0);
    let t = &r.time;
    let temp = channel(&r, "Body", "temperature");
    let p0 = I * I * R0;
    let dt_ss = p0 / (G - ALPHA * p0);

    for &t_probe in &[5.0, 10.0, 20.0, 60.0] {
        let k = t.iter().position(|&x| x >= t_probe - 1e-9).expect("sample");
        let got = temp[k] - T_AMB;
        let want = closed_form(t[k]);
        assert!((got - want).abs() < 0.01 * dt_ss, "t = {}: dT = {got} K vs closed form {want} K", t[k]);
    }

    // The warm winding dissipates more: P = P0 (1 + alpha dT).
    let d_final = last(&r, "Body", "temperature") - T_AMB;
    assert_rel_close(
        last(&r, "Coax", "copper loss"),
        p0 * (1.0 + ALPHA * d_final),
        1e-3,
        "copper loss at the final temperature",
    );
    assert_rel_close(last(&r, "Leak", "heat flow"), G * d_final, 1e-3, "heat flow into the ambient");
    // The domain heat interface carries no loss of a magnetostatic field.
    assert!(
        channel(&r, "DomainBody", "temperature").iter().all(|&x| (x - T_AMB).abs() < 1e-9),
        "the domain node must stay at its initial temperature"
    );

    // Energy across the interface, first order in dt.
    let res1 = balance_residual(&r).abs();
    let mut half = p.clone();
    half.study.dt = 0.5 * p.study.dt;
    half.study.out_dt = 0.5 * p.study.dt;
    let res2 = balance_residual(&run(&half, 0)).abs();
    assert!(res1 < 0.0005, "energy residual at dt = 0.1 s: {res1}");
    assert!(res1 / res2 > 1.5 && res1 / res2 < 2.5, "residual must fall about 2x with dt/2: {res1} -> {res2}");

    // Reversed current: the same loss and temperature.
    let mut rev = p.clone();
    let coil = rev.components.iter().find(|c| c.name == "Coax").unwrap().id;
    rev.set(coil, "i_src", f(FnSpec::Const { v: -I }));
    let rr = run(&rev, 0);
    assert_rel_close(last(&rr, "Body", "temperature") - T_AMB, d_final, 1e-9, "temperature rise with reversed current");
}

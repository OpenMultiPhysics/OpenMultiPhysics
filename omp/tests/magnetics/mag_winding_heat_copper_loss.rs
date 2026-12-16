//! Copper loss of a 0D magnetic winding through its `heat` interface into a thermal mass, with the winding
//! resistance following the temperature it is wired to. A current I = 2 A through r0 = 5 Ohm (alpha = 0.00393 1/K,
//! reference 25 C) dissipates P(T) = I^2 r0 (1 + alpha dT); the mass C = 30 J/K leaks G = 1 W/K to a 25 C ambient:
//!   C d(dT)/dt = P0 + alpha P0 dT - G dT   =>   dT = dT_ss (1 - exp(-t/tau)),
//!   dT_ss = P0 / (G - alpha P0) = 21.70 K,   tau = C / (G - alpha P0) = 32.56 s.
//! Checked: the temperature history, the loss rising with temperature, the balance across the interface
//!   E_copper = C dT + E_leaked,   with dt and dt/2, and reversed current (the loss depends on I^2).
//!
//! Tolerances: implicit Euler (dt = 0.5 s, tau = 32.6 s) deviates from the exponential by about 0.3% of dT_ss
//! at worst, so the history is compared to 1% of dT_ss. The interface carries the loss of a step into the mass
//! of the same step (a thermal exchange with a one-step lag that is paid back as a debt), so the energy
//! residual is first order: below 0.5% of the heat produced, and smaller by a factor of 1.5..2.5 at dt/2.

use crate::common::*;

const I: f64 = 2.0;
const R0: f64 = 5.0;
const ALPHA: f64 = 0.00393;
const C: f64 = 30.0;
const G: f64 = 1.0;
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
    let e_cu = cumulative(&r.time, &channel(r, "Coil", "copper loss"));
    let stored = C * (last(r, "Body", "temperature") - T_AMB);
    let leaked = last(r, "Leak", "heat transferred");
    (e_cu - stored - leaked) / e_cu
}

#[test]
fn winding_copper_loss_heats_mass_with_temperature_dependent_resistance() {
    let p = demo_id("mag_winding_heat_0d");
    let r = run(&p, 0);
    let t = &r.time;
    let temp = channel(&r, "Body", "temperature");
    let p0 = I * I * R0;
    let dt_ss = p0 / (G - ALPHA * p0);

    for &t_probe in &[20.0, 50.0, 100.0, 200.0] {
        let k = t.iter().position(|&x| x >= t_probe - 1e-9).expect("sample");
        let got = temp[k] - T_AMB;
        let want = closed_form(t[k]);
        assert!((got - want).abs() < 0.01 * dt_ss, "t = {}: dT = {got} K vs closed form {want} K", t[k]);
    }

    // The warm winding dissipates more: P = P0 (1 + alpha dT).
    let d_final = last(&r, "Body", "temperature") - T_AMB;
    assert_rel_close(
        last(&r, "Coil", "copper loss"),
        p0 * (1.0 + ALPHA * d_final),
        1e-3,
        "copper loss at the final temperature",
    );
    assert_rel_close(last(&r, "Leak", "heat flow"), G * d_final, 1e-3, "heat flow into the ambient");

    // Energy across the interface, first order in dt.
    let res1 = balance_residual(&r).abs();
    let mut half = p.clone();
    half.study.dt = 0.25;
    half.study.out_dt = 0.25;
    let res2 = balance_residual(&run(&half, 0)).abs();
    assert!(res1 < 0.005, "energy residual at dt = 0.5 s: {res1}");
    assert!(res1 / res2 > 1.5 && res1 / res2 < 2.5, "residual must fall about 2x with dt/2: {res1} -> {res2}");

    // Reversed current: the same loss and temperature.
    let mut rev = p.clone();
    let coil = rev.components.iter().find(|c| c.name == "Coil").unwrap().id;
    rev.set(coil, "i_src", f(FnSpec::Const { v: -I }));
    let rr = run(&rev, 0);
    assert_rel_close(last(&rr, "Body", "temperature") - T_AMB, d_final, 1e-9, "temperature rise with reversed current");
}

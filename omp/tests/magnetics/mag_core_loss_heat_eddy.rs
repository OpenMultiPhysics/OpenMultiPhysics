//! Core eddy-current loss through the `heat` interface of a 0D magnetic core. An imposed sinusoidal MMF
//! F = 200 A-turns at f = 400 Hz drives a linear core (mu_r = 2000, l = 0.2 m, A = 4 cm^2, k_stack = 0.95) in series
//! with a 0.5 mm air gap (A = 4 cm^2). With the classical eddy term only (k_c = 5 W s^2/(m^3 T^2), no hysteresis
//! and no excess loss) the loss is P = k_c (f B_pk)^2 V, V = l A k_stack, with
//!   Phi_pk = F / (R_core + R_gap),  R_core = l / (mu0 mu_r A k_stack),  R_gap = g / (mu0 A),  B_pk = Phi_pk / (A k_stack).
//! The heat goes into a mass C = 1 J/K that leaks G = 0.5 W/K to ambient: dT = (P/G)(1 - exp(-t G/C)).
//! Checked: peak flux density, mean loss, temperature history, balance E_loss = C dT + E_leaked, and the sign of the
//! source (the loss is even in F).
//!
//! Tolerances: the loss is sampled every 10.1 ms, a period that is not a multiple of the 2.5 ms line period, so the
//! sampled mean of the oscillating loss is within 1% of the true mean; the flux uses an implicit-Euler time step of
//! 1/100 of the period, so the peak is within 1%. The energy residual is compared to 2% for the same sampling reason.

use crate::common::*;
use omp::mag::MU0;

const F0: f64 = 200.0;
const FREQ: f64 = 400.0;
const L: f64 = 0.2;
const A: f64 = 4e-4;
const KS: f64 = 0.95;
const MUR: f64 = 2000.0;
const GAP: f64 = 0.5e-3;
const KC: f64 = 5.0;
const C: f64 = 1.0;
const G: f64 = 0.5;
const T_AMB: f64 = 298.15;

#[test]
fn core_eddy_loss_heats_mass_as_classical_term() {
    let p = demo_id("mag_core_loss_heat_0d");
    let r = run(&p, 0);
    let t = &r.time;
    let n = t.len();

    let r_core = L / (MU0 * MUR * A * KS);
    let r_gap = GAP / (MU0 * A);
    let phi_pk = F0 / (r_core + r_gap);
    let b_pk = phi_pk / (A * KS);
    let p_mean = KC * (FREQ * b_pk).powi(2) * L * A * KS;

    let flux = channel(&r, "Core", "flux");
    let peak = flux.iter().map(|x| x.abs()).fold(0.0, f64::max);
    assert_rel_close(peak, phi_pk, 0.01, "peak flux");
    let bmax = channel(&r, "Core", "flux density").iter().map(|x| x.abs()).fold(0.0, f64::max);
    assert_rel_close(bmax, b_pk, 0.01, "peak flux density in the iron");

    let loss = channel(&r, "Core", "core loss");
    let k0 = t.iter().position(|&x| x >= 0.5).unwrap();
    let mean = loss[k0..].iter().sum::<f64>() / (n - k0) as f64;
    assert_rel_close(mean, p_mean, 0.01, "mean core loss");

    let d_end = last(&r, "Body", "temperature") - T_AMB;
    let t_end = t[n - 1];
    assert_rel_close(d_end, (p_mean / G) * (1.0 - (-t_end * G / C).exp()), 0.01, "temperature rise at the end");

    let e_loss: f64 = (1..n).map(|k| 0.5 * (loss[k] + loss[k - 1]) * (t[k] - t[k - 1])).sum();
    let stored_plus_leaked = C * d_end + last(&r, "Leak", "heat transferred");
    assert_rel_close(stored_plus_leaked, e_loss, 0.02, "heat produced vs stored plus leaked");

    // Opposite MMF phase: the loss is quadratic in the field, so the heating is identical.
    let mut rev = p.clone();
    let coil = rev.components.iter().find(|c| c.name == "Coil").unwrap().id;
    rev.set(coil, "mmf", f(FnSpec::Sine { amp: -F0, freq: FREQ, phase: 0.0, offset: 0.0 }));
    let rr = run(&rev, 0);
    assert_rel_close(last(&rr, "Body", "temperature") - T_AMB, d_end, 1e-6, "temperature rise with reversed MMF");
}

//! Transient 0D core loss for Steinmetz (iGSE) and Bertotti hysteresis models pushing heat through
//! the `mag_core` `heat` interface into a thermal mass.
//!
//! Reference (Steinmetz / Venkatachalam et al., IEEE PESC 2002; Bertotti):
//! A 200 A-turn, 400 Hz sinusoidal MMF drives flux through a linear core (mu_r = 2000, l = 0.2 m,
//! A = 4 cm^2, k_stack = 0.95, V = l A k_stack = 7.6e-5 m^3) in series with a 0.5 mm air gap
//! (A = 4 cm^2). Peak core flux density is B_pk = F0 / ((R_core + R_gap) A k_stack) = 0.4368 T.
//!   * Steinmetz (k_s = 25, alpha = 1.6, beta = 2.0):
//!     P_mean = k_s * f^alpha * B_pk^beta * V.
//!   * Bertotti hysteresis-only (k_h = 200, k_c = 0, k_e = 0, alpha = 1.8):
//!     P_mean = k_h * f * B_pk^alpha * V.
//!
//! Checked:
//!   1. Cycle-averaged transient core loss over steady sinusoidal cycles agrees with the analytical
//!      Steinmetz / Bertotti-hysteresis formula within 2%.
//!   2. The core heats the attached thermal mass C = 0.01 J/K (with leak G = 0.5 W/K to 25 C ambient)
//!      according to energy balance C dT + E_leaked = int P_core dt within 2% and reaches the
//!      expected exponential temperature rise dT = (P_mean / G)(1 - exp(-t G / C)) within 3%.

use crate::common::*;
use omp::mag::MU0;

const F0: f64 = 200.0;
const FREQ: f64 = 400.0;
const L: f64 = 0.2;
const A: f64 = 4e-4;
const K_STACK: f64 = 0.95;
const MUR: f64 = 2000.0;
const GAP: f64 = 0.5e-3;
const C_TH: f64 = 0.01;
const G_TH: f64 = 0.5;
const T_AMB: f64 = 298.15;

fn core_b_pk() -> f64 {
    let r_core = L / (MU0 * MUR * A * K_STACK);
    let r_gap = GAP / (MU0 * A);
    F0 / ((r_core + r_gap) * A * K_STACK)
}

fn core_vol() -> f64 {
    L * A * K_STACK
}

fn configure_short_thermal_run(p: &mut Project) {
    let body_id = p.components.iter().find(|c| c.name == "Body").unwrap().id;
    p.set(body_id, "c", n(C_TH));
    p.study.t_end = 0.05; // 20 cycles at 400 Hz, 2.5 thermal time constants (tau = C/G = 0.02 s)
    p.study.dt = 2.5e-5; // 100 steps per cycle
    p.study.out_dt = 2.5e-5;
}

fn verify_loss_and_heating(r: &CaseResult, p_expected: f64, label: &str) {
    let t = &r.time;
    let n = t.len();
    let loss = channel(r, "Core", "core loss");
    // Cycle-average over the last 10 full cycles [0.025, 0.05] s (steady-state turning points).
    let k0 = t.iter().position(|&x| x >= 0.025 - 1e-12).unwrap();
    let e_steady: f64 = (k0 + 1..n).map(|k| 0.5 * (loss[k] + loss[k - 1]) * (t[k] - t[k - 1])).sum();
    let p_mean = e_steady / (t[n - 1] - t[k0]);
    assert!(p_mean > 0.0, "{label}: transient core loss must be positive");
    assert_rel_close(p_mean, p_expected, 0.02, &format!("{label}: cycle-averaged core loss"));

    let d_end = last(r, "Body", "temperature") - T_AMB;
    let t_end = t[n - 1];
    let dt_expected = (p_expected / G_TH) * (1.0 - (-t_end * G_TH / C_TH).exp());
    assert!(d_end > 0.5, "{label}: thermal mass must heat up significantly (dT = {d_end} K)");
    assert_rel_close(d_end, dt_expected, 0.03, &format!("{label}: temperature rise at t_end"));

    let e_total: f64 = (1..n).map(|k| 0.5 * (loss[k] + loss[k - 1]) * (t[k] - t[k - 1])).sum();
    let stored_plus_leaked = C_TH * d_end + last(r, "Leak", "heat transferred");
    assert_rel_close(stored_plus_leaked, e_total, 0.02, &format!("{label}: heat energy balance"));
}

#[test]
fn transient_steinmetz_core_loss_matches_formula_and_heats_thermal_mass() {
    let mut p = demo_id("mag_core_loss_heat_0d");
    configure_short_thermal_run(&mut p);
    let core_id = p.components.iter().find(|c| c.name == "Core").unwrap().id;
    let (ks, alpha, beta) = (25.0, 1.6, 2.0);
    p.set(core_id, "loss_model", ch("Steinmetz"));
    p.set(core_id, "ks", n(ks));
    p.set(core_id, "alpha", n(alpha));
    p.set(core_id, "beta", n(beta));

    let p_expected = ks * FREQ.powf(alpha) * core_b_pk().powf(beta) * core_vol();
    let r = run(&p, 0);
    verify_loss_and_heating(&r, p_expected, "Steinmetz");
}

#[test]
fn transient_bertotti_hysteresis_core_loss_matches_formula_and_heats_thermal_mass() {
    let mut p = demo_id("mag_core_loss_heat_0d");
    configure_short_thermal_run(&mut p);
    let core_id = p.components.iter().find(|c| c.name == "Core").unwrap().id;
    let (kh, alpha) = (200.0, 1.8);
    p.set(core_id, "loss_model", ch("Bertotti"));
    p.set(core_id, "kh", n(kh));
    p.set(core_id, "kc", n(0.0));
    p.set(core_id, "ke", n(0.0));
    p.set(core_id, "alpha", n(alpha));

    let p_expected = kh * FREQ * core_b_pk().powf(alpha) * core_vol();
    let r = run(&p, 0);
    verify_loss_and_heating(&r, p_expected, "Bertotti hysteresis");
}

//! Creep, crack growth, gear and wear life monitors (`ctl_life_creep`, `ctl_life_crack`, `ctl_life_gear`, `ctl_life_wear`)
//! of the example `life_creep_crack_gear_wear`: the component wrappers (attributes, channel scaling, window, metrics) against
//! the life laws they implement, evaluated here independently on the analytic signals of the example (60 s period, 600 s run).
//!
//! * Larson-Miller creep rupture (Larson & Miller 1952): t_r(σ) = 10^[(a0 − a1 log10(σ/MPa))/T − C] with a0 = 32 700 K,
//!   a1 = 5 600 K, C = 20 at T = 923.15 K; the Robinson life fraction is D = ∫ dt / t_r(σ(t)) for σ = 100 MPa (1 + 0.2 sin(2πt/60 s)).
//! * Norton-Bailey creep (316 SS preset: A = 520 1/(h·MPa^n), n = 5.5, Q = 320 kJ/mol) with Monkman-Grant rupture t_r = C_MG/ε̇ (C_MG = 0.08):
//!   D = ∫ ε̇/C_MG dt and the creep strain ∫ ε̇ dt, with R = 8.314462618 J/(mol K).
//! * Paris crack growth in an infinite plate (Y = 1, Δσ = 200 MPa, σmax = 250 MPa, one stress cycle per 60 s window): the
//!   cycles from a0 = 1 mm to the length a_c = (K_Ic/σmax)²/π where K_max reaches K_Ic = 60 MPa√m are
//!   N = [a0^(1 − m/2) − a_c^(1 − m/2)] / [(m/2 − 1) C (Δσ √π)^m] (Paris & Erdogan 1963).
//! * Archard wear (1953): V = (K/H) ∫ |F| v dt, depth V/A, sliding distance ∫ v dt.
//! * Knapp cavitation erosion: depth = ∫ ḣ_ref (v/v_ref)^n (p_v − p)+/Δp_ref dt.
//! * Gear: the monitor wraps `gear_fatigue_life_from_duty` and `rate_gear_pair` (ISO 6336 rating of the FZG type C pair): the same calls
//!   on the torque channel must give the same stresses, damages and safety factors; the pinion turns 1500/60 = 25 times per second.
//!
//! Tolerances. The monitors integrate the 0.5 s samples by the trapezoid rule over exact periods (120 samples per period), the references
//! use a 200 000-point midpoint quadrature of the continuous signals: the creep and wear integrals agree to 1e-3 (the sampled signal of a
//! ctl_math block lags the continuous one by a fraction of a step). The crack life comes from a block integration of the crack length in
//! steps of 1 % of the allowed growth, so 1 % of the closed form is allowed (the run of the example differs by 0.15 %). The cavitation exposure
//! fraction counts whole samples, hence 0.02.

use crate::common::*;
use crate::{metric, run_life};
use omp::gears::iso6336::{RatingOptions, fzg_type_c_preset, gear_fatigue_life_from_duty, rate_gear_pair};
use std::f64::consts::PI;

const T_RUN: f64 = 600.0;
const OMEGA: f64 = 2.0 * PI / 60.0;

/// Midpoint quadrature of `f(t)` over the run.
fn quad(f: impl Fn(f64) -> f64) -> f64 {
    let n = 200_000;
    (0..n).map(|k| f((k as f64 + 0.5) * T_RUN / n as f64)).sum::<f64>() * T_RUN / n as f64
}

#[test]
fn creep_crack_gear_wear_monitors_match_their_life_laws() {
    let p = demo_id("life_creep_crack_gear_wear");
    let res = run_life(&p);

    // ---- creep, Larson-Miller (Robinson life fraction; creep strain uses LM + Monkman-Grant C_MG * D)
    let sigma_mpa = |t: f64| 100.0 * (1.0 + 0.2 * (OMEGA * t).sin());
    let temp = 650.0 + 273.15;
    let t_r_h = |s_mpa: f64| 10f64.powf((32700.0 - 5600.0 * s_mpa.log10()) / temp - 20.0);
    let d_lm = quad(|t| 1.0 / t_r_h(sigma_mpa(t))) / 3600.0;
    let d_mon = metric(&res, "CreepLM", "creep damage (Robinson)");
    assert!(rel(d_mon, d_lm) < 1e-3, "Larson-Miller damage {d_mon:.6e} vs closed form {d_lm:.6e}");
    assert!(rel(metric(&res, "CreepLM", "damage"), d_lm) < 1e-3);
    assert!(
        rel(metric(&res, "CreepLM", "creep strain"), 0.08 * d_lm * 100.0) < 1e-3,
        "LM creep strain must follow C_MG * D_LM"
    );
    assert!(rel(t_r_h(100.0), 1949.05) < 1e-4, "rupture time at 100 MPa and 650 C: {} h", t_r_h(100.0));
    // a stress of 120 MPa at the peak; temperature in K
    assert_rel_close(metric(&res, "CreepLM", "peak stress"), 120e6, 1e-3, "peak stress");
    assert_rel_close(metric(&res, "CreepLM", "peak temperature"), temp, 1e-9, "peak temperature");

    // ---- creep, Norton-Bailey with Monkman-Grant rupture (316 SS preset)
    let eps_dot = |s_mpa: f64| 520.0 * s_mpa.powf(5.5) * (-320e3 / (8.314462618 * temp)).exp();
    let d_nb = quad(|t| eps_dot(sigma_mpa(t)) / 0.08) / 3600.0;
    let strain_pct = quad(|t| eps_dot(sigma_mpa(t))) / 3600.0 * 100.0;
    assert!(rel(metric(&res, "CreepNorton", "creep damage (Robinson)"), d_nb) < 1e-3, "Norton damage");
    assert!(rel(metric(&res, "CreepNorton", "creep strain"), strain_pct) < 1e-3, "creep strain");

    // ---- crack growth, Paris law, infinite plate
    let (c, m, a0, k_ic, d_sigma, s_max) = (6.9e-12_f64, 3.0_f64, 1.0e-3_f64, 60.0_f64, 200.0_f64, 250.0_f64);
    let a_c = (k_ic / s_max).powi(2) / PI;
    let cycles =
        (a0.powf(1.0 - m / 2.0) - a_c.powf(1.0 - m / 2.0)) / ((m / 2.0 - 1.0) * c * (d_sigma * PI.sqrt()).powf(m));
    let got = metric(&res, "Crack", "cycles to fracture");
    assert!(rel(got, cycles) < 0.01, "cycles to fracture {got:.4e} vs closed form {cycles:.4e}");
    assert_rel_close(metric(&res, "Crack", "critical crack length"), a_c, 0.01, "critical crack length");
    assert_rel_close(metric(&res, "Crack", "max ΔK"), d_sigma * (PI * a0).sqrt(), 1e-3, "ΔK at the initial length");
    assert_rel_close(metric(&res, "Crack", "cycles counted"), 1.0, 1e-9, "cycles in the periodic window");
    // life = repeats of the 60 s window to fracture
    assert!(rel(metric(&res, "Crack", "life") * 3600.0, 60.0 * cycles) < 0.01, "life in hours");

    // ---- gear: the same ISO 6336 calls on the torque channel
    let torque = channel(&res, "Torque", "out");
    let n = torque.len();
    assert_eq!(n, res.time.len());
    let dt_s = (res.time[n - 1] - res.time[0]) / (n - 1) as f64;
    let pair = fzg_type_c_preset();
    let opts = RatingOptions { k_a: 1.0, accuracy_grade: 5, ..RatingOptions::default() };
    let rpm = vec![1500.0; n];
    let gf = gear_fatigue_life_from_duty(&pair, &torque, &rpm, dt_s, opts).unwrap();
    let peak_t = torque.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let rating = rate_gear_pair(&pair, peak_t, 1500.0, opts).unwrap();
    assert_rel_close(metric(&res, "Gear", "bending damage"), gf.damage_bending, 1e-9, "bending damage");
    assert_rel_close(metric(&res, "Gear", "contact damage"), gf.damage_contact, 1e-9, "contact damage");
    assert_rel_close(metric(&res, "Gear", "peak bending stress"), gf.peak_sigma_f_pa, 1e-9, "peak root stress");
    assert_rel_close(metric(&res, "Gear", "peak contact stress"), gf.peak_sigma_h_pa, 1e-9, "peak contact stress");
    assert_rel_close(
        metric(&res, "Gear", "root bending safety S_F"),
        rating.bending_pinion.safety_factor_sf,
        1e-9,
        "S_F",
    );
    assert_rel_close(metric(&res, "Gear", "contact safety S_H"), rating.safety_factor_sh1, 1e-9, "S_H");
    assert!(gf.damage_bending > 0.0 && gf.damage_contact > 0.0, "the duty loads the pair");
    // 25 pinion revolutions per second over the 600 s run: exact composite trapezoidal integration over 1200 intervals
    assert_rel_close(metric(&res, "Gear", "pinion cycles"), 25.0 * T_RUN, 1e-9, "pinion revolutions");

    // ---- Archard sliding wear
    let vol = 1.0e-5 / 2.0e9 * quad(|t| 500.0 + 200.0 * (OMEGA * t).sin()) * 2.0;
    assert!(rel(metric(&res, "WearArchard", "wear volume"), vol) < 1e-3, "Archard volume");
    assert!(rel(metric(&res, "WearArchard", "wear depth"), vol / 1.0e-4) < 1e-3, "Archard depth");
    assert_rel_close(metric(&res, "WearArchard", "sliding distance"), 2.0 * T_RUN, 2e-3, "sliding distance");
    assert!(rel(metric(&res, "WearArchard", "damage"), vol / 1.0e-4 / 1.0e-3) < 1e-3, "depth over the allowed wear");

    // ---- Knapp cavitation erosion
    let rate = 1.0e-8 * (30.0f64 / 20.0).powf(6.0) / 1.0e5;
    let depth = quad(|t| rate * (8000.0 * (OMEGA * t).sin()).max(0.0));
    assert!(rel(metric(&res, "WearCavitation", "erosion depth"), depth) < 2e-3, "erosion depth {depth:.4e} m");
    assert_rel_close(metric(&res, "WearCavitation", "peak underpressure"), 8000.0, 1e-3, "peak underpressure");
    assert!(
        (metric(&res, "WearCavitation", "cavitation exposure fraction") - 0.5).abs() < 0.02,
        "half of each period is below the vapour pressure"
    );
}

#[test]
fn creep_alloy_presets_are_mutually_consistent_and_lm_mode_ignores_norton() {
    use omp::life::domains::{CREEP_ALLOYS, CREEP_MODELS};

    let make_sig_project = |stress_pa: f64| -> Project {
        let mut p = Project::default();
        let sig_id = p.add("ctl_math", [0.0, 0.0]);
        p.rename(sig_id, "Sig");
        p.set(sig_id, "op", Value::Choice("CustomExpr".into()));
        p.set(sig_id, "expr", Value::Text(format!("{stress_pa}")));
        p.study.kind = StudyKind::Transient;
        p.study.t_end = 3600.0; // 1 hour at constant stress
        p.study.dt = 600.0;
        p.study.out_dt = 600.0;
        p
    };

    // Reference operating conditions for each built-in alloy preset:
    // (alloy, T_C, stress_Pa, expected C_MG)
    let cases = [
        (CREEP_ALLOYS[0], 650.0, 100e6, 0.08), // 316 SS
        (CREEP_ALLOYS[1], 600.0, 120e6, 0.06), // P91
        (CREEP_ALLOYS[2], 700.0, 400e6, 0.05), // Inconel-class Ni superalloy
    ];
    for (alloy, t_c, stress_pa, c_mg) in cases {
        let mut p = make_sig_project(stress_pa);
        let id_lm = p.add("ctl_life_creep", [240.0, 0.0]);
        p.rename(id_lm, "LM");
        p.set(id_lm, "meas", Value::Text("Sig | out".into()));
        p.set(id_lm, "model", Value::Choice(CREEP_MODELS[0].into()));
        p.set(id_lm, "alloy", Value::Choice(alloy.into()));
        p.set(id_lm, "t_const_c", Value::Num(t_c));

        let id_nb = p.add("ctl_life_creep", [240.0, 100.0]);
        p.rename(id_nb, "NB");
        p.set(id_nb, "meas", Value::Text("Sig | out".into()));
        p.set(id_nb, "model", Value::Choice(CREEP_MODELS[1].into()));
        p.set(id_nb, "alloy", Value::Choice(alloy.into()));
        p.set(id_nb, "t_const_c", Value::Num(t_c));

        let res = run_life(&p);

        let d_lm = metric(&res, "LM", "creep damage (Robinson)");
        let d_nb = metric(&res, "NB", "creep damage (Robinson)");
        let eps_lm = metric(&res, "LM", "creep strain");
        let eps_nb = metric(&res, "NB", "creep strain");
        assert!(d_lm > 0.0 && d_nb > 0.0, "{alloy}: damages must be positive ({d_lm}, {d_nb})");
        assert!(rel(d_nb, d_lm) < 0.05, "{alloy}: Norton+MG damage {d_nb:.4e} disagrees with LM {d_lm:.4e}");
        assert!(rel(eps_lm, c_mg * d_lm * 100.0) < 1e-9, "{alloy}: LM creep strain {eps_lm:.4e}% vs C_MG*D_LM");
        assert!(rel(eps_nb, eps_lm) < 0.05, "{alloy}: Norton creep strain {eps_nb:.4e}% vs LM {eps_lm:.4e}%");
    }

    // In Larson-Miller mode with Custom alloy, bogus Norton constants must not affect creep strain
    let mut p = make_sig_project(100e6);
    let id = p.add("ctl_life_creep", [240.0, 0.0]);
    p.rename(id, "CustomLM");
    p.set(id, "meas", Value::Text("Sig | out".into()));
    p.set(id, "model", Value::Choice(CREEP_MODELS[0].into()));
    p.set(id, "alloy", Value::Choice(CREEP_ALLOYS[3].into()));
    p.set(id, "t_const_c", Value::Num(650.0));
    p.set(id, "c_lm", Value::Num(20.0));
    p.set(id, "lmp_a0", Value::Num(32700.0));
    p.set(id, "lmp_a1", Value::Num(5600.0));
    p.set(id, "c_mg", Value::Num(0.08));
    p.set(id, "norton_a", Value::Num(1.0e15)); // deliberately huge Norton A_c
    let res = run_life(&p);
    let d_lm = metric(&res, "CustomLM", "creep damage (Robinson)");
    let eps_lm = metric(&res, "CustomLM", "creep strain");
    assert!(rel(eps_lm, 0.08 * d_lm * 100.0) < 1e-9, "LM mode creep strain {eps_lm:.4e}% leaked Norton constants");
}

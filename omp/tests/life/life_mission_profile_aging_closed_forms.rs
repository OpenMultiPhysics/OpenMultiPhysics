//! Aging, bond-wire and bearing monitors (`ctl_life_aging`, `ctl_life_bondwire`, `ctl_life_bearing`) of the example
//! `life_mission_profile_aging_bondwire_bearing`: a 400 s mission built from signal blocks, checked against the closed forms of the laws.
//!
//! * Hot-spot temperature T(t) = 85 °C + 20 K sin(2πt/100 s) (four periods). 10 K rule with L_ref = 20 000 h at 105 °C: the damage is
//!   D = (400 s/3600) / L_ref · <2^((T − 105 °C)/10 K)> and the mean over the sine is 2⁻² I₀(2 ln 2) = 0.38534 with the modified Bessel function
//!   I₀(x) = Σ (x²/4)^k/(k!)². The electrolytic capacitor (L_ref = 10 000 h, V/V_rated = 0.8, exponent 4) multiplies the acceleration by 0.8⁴.
//!   Arrhenius insulation (E_a = 1 eV, 105 °C, k = 8.617333262e-5 eV/K): mean of exp[E_a/k (1/T_ref − 1/T)] by quadrature of the continuous signal.
//! * Bond wire, junction temperature 90 °C ± 20 K square wave (20 s period, 40 K swing, T_min = 70 °C, t_on = 10 s, 100 A, 1200 V, 300 µm):
//!   Bayerer (CIPS 2008) N = 9.34e14 ΔT^−4.416 exp(1285/T_min) t_on^−0.463 I^−0.716 (V/100)^−0.761 d^−0.5 = 3.69e5; LESIT (Held et al. 1997)
//!   N = 3.025e5 ΔT^−5.039 exp(E_a/(k_B T_jm)), E_a = 9.89e-20 J, T_jm = 363.15 K = 9.43e5. The rainflow count of the run is 20.0 cycles
//!   (19.5 cycles of ΔT = 40 K plus the initial 0.5 half-cycle of ΔT = 20 K), giving a damage just above 19.5 / N of the largest swing.
//! * Bearing (ISO 281): P_m = (<P^p>)^(1/p), L10 = (C/P_m)^p [10⁶ rev], p = 10/3 (roller) or 3 (ball), P = 8 kN + 2 kN sin(2πt/10 s), C = 100 kN,
//!   1500 rpm for 400 s = 10⁴ revolutions, damage = revolutions / L10.
//! Tolerance 1e-3: the monitors integrate the 0.5 s samples by the trapezoid rule over whole periods of smooth signals (the sampled signal of a
//! ctl_math block lags the continuous one by a fraction of a step), the references integrate the continuous signal with 400 000 midpoints.

use crate::common::*;
use crate::metric;
use std::f64::consts::PI;

const T_RUN: f64 = 400.0;

fn quad(f: impl Fn(f64) -> f64) -> f64 {
    let n = 400_000;
    (0..n).map(|k| f((k as f64 + 0.5) * T_RUN / n as f64)).sum::<f64>() * T_RUN / n as f64
}

/// Modified Bessel function I0 by its power series.
fn bessel_i0(x: f64) -> f64 {
    let (mut term, mut sum) = (1.0, 1.0);
    for k in 1..60 {
        term *= x * x / 4.0 / (k as f64 * k as f64);
        sum += term;
    }
    sum
}

/// Runs case `case` and evaluates the life monitors unless the run already did.
fn run_life_case(p: &Project, case: usize) -> CaseResult {
    let mut r = run(p, case);
    let has = r.metrics.iter().any(|m| p.components.iter().any(|c| omp::life::is_life(&c.kind) && c.name == m.0));
    if !has {
        omp::life::finalize(p, case, &mut r);
    }
    r
}

#[test]
fn aging_bond_wire_and_bearing_monitors_match_closed_forms() {
    let p = demo_id("life_mission_profile_aging_bondwire_bearing");
    let hours = T_RUN / 3600.0;
    let t_hot = |t: f64| 85.0 + 20.0 * (2.0 * PI * t / 100.0).sin();

    // ---- case 0: Bayerer bond wire and a roller bearing
    let r0 = run_life_case(&p, 0);

    // 10 K rule: <2^((T - 105)/10)> = 2^-2 I0(2 ln 2)
    let acc_10k = 0.25 * bessel_i0(2.0 * 2f64.ln());
    let d_10k = hours / 20000.0 * acc_10k;
    assert!(
        rel(metric(&r0, "Rule10K", "damage"), d_10k) < 1e-3,
        "10 K rule damage {} vs {d_10k}",
        metric(&r0, "Rule10K", "damage")
    );
    assert!(rel(metric(&r0, "Rule10K", "mean aging acceleration"), acc_10k) < 1e-3, "10 K rule acceleration");
    // electrolytic capacitor: the same temperature law, voltage derating 0.8^4, L_ref = 10 000 h
    let d_cap = hours / 10000.0 * acc_10k * 0.8f64.powi(4);
    assert!(
        rel(metric(&r0, "Capacitor", "damage"), d_cap) < 1e-3,
        "capacitor damage {} vs {d_cap}",
        metric(&r0, "Capacitor", "damage")
    );
    // life = L_ref / acceleration
    assert!(rel(metric(&r0, "Capacitor", "life"), 10000.0 / (acc_10k * 0.8f64.powi(4))) < 1e-3, "capacitor life");
    // Arrhenius insulation: mean of exp[E_a/k (1/T_ref - 1/T)]
    let k_b = 8.617333262e-5;
    let acc_arr = quad(|t| (1.0 / k_b * (1.0 / 378.15 - 1.0 / (t_hot(t) + 273.15))).exp()) / T_RUN;
    assert!(
        rel(metric(&r0, "Insulation", "mean aging acceleration"), acc_arr) < 1e-3,
        "Arrhenius acceleration {acc_arr}"
    );
    assert!(rel(metric(&r0, "Insulation", "damage"), hours / 20000.0 * acc_arr) < 1e-3, "Arrhenius damage");
    assert_rel_close(metric(&r0, "Insulation", "peak temperature"), 378.15, 1e-9, "peak hot-spot temperature in K");

    // Bayerer: 40 K swing, T_min = 70 C
    let bayerer = 9.34e14
        * 40f64.powf(-4.416)
        * (1285.0 / 343.15f64).exp()
        * 10f64.powf(-0.463)
        * 100f64.powf(-0.716)
        * (1200.0f64 / 100.0).powf(-0.761)
        * 300f64.powf(-0.5);
    let nf = metric(&r0, "BondWires", "cycles to failure at the largest swing");
    assert!(rel(nf, bayerer) < 1e-3, "Bayerer cycles to failure {nf:.4e} vs {bayerer:.4e}");
    assert!((metric(&r0, "BondWires", "largest junction temperature swing") - 40.0).abs() < 0.1, "swing");
    assert_rel_close(
        metric(&r0, "BondWires", "cycles counted"),
        20.0,
        1e-9,
        "rainflow cycle count (19.5 at 40 K + 0.5 at 20 K)",
    );
    let d_bw = metric(&r0, "BondWires", "damage");
    assert!(
        d_bw * bayerer > 19.4 && d_bw * bayerer < 19.7,
        "Bayerer damage {d_bw:.4e} = {:.2}/N (19.5 at 40 K + 0.5 at 20 K)",
        d_bw * bayerer
    );

    // roller bearing, p = 10/3
    let load = |t: f64| 8000.0 + 2000.0 * (2.0 * PI * t / 10.0).sin();
    let bearing = |p_exp: f64| {
        let p_eq = (quad(|t| load(t).powf(p_exp)) / T_RUN).powf(1.0 / p_exp);
        let l10 = (100000.0 / p_eq).powf(p_exp);
        (p_eq, l10)
    };
    let (p_roller, l10_roller) = bearing(10.0 / 3.0);
    assert!(rel(metric(&r0, "Bearing", "equivalent load"), p_roller) < 1e-3, "roller equivalent load {p_roller}");
    assert!(rel(metric(&r0, "Bearing", "L10"), l10_roller) < 3e-3, "roller L10 {l10_roller} Mrev");
    assert_rel_close(metric(&r0, "Bearing", "revolutions in the run"), 1500.0 / 60.0 * T_RUN, 1e-6, "revolutions");
    assert!(rel(metric(&r0, "Bearing", "L10h"), l10_roller * 1e6 / (60.0 * 1500.0)) < 3e-3, "roller L10h");
    assert!(rel(metric(&r0, "Bearing", "damage"), 1.0e4 / (l10_roller * 1e6)) < 3e-3, "roller damage");

    // ---- case 1: LESIT bond wire and a ball bearing (exponent 3)
    let r1 = run_life_case(&p, 1);
    let lesit = 3.025e5 * 40f64.powf(-5.039) * (9.89e-20_f64 / (1.380649e-23 * 363.15)).exp();
    let nf1 = metric(&r1, "BondWires", "cycles to failure at the largest swing");
    assert!(rel(nf1, lesit) < 2e-3, "LESIT cycles to failure {nf1:.4e} vs {lesit:.4e}");
    let d_bw1 = metric(&r1, "BondWires", "damage");
    assert!(d_bw1 * lesit > 19.0 && d_bw1 * lesit < 20.2, "LESIT damage {d_bw1:.4e} = {:.2}/N", d_bw1 * lesit);
    let (p_ball, l10_ball) = bearing(3.0);
    assert!(rel(metric(&r1, "Bearing", "equivalent load"), p_ball) < 1e-3, "ball equivalent load {p_ball}");
    assert!(rel(metric(&r1, "Bearing", "L10"), l10_ball) < 3e-3, "ball L10 {l10_ball} Mrev");
    // the aging monitors do not depend on the case
    assert!(rel(metric(&r1, "Rule10K", "damage"), d_10k) < 1e-3, "10 K rule damage in case 2");
}

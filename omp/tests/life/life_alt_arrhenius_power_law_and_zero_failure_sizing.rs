//! Accelerated-life-test monitor (`ctl_life_alt`, combined Arrhenius and inverse power law) of the example `life_power_module_alt`, in all
//! three cases, against the acceleration factor and the zero-failure test-sizing formulas.
//!
//! * Acceleration factor AF(t) = exp[E_a/k (1/T_use − 1/T_j(t))] (V(t)/V_use)^n with E_a = 0.7 eV, T_use = 95 °C = 368.15 K,
//!   V_use = 800 V, n = 4, k = 8.617333262e-5 eV/K, T_j and V from the recorded junction temperature and bus voltage channels.
//! * Equivalent field time = ∫ AF dt (trapezoid rule), mean AF = equivalent field time / duration, and the test run covers 60 s.
//! * Zero-failure sizing for n = 12 units, confidence C = 0.90, Weibull shape β = 2 (the operating preset of the example) and target
//!   B10 = 30 000 h: required duration t = (B10_target/AF) [−ln(1 − C)/(n (−ln 0.9))]^(1/β), and the field B10 demonstrated by a test of
//!   1000 h is AF·1000 h·[n (−ln 0.9)/(−ln(1 − C))]^(1/β) (Lipson and Sheth style chi-square bound for r = 0).
//! The reference uses the monitor's own samples, so the tolerance is roundoff (1e-9) on the acceleration, 1e-9 on the sizing.

use crate::common::*;
use crate::metric;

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
fn alt_monitor_matches_the_acceleration_factor_and_the_zero_failure_sizing() {
    let p = demo_id("life_power_module_alt");
    let k_b = 8.617333262e-5;
    let v_bus = [800.0, 800.0, 960.0];
    let mut af_means = vec![];
    for case in 0..3 {
        let r = run_life_case(&p, case);
        let name = "ALT_Sizing";
        let t = &r.time;
        let tj = channel(&r, "SiC_Junction", "temperature");
        let vb = channel(&r, "V_DC_Bus", "voltage");
        let af = |k: usize| ((0.7 / k_b) * (1.0 / 368.15 - 1.0 / tj[k])).exp() * (vb[k].abs() / 800.0).powi(4);
        let mut eq_s = 0.0;
        for k in 1..t.len() {
            eq_s += 0.5 * (af(k - 1) + af(k)) * (t[k] - t[k - 1]);
        }
        let duration_s = t[t.len() - 1] - t[0];
        let af_mean = eq_s / duration_s;
        let af_peak = (0..t.len()).map(af).fold(0.0, f64::max);
        assert_rel_close(metric(&r, name, "simulated duration"), duration_s / 3600.0, 1e-9, "simulated duration");
        assert_rel_close(
            metric(&r, name, "equivalent field time"),
            eq_s / 3600.0,
            1e-9,
            &format!("case {case} equivalent field time"),
        );
        assert_rel_close(
            metric(&r, name, "mean acceleration factor"),
            af_mean,
            1e-9,
            &format!("case {case} mean acceleration factor"),
        );
        assert_rel_close(
            metric(&r, name, "peak acceleration factor"),
            af_peak,
            1e-9,
            &format!("case {case} peak acceleration factor"),
        );
        // the voltage factor alone: the ALT bus at 960 V is (1.2)^4 = 2.0736 times the 800 V acceleration
        assert!((vb.iter().cloned().fold(0.0, f64::max) - v_bus[case]).abs() < 1e-6, "bus voltage of case {case}");

        // sizing: 12 units, 90 % confidence, beta = 2, B10 target 30 000 h; 1000 h of test
        let (n_units, c, beta, q) = (12.0, 0.90, 2.0, 0.10);
        let num = -(1.0f64 - c).ln();
        let den = n_units * -(1.0f64 - q).ln();
        let t_required = 30000.0 / af_mean * (num / den).powf(1.0 / beta);
        let b10_field = af_mean * 1000.0 * (den / num).powf(1.0 / beta);
        assert_rel_close(
            metric(&r, name, "required ALT test duration"),
            t_required,
            1e-9,
            &format!("case {case} required test duration"),
        );
        assert_rel_close(metric(&r, name, "B10 field life"), b10_field, 1e-9, &format!("case {case} B10 field life"));
        assert_rel_close(
            metric(&r, name, "projected field operating time"),
            af_mean * 1000.0,
            1e-9,
            &format!("case {case} projected field time"),
        );
        // Weibull B1 from B10: ratio (ln(1/0.99)/ln(1/0.9))^(1/beta)
        let ratio = ((1.0f64 / 0.99).ln() / (1.0f64 / 0.90).ln()).powf(1.0 / beta);
        assert_rel_close(metric(&r, name, "B1 life"), b10_field * ratio, 1e-9, &format!("case {case} B1 life"));
        af_means.push(af_mean);
    }
    // the accelerated case (hot coolant, 960 V) accelerates the most, the mild city cycle the least
    assert!(af_means[0] < af_means[1] && af_means[1] < af_means[2], "mean AF by case: {af_means:?}");
}

//! DC-link film capacitor monitor (`ctl_life_capacitor`) of the example `life_power_module_alt`: ripple heating and voltage-
//! and temperature-dependent wear-out against the closed forms of the law, in all three cases.
//!
//! * Ripple current i(t) = I_c sin(2π·1 Hz·t) through R_ESR = 4 mΩ: I_rms = I_c/√2, ESR loss P = I_rms² R_ESR, steady hot-spot rise
//!   ΔT = P·R_th,ca with R_th,ca = 3.5 K/W (the monitor's thermal time constant is 0, so the rise is constant). I_c = 30, 45, 65 A.
//! * Bus voltage ratio V/V_rated = V_bus/900 V (800, 800, 960 V).
//! * Wear-out (film, Arrhenius): L(T, V) = L_ref exp[E_a/k (1/T − 1/T_ref)] (V/V_rated)^−8 with L_ref = 10⁵ h at 85 °C, E_a = 0.85 eV,
//!   T = T_baseplate + ΔT, k = 8.617333262e-5 eV/K. The damage over the evaluated window (the last 12 s, 12 periods of the ripple) is
//!   D = ∫ dt/(3600 s/h · L); the mean aging acceleration is D·L_ref·3600/window, and the life is L_ref divided by it.
//! The reference integrates the recorded Baseplate temperature and bus voltage channels by the trapezoid rule on the same samples, so the
//! tolerance is only roundoff (1e-9); the closed forms of the ripple are exact for whole periods sampled ten times per period (1e-6).

use crate::common::*;
use crate::metric;

/// Index range of the last `span` seconds of the run (the monitor's "Last steady-state period" window).
fn last_window(t: &[f64], span: f64) -> std::ops::Range<usize> {
    let n = t.len();
    let (t0, t1) = (t[0], t[n - 1]);
    let t_cut = t1 - span;
    let idx = t.iter().position(|&x| x >= t_cut - 1e-12 * (t1 - t0).max(1.0)).unwrap_or(0);
    idx.min(n - 2)..n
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
fn film_capacitor_monitor_matches_ripple_heating_and_wear_out_law() {
    let p = demo_id("life_power_module_alt");
    let k_b = 8.617333262e-5;
    let (i_amp, v_bus) = ([30.0, 45.0, 65.0], [800.0, 800.0, 960.0]);
    let mut life = vec![];
    for case in 0..3 {
        let r = run_life_case(&p, case);
        let name = "DCLink_MKP_Life";

        // ripple heating
        let i_rms = i_amp[case] / 2f64.sqrt();
        let loss = i_rms * i_rms * 0.004;
        assert_rel_close(
            metric(&r, name, "RMS ripple current"),
            i_rms,
            1e-6,
            &format!("case {case} RMS ripple current"),
        );
        assert_rel_close(metric(&r, name, "ESR power loss"), loss, 1e-6, &format!("case {case} ESR loss"));
        assert_rel_close(
            metric(&r, name, "mean hotspot rise"),
            loss * 3.5,
            1e-6,
            &format!("case {case} hot-spot rise"),
        );
        assert_rel_close(
            metric(&r, name, "mean voltage ratio"),
            v_bus[case] / 900.0,
            1e-6,
            &format!("case {case} voltage ratio"),
        );

        // wear-out by integration of the recorded channels
        let w = last_window(&r.time, 12.0);
        let tb: Vec<f64> = channel(&r, "Baseplate_DBC", "temperature")[w.clone()].to_vec();
        let vb: Vec<f64> = channel(&r, "V_DC_Bus", "voltage")[w.clone()].to_vec();
        let t: Vec<f64> = r.time[w.clone()].to_vec();
        let rise = loss * 3.5;
        let rate = |k: usize| {
            let t_core = tb[k] + rise;
            let l_h = 1.0e5
                * ((0.85 / k_b) * (1.0 / t_core - 1.0 / 358.15)).exp()
                * (vb[k].abs() / 900.0).max(0.25).powf(-8.0);
            1.0 / (l_h * 3600.0)
        };
        let mut damage = 0.0;
        for k in 1..t.len() {
            damage += 0.5 * (rate(k - 1) + rate(k)) * (t[k] - t[k - 1]);
        }
        let span = t[t.len() - 1] - t[0];
        assert!((span - 12.0).abs() < 1e-9, "the window covers 12 s: {span}");
        assert_rel_close(metric(&r, name, "damage"), damage, 1e-9, &format!("case {case} damage"));
        let accel = damage * 1.0e5 * 3600.0 / span;
        assert_rel_close(
            metric(&r, name, "mean aging acceleration"),
            accel,
            1e-9,
            &format!("case {case} aging acceleration"),
        );
        assert_rel_close(metric(&r, name, "life"), 1.0e5 / accel, 1e-9, &format!("case {case} life"));
        let t_core_peak = tb.iter().cloned().fold(f64::MIN, f64::max) + rise;
        assert_rel_close(
            metric(&r, name, "peak core temperature"),
            t_core_peak,
            1e-9,
            &format!("case {case} peak core temperature"),
        );
        life.push(1.0e5 / accel);
    }
    // a hotter, higher-voltage, higher-ripple case ages faster: the cases are ordered by severity
    assert!(life[0] > life[1] && life[1] > life[2], "life by case: {life:?}");
}

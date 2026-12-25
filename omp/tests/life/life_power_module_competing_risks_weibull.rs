//! Power-module monitor (`ctl_life_power_module`) of the example `life_power_module_alt`: cycle swings read from the channels and the
//! competing-risks (series Weibull) module life from the three mechanism lives, in all three cases.
//! The example attaches the dies with sintered silver (no solder joint, solder mechanism exempt); a copy with an empty preset JSON keeps the
//! solder joint, so both the two-mechanism and the three-mechanism series systems are checked.
//!
//! * One heating pulse per 12 s window gives one junction cycle and one case (baseplate) cycle; the largest swings are the maximum minus
//!   the minimum of the recorded junction and baseplate temperatures over the last 12 s window (periodic rainflow of one cycle).
//! * The mean DC bus voltage over the window is V_bus (800, 800, 960 V); the auto-detected heating pulse (half-height width of a 5 s
//!   pulse with 0.2 s edges) is 5.2 s, resolved to the 0.1 s output step.
//! * Mechanisms (wire bond, solder, ceramic substrate) have Weibull shapes 3, 3.5 and 4. From each reported B10 life the scale is
//!   η = B10/(−ln 0.9)^(1/β). The module is a series system, R(t) = exp[−Σ (t/η_k)^β_k], so its B10 life t solves Σ (t/η_k)^β_k = −ln 0.9;
//!   the root is found by bisection here and compared with the reported module B10 life. It lies below every mechanism's B10 life (within
//!   a part in 10⁵ of the shortest when one mechanism dominates, as the bond wire or the solder does here), and
//!   the governing mechanism code is the index (1 wire, 2 solder, 3 substrate) of the shortest mechanism B10 life.
//! * The window damage is the sum of the damage of the mechanisms.
//! Tolerances: 1e-9 on the swings (same samples), 1e-6 on the Weibull solution (the monitor bisects 100 times, metrics are exact doubles).

use crate::common::*;
use crate::metric;

/// Time at which the hazard Σ (t/η)^β reaches `h` (bisection on a bracketing interval).
fn series_weibull_time(mech: &[(f64, f64)], h: f64) -> f64 {
    let hazard = |t: f64| mech.iter().map(|&(eta, beta)| (t / eta).powf(beta)).sum::<f64>();
    let (mut lo, mut hi) =
        (0.0, mech.iter().map(|&(eta, beta)| eta * h.powf(1.0 / beta)).fold(f64::INFINITY, f64::min));
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if hazard(mid) < h {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn power_module_monitor_reads_swings_and_combines_mechanisms_as_a_series_system() {
    let sintered = demo_id("life_power_module_alt");
    let mut soldered = sintered.clone();
    let monitor = soldered.components.iter_mut().find(|c| c.name == "SiC_Module_Life").expect("module monitor");
    monitor.params.insert("preset_json".into(), Value::Text(String::new()));
    let name = "SiC_Module_Life";
    let v_bus = [800.0, 800.0, 960.0];
    let h10 = -(0.9f64).ln();
    for (p, solder, case) in
        [(&sintered, false), (&soldered, true)].into_iter().flat_map(|(p, s)| (0..3).map(move |case| (p, s, case)))
    {
        let r = run_life_case(p, case);
        let n = r.time.len();
        let t_cut = r.time[n - 1] - 12.0;
        let start = r.time.iter().position(|&x| x >= t_cut - 1e-12 * r.time[n - 1].max(1.0)).unwrap().min(n - 2);
        let span = |y: &[f64]| {
            y[start..].iter().cloned().fold(f64::MIN, f64::max) - y[start..].iter().cloned().fold(f64::MAX, f64::min)
        };
        let tj = channel(&r, "SiC_Junction", "temperature");
        let tc = channel(&r, "Baseplate_DBC", "temperature");
        assert_rel_close(
            metric(&r, name, "max junction swing"),
            span(&tj),
            1e-9,
            &format!("case {case} junction swing"),
        );
        assert_rel_close(metric(&r, name, "max case swing"), span(&tc), 1e-9, &format!("case {case} case swing"));
        assert_rel_close(metric(&r, name, "junction cycles counted"), 1.0, 1e-9, "junction cycles");
        assert_rel_close(metric(&r, name, "case cycles counted"), 1.0, 1e-9, "case cycles");
        assert_rel_close(
            metric(&r, name, "mean DC bus voltage"),
            v_bus[case],
            1e-6,
            &format!("case {case} bus voltage"),
        );
        close(metric(&r, name, "mean heating pulse t_on"), 5.2, 0.15, &format!("case {case} heating pulse"));

        // competing risks
        // (mechanism code, B10 life, Weibull shape)
        let mut risks = vec![(1.0, metric(&r, name, "bondwire B10 life"), 3.0)];
        if solder {
            risks.push((2.0, metric(&r, name, "solder B10 life"), 3.5));
        } else {
            close(metric(&r, name, "solder exempt"), 1.0, 0.0, "solder exempt flag");
            close(metric(&r, name, "solder damage"), 0.0, 0.0, "no solder damage without a solder joint");
        }
        risks.push((3.0, metric(&r, name, "dbc B10 life"), 4.0));
        let mech: Vec<(f64, f64)> = risks.iter().map(|&(_, b, beta)| (b / h10.powf(1.0 / beta), beta)).collect();
        let module_b10 = series_weibull_time(&mech, h10);
        assert_rel_close(
            metric(&r, name, "module B10 life"),
            module_b10,
            1e-6,
            &format!("case {case} module B10 life"),
        );
        assert_rel_close(metric(&r, name, "B10 life"), module_b10, 1e-6, &format!("case {case} B10 life"));
        let shortest = risks.iter().map(|&(_, b, _)| b).fold(f64::INFINITY, f64::min);
        assert!(
            module_b10 <= shortest * (1.0 + 1e-12),
            "case {case}: the series system fails earlier than its weakest mechanism ({module_b10} vs {shortest})"
        );
        assert!(
            module_b10 > shortest / 3f64.powf(1.0 / 3.0) * 0.99,
            "case {case}: and not earlier than three equal mechanisms would ({module_b10})"
        );
        let code = risks.iter().find(|&&(_, b, _)| b == shortest).unwrap().0;
        assert_rel_close(
            metric(&r, name, "governing mechanism code"),
            code,
            1e-12,
            &format!("case {case} governing mechanism"),
        );

        // the damage of the window is the sum of the mechanisms
        let sum =
            metric(&r, name, "bondwire damage") + metric(&r, name, "solder damage") + metric(&r, name, "dbc damage");
        assert_rel_close(metric(&r, name, "damage"), sum, 1e-6, &format!("case {case} damage"));
    }
}

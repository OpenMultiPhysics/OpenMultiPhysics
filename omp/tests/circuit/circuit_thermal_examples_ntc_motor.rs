//! Heat examples of the circuit library: the NTC inrush limiter (`el_ntc_inrush`) and the DC motor with a thermal
//! winding model (`el_dc_motor_thermal`), plus the model check of `el_heater_selfheating`. NTC: the temperature rises and
//! the resistance falls (negative coefficient, to below 70 % of the cold value, above 50 °C); the capacitor-input load
//! sees a switch-on current limited by the cold NTC to about 325 V / 10 Ω (above 25 A) and the hot one carries the load
//! current 325 V / (330 Ω + R_NTC) to 0.2 %. DC motor duty cycle: the winding heats under load (60 … 90 °C at 25 s),
//! cools in the light-load phase (below 50 °C at 40 s) and heats again (more than 20 K above at 59.9 s).
//!
//! Closed-form reference for the motor (the example's parameters: R_a = 0.5 Ω at 25 °C with α = 0.0039 /K,
//! L_a = 1.5 mH, k = 0.06 N·m/A, J = 0.01 kg·m², b = 1e-4 N·m·s/rad, V = 24 V, C_th = 6 J/K, R_th = 1.5 K/W to a
//! 25 °C ambient, load torque table 0.05 / 0.45 N·m with 0.2 s and 0.5 s ramps): the winding temperature follows
//! `C_th dT/dt = R_a(T) i² - (T - 25) / R_th` with `R_a(T) = 0.5 (1 + α (T - 25))`, coupled to
//! `L_a di/dt = V - R_a(T) i - k ω` and `J dω/dt = k i - T_load(t) - b ω`. Integrating these three equations
//! (RK4, 20 µs step, independent of the starting current) gives `T = 76.17 °C` at 25 s, `37.93 °C` at 40 s and
//! `73.61 °C` at 59.9 s. The test compares within 0.5 K: the run uses a 5 ms step against the 9 s thermal time
//! constant and the 0.1 s output grid shifts the sampled instant by at most 0.1 s (at most 0.15 K at the
//! steepest point, `|dT/dt| = 1.2 K/s` at 40 s).
//!
//! NTC closed-form reference (the example's parameters: V = 325 V, C = 470 µF, load 330 Ω, NTC 10 Ω at 25 °C with
//! B = 2800 K, C_th = 0.6 J/K, R_th = 90 K/W to a 25 °C ambient): integrating `C dV_c/dt = (V - V_c)/R - V_c/330` and
//! `0.6 dT/dt = i² R - (T - 25)/90` with `R = 10 exp(2800 (1/T - 1/298.15))` and `i = (V - V_c)/R` (RK4, steps of
//! 10 µs and 200 µs, which agree to 1e-8) gives `T = 70.78 °C` at 1 s, `92.47 °C` at 10 s and `116.23 °C`,
//! `R = 1.1077 Ω`, `i = 0.98155 A` at 60 s; sampled at 1 ms the current is `41.70 A` at 1 ms and `1.217 A` at 10 ms
//! (the switch-on pulse of `½ C V² ≈ 25 J` heats the NTC to about 67 °C within 10 ms). The example's 1 ms step is
//! coarse against the 4.7 ms charging time constant: the first step of the backward-Euler capacitor gives
//! `i = (V/R)/(1 + R C/h) = 26.8 A` instead of 41.7 A, so the pulse energy is under-deposited and the temperature
//! lags the ODE early on (observed `-3.6 K` at 1 s, `-1.5 K` at 10 s, `-0.09 K` at 60 s, decaying with the 54 s thermal
//! time constant). The same model run with steps of 0.1 ms and 20 µs gives `70.34 °C` and `70.69 °C` at 1 s (errors
//! `-0.44 K` and `-0.09 K` against the ODE value `70.78 °C`, first-order convergence), so the lag is time
//! discretisation, not a model error. Tolerances: temperature 5.5 K at 1 s, 2.5 K at 10 s and 0.3 K at 60 s
//! (about 1.5x the observed values), resistance 0.5 % (`dR/R = -B/T² dT = -1.9 %/K`), final bus current 0.3 %.
//! The deviations are recorded with `OMP-MEASURE` (`ntc_*`).

use crate::common::*;

#[test]
fn heat_examples_run_and_heat() {
    for id in ["el_heater_selfheating", "el_ntc_inrush", "el_dc_motor_thermal"] {
        let p = demo_id(id);
        assert!(omp::validate::validate(&p).iter().all(|i| !i.error), "{id}");
    }
    // NTC: the temperature rises and the resistance falls (negative coefficient)
    let r = run(&demo_id("el_ntc_inrush"), 0);
    let res = channel(&r, "NTC", "resistance");
    assert!(res.last().unwrap() < &(0.7 * res[0]));
    assert!(last(&r, "NTC", "temperature") > 50.0);
    // capacitor-input load: the cold NTC limits the switch-on current to ≈ 325 V / 10 Ω, the hot one carries the
    // load current 325 V / (330 Ω + R_NTC)
    let i = channel(&r, "Iload", "current");
    assert!(i.iter().cloned().fold(0.0, f64::max) > 25.0);
    // Independent ODE integration of the capacitor and the NTC self-heating (file header).
    let tn = channel(&r, "NTC", "temperature");
    let at_n = |t: f64| r.time.iter().position(|x| *x >= t - 1e-9).unwrap();
    crate::common::measure("ntc_i_peak_1ms", i[at_n(1e-3)], 41.70);
    crate::common::measure("ntc_i_10ms", i[at_n(10e-3)], 1.217);
    crate::common::measure("ntc_t_10ms", tn[at_n(10e-3)], 66.87);
    crate::common::measure("ntc_t_1s", tn[at_n(1.0)], 70.78);
    crate::common::measure("ntc_t_10s", tn[at_n(10.0)], 92.47);
    crate::common::measure("ntc_t_60s", *tn.last().unwrap(), 116.23);
    crate::common::measure("ntc_r_60s", *res.last().unwrap(), 1.1077);
    crate::common::measure("ntc_i_60s", *i.last().unwrap(), 0.98155);
    for (t_s, t_ref, tol) in [(1.0, 70.78, 5.5), (10.0, 92.47, 2.5), (60.0, 116.23, 0.3)] {
        let got = if t_s >= 60.0 { *tn.last().unwrap() } else { tn[at_n(t_s)] };
        assert!((got - t_ref).abs() < tol, "NTC T at {t_s} s: {got:.2} °C vs ODE {t_ref:.2} °C (tol {tol} K)");
    }
    assert!(rel(*res.last().unwrap(), 1.1077) < 0.005, "NTC R(60 s) = {:.4} Ω vs ODE 1.1077 Ω", res.last().unwrap());
    assert!(
        rel(*i.last().unwrap(), 0.98155) < 0.003,
        "bus current at 60 s = {:.4} A vs ODE 0.98155 A",
        i.last().unwrap()
    );
    assert!(rel(*i.last().unwrap(), 325.0 / (330.0 + res.last().unwrap())) < 2e-3);
    // DC motor duty cycle: the winding heats under load, cools in the light-load phase and heats again
    let r = run(&demo_id("el_dc_motor_thermal"), 0);
    let tw = channel(&r, "Motor", "winding temperature");
    let at = |t: f64| tw[r.time.iter().position(|x| *x >= t).unwrap()];
    assert!(at(25.0) > 60.0 && at(25.0) < 90.0, "{}", at(25.0));
    assert!(at(40.0) < 50.0, "{}", at(40.0));
    assert!(at(59.9) > at(40.0) + 20.0);
    // Independent integration of the electro-thermal equations (see the file header), within 0.5 K.
    for (t_s, t_ref) in [(25.0, 76.17), (40.0, 37.93), (59.9, 73.61)] {
        assert!((at(t_s) - t_ref).abs() < 0.5, "winding temperature at {t_s} s: {:.2} °C vs {t_ref:.2} °C", at(t_s));
    }
    // R_a(T) = 0.5 (1 + 0.0039 (T - 25)) at the last sample (the resistance channel is the temperature-corrected R_a).
    let r_end = last(&r, "Motor", "winding resistance");
    let r_law = 0.5 * (1.0 + 0.0039 * (tw.last().unwrap() - 25.0));
    assert!(rel(r_end, r_law) < 1e-3, "winding resistance {r_end:.4} Ω vs 0.5 (1 + α ΔT) = {r_law:.4} Ω");
    assert!(last(&r, "Motor", "winding resistance") > 0.5);
}

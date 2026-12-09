//! Example `ctl_fmu_actuator_lag`: a heater whose power follows an actuator FMU (built-in first-order lag, tau_a = 20 s,
//! k = 800 W) heating a lumped mass (C = 500 J/K, G = 10 W/K, tau_p = 50 s), against the analytic response
//!   T(t) = 300 + P0/G [1 - (tau_p exp(-t/tau_p) - tau_a exp(-t/tau_a)) / (tau_p - tau_a)].
//!
//! The example must be registered in `omp/src/demos/mod.rs` (`ctl_fmu_actuator_lag`).

use crate::common::*;

fn analytic(t: f64) -> f64 {
    let (p0, g, tp, ta) = (800.0, 10.0, 50.0, 20.0);
    300.0 + p0 / g * (1.0 - (tp * (-t / tp).exp() - ta * (-t / ta).exp()) / (tp - ta))
}

#[test]
fn demo_temperature_follows_the_lagged_heater_response() {
    let r = run(&demo_id("ctl_fmu_actuator_lag"), 0);
    let temp = channel(&r, "Plant", "temperature");
    assert!((analytic(300.0) - 379.67).abs() < 0.01, "analytic reference value");
    assert!((r.time.last().unwrap() - 300.0).abs() < 1e-6);
    let mut worst: f64 = 0.0;
    for (t, v) in r.time.iter().zip(&temp) {
        worst = worst.max((v - analytic(*t)).abs());
    }
    assert!(worst < 1.0, "largest deviation from the analytic response {worst} K");
    let t_end = *temp.last().unwrap();
    assert!((t_end - analytic(300.0)).abs() < 0.5, "T(300 s) = {t_end} K, analytic {} K", analytic(300.0));
}

#[test]
fn demo_fmu_output_is_the_first_order_lag_of_the_command() {
    // A control block's channel at result time t holds the value the plant used over the step that ended at t (the
    // signal graph is sampled at the start of each step and held), here the FMU output of the previous sample:
    // y(t - dt) with the study step dt = 0.5 s. The FMU itself advances the lag exactly, y(t) = 800 (1 - exp(-t/20)).
    let p = demo_id("ctl_fmu_actuator_lag");
    let dt = p.study.dt;
    let r = run(&p, 0);
    let y = channel(&r, "HeaterFmu", "out1");
    let mut worst: f64 = 0.0;
    for (t, v) in r.time.iter().zip(&y) {
        let t_sample = (t - dt).max(0.0);
        worst = worst.max((v - 800.0 * (1.0 - (-t_sample / 20.0).exp())).abs());
    }
    assert!(worst < 1e-3, "the FMU lag is exact at the samples: deviation {worst} W");
    assert!((y.last().unwrap() - 800.0).abs() < 0.01, "final heater command {} W", y.last().unwrap());
}

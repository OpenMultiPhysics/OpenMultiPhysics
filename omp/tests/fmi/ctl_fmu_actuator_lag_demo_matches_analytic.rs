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
    let p = demo_id("ctl_fmu_actuator_lag");
    let r = run(&p, 0);
    let temp = channel(&r, "Plant", "temperature");
    assert!((analytic(300.0) - 379.67).abs() < 0.01, "analytic reference value");
    assert!((r.time.last().unwrap() - 300.0).abs() < 1e-6);

    // At the demo's dt = 0.5 s, zero-order hold on the FMU command plus backward Euler on the
    // thermal network yields a known theoretical peak transient lag of 0.311 K and 0.011 K at t = 300 s.
    let mut worst: f64 = 0.0;
    for (t, v) in r.time.iter().zip(&temp) {
        worst = worst.max((v - analytic(*t)).abs());
    }
    assert!(worst < 0.35, "demo (dt = 0.5 s) largest transient deviation {worst} K (expected ~0.311 K)");
    let t_end = *temp.last().unwrap();
    assert!(
        (t_end - analytic(300.0)).abs() < 0.02,
        "demo T(300 s) = {t_end} K, analytic {} K",
        analytic(300.0)
    );

    // Exact discrete ZOH + backward-Euler reference at dt = 0.5 s matches to < 1e-5 K.
    let dt = p.study.dt;
    let (c_th, g_th, p0, ta) = (500.0, 10.0, 800.0, 20.0);
    let mut t_disc = 300.0;
    let n_steps = (300.0 / dt).round() as usize;
    let mut disc_hist = Vec::with_capacity(n_steps + 1);
    disc_hist.push(t_disc);
    for k in 1..=n_steps {
        let t_prev = (k - 1) as f64 * dt;
        let p_prev = p0 * (1.0 - (-t_prev / ta).exp());
        t_disc = (c_th / dt * t_disc + g_th * 300.0 + p_prev) / (c_th / dt + g_th);
        disc_hist.push(t_disc);
    }
    let mut worst_disc: f64 = 0.0;
    for (&t, &v) in r.time.iter().zip(&temp) {
        let k = (t / dt).round() as usize;
        if (k as f64 * dt - t).abs() < 1e-9 && k < disc_hist.len() {
            worst_disc = worst_disc.max((v - disc_hist[k]).abs());
        }
    }
    assert!(worst_disc < 1e-5, "demo deviates from exact ZOH+BE recurrence by {worst_disc:.3e} K");

    // Refined step (dt = 0.05 s) converges cleanly below 0.05 K transient and 0.02 K steady.
    let mut p_fine = p;
    p_fine.study.dt = 0.05;
    let r_fine = run(&p_fine, 0);
    let temp_fine = channel(&r_fine, "Plant", "temperature");
    let mut worst_fine: f64 = 0.0;
    for (t, v) in r_fine.time.iter().zip(&temp_fine) {
        worst_fine = worst_fine.max((v - analytic(*t)).abs());
    }
    assert!(
        worst_fine < 0.05,
        "refined (dt = 0.05 s) largest transient deviation {worst_fine} K (limit 0.05 K)"
    );
    let t_end_fine = *temp_fine.last().unwrap();
    assert!(
        (t_end_fine - analytic(300.0)).abs() < 0.02,
        "refined T(300 s) = {t_end_fine} K, analytic {} K",
        analytic(300.0)
    );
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

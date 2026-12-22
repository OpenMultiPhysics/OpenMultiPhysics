//! The `ctl_fmu` block with the built-in `builtin:lag1` FMU against the exact first-order response, at the
//! block level (`FmuBlock`) and inside a run of a model.
//!
//! The block gives the FMU the inputs of an instant, advances it from the previous instant, and returns the outputs at
//! the new instant. For a constant input u the lag y' = (k u - y)/tau is advanced exactly: y(t) = k u (1 - exp(-t/tau)).

use crate::common::*;
use omp::fmu_import::{BUILTIN_LAG, FmuBlock, split_names};

#[test]
fn block_output_is_the_exact_first_order_response_at_every_sample() {
    let (tau, k, u, dt) = (20.0, 800.0, 1.0, 0.5);
    let blk = FmuBlock::new(BUILTIN_LAG, "Lag", "u", "y", "tau=20; k=800", 0.0, 0.0).unwrap();
    assert_eq!(blk.in_names, vec!["u"]);
    assert_eq!(blk.out_names, vec!["y"]);
    let y0 = blk.step(0.0, &[u]);
    assert_eq!(y0, vec![0.0], "the lag starts at rest");
    let mut worst: f64 = 0.0;
    for j in 1..=600 {
        let y = blk.step(dt, &[u])[0];
        worst = worst.max((y - k * u * (1.0 - (-(j as f64) * dt / tau).exp())).abs());
    }
    assert!(worst < 1e-6, "largest deviation {worst}");
    assert!(blk.take_error().is_none());
}

#[test]
fn communication_step_holds_the_output_between_points() {
    let blk = FmuBlock::new(BUILTIN_LAG, "Lag", "u", "y", "tau=10; k=1", 2.0, 0.0).unwrap();
    blk.step(0.0, &[1.0]);
    let mut ys = vec![];
    for _ in 0..8 {
        ys.push(blk.step(0.5, &[1.0])[0]);
    }
    // communication points every 2 s = every 4th sample
    assert_eq!(ys[0], 0.0);
    assert_eq!(ys[1], 0.0);
    assert_eq!(ys[2], 0.0);
    assert!((ys[3] - (1.0 - (-0.2f64).exp())).abs() < 1e-12, "first point at 2 s: {}", ys[3]);
    assert_eq!(ys[4], ys[3]);
    assert_eq!(ys[6], ys[3]);
    assert!((ys[7] - (1.0 - (-0.4f64).exp())).abs() < 1e-12, "second point at 4 s: {}", ys[7]);
}

#[test]
fn block_configuration_errors_name_the_problem() {
    let e = FmuBlock::new(BUILTIN_LAG, "Lag", "nonsense", "y", "", 0.0, 0.0).unwrap_err();
    assert!(e.contains("nonsense") && e.contains("tau"), "the message lists the variables: {e}");
    let e = FmuBlock::new(BUILTIN_LAG, "Lag", "u", "y", "tau", 0.0, 0.0).unwrap_err();
    assert!(e.contains("name=value"), "{e}");
    let e = FmuBlock::new("builtin:nothing", "Lag", "u", "y", "", 0.0, 0.0).unwrap_err();
    assert!(e.contains("builtin:lag1"), "{e}");
    let e = FmuBlock::new("no_such_actuator_model.fmu", "Lag", "u", "y", "", 0.0, 0.0).unwrap_err();
    assert!(e.contains("no_such_actuator_model.fmu"), "{e}");
    let e = FmuBlock::new(BUILTIN_LAG, "Lag", "u;u;u;u;u;u;u", "y", "", 0.0, 0.0).unwrap_err();
    assert!(e.contains('6'), "at most six ports: {e}");
    assert_eq!(split_names(" a ;b\n\n c ;"), vec!["a", "b", "c"]);
}

#[test]
fn run_with_a_missing_fmu_file_fails_with_the_file_name() {
    let mut b = crate::support::thermal_plant_builder(1.0, 0.1, 0.0);
    b.add("ctl_gain", "Cmd", 100.0, 300.0, &[("gain", n(0.0)), ("bias", n(1.0))]);
    b.add(
        "ctl_fmu",
        "Act",
        300.0,
        300.0,
        &[
            ("fmu", omp::demos::txt("no_such_actuator_model.fmu")),
            ("in_vars", omp::demos::txt("u")),
            ("out_vars", omp::demos::txt("y")),
        ],
    );
    let r = run_case(&b.p, 0, &AtomicBool::new(false), &mut |_| {});
    let e = r.error.expect("the run reports the missing file");
    assert!(e.contains("no_such_actuator_model.fmu"), "{e}");
}


// Merged from fmi/ctl_fmu_actuator_lag_demo_matches_analytic.rs
mod merged_ctl_fmu_actuator_lag_demo_matches_analytic {
    // Example `ctl_fmu_actuator_lag`: a heater whose power follows an actuator FMU (built-in first-order lag, tau_a = 20 s,
    // k = 800 W) heating a lumped mass (C = 500 J/K, G = 10 W/K, tau_p = 50 s), against the analytic response
    //   T(t) = 300 + P0/G [1 - (tau_p exp(-t/tau_p) - tau_a exp(-t/tau_a)) / (tau_p - tau_a)].
    //
    // The example must be registered in `omp/src/demos/mod.rs` (`ctl_fmu_actuator_lag`).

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
        assert!((t_end - analytic(300.0)).abs() < 0.02, "demo T(300 s) = {t_end} K, analytic {} K", analytic(300.0));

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
        assert!(worst_fine < 0.05, "refined (dt = 0.05 s) largest transient deviation {worst_fine} K (limit 0.05 K)");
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
}

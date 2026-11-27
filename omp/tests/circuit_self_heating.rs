//! Electro-thermal self-heating of circuit components: C·dT/dt = P − (T − T_amb)/R_th with R(T) = R0·(1 + α·ΔT).
//! Without temperature feedback (α = 0) the rise is T_amb + P·R_th·(1 − exp(−t/τ)), τ = R_th·C; with feedback the
//! steady state solves ΔT·(1 + α·ΔT) = V²·R_th/R0.

mod common;
use common::*;

fn heater(alpha: f64, r_th: f64) -> Project {
    let mut b = B::new("heater", "");
    let v = b.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(24.0))]);
    let h = b.add("el_resistor", "H1", 200.0, 0.0, &[("r", n(4.8)), ("thermal", Value::Bool(true)), ("c_th", n(60.0)), ("r_th", n(r_th)), ("alpha_r", n(alpha))]);
    let g = b.add("el_ground", "GND", 100.0, 100.0, &[]);
    b.con(v, "p", h, "p");
    b.con(h, "n", g, "p");
    b.con(v, "n", g, "p");
    let mut p = b.p;
    p.study.t_end = 300.0;
    p.study.dt = 0.05;
    p.study.out_dt = 0.5;
    p
}

#[test]
fn resistor_heating_without_feedback_is_exponential() {
    let (r_th, c) = (0.6, 60.0);
    let r = run(&heater(0.0, r_th), 0);
    let t = channel(&r, "H1", "temperature");
    let p = 24.0 * 24.0 / 4.8;
    for (time, temp) in r.time.iter().zip(&t) {
        let exact = 25.0 + p * r_th * (1.0 - (-time / (r_th * c)).exp());
        assert!((temp - exact).abs() < 0.05, "t = {time}: {temp} vs {exact}");
    }
    assert!(rel(last(&r, "H1", "power"), p) < 1e-6);
}

#[test]
fn resistor_heating_with_feedback_reaches_the_fixed_point() {
    for r_th in [0.6, 0.2] {
        let alpha = 0.004;
        let r = run(&heater(alpha, r_th), 0);
        let k = 24.0f64.powi(2) * r_th / 4.8;
        let dt = (-1.0 + (1.0 + 4.0 * alpha * k).sqrt()) / (2.0 * alpha);
        let t = last(&r, "H1", "temperature");
        assert!((t - (25.0 + dt)).abs() < 0.5, "R_th = {r_th}: {t} vs {}", 25.0 + dt);
        let res = last(&r, "H1", "resistance");
        assert!(rel(res, 4.8 * (1.0 + alpha * dt)) < 5e-3);
        // the power sags below the cold value because the resistance grew
        assert!(last(&r, "H1", "power") < 120.0);
    }
}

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
    assert!(rel(*i.last().unwrap(), 325.0 / (330.0 + res.last().unwrap())) < 2e-3);
    // DC motor duty cycle: the winding heats under load, cools in the light-load phase and heats again
    let r = run(&demo_id("el_dc_motor_thermal"), 0);
    let tw = channel(&r, "Motor", "winding temperature");
    let at = |t: f64| tw[r.time.iter().position(|x| *x >= t).unwrap()];
    assert!(at(25.0) > 60.0 && at(25.0) < 90.0, "{}", at(25.0));
    assert!(at(40.0) < 50.0, "{}", at(40.0));
    assert!(at(59.9) > at(40.0) + 20.0);
    assert!(last(&r, "Motor", "winding resistance") > 0.5);
}

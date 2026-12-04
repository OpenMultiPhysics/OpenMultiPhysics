//! Heat examples of the circuit library: the NTC inrush limiter (`el_ntc_inrush`) and the DC motor with a thermal
//! winding model (`el_dc_motor_thermal`), plus the model check of `el_heater_selfheating`. NTC: the temperature rises and
//! the resistance falls (negative coefficient, to below 70 % of the cold value, above 50 °C); the capacitor-input load
//! sees a switch-on current limited by the cold NTC to about 325 V / 10 Ω (above 25 A) and the hot one carries the load
//! current 325 V / (330 Ω + R_NTC) to 0.2 %. DC motor duty cycle: the winding heats under load (60 … 90 °C at 25 s),
//! cools in the light-load phase (below 50 °C at 40 s) and heats again (more than 20 K above at 59.9 s).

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

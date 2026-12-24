//! FOC speed control rejects an 8 N·m active load step (small dip, back to 1000 rpm) and reverses
//! to −1000 rpm, braking regeneratively (negative DC-link current) while the load drives the shaft.

use crate::common::*;

#[test]
fn pmsm_speed_control_load_step() {
    let p = demo_id("el_pmsm_load_step");
    let r = run(&p, 0);
    assert!(r.error.is_none(), "{:?}", r.error);
    let rpm = channel(&r, "Motor", "speed (rpm)");
    let te = channel(&r, "Motor", "electromagnetic torque");
    let idc = channel(&r, "Vdc", "current");
    let at = |t: f64| r.time.iter().position(|x| *x >= t).unwrap();
    assert_abs_below(rpm[at(0.55)], 1000.0, 2.0, "speed under load");
    assert_abs_below(te[at(0.55)], 8.0, 0.2, "torque under load");
    let dip = (at(0.3)..at(0.5)).map(|k| rpm[k]).fold(f64::INFINITY, f64::min);
    assert!(dip > 980.0 && dip < 1000.0, "speed dip {dip}");
    assert_abs_below(rpm[rpm.len() - 1] + 1000.0, 0.0, 5.0, "final speed [rpm]");
    assert!(idc[rpm.len() - 1] < 0.0, "reverse with an assisting load regenerates: DC current {}", idc[rpm.len() - 1]);
}

//! Induction motor with open-loop V/Hz control and a fan load: steady state at the synchronous speed minus
//! the slip, torque equal to the load torque k·ω².

mod common;
use common::*;

#[test]
fn induction_motor_vhz_startup() {
    let p = demo_id("el_induction_vhz");
    let r = run(&p, 0);
    let w = last(&r, "Motor", "speed");
    let w_sync = 2.0 * std::f64::consts::PI * 50.0 / 2.0;
    let slip = (w_sync - w) / w_sync;
    assert!(slip > 0.005 && slip < 0.06, "slip {slip}");
    let te = last(&r, "Motor", "electromagnetic torque");
    assert!(rel(te, 4.4e-4 * w * w) < 0.03, "torque {te}");
    // the voltage follows V/f up to the rated 400 V (326.6 V peak)
    assert!(rel(last(&r, "VHz", "voltage amplitude"), 400.0 * (2.0f64 / 3.0).sqrt()) < 1e-3);
    // energy balance: electrical input = mechanical output + copper loss
    let pe = last(&r, "Motor", "electrical power");
    let pm = last(&r, "Motor", "mechanical power");
    let pc = last(&r, "Motor", "copper loss");
    assert!(((pe - pm - pc) / pe).abs() < 0.03, "{pe} {pm} {pc}");
}

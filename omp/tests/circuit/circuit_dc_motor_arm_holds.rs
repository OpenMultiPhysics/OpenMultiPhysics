//! DC motor with speed / current control lifting a Chrono arm through a 20:1 gear: the arm angle follows
//! the integral of the speed reference and the motor holds the arm against gravity (T = m·g·(L/2)·cos θ / 20).

use crate::common::*;

#[test]
fn dc_motor_lifts_and_holds_an_arm() {
    let p = demo_id("el_dc_motor_arm");
    let r = run(&p, 0);
    let theta = last(&r, "ArmShaft", "angle");
    // speed reference 100 rpm at the motor = (100·π/30)/20 = 0.5236 rad/s at the arm for ≈ 0.6 s (ramps included)
    let theta_ref = (100.0 * std::f64::consts::PI / 30.0 / 20.0) * 0.6;
    assert!((theta - theta_ref).abs() < 0.03, "arm angle {theta} vs integral {theta_ref:.4} rad");
    assert!(last(&r, "ArmShaft", "speed").abs() < 1e-3);
    let hold = last(&r, "Motor", "electromagnetic torque");
    let expected = 2.0 * 9.81 * 0.25 * theta.cos() / 20.0;
    assert_rel_below(hold, expected, 0.03, "hold torque");
    // the motor speed is 20 times the arm speed during the lift
    let wm = channel(&r, "Motor", "speed");
    let wa = channel(&r, "ArmShaft", "speed");
    let k = r.time.iter().position(|t| *t >= 0.5).unwrap();
    assert_rel_below(wm[k], 20.0 * wa[k], 1e-3, "motor speed vs 20 x arm speed");
    assert_rel_below(wm[k], 100.0 * std::f64::consts::PI / 30.0, 0.03, "speed");
}

//! PMSM with field-oriented speed control driving a Chrono flywheel: the speed reaches the reference
//! (1500 rpm), the Chrono shaft and the motor model agree, the current limit holds and the torque at
//! steady state is zero (no load, no friction).

mod common;
use common::*;

#[test]
fn pmsm_foc_drives_a_flywheel() {
    let p = demo_id("el_pmsm_foc");
    let r = run(&p, 0);
    let rpm = last(&r, "MotorShaft", "speed (rpm)");
    assert!(rel(rpm, 1500.0) < 0.005, "speed {rpm} rpm");
    // co-simulation: the flywheel turns with the shaft and the motor rotor
    let wz = last(&r, "Flywheel", "angular velocity z");
    assert!(rel(wz, last(&r, "MotorShaft", "speed")) < 1e-4);
    assert!(rel(last(&r, "Motor", "speed"), last(&r, "MotorShaft", "speed")) < 1e-3);
    // current limit (12 A amplitude) and a zero steady-state torque
    let imax = channel(&r, "Motor", "current amplitude").iter().cloned().fold(0.0, f64::max);
    assert!(imax < 12.5, "current amplitude {imax}");
    assert!(last(&r, "Motor", "electromagnetic torque").abs() < 0.5);
    // the flywheel energy ½·J·ω² = kinetic energy of the body plus the shaft inertia (≥ the flywheel part)
    let w = last(&r, "Flywheel", "angular velocity z");
    let j_fw = 0.5 * 7800.0 * std::f64::consts::PI * 0.1f64.powi(2) * 0.04 * 0.1f64.powi(2);
    assert!(rel(last(&r, "Flywheel", "kinetic energy"), 0.5 * j_fw * w * w) < 0.02);
}

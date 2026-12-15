//! Closed-loop solenoid plunger position regulation using `el_solenoid.sense` (`el_solenoid_position_control`).
//!
//! Physics: `Solenoid.sense` emits plunger position x [m] into `PID.meas` (`ctl_pid_gs`), which commands
//! `Supply | dc` through `DriveAct` (`ctl_actuator`) to regulate x -> 2.0 mm against a 1000 N/m return spring.
//! At steady state (x = 2.0 mm, gap g = 3.5 mm), electromagnetic force balances the spring (F_em = 2.0 N).

use crate::common::*;

#[test]
fn solenoid_sense_drives_closed_loop_position_regulation() {
    let p = demo_id("el_solenoid_position_control");
    let r = run(&p, 0);

    let x_end = last(&r, "Solenoid", "position");
    let v_end = last(&r, "Solenoid", "velocity");
    let f_end = last(&r, "Solenoid", "force");
    let i_end = last(&r, "Solenoid", "current");
    let u_end = last(&r, "Supply", "voltage");

    // Plunger settles cleanly to 2.0 mm setpoint (within 2 %) with negligible residual speed.
    assert_rel_close(x_end, 2.0e-3, 0.02, "solenoid closed-loop plunger position");
    assert!(v_end.abs() < 0.02, "plunger should settle near rest, got v = {v_end:.4} m/s");
    // Electromagnetic pull balances k_spring * x_end = 1000 * 0.002 = 2.0 N.
    assert_rel_close(f_end, 1000.0 * x_end, 0.02, "steady-state force balances return spring");
    // Ohm's law at steady state: V = R * I with R = 4 Ohm, I ~ 1.1 A.
    assert!(i_end > 0.8 && i_end < 1.6, "steady-state current out of expected range: {i_end:.3} A");
    assert_rel_close(u_end, 4.0 * i_end, 0.02, "steady-state coil voltage V = R * I");
}

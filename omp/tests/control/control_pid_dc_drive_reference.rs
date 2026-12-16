//! PID Controller driving the reference of a DC Drive Controller (`ctl_pid` -> `el_dc_ctrl | ref`): the reference input is in rpm, the
//! measured flywheel speed in rad/s. The drive's cascaded speed / current PI has no steady-state error, so the shaft turns at
//! the speed its reference asks for, w = ref * 2 pi/60. A proportional outer controller ref [rpm] = K_p (r - w) with K_p = 20 rpm per
//! rad/s and r = 200 rad/s therefore settles where w * 60/(2 pi) = K_p (r - w):
//!   w = K_p r/(K_p + 60/(2 pi)) = 135.4 rad/s (1293 rpm).
//! Taking the reference in rad/s instead of rpm would give K_p r/(K_p + 1) = 190.5 rad/s, so the test distinguishes the units. The
//! drive channel 'speed reference' is in rad/s and equals the speed at rest, and the controller output is the reference in rpm. The
//! final values are averaged over the last 0.5 s (the loop time constant is below 0.3 s, so 3 s is more than 10 time constants);
//! tolerance 1 % (the drive tracks its reference to its own estimation accuracy, the P law has no further error).

use crate::common::*;

fn num_of(p: &Project, comp: &str, key: &str) -> f64 {
    match p.components.iter().find(|c| c.name == comp).unwrap_or_else(|| panic!("no component {comp}")).params.get(key)
    {
        Some(Value::Num(v)) => *v,
        other => panic!("{comp}.{key} = {other:?}"),
    }
}

fn mean_tail(t: &[f64], y: &[f64], from: f64) -> f64 {
    let v: Vec<f64> = t.iter().zip(y).filter(|(ti, _)| **ti >= from).map(|(_, y)| *y).collect();
    v.iter().sum::<f64>() / v.len() as f64
}

#[test]
fn speed_p_controller_on_the_dc_drive_reference_settles_at_the_rpm_balance() {
    let p = demo_id("ctl_pid_dc_drive_speed_reference");
    let kp = num_of(&p, "SpeedP", "kp");
    let r_set = match p.components.iter().find(|c| c.name == "SpeedP").unwrap().params.get("sp") {
        Some(Value::Func(FnSpec::Const { v })) => *v,
        other => panic!("sp = {other:?}"),
    };
    let rpm = 60.0 / (2.0 * std::f64::consts::PI);
    let w_ss = kp * r_set / (kp + rpm);
    let w_wrong_units = kp * r_set / (kp + 1.0);
    assert!((w_ss - 135.4).abs() < 0.1 && (w_wrong_units - 190.5).abs() < 0.1, "example constants changed");
    let r = run(&p, 0);
    let t = r.time.clone();
    assert!(t[t.len() - 1] >= 2.9);
    let tail = t[t.len() - 1] - 0.5;
    let w = mean_tail(&t, &channel(&r, "Flywheel", "speed"), tail);
    assert_rel_close(w, w_ss, 0.01, "settled flywheel speed");
    assert!((w - w_wrong_units).abs() > 20.0, "speed matches the wrong-units value");
    let w_ref = mean_tail(&t, &channel(&r, "DriveCtrl", "speed reference"), tail);
    assert_rel_close(w_ref, w, 0.01, "drive speed reference [rad/s] equals the speed");
    let out_rpm = mean_tail(&t, &channel(&r, "SpeedP", "output"), tail);
    assert_rel_close(out_rpm, w * rpm, 0.01, "PID output is the reference in rpm");
    assert_rel_close(out_rpm, kp * (r_set - w), 0.01, "P law");
    // the speed approaches the balance without a large overshoot (the P loop around the drive's speed loop overshoots by at most 10 %)
    let ws = channel(&r, "Flywheel", "speed");
    let peak = ws.iter().cloned().fold(f64::MIN, f64::max);
    assert!(peak < w_ss * 1.10, "overshoot to {peak} rad/s");
}

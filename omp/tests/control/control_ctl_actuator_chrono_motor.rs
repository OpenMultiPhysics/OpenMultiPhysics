//! Sensor -> gain -> actuator signal loop on a mechanical target: a Signal Sensor reads the speed of a flywheel (scale -1), a Signal
//! Gain forms K (r - w) = K u + K r, and a Signal Actuator writes it to a Torque Source on the shaft. Plant J w' = T - b w with
//! J = 1 kg m^2, b = 0.5 N m s/rad, K = 4 N m s/rad, r = 10 rad/s, so the closed loop is J w' = K (r - w) - b w:
//!   w(t) = w_ss (1 - exp(-t/tau)),  w_ss = K r/(K + b) = 8.889 rad/s,  tau = J/(K + b) = 0.2222 s,  torque -> b w_ss = 4.444 N m.
//! All constants are read from the example. The loop samples the speed once per 1 ms step and holds the torque over the step, a
//! delay of one step in a loop of bandwidth (K + b)/J = 4.5 1/s, which moves the response by about w'(0) dt = 40 rad/s^2 * 1 ms =
//! 0.04 rad/s (0.45 % of w_ss): the trajectory tolerance is 1 % of w_ss, the final value (a fixed point of the sampled loop, so free
//! of the delay) 0.3 %. The first gain output is K r = 40 N m (the sensor reads w = 0), the actuator command equals the gain output
//! of the same sample, and the measured torque equals b w_ss at rest of the transient.

use crate::common::*;

fn num_of(p: &Project, comp: &str, key: &str) -> f64 {
    match p.components.iter().find(|c| c.name == comp).unwrap_or_else(|| panic!("no component {comp}")).params.get(key)
    {
        Some(Value::Num(v)) => *v,
        other => panic!("{comp}.{key} = {other:?}"),
    }
}

#[test]
fn sensor_gain_actuator_loop_closes_a_speed_loop_on_a_torque_source() {
    let p = demo_id("ctl_signal_loop_shaft_speed");
    let (j, b, k) = (num_of(&p, "Wheel", "inertia"), num_of(&p, "Drag", "c"), num_of(&p, "Gain", "gain"));
    let r_set = num_of(&p, "Gain", "bias") / k;
    let (w_ss, tau) = (k * r_set / (k + b), j / (k + b));
    assert!((w_ss - 8.889).abs() < 1e-3 && (tau - 0.2222).abs() < 1e-4, "example constants changed: {w_ss} {tau}");
    let r = run(&p, 0);
    let t = r.time.clone();
    let w = channel(&r, "Wheel", "speed");
    let mut worst = 0.0_f64;
    for i in 0..t.len() {
        worst = worst.max((w[i] - w_ss * (1.0 - (-t[i] / tau).exp())).abs());
    }
    assert!(
        worst < 0.01 * w_ss,
        "worst deviation from the first-order response {worst} rad/s (1 % of w_ss = {})",
        0.01 * w_ss
    );
    assert_rel_close(*w.last().unwrap(), w_ss, 0.003, "final speed");
    assert!(t[t.len() - 1] > 8.0 * tau, "run too short to settle");

    let gain = channel(&r, "Gain", "out");
    let cmd = channel(&r, "TorqueCmd", "command");
    close(gain[0], k * r_set, 1e-9, "first gain output = K r (the sensor reads zero speed)");
    for i in 0..t.len() {
        close(cmd[i], gain[i], 1e-9, &format!("actuator command at t = {}", t[i]));
    }
    assert_rel_close(*gain.last().unwrap(), b * w_ss, 0.01, "settled loop torque");
    let torque = channel(&r, "Drive", "motor torque");
    assert_rel_close(torque.last().unwrap().abs(), b * w_ss, 0.01, "torque delivered by the torque source");
    // the loop is monotone: the speed rises and the torque falls
    assert!(w.windows(2).all(|x| x[1] >= x[0] - 1e-9), "speed not monotone");
    assert!(gain.windows(2).all(|x| x[1] <= x[0] + 1e-9), "loop torque not monotone");
}

//! Sensor -> gain -> actuator signal loop on an electrical source: a Signal Sensor reads the voltage of an RC node (scale -1), a
//! Signal Gain forms I = K (r - v) and a Signal Actuator writes it to a Current Source. Plant C v' = I - v/R with R = 100 ohm,
//! C = 100 uF, K = 50 mS and r = 6 V (all read from the example), so the closed loop is
//!   v_ss = K R r/(1 + K R) = 5 V,  I_ss = v_ss/R = 50 mA,  tau = C/(K + 1/R) = 1.667 ms.
//! The steady state is the fixed point of the sampled loop and independent of the one-step delay and of the circuit integrator, so
//! it is checked tightly (0.2 %); the time constant is checked through the 63.2 % rise time with 0.3 ms (18 % of tau, covering the
//! 50 us hold and the circuit integrator); the trajectory is compared with the sampled-data recursion v(k+1) = a v(k) +
//! K R (r - v(k)) (1 - a), a = exp(-dt/(R C)) to 6 % of v_ss (the recursion holds the current over a step, the circuit solver
//! integrates inside the step with its own order, and the alignment of the recorded sample with the step is uncertain by one
//! step, v'(0) dt = 3 % of v_ss; the check still excludes a wrong gain, sign or time constant).

use crate::common::*;

fn num_of(p: &Project, comp: &str, key: &str) -> f64 {
    match p.components.iter().find(|c| c.name == comp).unwrap_or_else(|| panic!("no component {comp}")).params.get(key)
    {
        Some(Value::Num(v)) => *v,
        other => panic!("{comp}.{key} = {other:?}"),
    }
}

#[test]
fn sensor_gain_actuator_loop_regulates_an_rc_node_through_a_current_source() {
    let p = demo_id("ctl_signal_loop_rc_current");
    let (rr, cc, k) = (num_of(&p, "R", "r"), num_of(&p, "C", "c"), num_of(&p, "Gain", "gain"));
    let r_set = num_of(&p, "Gain", "bias") / k;
    let (v_ss, tau) = (k * rr * r_set / (1.0 + k * rr), cc / (k + 1.0 / rr));
    assert!((v_ss - 5.0).abs() < 1e-9 && (tau - 1.667e-3).abs() < 1e-5, "example constants changed: {v_ss} {tau}");
    let dt = p.study.dt;
    let r = run(&p, 0);
    let t = r.time.clone();
    let v = channel(&r, "R", "voltage");
    assert!(t[t.len() - 1] > 8.0 * tau, "run too short to settle");
    // steady state
    assert_rel_close(*v.last().unwrap(), v_ss, 0.002, "final node voltage");
    assert_rel_close(last(&r, "Isrc", "current"), v_ss / rr, 0.005, "final source current");
    assert_rel_close(last(&r, "CurrentCmd", "command"), v_ss / rr, 0.005, "final actuator command");
    // 63.2 % rise time
    let level = v_ss * (1.0 - (-1.0_f64).exp());
    let i63 = v.iter().position(|&x| x >= level).expect("the node never reaches 63 % of v_ss");
    let t63 = t[i63 - 1] + (t[i63] - t[i63 - 1]) * (level - v[i63 - 1]) / (v[i63] - v[i63 - 1]);
    close(t63, tau, 0.3e-3, "63 % rise time");
    // sampled-data recursion
    let a = (-dt / (rr * cc)).exp();
    let mut vm = 0.0;
    let mut worst = 0.0_f64;
    for i in 0..t.len() {
        worst = worst.max((v[i] - vm).abs());
        vm = a * vm + k * rr * (r_set - vm) * (1.0 - a);
    }
    assert!(worst < 0.06 * v_ss, "worst deviation from the sampled recursion {worst} V");
    // the current follows the gain law of the same loop: the source never exceeds K r and falls as the node charges
    let i_src = channel(&r, "Isrc", "current");
    assert!(i_src.iter().all(|&x| x <= k * r_set + 1e-9 && x >= -1e-9), "source current outside [0, K r]");
    assert!(v.windows(2).all(|w| w[1] >= w[0] - 1e-9), "node voltage not monotone");
}

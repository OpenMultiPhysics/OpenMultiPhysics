//! PID Controller (P only) driving a torque source on a first-order plant: an inertia J = 2 kg·m² with viscous drag
//! b = 4 N·m·s/rad, T = K_p·e with K_p = 20, speed reference r = 10 rad/s. Closed loop J·ω' = K_p·(r − ω) − b·ω:
//! ω(t) = ω_ss·(1 − e^(−t/τ)) with ω_ss = K_p·r/(b + K_p) = 8.333 rad/s and τ = J/(b + K_p) = 0.0833 s, i.e. a
//! steady-state error r/(1 + K_p/b) = 1.667 rad/s and a drive torque K_p·e = b·ω_ss. Tolerances: 1 % of ω_ss on the
//! largest deviation from the first-order response over the run (controller sampling at dt = 1 ms, τ = 83 ms),
//! 0.1 % on the signed steady-state values.

use crate::common::*;

#[test]
fn p_only_speed_control_has_the_closed_form_steady_state_error() {
    let (j, bd, r, kp) = (2.0, 4.0, 10.0, 20.0);
    let res = run(&pid_shaft_plant(j, bd, r, kp, 0.0, 1000.0), 0);
    let w = channel(&res, "Wheel", "speed");
    // closed loop J·ω' = K_p·(r − ω) − b·ω
    let (w_ss, tau) = (kp * r / (bd + kp), j / (bd + kp));
    let mut worst: f64 = 0.0;
    for (k, t) in res.time.iter().enumerate() {
        worst = worst.max((w[k] - w_ss * (1.0 - (-t / tau).exp())).abs());
    }
    assert!(worst < 0.01 * w_ss, "largest deviation from the first-order response {worst} rad/s");
    // steady-state error r/(1 + K·G0), G0 = 1/b
    let e = last(&res, "Cruise", "error");
    assert!(rel(e, r / (1.0 + kp / bd)) < 1e-3, "error {e} rad/s");
    assert!(rel(last(&res, "Wheel", "speed"), w_ss) < 1e-3);
    let tq = last(&res, "Drive", "motor torque");
    assert!(tq > 0.0 && rel(tq, kp * e) < 1e-3, "signed torque {tq} N·m vs +{} N·m", kp * e);
}

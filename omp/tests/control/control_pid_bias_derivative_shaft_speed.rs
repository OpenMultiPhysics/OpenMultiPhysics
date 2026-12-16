//! PID Controller with output bias and derivative action on a Chrono shaft (torque source on an inertia with viscous drag):
//! u = bias + K_p·(r − ω) − K_d·dω/dt, J·dω/dt = u − b·ω. The derivative acts on the measurement, so it adds apparent
//! inertia: (J + K_d)·ω' = K_p·r + bias − (K_p + b)·ω, giving
//! ω(t) = ω_ss·(1 − exp(−t/τ)), ω_ss = (K_p·r + bias)/(K_p + b), τ = (J + K_d)/(K_p + b).
//! Parameters: J = 1 kg·m², b = 0.5 N·m·s, r = 10 rad/s, K_p = 2, K_d = 0.5, bias = 1 N·m: ω_ss = 21/2.5 = 8.4 rad/s,
//! τ = 1.5/2.5 = 0.6 s (without the derivative τ would be 0.4 s, 1.1 rad/s apart at t = 0.3 s; a wrong sign would give
//! (J − K_d) and a faster response). Run for 3 s = 5 τ at dt = 1 ms.
//! Tolerance: 0.5 % of ω_ss on the largest deviation over the run; 0.01 N·m on the control law
//! at the end of the run, with ω' taken from the closed form (the measured ω enters the proportional term). The derivative is a backward difference over the previous
//! sample interval, so it acts one step late: the discrete loop has the delayed feedback factor −K_d/J = −0.5 per step,
//! which decays within a few steps (an inertia smaller than K_d would be unstable at this sampling), and the closed
//! form is approached to O(dt/τ) = 0.2 %.

use crate::common::*;

#[test]
fn bias_and_derivative_action_follow_the_closed_form() {
    let (j, bd, r, kp, kd, bias) = (1.0, 0.5, 10.0, 2.0, 0.5, 1.0);
    let mut p = pid_shaft_plant(j, bd, r, kp, 0.0, 100.0);
    set_attr(&mut p, "ctl_pid", "kd", n(kd));
    set_attr(&mut p, "ctl_pid", "bias", n(bias));
    let res = run(&p, 0);
    let w = channel(&res, "Wheel", "speed");
    let (w_ss, tau) = ((kp * r + bias) / (kp + bd), (j + kd) / (kp + bd));
    let mut worst: f64 = 0.0;
    for (k, t) in res.time.iter().enumerate() {
        worst = worst.max((w[k] - w_ss * (1.0 - (-t / tau).exp())).abs());
    }
    assert!(
        worst < 0.005 * w_ss,
        "largest deviation from the closed form {worst} rad/s (ω_ss = {w_ss} rad/s, τ = {tau} s)"
    );
    // the derivative really slows the response: at t = 0.3 s the speed is that of τ = 0.6 s, not of τ = 0.4 s
    let k3 = res.time.iter().position(|t| *t >= 0.3 - 1e-9).unwrap();
    let w_no_kd = w_ss * (1.0 - (-0.3 / (j / (kp + bd))).exp());
    assert!(
        (w[k3] - w_no_kd).abs() > 0.5,
        "speed at 0.3 s {} rad/s is that of the loop without derivative action ({w_no_kd} rad/s)",
        w[k3]
    );
    // the control law at the end of the run: u = bias + K_p·(r − ω) − K_d·ω', ω' = ω_ss·exp(−t/τ)/τ from the closed form
    let w_end = w[w.len() - 1];
    let t_end = res.time[res.time.len() - 1];
    let w_dot = w_ss * (-t_end / tau).exp() / tau;
    let u_ref = bias + kp * (r - w_end) - kd * w_dot;
    let u = last(&res, "Cruise", "output");
    assert!((u - u_ref).abs() < 0.01, "output {u} N·m vs bias + K_p·e − K_d·ω' = {u_ref} N·m");
}

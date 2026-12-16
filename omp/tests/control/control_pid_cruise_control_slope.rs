//! Example `ctl_cruise_control` (ctl_pid → Linear Actuator in force mode on a 3° slope, drag c·v, grade step to 6° at
//! 60 s; m = 1500 kg, c = 15 N·s/m, K_p = 800, K_i = 80, r = 25 m/s, force limit 3 kN), checked against its closed form.
//! Case 0 (PI): F = m·g·sin θ + c·v with zero speed error, before (F = m·g·sin 3° + c·r) and after the step
//! (+ m·g·(sin 6° − sin 3°)); saturation at the 3 kN force limit at the start with a held integrator (anti-windup, the
//! speed does not overshoot); the dip after the grade step is ΔF/(m·(p1 − p2))·(e^(p1·t*) − e^(p2·t*)) with the poles
//! p1,2 of m·s² + (c + K_p)·s + K_i = 0 and t* = ln(p2/p1)/(p1 − p2). Case 1 (P only): the offset
//! v = (K_p·r − F_grade)/(K_p + c) before and after the step. Tolerances: 0.01 m/s on the PI speed, 0.5 % on the
//! forces, 0.03 m/s on the dip, 0.1 % on the P-only speed (steady state).

use crate::common::*;

#[test]
fn cruise_control_matches_slope_drag_balance_and_the_p_only_offset() {
    let p = demo_id("ctl_cruise_control");
    let (m, g, c, kp, r) = (1500.0, 9.81, 15.0, 800.0, 25.0);
    let th = 3.0_f64.to_radians();
    let f_slope = m * g * th.sin();
    let f_step = m * g * (6.0_f64.to_radians().sin() - th.sin());
    // case 0: PI
    let pi = run(&p, 0);
    let v = channel(&pi, "Drive", "speed");
    let f = channel(&pi, "Drive", "force");
    let k0 = index_at_time(&pi.time, 59.9);
    assert!((v[k0] - r).abs() < 0.01, "speed before the step {} m/s", v[k0]);
    assert!((last(&pi, "Drive", "speed") - r).abs() < 0.01, "speed at the end {} m/s", last(&pi, "Drive", "speed"));
    assert!(rel(f[k0], f_slope + c * r) < 5e-3, "force before the step {} N vs {}", f[k0], f_slope + c * r);
    assert!(
        rel(last(&pi, "Drive", "force"), f_slope + f_step + c * r) < 5e-3,
        "force at the end {} N",
        last(&pi, "Drive", "force")
    );
    // saturation from rest: the force sits at the 3 kN limit, the integrator is held at zero and the speed does not overshoot
    let out = channel(&pi, "CruisePID", "output");
    let integ = channel(&pi, "CruisePID", "integral term");
    let k10 = index_at_time(&pi.time, 10.0);
    assert!((out[k10] - 3000.0).abs() < 1e-9, "output {} N", out[k10]);
    assert!(integ[k10].abs() < 1e-9, "integral term {} N while saturated", integ[k10]);
    assert!(out.iter().all(|x| *x >= -1e-9 && *x <= 3000.0 + 1e-9));
    let peak = v[..k0].iter().cloned().fold(f64::MIN, f64::max);
    assert!(peak < r + 0.05, "peak speed {peak} m/s before the step");
    // dip after the grade step: ΔF/(m·(p2 − p1))·(e^(p1·t*) − e^(p2·t*)), poles of m·s² + (c + K_p)·s + K_i = 0
    let (ki, b2) = (80.0, c + kp);
    let disc = (b2 * b2 - 4.0 * m * ki).sqrt();
    let (p1, p2) = ((-b2 + disc) / (2.0 * m), (-b2 - disc) / (2.0 * m));
    let ts = (p2 / p1).ln() / (p1 - p2);
    let dip = f_step / (m * (p1 - p2)) * ((p1 * ts).exp() - (p2 * ts).exp());
    let v_min = v[index_at_time(&pi.time, 60.0)..].iter().cloned().fold(f64::MAX, f64::min);
    assert!(((r - v_min) - dip).abs() < 0.03, "dip {} m/s vs {dip}", r - v_min);
    // case 1: P only, v = (K_p·r − F_grade)/(K_p + c) before and after the step
    let po = run(&p, 1);
    let vp = channel(&po, "Drive", "speed");
    let kp0 = index_at_time(&po.time, 59.9);
    let v_before = (kp * r - f_slope) / (kp + c);
    let v_after = (kp * r - f_slope - f_step) / (kp + c);
    assert!(rel(vp[kp0], v_before) < 1e-3, "P-only speed before the step {} m/s vs {v_before}", vp[kp0]);
    assert!(
        rel(last(&po, "Drive", "speed"), v_after) < 1e-3,
        "P-only speed at the end {} m/s vs {v_after}",
        last(&po, "Drive", "speed")
    );
    assert!(rel(last(&po, "Drive", "force"), f_slope + f_step + c * v_after) < 5e-3);
}

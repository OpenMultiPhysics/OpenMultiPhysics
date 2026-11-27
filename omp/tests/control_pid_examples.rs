//! The two PID examples of the new control targets, checked against their closed forms.
//!
//! `ctl_pump_flow_cooling` (ctl_pid → Speed Motor → shaft-driven pump): steady state of the coolant ring,
//! T_plate = T_amb + Q/UA + Q/(ṁ·c_p) + Q/G with the pump losses added to the heat the radiator rejects; at 2 kW
//! the 65 °C set-point fixes the pump speed (≈ 205.1 rad/s), at 0.6 kW the pump idles at its minimum speed (the
//! output sits at the limit, the integral term stays at zero) and the plate settles on its open-loop temperature.
//!
//! `ctl_cruise_control` (ctl_pid → Linear Actuator in force mode on a 3° slope, drag c·v, grade step at 60 s):
//! F = m·g·sin θ + c·v with integral action (zero error), the P-only offset v = (K_p·r − F_grade)/(K_p + c),
//! saturation at the force limit at the start with a held integrator (anti-windup, no overshoot).

mod common;
use common::*;

/// Plate temperature [K] of the pump example in steady state at module loss `q` [W] and pump speed `w` [rad/s].
fn plate_temp(q: f64, w: f64) -> f64 {
    // ṁ·c_p per rad/s: 5 L/min at 300 rad/s, ρ = 1070 kg/m³, c_p = 3300 J/(kg·K); UA of the radiator, 1/R of the
    // plate-to-coolant path, ambient air; pump losses (20 W at 300 rad/s, cubic in the speed) heat the coolant
    let (k, ua, g, t_amb) = (5.0 / 60000.0 * 1070.0 * 3300.0 / 300.0, 250.0, 1.0 / 0.006, 308.15);
    let q_all = q + 20.0 * (w / 300.0).powi(3);
    t_amb + q_all / ua + q_all / (k * w) + q / g
}

/// Pump speed [rad/s] that holds the plate at `t_sp` [K] at module loss `q` [W] (bisection, the temperature falls with the speed).
fn pump_speed_for(q: f64, t_sp: f64) -> f64 {
    let (mut lo, mut hi) = (20.0, 400.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if plate_temp(q, mid) > t_sp {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn index_at(t: &[f64], t0: f64) -> usize {
    t.iter().position(|x| *x >= t0).unwrap()
}

#[test]
fn pump_speed_control_holds_the_plate_with_the_energy_balance_speed() {
    let res = run(&demo_id("ctl_pump_flow_cooling"), 0);
    let t_sp = 338.15;
    let w_ss = pump_speed_for(2000.0, t_sp);
    // end of the run: set-point held, pump speed and flow rate from the energy balance of the ring
    assert!((last(&res, "ColdPlate", "temperature") - t_sp).abs() < 0.02, "plate {} K", last(&res, "ColdPlate", "temperature"));
    let w = last(&res, "PlatePID", "output");
    assert!(rel(w, w_ss) < 5e-3, "pump speed {w} rad/s vs {w_ss}");
    assert!(rel(last(&res, "Pump", "flow rate"), 5.0 * w_ss / 300.0) < 5e-3, "flow {} L/min", last(&res, "Pump", "flow rate"));
    assert!(rel(last(&res, "PumpShaft", "speed"), w_ss) < 5e-3, "shaft speed {} rad/s", last(&res, "PumpShaft", "speed"));
    // the radiator rejects Q plus the pump losses: T_rad = T_amb + (Q + P_pump)/UA
    let t_rad = 308.15 + (2000.0 + 20.0 * (w_ss / 300.0).powi(3)) / 250.0;
    assert!((last(&res, "Radiator", "temperature") - t_rad).abs() < 0.1, "radiator {} K vs {t_rad}", last(&res, "Radiator", "temperature"));
    // light load: 0.6 kW would need 25 rad/s, below the 60 rad/s minimum: the pump idles, the plate sits at its open-loop temperature,
    // the output is at the limit and the integral term is held at zero
    let t = &res.time;
    let k = index_at(t, 1190.0);
    let temp = channel(&res, "ColdPlate", "temperature");
    let t_idle = plate_temp(600.0, 60.0);
    assert!((temp[k] - t_idle).abs() < 0.05, "idle plate {} K vs {t_idle}", temp[k]);
    assert!(pump_speed_for(600.0, t_sp) < 60.0);
    let out = channel(&res, "PlatePID", "output");
    let integ = channel(&res, "PlatePID", "integral term");
    assert!((out[k] - 60.0).abs() < 1e-9, "output {} rad/s", out[k]);
    assert!(integ[..=k].iter().all(|x| x.abs() < 1e-9), "the integrator must not wind up while the output is at the limit");
    // limits hold all the time; the load step overshoots by a few kelvin only (without anti-windup: 89 °C)
    assert!(out.iter().all(|x| *x >= 60.0 - 1e-9 && *x <= 300.0 + 1e-9));
    let peak = temp.iter().cloned().fold(f64::MIN, f64::max);
    assert!(peak < t_sp + 5.0, "peak {peak} K");
}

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
    let k0 = index_at(&pi.time, 59.9);
    assert!((v[k0] - r).abs() < 0.01, "speed before the step {} m/s", v[k0]);
    assert!((last(&pi, "Drive", "speed") - r).abs() < 0.01, "speed at the end {} m/s", last(&pi, "Drive", "speed"));
    assert!(rel(f[k0], f_slope + c * r) < 5e-3, "force before the step {} N vs {}", f[k0], f_slope + c * r);
    assert!(rel(last(&pi, "Drive", "force"), f_slope + f_step + c * r) < 5e-3, "force at the end {} N", last(&pi, "Drive", "force"));
    // saturation from rest: the force sits at the 3 kN limit, the integrator is held at zero and the speed does not overshoot
    let out = channel(&pi, "CruisePID", "output");
    let integ = channel(&pi, "CruisePID", "integral term");
    let k10 = index_at(&pi.time, 10.0);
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
    let v_min = v[index_at(&pi.time, 60.0)..].iter().cloned().fold(f64::MAX, f64::min);
    assert!(((r - v_min) - dip).abs() < 0.03, "dip {} m/s vs {dip}", r - v_min);
    // case 1: P only, v = (K_p·r − F_grade)/(K_p + c) before and after the step
    let po = run(&p, 1);
    let vp = channel(&po, "Drive", "speed");
    let kp0 = index_at(&po.time, 59.9);
    let v_before = (kp * r - f_slope) / (kp + c);
    let v_after = (kp * r - f_slope - f_step) / (kp + c);
    assert!(rel(vp[kp0], v_before) < 1e-3, "P-only speed before the step {} m/s vs {v_before}", vp[kp0]);
    assert!(rel(last(&po, "Drive", "speed"), v_after) < 1e-3, "P-only speed at the end {} m/s vs {v_after}", last(&po, "Drive", "speed"));
    assert!(rel(last(&po, "Drive", "force"), f_slope + f_step + c * v_after) < 5e-3);
}

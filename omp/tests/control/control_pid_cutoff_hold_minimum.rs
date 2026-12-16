//! PID Controller with "Below the output minimum" = Hold minimum (the default of ctl_pid; attribute below_min, channel
//! "enabled"): the controller never switches the machine off.
//!
//! Plant A (reverse action, cooling): a thermal mass C = 2000 J/K with a constant load Q = 20 W is cooled by a
//! Convection to a fluid at T_f = 293.15 K, driven by the PID through its film coefficient h (fan speed, A = 1 m²):
//!   C·dT/dt = Q − h·A·(T − T_f).
//! The controller is P-only (plus a small K_i = 0.05 here): demand v = K_p·(T − T_sp) with T_sp = 300 K,
//! K_p = 5 (W/K)/K, limits h ∈ [10, 100]. At the minimum h = 10 the plant settles at T_inf = T_f + Q/h = 295.15 K, i.e.
//! 4.85 K below the set-point: the minimum over-delivers (the load needs only a duty of Q/(h·A·(T − T_f)) ≈ 0.28).
//! The output stays at h = 10 and T settles at T_inf, with the integral frozen by the anti-windup (the error is
//! negative while the output sits at its minimum) and `enabled` stays 1; saved models behave as before.
//!
//! Tolerances: the controller samples once per step (dt = 0.25 s) and the thermal network is backward Euler; the
//! temperature settles to T_inf within 0.01 K after 3000 s (τ = C/(h·A) = 200 s), the frozen integral is constant to
//! 1e-9 over the late window.

use crate::common::pid_cutoff::*;
use crate::common::*;

fn spread(x: &[f64]) -> f64 {
    x.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - x.iter().cloned().fold(f64::INFINITY, f64::min)
}

#[test]
fn hold_minimum_keeps_running_and_overcools_to_the_analytic_temperature() {
    // the default 'Hold minimum': saved models behave as before
    let res = run(
        &plant_a(&Cfg { ki: 0.05, cut: false, m_off: 0.0, min_off: 0.0, min_on: 0.0, t0: 305.0, t_end: 3000.0 }),
        0,
    );
    let t = last(&res, "Mass", "temperature");
    assert!((t - T_INF).abs() < 0.01, "temperature {t} K vs T_inf = {T_INF} K (the set-point is {TSP} K)");
    let u = channel(&res, "FanPID", "output");
    assert!(u.iter().all(|x| *x >= U_MIN - 1e-9), "the output never drops below the minimum");
    assert!((u[u.len() - 1] - U_MIN).abs() < 1e-9, "output {}", u[u.len() - 1]);
    let en = channel(&res, "FanPID", "enabled");
    assert!(en.iter().all(|x| *x == 1.0), "enabled stays 1 with 'Hold minimum'");
    // anti-windup: the error is negative while the output sits at its minimum, so the integral is frozen (and bounded)
    let integ = channel(&res, "FanPID", "integral term");
    let tail: Vec<f64> = res.time.iter().zip(&integ).filter(|(t, _)| **t > 1500.0).map(|(_, x)| *x).collect();
    assert!(spread(&tail) < 1e-9, "integral drifts by {} while the output is at its minimum", spread(&tail));
    assert!(
        integ.iter().all(|x| *x >= 0.0 && *x < 20.0),
        "integral between {} and {}",
        integ.iter().cloned().fold(f64::INFINITY, f64::min),
        integ.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
    );
}

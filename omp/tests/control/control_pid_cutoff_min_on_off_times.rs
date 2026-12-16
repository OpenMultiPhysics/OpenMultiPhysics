//! PID Controller with "Below the output minimum" = Switch off and minimum on / off times (ctl_pid attributes min_on,
//! min_off; channel "enabled"): the run and the stop are held for the minimum times.
//!
//! Plant A (reverse action, cooling): a thermal mass C = 2000 J/K with a constant load Q = 20 W is cooled by a
//! Convection to a fluid at T_f = 293.15 K, driven by the PID through its film coefficient h (fan speed, A = 1 m²):
//!   C·dT/dt = Q − h·A·(T − T_f).
//! The controller is P-only: demand v = K_p·(T − T_sp) with T_sp = 300 K, K_p = 5 (W/K)/K, limits h ∈ [10, 100]
//! (T_inf = T_f + Q/h_min = 295.15 K, τ = C/(h·A) = 200 s), switch-off margin m_off = 15, restart margin m_on = 0
//! (T_off = 299 K, T_on = 302 K): the relay alone would run 115 s and stop 300 s.
//! With min_on = 200 s the run is held 200 s, with min_off = 450 s the stop is held 450 s: the temperature then ends the
//! stop above T_on and the limit cycle follows from the fixed point T_s = T_inf + (T_s − T_inf)·e^(−200/200) + Q·450/C,
//! i.e. T_s − T_inf = 4.5/(1 − e^(−1)) = 7.119 K: T = 302.27 K at a restart and T_inf + 7.119·e^(−1) = 297.77 K at a stop.
//!
//! Tolerances: the controller samples once per step (dt = 0.25 s), so the states last exactly the minimum times to one
//! step; the restart output exceeds the minimum for a few tens of seconds (K_p·(T − 300) up to 11.3), which cools by
//! about 0.02 K more, so the cycle extremes are accepted to ±0.05 K.

use crate::common::pid_cutoff::*;
use crate::common::*;

#[test]
fn minimum_on_and_off_times_hold_the_state_and_shift_the_limit_cycle() {
    let (min_on, min_off) = (200.0, 450.0);
    let res = run(&plant_a(&Cfg { ki: 0.0, cut: true, m_off: 15.0, min_off, min_on, t0: 302.0, t_end: 4000.0 }), 0);
    let en = channel(&res, "FanPID", "enabled");
    let (on, off) = (durations(&en, true), durations(&en, false));
    assert!(on.len() >= 4 && off.len() >= 4, "{} on and {} off runs", on.len(), off.len());
    // the timers bind (the relay alone: 115 s on, 300 s off): the states last exactly the minimum times (to one step)
    for d in &on {
        assert!((d - min_on).abs() <= DT + 1e-9, "on time {d} s vs the minimum {min_on} s");
    }
    for d in &off {
        assert!((d - min_off).abs() <= DT + 1e-9, "off time {d} s vs the minimum {min_off} s");
    }
    // limit cycle of the fixed point: T_s − T_inf = Q·t_off/C/(1 − e^(−t_on/τ)); the restart output exceeds the minimum
    // for a few tens of seconds (K_p·(T − 300) up to 11.3), which cools by about 0.02 K more
    let ex = (-min_on / TAU).exp();
    let t_start = T_INF + Q * min_off / C / (1.0 - ex);
    let t_stop = T_INF + (t_start - T_INF) * ex;
    let temp = channel(&res, "Mass", "temperature");
    let late: Vec<f64> = res.time.iter().zip(&temp).filter(|(t, _)| **t > 1500.0).map(|(_, x)| *x).collect();
    let (lo, hi) =
        (late.iter().cloned().fold(f64::INFINITY, f64::min), late.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
    assert!((hi - t_start).abs() < 0.05, "restart temperature {hi} K vs {t_start} K");
    assert!((lo - t_stop).abs() < 0.05, "stop temperature {lo} K vs {t_stop} K");
}

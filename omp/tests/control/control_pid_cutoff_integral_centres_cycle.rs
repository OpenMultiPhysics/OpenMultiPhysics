//! PID Controller with "Below the output minimum" = Switch off and integral action (ctl_pid K_i > 0): the clamp
//! anti-windup acts against the switch-off level only (v < u_min − m_off).
//!
//! Plant A (reverse action, cooling): a thermal mass C = 2000 J/K with a constant load Q = 20 W is cooled by a
//! Convection to a fluid at T_f = 293.15 K, driven by the PID through its film coefficient h (fan speed, A = 1 m²):
//!   C·dT/dt = Q − h·A·(T − T_f).
//! The controller has K_p = 5 (W/K)/K, K_i = 0.02, T_sp = 300 K, limits h ∈ [10, 100], switch-off margin m_off = 15 and
//! restart margin m_on = 0. Inside the band the integral integrates in both directions, so in the limit cycle I returns
//! to the same value after a period and the error integrates to zero over a cycle: the mean temperature is the
//! set-point (a clamp at u_min would freeze I at its highest value and leave the mass below the set-point). With
//! v = K_p·e + I in [u_off, u_on] = [−5, 10] and |e| < 1.6 K, I = v − K_p·e stays within [−5 − 8, 10 + 8].
//!
//! Tolerances: the controller samples once per step (dt = 0.25 s); two later windows (each several cycles of about
//! 420 s) show the same extremes of T and I to 0.02 K, the mean temperature over whole cycles is the set-point to 0.02 K,
//! and no run is shorter than 100 s (the relay of the plant alone needs 115 s on / 300 s off).

use crate::common::pid_cutoff::*;
use crate::common::*;

#[test]
fn integral_action_centres_the_cycle_on_the_setpoint_and_stays_bounded() {
    let res = run(
        &plant_a(&Cfg { ki: 0.02, cut: true, m_off: 15.0, min_off: 0.0, min_on: 0.0, t0: 302.0, t_end: 6000.0 }),
        0,
    );
    let integ = channel(&res, "FanPID", "integral term");
    let temp = channel(&res, "Mass", "temperature");
    let en = channel(&res, "FanPID", "enabled");
    // bounded: I = v − K_p·e with v in the hysteresis band [−5, 10] and |e| < 1.6 K
    let (i_lo, i_hi) =
        (integ.iter().cloned().fold(f64::INFINITY, f64::min), integ.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
    assert!(i_lo > -13.0 && i_hi < 18.0, "integral between {i_lo} and {i_hi}");
    // limit cycle: two later windows (each several cycles of about 420 s) show the same extremes of T and I
    let window = |x: &[f64], a: f64, b: f64| -> (f64, f64) {
        let w: Vec<f64> = res.time.iter().zip(x).filter(|(t, _)| **t > a && **t <= b).map(|(_, v)| *v).collect();
        (w.iter().cloned().fold(f64::INFINITY, f64::min), w.iter().cloned().fold(f64::NEG_INFINITY, f64::max))
    };
    for x in [&temp, &integ] {
        let (a, b) = (window(x, 3000.0, 4500.0), window(x, 4500.0, 6000.0));
        assert!((a.0 - b.0).abs() < 0.02 && (a.1 - b.1).abs() < 0.02, "window extremes {a:?} and {b:?}");
    }
    // the error integrates to zero over whole cycles (between the first and the last restart after 2500 s): mean T = set-point
    let rise: Vec<usize> = runs(&en).iter().filter(|r| r.0 && r.1 > 0 && res.time[r.1] > 2500.0).map(|r| r.1).collect();
    assert!(rise.len() >= 5, "{} restarts after 2500 s", rise.len());
    let (i0, i1) = (rise[0], *rise.last().unwrap());
    let mean_t = temp[i0..i1].iter().sum::<f64>() / (i1 - i0) as f64;
    assert!((mean_t - TSP).abs() < 0.02, "mean temperature {mean_t} K vs the set-point {TSP} K");
    // no chatter: every complete run lasts more than 100 s (the relay of the plant alone needs 115 s on / 300 s off)
    let (on, off) = (durations(&en, true), durations(&en, false));
    assert!(
        on.iter().chain(&off).all(|d| *d > 100.0),
        "shortest run {} s",
        on.iter().chain(&off).cloned().fold(f64::INFINITY, f64::min)
    );
}

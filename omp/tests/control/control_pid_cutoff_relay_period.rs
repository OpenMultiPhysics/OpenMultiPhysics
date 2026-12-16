//! PID Controller with "Below the output minimum" = Switch off (ctl_pid attributes below_min, off_margin, on_margin,
//! min_off, min_on; channel "enabled"): a machine that cannot run below a minimum output (an inverter compressor,
//! a pump or fan drive) stops when the demand falls below the minimum and restarts when it has recovered.
//!
//! Plant A (reverse action, cooling): a thermal mass C = 2000 J/K with a constant load Q = 20 W is cooled by a
//! Convection to a fluid at T_f = 293.15 K, driven by the PID through its film coefficient h (fan speed, A = 1 m²):
//!   C·dT/dt = Q − h·A·(T − T_f).
//! The controller is P-only: demand v = K_p·(T − T_sp) with T_sp = 300 K, K_p = 5 (W/K)/K, limits h ∈ [10, 100].
//! At the minimum h = 10 the plant settles at T_inf = T_f + Q/h = 295.15 K, i.e. 4.85 K below the set-point.
//!
//! Switch off with the switch-off margin m_off = 15 and the restart margin m_on = 0 (restart exactly where the demand
//! equals the minimum): the fan is off (h = 0) when v < 10 − 15, i.e. at T_off = T_sp + (10 − 15)/5 = 299 K, and it
//! restarts when v ≥ 10, i.e. at T_on = T_sp + 10/5 = 302 K. A relay with hysteresis on a first-order plant:
//! on (h = 10, τ = C/(h·A) = 200 s, equilibrium T_inf = 295.15 K): t_on = τ·ln((T_on − T_inf)/(T_off − T_inf))
//! = 200·ln(6.85/3.85) = 115.24 s;
//! off (h = 0, the mass only gains Q): t_off = C·(T_on − T_off)/Q = 2000·3/20 = 300 s.
//! The period is 415.24 s, the duty t_on/(t_on + t_off) = 0.2775, and since T is the same at both restarts the mean
//! heat flow of the fan over whole cycles is the load Q (duty = load / capacity, capacity = the mean on-flow).
//! Starting at T_on = 302 K the switch-over instants are t_on + k·P (off) and j·P (on): 19 switchings in 4000 s.
//!
//! Tolerances: the controller samples once per step (dt = 0.25 s) and the thermal network is backward Euler, so
//! a switching instant is delayed by up to one step and the temperature overshoots a threshold by at most the rate times one
//! step (0.005 K here): durations ±1 s (the quantisation of 2 steps plus dt/(2τ)·t ≈ 0.07 % of backward Euler),
//! temperature extremes ±0.02 K, duty ±0.005, mean fan heat flow 2 % of Q.

use crate::common::pid_cutoff::*;
use crate::common::*;

#[test]
fn switch_off_cycles_with_the_relay_period_of_a_first_order_plant() {
    let t_end = 4000.0;
    let res = run(&plant_a(&Cfg { ki: 0.0, cut: true, m_off: 15.0, min_off: 0.0, min_on: 0.0, t0: 302.0, t_end }), 0);
    let (t_on_th, t_off_th) = (TAU * ((302.0 - T_INF) / (299.0 - T_INF)).ln(), C * 3.0 / Q);
    let period = t_on_th + t_off_th;
    let en = channel(&res, "FanPID", "enabled");
    let temp = channel(&res, "Mass", "temperature");
    // closed-form on and off times (115.24 s and 300 s)
    let (on, off) = (durations(&en, true), durations(&en, false));
    assert!(on.len() >= 8 && off.len() >= 8, "{} on and {} off runs", on.len(), off.len());
    for d in &on {
        assert!((d - t_on_th).abs() < 1.0, "on time {d} s vs {t_on_th} s");
    }
    for d in &off {
        assert!((d - t_off_th).abs() < 1.0, "off time {d} s vs {t_off_th} s");
    }
    // number of switchings: off at t_on + k·P, on at j·P (no chatter: not one more or less than one)
    let n_off = (0..).take_while(|k| t_on_th + *k as f64 * period < t_end).count();
    let n_on = (1..).take_while(|j| *j as f64 * period < t_end).count();
    let switchings = runs(&en).len() - 1;
    assert!(switchings.abs_diff(n_off + n_on) <= 1, "{switchings} switchings vs {} analytic", n_off + n_on);
    // temperature stays between the two thresholds (overshoot at most the rate times one step)
    assert!(
        temp.iter().cloned().fold(f64::INFINITY, f64::min) > 299.0 - 0.02,
        "minimum {}",
        temp.iter().cloned().fold(f64::INFINITY, f64::min)
    );
    assert!(
        temp.iter().cloned().fold(f64::NEG_INFINITY, f64::max) < 302.0 + 0.02,
        "maximum {}",
        temp.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
    );
    // output: exactly 0 when off, the minimum when on (v = K_p·e ≤ 10 + 0.013 at the restart sample), enabled agrees
    let u = channel(&res, "FanPID", "output");
    for (k, (uk, ek)) in u.iter().zip(&en).enumerate() {
        if *ek == 0.0 {
            assert!(*uk == 0.0, "output {uk} at sample {k} while off");
        } else {
            assert!(*uk >= U_MIN && *uk < U_MIN + 0.05, "output {uk} at sample {k} while on");
        }
    }
    // the integral stays at zero (K_i = 0)
    assert!(channel(&res, "FanPID", "integral term").iter().all(|x| x.abs() < 1e-12));
    // duty and energy balance over whole cycles (between the first and the last restart)
    let rise: Vec<usize> = runs(&en).iter().filter(|r| r.0 && r.1 > 0).map(|r| r.1).collect();
    let (i0, i1) = (rise[0], *rise.last().unwrap());
    let duty = en[i0..i1].iter().sum::<f64>() / (i1 - i0) as f64;
    assert!((duty - t_on_th / period).abs() < 0.005, "duty {duty} vs {}", t_on_th / period);
    // the fan removes the load on average: mean heat flow = Q = duty·(mean flow while on)
    let q = channel(&res, "Fan", "heat flow");
    let mean_q = q[i0..i1].iter().sum::<f64>() / (i1 - i0) as f64;
    assert!(rel(mean_q, Q) < 0.02, "mean fan heat flow {mean_q} W vs the load {Q} W");
}

//! PID Controller with "Below the output minimum" = Switch off (ctl_pid, attributes below_min, off_margin, on_margin,
//! min_off, min_on; channel "enabled"): a machine that cannot run below a minimum output (an inverter compressor,
//! a pump or fan drive) stops when the demand falls below the minimum and restarts when it has recovered.
//!
//! Plant A (reverse action, cooling): a thermal mass C = 2000 J/K with a constant load Q = 20 W is cooled by a
//! Convection to a fluid at T_f = 293.15 K, driven by the PID through its film coefficient h (fan speed, A = 1 m²):
//!   C·dT/dt = Q − h·A·(T − T_f).
//! The controller is P-only: demand v = K_p·(T − T_sp) with T_sp = 300 K, K_p = 5 (W/K)/K, limits h ∈ [10, 100].
//! At the minimum h = 10 the plant settles at T_inf = T_f + Q/h = 295.15 K, i.e. 4.85 K below the set-point: the
//! minimum over-delivers (the load needs only a duty of Q/(h·A·(T − T_f)) ≈ 0.28).
//! * Hold minimum (the default): the output stays at h = 10 and T settles at T_inf, with the integral frozen
//!   by the anti-windup (the error is negative while the output sits at its minimum).
//! * Switch off with the switch-off margin m_off = 15 and the restart margin m_on = 0 (restart exactly where the demand
//!   equals the minimum): the fan is off (h = 0) when v < 10 − 15, i.e. at T_off = T_sp + (10 − 15)/5 = 299 K, and it
//!   restarts when v ≥ 10, i.e. at T_on = T_sp + 10/5 = 302 K. A relay with hysteresis on a first-order plant:
//!   on (h = 10, τ = C/(h·A) = 200 s, equilibrium T_inf = 295.15 K): t_on = τ·ln((T_on − T_inf)/(T_off − T_inf))
//!   = 200·ln(6.85/3.85) = 115.24 s;
//!   off (h = 0, the mass only gains Q): t_off = C·(T_on − T_off)/Q = 2000·3/20 = 300 s.
//!   The period is 415.24 s, the duty t_on/(t_on + t_off) = 0.2775, and since T is the same at both restarts the mean
//!   heat flow of the fan over whole cycles is the load Q (duty = load / capacity, capacity = the mean on-flow).
//!   Starting at T_on = 302 K the switch-over instants are t_on + k·P (off) and j·P (on): 19 switchings in 4000 s.
//! * Minimum times: with min_on = 200 s the run is held 200 s (the relay alone would stop after 115 s), with
//!   min_off = 450 s the stop is held 450 s (300 s alone): the temperature then ends the stop above T_on and the
//!   limit cycle follows from the fixed point T_s = T_inf + (T_s − T_inf)·e^(−200/200) + Q·450/C, i.e.
//!   T_s − T_inf = 4.5/(1 − e^(−1)) = 7.119 K: T = 302.27 K at a restart and T_inf + 7.119·e^(−1) = 297.77 K at a stop.
//! * With K_i > 0 the clamp anti-windup acts against the switch-off level only (v < u_min − m_off): inside the band the
//!   integral integrates in both directions, so in the limit cycle I returns to the same value after a period and the
//!   error integrates to zero over a cycle: the mean temperature is the set-point (a clamp at u_min would freeze I at
//!   its highest value and leave the mass below the set-point). With v = K_p·e + I in [u_off, u_on] = [−5, 10] and
//!   |e| < 1.6 K, I = v − K_p·e stays within [−5 − 8, 10 + 8].
//!
//! Plant B (direct action, heating): C = 2000 J/K loses heat through G = 2 W/K to T_f = 293.15 K, a Heat Flow Source
//! driven by the PID with u ∈ [50, 500] W (minimum 50 W, equilibrium 318.15 K above the set-point 300 K), K_p = 20 W/K,
//! m_off = 40, m_on = 0: T_on = 300 − 50/20 = 297.5 K, T_off = 300 − (50 − 40)/20 = 299.5 K, with
//! t_on = τ·ln((T_inf,on − T_on)/(T_inf,on − T_off)) = 1000·ln(20.65/18.65) = 101.87 s (T_inf,on = T_f + 50/2 = 318.15 K)
//! and t_off = τ·ln((T_off − T_f)/(T_on − T_f)) = 1000·ln(6.35/4.35) = 378.28 s (u = 0).
//!
//! Tolerances: the controller samples once per step (dt = 0.25 s) and the thermal network is backward Euler, so
//! a switching instant is delayed by up to one step and the temperature overshoots a threshold by at most the rate times one
//! step (0.005 K here): durations ±1 s (the quantisation of 2 steps plus dt/(2τ)·t ≈ 0.07 % of backward Euler),
//! temperature extremes ±0.02 K.

mod common;
use common::*;

const C: f64 = 2000.0;
const Q: f64 = 20.0;
const TF: f64 = 293.15;
const TSP: f64 = 300.0;
const KP: f64 = 5.0;
const U_MIN: f64 = 10.0;
const DT: f64 = 0.25;
const T_INF: f64 = TF + Q / U_MIN; // 295.15 K
const TAU: f64 = C / U_MIN; // 200 s

struct Cfg {
    ki: f64,
    cut: bool,
    m_off: f64,
    min_off: f64,
    min_on: f64,
    t0: f64,
    t_end: f64,
}

/// Plant A: cooled thermal mass with a constant load, fan film coefficient driven by the PID (reverse action).
fn plant_a(c: &Cfg) -> Project {
    let mut b = B::new("PID cut-off: fan cooling", "");
    let m = b.add("th_mass", "Mass", 0.0, 0.0, &[("c", n(C)), ("T0", n(c.t0))]);
    let cv = b.add("th_convection", "Fan", 150.0, 0.0, &[("h", n(U_MIN)), ("area", n(1.0)), ("Tf", f(FnSpec::Const { v: TF }))]);
    let src = b.add("th_heat_source", "Load", -150.0, 0.0, &[("P", f(FnSpec::Const { v: Q }))]);
    let mut pa: Vec<(&str, Value)> = vec![
        ("meas", Value::Text("Mass | temperature".into())),
        ("sp", f(FnSpec::Const { v: TSP })),
        ("target", Value::Text("Fan | h".into())),
        ("action", ch("Reverse (more output lowers the measurement)")),
        ("kp", n(KP)),
        ("ki", n(c.ki)),
        ("u_min", n(U_MIN)),
        ("u_max", n(100.0)),
    ];
    if c.cut {
        pa.extend([("below_min", ch("Switch off")), ("off_margin", n(c.m_off)), ("on_margin", n(0.0)), ("min_off", n(c.min_off)), ("min_on", n(c.min_on))]);
    }
    b.add("ctl_pid", "FanPID", -150.0, -120.0, &pa);
    b.con(cv, "surface", m, "node");
    b.con(src, "node", m, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = c.t_end;
    p.study.dt = DT;
    p.study.out_dt = DT;
    p
}

/// Plant B: heated thermal mass with a loss, heater power driven by the PID (direct action).
fn plant_b(t_end: f64) -> Project {
    let mut b = B::new("PID cut-off: heater", "");
    let m = b.add("th_mass", "Mass", 0.0, 0.0, &[("c", n(C)), ("T0", n(297.5))]);
    let cv = b.add("th_convection", "Loss", 150.0, 0.0, &[("h", n(2.0)), ("area", n(1.0)), ("Tf", f(FnSpec::Const { v: TF }))]);
    let src = b.add("th_heat_source", "Heater", -150.0, 0.0, &[("P", f(FnSpec::Const { v: 0.0 }))]);
    b.add(
        "ctl_pid",
        "HeaterPID",
        -150.0,
        -120.0,
        &[
            ("meas", Value::Text("Mass | temperature".into())),
            ("sp", f(FnSpec::Const { v: TSP })),
            ("target", Value::Text("Heater | P".into())),
            ("kp", n(20.0)),
            ("u_min", n(50.0)),
            ("u_max", n(500.0)),
            ("below_min", ch("Switch off")),
            ("off_margin", n(40.0)),
            ("min_off", n(0.0)),
            ("min_on", n(0.0)),
        ],
    );
    b.con(cv, "surface", m, "node");
    b.con(src, "node", m, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = t_end;
    p.study.dt = DT;
    p.study.out_dt = DT;
    p
}

/// Runs of the 0/1 channel `en`: (state, first sample, number of samples).
fn runs(en: &[f64]) -> Vec<(bool, usize, usize)> {
    let mut v: Vec<(bool, usize, usize)> = vec![];
    for (i, x) in en.iter().enumerate() {
        let s = *x > 0.5;
        match v.last_mut() {
            Some(r) if r.0 == s => r.2 += 1,
            _ => v.push((s, i, 1)),
        }
    }
    v
}

/// Durations [s] of the complete runs in state `s` (the first and the last run are cut by the record).
fn durations(en: &[f64], s: bool) -> Vec<f64> {
    let r = runs(en);
    r[1..r.len() - 1].iter().filter(|x| x.0 == s).map(|x| x.2 as f64 * DT).collect()
}

fn spread(x: &[f64]) -> f64 {
    x.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - x.iter().cloned().fold(f64::INFINITY, f64::min)
}

#[test]
fn hold_minimum_keeps_running_and_overcools_to_the_analytic_temperature() {
    // the default 'Hold minimum': saved models behave as before
    let res = run(&plant_a(&Cfg { ki: 0.05, cut: false, m_off: 0.0, min_off: 0.0, min_on: 0.0, t0: 305.0, t_end: 3000.0 }), 0);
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
    assert!(integ.iter().all(|x| *x >= 0.0 && *x < 20.0), "integral between {} and {}", integ.iter().cloned().fold(f64::INFINITY, f64::min), integ.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
}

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
    assert!(temp.iter().cloned().fold(f64::INFINITY, f64::min) > 299.0 - 0.02, "minimum {}", temp.iter().cloned().fold(f64::INFINITY, f64::min));
    assert!(temp.iter().cloned().fold(f64::NEG_INFINITY, f64::max) < 302.0 + 0.02, "maximum {}", temp.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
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
    let (lo, hi) = (late.iter().cloned().fold(f64::INFINITY, f64::min), late.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
    assert!((hi - t_start).abs() < 0.05, "restart temperature {hi} K vs {t_start} K");
    assert!((lo - t_stop).abs() < 0.05, "stop temperature {lo} K vs {t_stop} K");
}

#[test]
fn integral_action_centres_the_cycle_on_the_setpoint_and_stays_bounded() {
    let res = run(&plant_a(&Cfg { ki: 0.02, cut: true, m_off: 15.0, min_off: 0.0, min_on: 0.0, t0: 302.0, t_end: 6000.0 }), 0);
    let integ = channel(&res, "FanPID", "integral term");
    let temp = channel(&res, "Mass", "temperature");
    let en = channel(&res, "FanPID", "enabled");
    // bounded: I = v − K_p·e with v in the hysteresis band [−5, 10] and |e| < 1.6 K
    let (i_lo, i_hi) = (integ.iter().cloned().fold(f64::INFINITY, f64::min), integ.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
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
    assert!(on.iter().chain(&off).all(|d| *d > 100.0), "shortest run {} s", on.iter().chain(&off).cloned().fold(f64::INFINITY, f64::min));
}

#[test]
fn switch_off_with_direct_action_heats_with_exponential_on_and_off_phases() {
    let t_end = 6000.0;
    let res = run(&plant_b(t_end), 0);
    let (tau, t_inf_on) = (C / 2.0, TF + 50.0 / 2.0);
    let (t_on_th, t_off_th) = (tau * ((t_inf_on - 297.5) / (t_inf_on - 299.5)).ln(), tau * ((299.5 - TF) / (297.5 - TF)).ln());
    let period = t_on_th + t_off_th;
    let en = channel(&res, "HeaterPID", "enabled");
    let (on, off) = (durations(&en, true), durations(&en, false));
    assert!(on.len() >= 10 && off.len() >= 10, "{} on and {} off runs", on.len(), off.len());
    for d in &on {
        assert!((d - t_on_th).abs() < 1.0, "on time {d} s vs {t_on_th} s");
    }
    for d in &off {
        assert!((d - t_off_th).abs() < 1.0, "off time {d} s vs {t_off_th} s");
    }
    let n_off = (0..).take_while(|k| t_on_th + *k as f64 * period < t_end).count();
    let n_on = (1..).take_while(|j| *j as f64 * period < t_end).count();
    let switchings = runs(&en).len() - 1;
    assert!(switchings.abs_diff(n_off + n_on) <= 1, "{switchings} switchings vs {} analytic", n_off + n_on);
    // heater power: exactly the off value 0 when off, the minimum 50 W when on (the demand K_p·e is below it throughout,
    // except in the restart sample where it exceeds 50 W by at most K_p·rate·dt = 0.02 W)
    let u = channel(&res, "HeaterPID", "output");
    for (uk, ek) in u.iter().zip(&en) {
        assert!((*ek == 0.0 && *uk == 0.0) || (*ek == 1.0 && *uk >= 50.0 && *uk < 50.1), "output {uk} with enabled {ek}");
    }
}

//! PID Controller with "Below the output minimum" = Switch off, direct action, driving a Heat Flow Source (ctl_pid
//! attributes below_min, off_margin; channel "enabled"): a heater that cannot run below a minimum power stops when
//! the demand falls below it and restarts when it has recovered.
//!
//! Plant B (direct action, heating): C = 2000 J/K loses heat through G = 2 W/K to T_f = 293.15 K, a Heat Flow Source
//! driven by the PID with u ∈ [50, 500] W (minimum 50 W, equilibrium 318.15 K above the set-point 300 K), K_p = 20 W/K,
//! m_off = 40, m_on = 0: T_on = 300 − 50/20 = 297.5 K, T_off = 300 − (50 − 40)/20 = 299.5 K, with
//! t_on = τ·ln((T_inf,on − T_on)/(T_inf,on − T_off)) = 1000·ln(20.65/18.65) = 101.87 s (τ = C/G = 1000 s,
//! T_inf,on = T_f + 50/2 = 318.15 K)
//! and t_off = τ·ln((T_off − T_f)/(T_on − T_f)) = 1000·ln(6.35/4.35) = 378.28 s (u = 0).
//!
//! Tolerances: the controller samples once per step (dt = 0.25 s) and the thermal network is backward Euler, so
//! a switching instant is delayed by up to one step: durations ±1 s, the number of switchings in 6000 s within one of
//! the analytic count, heater power exactly 0 when off and between 50 W and 50.1 W when on (the demand K_p·e is below the
//! minimum throughout, except in the restart sample where it exceeds 50 W by at most K_p·rate·dt = 0.02 W).

use crate::common::pid_cutoff::*;
use crate::common::*;

const PID_CUTOFF: (&str, &str, &str) = ("ctl_pid", "below_min", "Switch off");

/// Plant B: heated thermal mass with a loss, heater power driven by the PID (direct action).
fn plant_b(t_end: f64) -> Project {
    let mut b = B::new("PID cut-off: heater", "");
    let m = b.add("th_mass", "Mass", 0.0, 0.0, &[("c", n(C)), ("T0", n(297.5))]);
    let cv = b.add(
        "th_convection",
        "Loss",
        150.0,
        0.0,
        &[("h", n(2.0)), ("area", n(1.0)), ("Tf", f(FnSpec::Const { v: TF }))],
    );
    let src = b.add("th_heat_source", "Heater", -150.0, 0.0, &[("P", f(FnSpec::Const { v: 0.0 }))]);
    b.add(
        PID_CUTOFF.0,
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
            (PID_CUTOFF.1, ch(PID_CUTOFF.2)),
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

#[test]
fn switch_off_with_direct_action_heats_with_exponential_on_and_off_phases() {
    let t_end = 6000.0;
    let res = run(&plant_b(t_end), 0);
    let (tau, t_inf_on) = (C / 2.0, TF + 50.0 / 2.0);
    let (t_on_th, t_off_th) =
        (tau * ((t_inf_on - 297.5) / (t_inf_on - 299.5)).ln(), tau * ((299.5 - TF) / (297.5 - TF)).ln());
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
        assert!(
            (*ek == 0.0 && *uk == 0.0) || (*ek == 1.0 && *uk >= 50.0 && *uk < 50.1),
            "output {uk} with enabled {ek}"
        );
    }
}

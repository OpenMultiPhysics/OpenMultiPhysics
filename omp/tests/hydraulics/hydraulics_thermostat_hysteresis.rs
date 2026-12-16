//! Wax thermostat: opening against the sensed temperature on the heating and cooling branches, plus
//! explicit verification of the first-order wax thermal lag `τ_wax = 1 s` (`dTs/dt = (T_in − Ts)/τ_wax`).
//!
//! The opening is a play operator on the sensed temperature Ts: on the heating curve x = (Ts - T_open)/dT_full,
//! on the cooling curve (shifted down by the hysteresis h) x = (Ts + h - T_open)/dT_full, both clamped to 0..1;
//! between the curves the opening is held.
//! * Ramp test: T_in ramps from 300 K to 320 K and back at r = 0.05 K/s (T_open = 310 K, dT_full = 6 K,
//!   h = 2 K, τ_wax = 1 s, dt = 0.05 s). Every sample of the up-ramp lies on the heating curve, every sample of
//!   the down-ramp on the cooling curve (0.5 vs 5/6 at Ts = 313 K), and the steady ramp lag satisfies
//!   `T_in(t) − Ts(t) = ±r·τ_wax = ±0.05 K` within 5 % on both ramps.
//! * Step test: a 20 K step in T_in from 300 K to 320 K verifies the exact exponential response
//!   `Ts(t) = 320 − 20·exp(−t / τ_wax)` within 0.01 K (including `1 − e⁻¹` at `t = τ_wax = 1 s`).

use crate::common::*;

fn thermostat_model(temp: Value, t_end: f64, dt: f64, out_dt: f64) -> Project {
    let mut b = B::new("thermostat", "hysteresis");
    let src = b.add("hyd_ambient", "Inlet", 0.0, 0.0, &[("p", f(FnSpec::Const { v: 2.0 })), ("T", temp)]);
    let th = b.add(
        "hyd_thermostat",
        "Thermostat",
        200.0,
        0.0,
        &[("T_open", n(310.0)), ("dT_full", n(6.0)), ("hyst", n(2.0)), ("tau_wax", n(1.0)), ("kvs", n(8.0))],
    );
    let o1 = b.add(
        "hyd_ambient",
        "Radiator",
        400.0,
        -80.0,
        &[("p", f(FnSpec::Const { v: 1.0 })), ("T", f(FnSpec::Const { v: 293.15 }))],
    );
    let o2 = b.add(
        "hyd_ambient",
        "Bypass",
        400.0,
        80.0,
        &[("p", f(FnSpec::Const { v: 1.0 })), ("T", f(FnSpec::Const { v: 293.15 }))],
    );
    b.con(src, "node", th, "common");
    b.con(th, "rad", o1, "node");
    b.con(th, "byp", o2, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = t_end;
    s.dt = dt;
    s.out_dt = out_dt;
    s.gravity = [0.0; 3];
    b.p
}

#[test]
fn thermostat_hysteresis() {
    let tau_wax = 1.0;
    let ramp_rate = 20.0 / 400.0; // 0.05 K/s
    let temp = f(FnSpec::Table { pts: vec![[0.0, 300.0], [400.0, 320.0], [800.0, 300.0]] });
    let r = run(&thermostat_model(temp, 800.0, 0.05, 0.5), 0);
    let ts = channel(&r, "Thermostat", "sensed temperature");
    let x = channel(&r, "Thermostat", "opening");
    let (t_open, d_full, hyst) = (310.0, 6.0, 2.0);
    let (mut heating, mut cooling) = (0, 0);
    let (mut lag_up_n, mut lag_dn_n) = (0, 0);
    let mut x_at_313 = (None, None);
    let t_in_of = |t: f64| if t <= 400.0 { 300.0 + ramp_rate * t } else { 320.0 - ramp_rate * (t - 400.0) };

    for k in 1..r.time.len() {
        let t = r.time[k];
        let t_in = t_in_of(t);
        // Verify steady ramp lag T_in(t) - Ts(t) = ± r * tau_wax once initial transient (> 20*tau_wax) has decayed
        if (20.0..=390.0).contains(&t) {
            let lag = t_in - ts[k];
            let expected = ramp_rate * tau_wax;
            assert!(
                rel(lag, expected) < 0.05,
                "heating ramp lag at t = {t}: T_in − Ts = {lag:.5} K vs r·τ_wax = {expected:.5} K"
            );
            lag_up_n += 1;
        } else if (420.0..=790.0).contains(&t) {
            let lag = ts[k] - t_in;
            let expected = ramp_rate * tau_wax;
            assert!(
                rel(lag, expected) < 0.05,
                "cooling ramp lag at t = {t}: Ts − T_in = {lag:.5} K vs r·τ_wax = {expected:.5} K"
            );
            lag_dn_n += 1;
        }

        if t < 300.0 {
            let up = ((ts[k] - t_open) / d_full).clamp(0.0, 1.0);
            assert!((x[k] - up).abs() < 0.01, "heating t = {t}: opening {} vs {up} at Ts = {}", x[k], ts[k]);
            heating += 1;
            if x_at_313.0.is_none() && ts[k] >= 313.0 {
                x_at_313.0 = Some(x[k]);
            }
        } else if t > 480.0 && ts[k] < 320.0 {
            let down = ((ts[k] + hyst - t_open) / d_full).clamp(0.0, 1.0);
            assert!((x[k] - down).abs() < 0.01, "cooling t = {t}: opening {} vs {down} at Ts = {}", x[k], ts[k]);
            cooling += 1;
            if x_at_313.1.is_none() && ts[k] <= 313.0 {
                x_at_313.1 = Some(x[k]);
            }
        }
    }
    assert!(heating > 100 && cooling > 100, "samples {heating} / {cooling}");
    assert!(lag_up_n > 500 && lag_dn_n > 500, "lag samples {lag_up_n} / {lag_dn_n}");
    let (up, down) = (x_at_313.0.unwrap(), x_at_313.1.unwrap());
    assert!(
        (up - 0.5).abs() < 0.03 && (down - 5.0 / 6.0).abs() < 0.03,
        "opening at 313 K: heating {up}, cooling {down}"
    );

    // Explicit step-response check of the τ_wax = 1 s first-order lag: Ts(t) = 320 − 20·exp(−t / τ_wax).
    // Hydraulic thermal advection updates the sensed node after `update_valves`, introducing a 1-step
    // stagger O(dt·ΔT/τ_wax); dt = 2.5e-4 s keeps that discretization offset ≤ 0.005 K (< 0.01 K).
    let step_t = f(FnSpec::Table { pts: vec![[0.0, 300.0], [1e-6, 320.0], [5.0, 320.0]] });
    let rs = run(&thermostat_model(step_t, 4.0, 2.5e-4, 0.1), 0);
    let ts_step = channel(&rs, "Thermostat", "sensed temperature");
    for (k, &t) in rs.time.iter().enumerate() {
        let exact = 320.0 - 20.0 * (-t / tau_wax).exp();
        assert!(
            (ts_step[k] - exact).abs() < 0.01,
            "step response at t = {t:.2} s: Ts = {:.4} K vs exact {exact:.4} K (τ_wax = {tau_wax} s)",
            ts_step[k]
        );
    }
}

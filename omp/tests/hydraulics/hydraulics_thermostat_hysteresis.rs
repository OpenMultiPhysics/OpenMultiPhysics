//! Wax thermostat: opening against the sensed temperature on the heating and on the cooling branch.
//!
//! The opening is a play operator on the sensed temperature Ts: on the heating curve x = (Ts - T_open)/dT_full,
//! on the cooling curve (shifted down by the hysteresis h) x = (Ts + h - T_open)/dT_full, both clamped to 0..1;
//! between the curves the opening is held. The inlet temperature ramps from 300 K to 320 K and back at 0.05 K/s
//! (T_open = 310 K, dT_full = 6 K, h = 2 K, wax time constant 1 s). Every sample of the up-ramp must lie on the
//! heating curve and every sample of the down-ramp (after the opening reached 1) on the cooling curve. The same
//! sensed temperature gives the two different openings: 0.5 against 0.83 at Ts = 313 K.

use crate::common::*;

#[test]
fn thermostat_hysteresis() {
    let mut b = B::new("thermostat", "hysteresis");
    let temp = f(FnSpec::Table { pts: vec![[0.0, 300.0], [400.0, 320.0], [800.0, 300.0]] });
    let src = b.add("hyd_ambient", "Inlet", 0.0, 0.0, &[("p", f(FnSpec::Const { v: 2.0 })), ("T", temp)]);
    let th = b.add("hyd_thermostat", "Thermostat", 200.0, 0.0, &[("T_open", n(310.0)), ("dT_full", n(6.0)), ("hyst", n(2.0)), ("tau_wax", n(1.0)), ("kvs", n(8.0))]);
    let o1 = b.add("hyd_ambient", "Radiator", 400.0, -80.0, &[("p", f(FnSpec::Const { v: 1.0 })), ("T", f(FnSpec::Const { v: 293.15 }))]);
    let o2 = b.add("hyd_ambient", "Bypass", 400.0, 80.0, &[("p", f(FnSpec::Const { v: 1.0 })), ("T", f(FnSpec::Const { v: 293.15 }))]);
    b.con(src, "node", th, "common");
    b.con(th, "rad", o1, "node");
    b.con(th, "byp", o2, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 800.0;
    s.dt = 0.5;
    s.out_dt = 0.5;
    s.gravity = [0.0; 3];
    let r = run(&b.p, 0);
    let ts = channel(&r, "Thermostat", "sensed temperature");
    let x = channel(&r, "Thermostat", "opening");
    let (t_open, d_full, hyst) = (310.0, 6.0, 2.0);
    let (mut heating, mut cooling) = (0, 0);
    let mut x_at_313 = (None, None);
    for k in 1..r.time.len() {
        let t = r.time[k];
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
    let (up, down) = (x_at_313.0.unwrap(), x_at_313.1.unwrap());
    assert!((up - 0.5).abs() < 0.03 && (down - 5.0 / 6.0).abs() < 0.03, "opening at 313 K: heating {up}, cooling {down}");
}

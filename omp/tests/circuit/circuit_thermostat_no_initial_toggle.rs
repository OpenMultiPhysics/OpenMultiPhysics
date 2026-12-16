//! Thermostat (opens on rising temperature at T_hi = 333.15 K, closes again at T_lo = 328.15 K) on a 500 J/K mass that
//! starts at 340 K, above the upper switching temperature, and cools through 1 W/K to 293.15 K (heater 24 V / 4.8 Ω on
//! the mass behind the thermostat). Setting the initial temperature of the network must not count as a switching
//! operation: the `switching operations` channel is 0 until the contacts really close again, which happens when the
//! mass has cooled to T_lo: t = τ·ln((340 − 293.15)/(328.15 − 293.15)) = 500·ln(46.85/35) = 145.8 s. From then on the
//! counter equals the number of contact changes in the `contacts closed` record (4 in 300 s: the heater cycles between
//! the two temperatures). The contacts are already open at the t = 0 sample (T0 > T_hi). Tolerance 1 s on the first closing (the thermostat samples the node once per step, dt = 0.05 s,
//! output interval 0.5 s). The old code counted the initial opening as an operation (one too many).

use crate::common::*;

#[test]
fn thermostat_does_not_count_the_initial_temperature_as_a_switching_operation() {
    let (c, g, ta) = (500.0, 1.0, 293.15);
    let (t_lo, t_hi, t0) = (328.15, 333.15, 340.0);
    let mut m = B::new("Thermostat start above T_hi", "");
    let src = m.add("el_vsource", "Supply", 0.0, 0.0, &[("dc", n(24.0))]);
    let ts = m.add("el_thermostat", "Thermostat", 150.0, 0.0, &[("T_lo", n(t_lo)), ("T_hi", n(t_hi))]);
    let h = m.add("el_resistor", "Heater", 300.0, 0.0, &[("r", n(4.8)), ("alpha_r", n(0.0))]);
    let gnd = m.add("el_ground", "GND", 150.0, 120.0, &[]);
    let mass = m.add("th_mass", "Mass", 300.0, 120.0, &[("c", n(c)), ("T0", n(t0))]);
    let cv = m.add(
        "th_convection",
        "Loss",
        450.0,
        120.0,
        &[("h", n(g)), ("area", n(1.0)), ("Tf", f(FnSpec::Const { v: ta }))],
    );
    m.con(src, "p", ts, "p");
    m.con(ts, "n", h, "p");
    m.con(h, "n", gnd, "p");
    m.con(src, "n", gnd, "p");
    m.con(h, "heat", mass, "node");
    m.con(ts, "heat", mass, "node");
    m.con(cv, "surface", mass, "node");
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 300.0;
    p.study.dt = 0.05;
    p.study.out_dt = 0.5;
    let r = run(&p, 0);
    let (closed, ops) =
        (channel(&r, "Thermostat", "contacts closed"), channel(&r, "Thermostat", "switching operations"));
    assert_eq!(ops[0], 0.0, "operations at t = 0");
    // the contacts are open from t = 0 (T > T_hi) until the mass has cooled to T_lo
    let k1 = closed.iter().position(|x| *x > 0.5).expect("the contacts never close");
    assert!(k1 > 1, "contacts closed at sample {k1}: the initial state must be open");
    assert!(closed[..k1].iter().all(|x| *x < 0.5));
    let t_close = (c / g) * ((t0 - ta) / (t_lo - ta)).ln();
    assert!((r.time[k1] - t_close).abs() < 1.0, "first closing at {} s vs {t_close} s", r.time[k1]);
    assert!(ops[..k1].iter().all(|x| *x == 0.0), "operations before the first closing: {:?}", &ops[..k1]);
    // from the first closing on, operations = contact changes in the record
    let changes = (k1..closed.len()).filter(|&k| (closed[k] > 0.5) != (closed[k - 1] > 0.5)).count();
    assert_eq!(
        *ops.last().unwrap() as usize,
        changes,
        "switching operations vs contact changes from the first closing on"
    );
}

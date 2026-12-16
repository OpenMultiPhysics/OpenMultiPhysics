//! Thermostat (bimetal switch) holding a heated thermal mass between its switching temperatures: the
//! temperature cycles between T_lower and T_upper, and over whole cycles the heater duty ratio equals the
//! heat loss at the mean temperature divided by the heater power, duty = G·(T̄ − T_a)/P (energy balance).

use crate::common::*;

#[test]
fn thermostat_cycles_between_its_switching_temperatures() {
    let (v, r, c, g, ta) = (24.0, 4.8, 500.0, 1.0, 293.15);
    let (t_lo, t_hi) = (323.15, 333.15);
    let mut b = B::new("Thermostat", "");
    let src = b.add("el_vsource", "Supply", 0.0, 0.0, &[("dc", n(v))]);
    let ts = b.add("el_thermostat", "Thermostat", 150.0, 0.0, &[("T_lo", n(t_lo)), ("T_hi", n(t_hi))]);
    // α = 0: a heat-wired resistor follows the node temperature through α (default 0.0039/K); this test checks the duty ratio at the nominal heater power
    let h = b.add("el_resistor", "Heater", 300.0, 0.0, &[("r", n(r)), ("alpha_r", n(0.0))]);
    let gnd = b.add("el_ground", "GND", 150.0, 120.0, &[]);
    let m = b.add("th_mass", "Mass", 300.0, 120.0, &[("c", n(c)), ("T0", n(ta))]);
    let cv = b.add(
        "th_convection",
        "Loss",
        450.0,
        120.0,
        &[("h", n(g)), ("area", n(1.0)), ("Tf", f(FnSpec::Const { v: ta }))],
    );
    b.con(src, "p", ts, "p");
    b.con(ts, "n", h, "p");
    b.con(h, "n", gnd, "p");
    b.con(src, "n", gnd, "p");
    b.con(h, "heat", m, "node");
    b.con(ts, "heat", m, "node");
    b.con(cv, "surface", m, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 3000.0;
    p.study.dt = 0.05;
    p.study.out_dt = 0.5;
    let res = run(&p, 0);
    let t = channel(&res, "Mass", "temperature");
    let time = &res.time;
    let closed = channel(&res, "Thermostat", "contacts closed");
    // after the first heat-up: bounded by the switching temperatures (one step of overshoot)
    let k0 = time.iter().position(|x| *x > 600.0).unwrap();
    let (lo, hi) = t[k0..].iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(*x), b.max(*x)));
    assert!(lo > t_lo - 0.2 && lo < t_lo + 0.5, "lowest temperature {lo}");
    assert!(hi < t_hi + 0.2 && hi > t_hi - 0.5, "highest temperature {hi}");
    // whole cycles: from the first opening after k0 to the last one
    let opens: Vec<usize> = (k0 + 1..closed.len()).filter(|&k| closed[k - 1] > 0.5 && closed[k] < 0.5).collect();
    assert!(opens.len() >= 4, "too few cycles: {}", opens.len());
    let (a, z) = (opens[0], *opens.last().unwrap());
    let span = time[z] - time[a];
    let duty = (a..z).map(|k| closed[k] * (time[k + 1] - time[k])).sum::<f64>() / span;
    let t_mean = (a..z).map(|k| t[k] * (time[k + 1] - time[k])).sum::<f64>() / span;
    let duty_x = g * (t_mean - ta) / (v * v / r);
    assert!(rel(duty, duty_x) < 0.03, "duty {duty} vs loss / power {duty_x} (mean T {t_mean})");
    // and the mean lies inside the band
    assert!(t_mean > t_lo && t_mean < t_hi);
}

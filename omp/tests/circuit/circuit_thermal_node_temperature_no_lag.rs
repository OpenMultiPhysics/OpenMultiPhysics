//! A resistor on a heat interface reports the temperature of the thermal node at the same output time (no one-step lag
//! between the circuit channel and the network result). 10 V on 10 Ω (α = 0, so P = 10 W) heats a 20 J/K mass that
//! leaks through 1 K/W to 300 K: T(t) = 300 + 10·(1 − exp(−t/20)) K, dT/dt = 0.5 K/s at the start, so a one-step lag
//! (dt = 0.5 s) would show a difference of 0.25 K between the resistor and the node. The resistor channel is in °C.
//! Tolerances: 1e-6 K between the two channels; 0.1 K against the closed form (first-order time integration, dt/τ = 0.025:
//! error ≈ ΔT·dt/(2τ)/e ≈ 0.05 K).
//! The t = 0 sample is included: the initial node temperature is pushed to the resistor before the first record.

use crate::common::*;

#[test]
fn circuit_temperature_channel_equals_the_node_temperature() {
    let mut m = B::new("lag", "");
    let v = m.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(10.0))]);
    let r = m.add("el_resistor", "R1", 150.0, 0.0, &[("r", n(10.0)), ("alpha_r", n(0.0))]);
    let g = m.add("el_ground", "GND", 75.0, 100.0, &[]);
    let node = m.add("th_mass", "Case", 150.0, 200.0, &[("c", n(20.0)), ("T0", n(300.0))]);
    let k = m.add("th_conduction", "Rth", 300.0, 200.0, &[("r", n(1.0))]);
    let a = m.add("th_temperature", "Amb", 450.0, 200.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    m.con(v, "p", r, "p");
    m.con(r, "n", g, "p");
    m.con(v, "n", g, "p");
    m.con(r, "heat", node, "node");
    m.con(k, "a", node, "node");
    m.con(k, "b", a, "node");
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 60.0;
    p.study.dt = 0.5;
    p.study.out_dt = 0.5;
    let res = run(&p, 0);
    let (tc, tr) = (channel(&res, "Case", "temperature"), channel(&res, "R1", "temperature"));
    assert!(tc.len() > 100);
    for q in 0..tc.len() {
        assert!(
            (tc[q] - (tr[q] + 273.15)).abs() < 1e-6,
            "t = {}: node {} K vs resistor {} °C",
            res.time[q],
            tc[q],
            tr[q]
        );
        let ex = 300.0 + 10.0 * (1.0 - (-res.time[q] / 20.0).exp());
        assert!((tc[q] - ex).abs() < 0.1, "t = {}: node {} K vs {ex} K", res.time[q], tc[q]);
    }
}

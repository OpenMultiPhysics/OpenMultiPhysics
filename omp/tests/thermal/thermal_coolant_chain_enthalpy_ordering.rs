//! Advected enthalpy along a series coolant loop (Static study): inlet (300 K) → Coolant Flow "In" → M1 (heated by
//! P1 = 800 W) → Coolant Flow → M2 (heated by P2 = 400 W) → Coolant Flow → drain (300 K). Flow 6 L/min, ρ = 1000 kg/m³,
//! c_p = 4000 J/(kg·K): G = ṁ·c_p = 6/60000 · 1000 · 4000 = 400 W/K; the second and third sections follow "In".
//! * Steady heat balance of a well-mixed volume with an upwind stream: T1 = T_in + P1/G = 302 K, T2 = T1 + P2/G = 303 K.
//! * Ordering: the stream only carries heat downstream. Without P2 the temperature of M1 is unchanged (302 K) and M2 is
//!   at 302 K; heating M2 cannot warm M1.
//! * Half speed (speed function 0.5 on the leader, which its sections follow): G = 200 W/K, T1 = 304 K, T2 = 306 K, flow
//!   rate channel 3 L/min.
//! * The enthalpy-flow channels (relative to 0 °C) are G·(T − 273.15 K): 10740, 11540 and 11940 W at the three
//!   sections, their differences are the heat inputs P1 and P2, and the two fixed temperatures absorb the net heat:
//!   drain + inlet "heat flow out" = P1 + P2 (the inlet delivers −G·(T_in − 273.15 K)).
//! Tolerance: the Static solve is a direct linear solve with a 1e-9 W/K anchor: 1e-6 K and 1e-6 relative.

use crate::common::*;

fn chain(p2: f64, speed: f64) -> Project {
    let mut b = B::new("coolant chain", "");
    let inlet = b.add("th_temperature", "Inlet", 0.0, 0.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let fin = b.add(
        "th_flow",
        "In",
        150.0,
        0.0,
        &[("q", n(6.0)), ("rho", n(1000.0)), ("cp", n(4000.0)), ("speed", f(FnSpec::Const { v: speed }))],
    );
    let m1 = b.add("th_mass", "M1", 300.0, 0.0, &[]);
    let q1 = b.add("th_heat_source", "Q1", 300.0, 120.0, &[("P", f(FnSpec::Const { v: 800.0 }))]);
    let f2 = b.add("th_flow", "Mid", 450.0, 0.0, &[("same_as", Value::Text("In".into()))]);
    let m2 = b.add("th_mass", "M2", 600.0, 0.0, &[]);
    let q2 = b.add("th_heat_source", "Q2", 600.0, 120.0, &[("P", f(FnSpec::Const { v: p2 }))]);
    let f3 = b.add("th_flow", "Out", 750.0, 0.0, &[("same_as", Value::Text("In".into()))]);
    let drain = b.add("th_temperature", "Drain", 900.0, 0.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    b.con(fin, "in", inlet, "node");
    b.con(fin, "out", m1, "node");
    b.con(q1, "node", m1, "node");
    b.con(f2, "in", m1, "node");
    b.con(f2, "out", m2, "node");
    b.con(q2, "node", m2, "node");
    b.con(f3, "in", m2, "node");
    b.con(f3, "out", drain, "node");
    let mut p = b.p;
    static_study(&mut p);
    p
}

#[test]
fn thermal_coolant_chain_enthalpy_ordering() {
    let g = 400.0;
    let p = chain(400.0, 1.0);
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    let r = run(&p, 0);
    let (t1, t2) = (last(&r, "M1", "temperature"), last(&r, "M2", "temperature"));
    assert!((t1 - 302.0).abs() < 1e-6 && (t2 - 303.0).abs() < 1e-6, "T1 = {t1} K, T2 = {t2} K vs 302 K, 303 K");
    let h = |c: &str| last(&r, c, "enthalpy flow (rel. 0 °C)");
    for (c, t) in [("In", 300.0), ("Mid", 302.0), ("Out", 303.0)] {
        assert!(rel(h(c), g * (t - 273.15)) < 1e-6, "{c}: enthalpy flow {} W vs {} W", h(c), g * (t - 273.15));
    }
    assert!(
        (h("Mid") - h("In") - 800.0).abs() < 1e-4 && (h("Out") - h("Mid") - 400.0).abs() < 1e-4,
        "enthalpy steps {} W, {} W",
        h("Mid") - h("In"),
        h("Out") - h("Mid")
    );
    let net = last(&r, "Drain", "heat flow out") + last(&r, "Inlet", "heat flow out");
    assert!((net - 1200.0).abs() < 1e-4, "net heat absorbed by the fixed temperatures {net} W vs 1200 W");
    assert!(rel(last(&r, "Out", "flow rate"), 6.0) < 1e-9);

    // ordering: no heat in M2 leaves M1 untouched
    let r0 = run(&chain(0.0, 1.0), 0);
    let (a1, a2) = (last(&r0, "M1", "temperature"), last(&r0, "M2", "temperature"));
    assert!(
        (a1 - 302.0).abs() < 1e-6 && (a2 - 302.0).abs() < 1e-6,
        "without P2: T1 = {a1} K, T2 = {a2} K vs 302 K, 302 K"
    );

    // half speed: the sections follow the leader
    let rh = run(&chain(400.0, 0.5), 0);
    let (h1, h2) = (last(&rh, "M1", "temperature"), last(&rh, "M2", "temperature"));
    assert!(
        (h1 - 304.0).abs() < 1e-6 && (h2 - 306.0).abs() < 1e-6,
        "half speed: T1 = {h1} K, T2 = {h2} K vs 304 K, 306 K"
    );
    assert!(rel(last(&rh, "Out", "flow rate"), 3.0) < 1e-9, "flow rate {}", last(&rh, "Out", "flow rate"));
}

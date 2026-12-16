//! Steady heat flow through a series / parallel network of conductions between two fixed temperatures (Static study):
//! the three definitions of a Conduction (geometry k·A / L, thermal resistance R, thermal conductance G) give the
//! same Ohm's-law network as electrical resistors (thermal resistances add in series, conductances add in parallel).
//!
//! Hot (400 K) – K1 – Node1 – (Rb ‖ Gb) – Node2 – K3 – Cold (300 K):
//! * K1: k = 200 W/(m·K), A = 1e-4 m², L = 0.1 m, so G = k·A/L = 0.2 W/K, R = 5 K/W;
//! * Rb: R = 10 K/W, Gb: G = 0.2 W/K (R = 5 K/W), in parallel R = 10·5/(10 + 5) = 10/3 K/W;
//! * K3: k = 50, A = 2e-4, L = 0.05, G = 0.2 W/K, R = 5 K/W.
//! Total R = 5 + 10/3 + 5 = 40/3 K/W, Q = 100 K / (40/3 K/W) = 7.5 W,
//! T1 = 400 − 7.5·5 = 362.5 K, T2 = 300 + 7.5·5 = 337.5 K, so the parallel branches (ΔT = 25 K) carry
//! 25/10 = 2.5 W and 25/5 = 5 W. The heat the Cold node absorbs equals the heat the Hot node gives up.
//! Tolerance: the Static solve is a direct linear solve (the only perturbation is the 1e-9 W/K anchor to the start
//! temperature of the nodes, ≈ 2e-7 K), so 1e-5 K on temperatures and 1e-6 relative on heat flows.

use crate::common::*;

#[test]
fn thermal_conduction_series_parallel_static() {
    let mut b = B::new("ladder", "");
    let hot = b.add("th_temperature", "Hot", 0.0, 0.0, &[("T", f(FnSpec::Const { v: 400.0 }))]);
    let k1 = b.add(
        "th_conduction",
        "K1",
        150.0,
        0.0,
        &[("mode", ch("Geometry (k·A / L)")), ("k", n(200.0)), ("area", n(1e-4)), ("length", n(0.1))],
    );
    let m1 = b.add("th_mass", "Node1", 300.0, 0.0, &[]);
    let rb = b.add("th_conduction", "Rb", 450.0, -60.0, &[("mode", ch("Thermal resistance")), ("r", n(10.0))]);
    let gb = b.add("th_conduction", "Gb", 450.0, 60.0, &[("mode", ch("Thermal conductance")), ("g", n(0.2))]);
    let m2 = b.add("th_mass", "Node2", 600.0, 0.0, &[]);
    let k3 = b.add(
        "th_conduction",
        "K3",
        750.0,
        0.0,
        &[("mode", ch("Geometry (k·A / L)")), ("k", n(50.0)), ("area", n(2e-4)), ("length", n(0.05))],
    );
    let cold = b.add("th_temperature", "Cold", 900.0, 0.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    b.con(k1, "a", hot, "node");
    b.con(k1, "b", m1, "node");
    b.con(rb, "a", m1, "node");
    b.con(rb, "b", m2, "node");
    b.con(gb, "a", m1, "node");
    b.con(gb, "b", m2, "node");
    b.con(k3, "a", m2, "node");
    b.con(k3, "b", cold, "node");
    let mut p = b.p;
    static_study(&mut p);
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    let r = run(&p, 0);
    let (t1, t2) = (last(&r, "Node1", "temperature"), last(&r, "Node2", "temperature"));
    assert!((t1 - 362.5).abs() < 1e-5, "Node1 {t1} K vs 362.5 K");
    assert!((t2 - 337.5).abs() < 1e-5, "Node2 {t2} K vs 337.5 K");
    for (c, q) in [("K1", 7.5), ("K3", 7.5), ("Rb", 2.5), ("Gb", 5.0)] {
        assert!(rel(last(&r, c, "heat flow"), q) < 1e-6, "{c}: {} W vs {q} W", last(&r, c, "heat flow"));
    }
    // conservation: the Cold node absorbs what the Hot node gives up
    let (q_cold, q_hot) = (last(&r, "Cold", "heat flow out"), last(&r, "Hot", "heat flow out"));
    assert!(rel(q_cold, 7.5) < 1e-6, "Cold absorbs {q_cold} W vs 7.5 W");
    assert!((q_cold + q_hot).abs() < 1e-6, "Hot {q_hot} W and Cold {q_cold} W do not balance");
}

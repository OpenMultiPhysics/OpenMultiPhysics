//! Two identical units on one heat node exchange twice the heat of a single unit (indexing and shared-state check).
//!
//! Example `th_two_identical_units_one_node`: (a) two resistors (10 ohm, alpha = 0) on 10 V dissipate 10 W each into one Thermal Mass
//! (C = 20 J/K, 300 K) joined by a Conduction of 1 K/W to a 300 K ambient, so tau = R C = 20 s and
//! T(t) = 300 K + P R (1 - exp(-t / tau)) with P = 20 W (rise 20 K at the end; 10 K for one resistor); (b) a 350 K Fixed Temperature
//! plate feeds two identical Convections (h A = 5 W/K each, fluid 300 K), each carrying h A dT = 250 W.
//! The same model with one unit of each pair removed is the single-unit reference. The system is linear, so at every output sample
//! (rise of the mass over the ambient and the Conduction heat flow of the two-unit model) = 2 x (single-unit value) to 1e-6 of the
//! final value (circuit solve tolerance), the convection flows equal each other and 2 x the single flow to 1e-9, and the plate gives
//! out the sum. The first-order law is checked with 2 % of the final rise (implicit Euler at dt = tau / 80).

use crate::common::*;

/// The example with the unit called `unit` removed together with its connections.
fn without(unit: &str, mut p: Project) -> Project {
    let id = p.components.iter().find(|c| c.name == unit).unwrap_or_else(|| panic!("unit {unit}")).id;
    p.components.retain(|c| c.id != id);
    p.connections.retain(|cn| cn.a.comp != id && cn.b.comp != id);
    p
}

#[test]
fn thermal_two_identical_units_one_node() {
    let two = demo_id("th_two_identical_units_one_node");
    assert!(validation_errors(&two).is_empty(), "{:?}", validation_errors(&two));
    let one = without("ConvB", without("R2", demo_id("th_two_identical_units_one_node")));
    assert!(validation_errors(&one).is_empty(), "single-unit reference: {:?}", validation_errors(&one));
    let (r2, r1) = (run(&two, 0), run(&one, 0));
    let n = r2.time.len();
    assert_eq!(n, r1.time.len(), "same output times");

    // (a) two resistors on one thermal mass
    let (t2, t1) = (channel(&r2, "CaseNode", "temperature"), channel(&r1, "CaseNode", "temperature"));
    let (q2, q1) = (channel(&r2, "Rth", "heat flow"), channel(&r1, "Rth", "heat flow"));
    let (tau, rise_end) = (20.0, 20.0);
    for i in 0..n {
        let (d2, d1) = (t2[i] - 300.0, t1[i] - 300.0);
        assert!((d2 - 2.0 * d1).abs() < 1e-6 * rise_end, "t = {} s: rise {d2} K vs 2 x {d1} K", r2.time[i]);
        assert!(
            (q2[i] - 2.0 * q1[i]).abs() < 1e-6 * 20.0,
            "t = {} s: heat flow {} W vs 2 x {} W",
            r2.time[i],
            q2[i],
            q1[i]
        );
        let exact = rise_end * (1.0 - (-r2.time[i] / tau).exp());
        assert!((d2 - exact).abs() < 0.02 * rise_end, "t = {} s: rise {d2} K vs {exact} K", r2.time[i]);
    }
    assert!(
        (t2[n - 1] - 300.0 - rise_end).abs() < 0.02 * rise_end,
        "two resistors settle {} K above ambient",
        t2[n - 1] - 300.0
    );
    assert!(
        rel(last(&r2, "Rth", "heat flow"), 20.0) < 1e-3 && rel(last(&r1, "Rth", "heat flow"), 10.0) < 1e-3,
        "end heat flow {} W (two), {} W (one)",
        last(&r2, "Rth", "heat flow"),
        last(&r1, "Rth", "heat flow")
    );
    for c in ["R1", "R2"] {
        assert!(rel(last(&r2, c, "power"), 10.0) < 1e-9, "{c} power {} W", last(&r2, c, "power"));
    }

    // (b) two convections on one held plate
    let (ca, cb, c1) =
        (last(&r2, "ConvA", "heat flow"), last(&r2, "ConvB", "heat flow"), last(&r1, "ConvA", "heat flow"));
    assert!(rel(c1, 250.0) < 1e-9, "single convection {c1} W vs h A dT = 250 W");
    assert!(
        rel(ca, c1) < 1e-9 && rel(cb, c1) < 1e-9,
        "each of the two convections carries {ca} W and {cb} W vs {c1} W alone"
    );
    let (p2, p1) = (last(&r2, "Plate", "heat flow in"), last(&r1, "Plate", "heat flow in"));
    assert!(
        rel(p2, 2.0 * p1) < 1e-9 && rel(p2, ca + cb) < 1e-9,
        "plate gives out {p2} W vs 2 x {p1} W and {} W",
        ca + cb
    );
}

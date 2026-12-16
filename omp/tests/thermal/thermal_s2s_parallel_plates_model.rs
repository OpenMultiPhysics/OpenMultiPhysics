//! End-to-end `th_s2s_enclosure` run (example `th_s2s_parallel_plates`): two 100 m × 100 m gray plates 0.1 m apart,
//! `ε = 0.8` at 400 K and `ε = 0.5` at 300 K, surroundings 293.15 K, closed-form view factor `F_12 = 0.99801`
//! (Hottel / Howell C-11, aspect ratio 1000).
//!
//! Infinite plates: `q = σ(T_1⁴ − T_2⁴)/(1/ε_1 + 1/ε_2 − 1) = 441.03 W/m²`. The finite plates lose 0.2 % of their
//! view to the black surroundings, which an independent numpy radiosity solve of the 3-surface problem (plate 1,
//! plate 2, environment of area `ΣA_iF_i∞`) gives as 442.698 W/m² leaving plate 1 and 439.901 W/m² reaching
//! plate 2. The run reproduces these to 1e-3 (same equations, solver tolerance) and the ideal value to 0.6 %.
//! Heat flow convention: the Fixed Temperature channel 'heat flow out' is the heat the node absorbs from the network
//! (negative for the hot plate that feeds it).

use crate::common::*;

#[test]
fn s2s_parallel_plates_model_exchange() {
    let p = demo_id("th_s2s_parallel_plates");
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    let r = run(&p, 0);
    let area = 1.0e4;
    let q1 = -last(&r, "Plate1_400K", "heat flow out") / area;
    let q2 = last(&r, "Plate2_300K", "heat flow out") / area;
    assert!((q1 - 442.698).abs() < 1e-3 * 442.698, "plate 1: {q1} W/m² vs 442.698");
    assert!((q2 - 439.901).abs() < 1e-3 * 439.901, "plate 2: {q2} W/m² vs 439.901");
    let ideal = 5.670_374_419e-8 * (400f64.powi(4) - 300f64.powi(4)) / (1.0 / 0.8 + 1.0 / 0.5 - 1.0);
    assert!(
        (q1 - ideal).abs() < 6e-3 * ideal && (q2 - ideal).abs() < 6e-3 * ideal,
        "{q1}, {q2} vs infinite plates {ideal}"
    );
    assert!(q1 > q2, "the surroundings take the difference: {q1} vs {q2}");
}

//! End-to-end `th_s2s_enclosure` run (example `th_s2s_cube_reradiating`): unit cube, `ε = 0.8` on all faces,
//! x0 at 600 K, x1 at 300 K, the four side walls adiabatic. Closed-form view factors (opposite 0.19982, adjacent
//! 0.20004).
//!
//! By symmetry the walls share one radiosity: the network `1 – (A_1F_12 ‖ (R_1r + R_2r)) – 2` with
//! `R_1r = R_2r = 1/(A F_1r)`, `F_1r = 1 − F_12`, gives `Q = σ(T_1⁴ − T_2⁴)/[2(1 − ε)/(εA) + R_mid]` = 3179.41 W
//! (evaluated independently in numpy), and the walls sit at `T_r = ((T_1⁴ + T_2⁴)/2)^{1/4} = 512.243 K`
//! (`J_1 + J_2 = E_b1 + E_b2` for equal emissivity and `Q_1 = −Q_2`). The enclosure is closed: the hot face loses
//! exactly what the cold face absorbs.

use crate::common::*;

#[test]
fn s2s_cube_reradiating_model() {
    let p = demo_id("th_s2s_cube_reradiating");
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    let r = run(&p, 0);
    let q_hot = -last(&r, "Face_x0_600K", "heat flow out");
    let q_cold = last(&r, "Face_x1_300K", "heat flow out");
    assert!((q_hot - 3179.4146).abs() < 1e-5 * 3179.4146, "hot face {q_hot} W vs 3179.4146");
    assert!((q_cold - q_hot).abs() < 1e-6 * q_hot, "closed enclosure: {q_hot} W out, {q_cold} W in");
    let tr = (0.5 * (600f64.powi(4) + 300f64.powi(4))).powf(0.25);
    for face in ["y0", "y1", "z0", "z1"] {
        let t = last(&r, &format!("Cube [{face}]"), "temperature");
        assert!((t - tr).abs() < 0.01, "wall {face}: {t} K vs {tr} K");
    }
}

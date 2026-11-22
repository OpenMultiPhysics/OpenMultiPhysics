//! DC generator braking a Chrono flywheel into a resistor: ω = ω₀·exp(−t/τ), τ = J·(R_a + R_L)/k² = 1 s,
//! and the load resistor takes R_L/(R_a + R_L) of the initial kinetic energy ½·J·ω₀² = 40 J.

mod common;
use common::*;

#[test]
fn dc_generator_braking() {
    let p = demo_id("el_dc_generator_brake");
    let r = run(&p, 0);
    assert!(r.error.is_none(), "{:?}", r.error);
    let w = channel(&r, "Flywheel", "speed");
    for (t, wi) in r.time.iter().zip(&w) {
        let exact = 200.0 * (-t).exp();
        assert!((wi - exact).abs() < 0.01 * 200.0, "t = {t}: {wi} vs {exact}");
    }
    let e = last(&r, "LoadCurrent", "energy");
    let expect = 0.8 * 0.5 * 2e-3 * 200.0f64.powi(2) * (1.0 - (-2.0f64 * 3.0).exp());
    assert!(rel(e, expect) < 0.02, "load energy {e} vs {expect}");
}

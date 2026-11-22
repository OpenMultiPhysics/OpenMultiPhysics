//! RC step response: v_C(t) = V·(1 − exp(−t/RC)) with R = 1 kΩ, C = 1 µF, V = 5 V.

mod common;
use common::*;

#[test]
fn rc_step_response() {
    let p = demo_id("el_rc_step");
    let r = run(&p, 0);
    let v = channel(&r, "C1", "voltage");
    let tau = 1e-3;
    for (t, vc) in r.time.iter().zip(&v) {
        let exact = 5.0 * (1.0 - (-t / tau).exp());
        assert!((vc - exact).abs() < 0.01, "t = {t}: {vc} vs {exact}");
    }
    // energy stored 1/2 C V² at the end (5 τ)
    let e = last(&r, "C1", "energy");
    assert!(rel(e, 0.5 * 1e-6 * (5.0 * (1.0 - (-5.0f64).exp())).powi(2)) < 5e-3, "energy {e}");
}

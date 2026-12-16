//! Electrode `pin` of a voltage boundary condition wired to a circuit node, as set up by the example
//! `fe_capacitor_electrode_pin_rc_charging`: a finite-element parallel-plate capacitor (A = 20 x 20 mm, d = 1 mm,
//! eps_r = 100, insulating side faces) charged from V0 = 10 V through R = 100 kOhm.
//!
//! Physics: for linear tetrahedra in the uniform field of the plates the part capacitance is C = eps_r eps_0 A / d
//! = 354.2 pF (relative tolerance 1e-6). With the pin wired the electrode takes the circuit node voltage, and the node
//! follows the RC law V(t) = V0 (1 - exp(-t/tau)), tau = R C = 35.42 us; sampled at tau, 2 tau, 4 tau and 5 tau within
//! 2e-3 V0 (the circuit engine is second order and the step is tau/100, so the observed error is far smaller; the
//! tolerance is the one of the equivalent circuit-only checks). The electrode charge is Q = C V (1e-6 relative:
//! the field is solved at every step on the node voltage), the bottom electrode carries -Q (|Q_top + Q_bottom| <= 1e-9 |Q|),
//! the stored energy is W = C V^2 / 2 (1e-6 of C V0^2 / 2) and the resistor current is (V0 - V) / R (1e-3 of V0 / R).

use crate::common::*;

#[test]
fn capacitor_electrode_pin() {
    let e0 = 8.8541878128e-12;
    let (d, w, eps_r, r_ohm, v0) = (1e-3_f64, 0.02_f64, 100.0_f64, 1e5_f64, 10.0_f64);
    let c = eps_r * e0 * w * w / d;
    let tau = r_ohm * c;
    let r = run(&demo_id("fe_capacitor_electrode_pin_rc_charging"), 0);
    let cap = last(&r, "Capacitor", "capacitance C");
    assert!(rel(cap, c) < 1e-6, "C = {cap} F, expected eps A / d = {c} F");
    let v = channel(&r, "Top plate", "surface potential (mean)");
    let q = channel(&r, "Top plate", "charge Q");
    let qb = channel(&r, "Bottom plate", "charge Q");
    let w_el = channel(&r, "Capacitor", "stored energy W");
    let i_r = channel(&r, "R", "current");
    for frac in [1.0, 2.0, 4.0, 5.0] {
        let k = index_at_time(&r.time, frac * tau);
        let t = r.time[k];
        let exact = v0 * (1.0 - (-t / tau).exp());
        assert!(
            (v[k] - exact).abs() < 2e-3 * v0,
            "t = {t} s: V = {} V, expected V0 (1 - e^(-t/tau)) = {exact} V",
            v[k]
        );
        assert!(rel(q[k], c * v[k]) < 1e-6, "t = {t} s: Q = {} C, C V = {} C", q[k], c * v[k]);
        assert!((q[k] + qb[k]).abs() <= 1e-9 * q[k].abs(), "t = {t} s: Q_top = {} C, Q_bottom = {} C", q[k], qb[k]);
        assert!((w_el[k] - 0.5 * c * v[k] * v[k]).abs() <= 1e-6 * 0.5 * c * v0 * v0, "t = {t} s: W = {} J", w_el[k]);
        assert!((i_r[k] - (v0 - v[k]) / r_ohm).abs() <= 1e-3 * v0 / r_ohm, "t = {t} s: I = {} A", i_r[k]);
    }
}

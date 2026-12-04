//! Piecewise-linear diode channels in forward conduction: the full-bridge rectifier of the `el_rectifier` example
//! (V_f = 0.9 V, r_d = 20 mΩ, junction temperature model on) reports the voltage and current of each diode from anode
//! to cathode, like the Shockley diode, so that
//! * the current is positive in conduction and the voltage is positive too, and above 0.4 V (V_f falls by 2 mV/K with the
//!   junction temperature, which reaches ≈ 265 °C in the 130 A inrush pulse: 0.9 − 0.48 V),
//! * the product v·i is never negative (a passive device) and equals the reported conduction loss,
//! * in the bridge the diodes of a diagonal carry the same current (D1 with D4, D2 with D3), and the first charging
//!   pulse into the empty 2.2 mF capacitor is ≈ 130 A (example description).
//! The negated channels of the old code (voltage and current of the switch drain-source pair) fail every one of these.

use crate::common::*;

#[test]
fn pwl_diode_voltage_and_current_positive_in_conduction() {
    let r = run(&demo_id("el_rectifier"), 0);
    let ch = |d: &str, n: &str| channel(&r, d, n);
    for d in ["D1", "D2", "D3", "D4"] {
        let (v, i, p) = (ch(d, "voltage"), ch(d, "current"), ch(d, "conduction loss"));
        let mut n_on = 0;
        for k in 0..v.len() {
            assert!(i[k] > -1e-3, "{d}: negative current {} A at t = {}", i[k], r.time[k]);
            assert!(v[k] * i[k] > -1e-6, "{d}: v·i = {} W at t = {} (negated channels)", v[k] * i[k], r.time[k]);
            if i[k] > 1.0 {
                n_on += 1;
                assert!(v[k] > 0.4, "{d}: forward voltage {} V at {} A, t = {}", v[k], i[k], r.time[k]);
                assert!(rel(p[k], v[k] * i[k]) < 1e-6, "{d}: conduction loss {} W vs v·i = {} W", p[k], v[k] * i[k]);
            }
        }
        assert!(n_on > 20, "{d} conducts in only {n_on} samples");
    }
    // diagonal pairs carry the same current
    let peak = ch("D1", "current").iter().cloned().fold(0.0, f64::max);
    for (a, b2) in [("D1", "D4"), ("D2", "D3")] {
        let (ia, ib) = (ch(a, "current"), ch(b2, "current"));
        for k in 0..ia.len() {
            assert!((ia[k] - ib[k]).abs() < 1e-3 * peak, "{a} {} A vs {b2} {} A at t = {}", ia[k], ib[k], r.time[k]);
        }
    }
    assert!(peak > 120.0 && peak < 140.0, "first charging pulse {peak} A, the example description says ≈ 130 A");
}

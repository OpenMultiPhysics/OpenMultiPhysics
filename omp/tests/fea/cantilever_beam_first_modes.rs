//! cantilever beam first modes.

use crate::common::*;

#[test]
fn cantilever_beam_first_modes() {
    let r = run(&demo("Cantilever beam"), 0);
    let (e, rho, l): (f64, f64, f64) = (100e6, 1000.0, 6.0);
    let f = |b: f64, h: f64| {
        1.87510407f64.powi(2) / (2.0 * std::f64::consts::PI * l * l) * (e * b * h.powi(3) / 12.0 / (rho * b * h)).sqrt()
    };
    let weak = f(0.3, 0.05);
    let strong = f(0.05, 0.3);
    assert_rel_below(r.modes[0].freq, weak, 5e-4, "weak-axis first bending frequency");
    assert_rel_below(r.modes[1].freq, strong, 5e-4, "strong-axis first bending frequency");
}

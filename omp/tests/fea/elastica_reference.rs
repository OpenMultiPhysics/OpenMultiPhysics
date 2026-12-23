//! The elastica reference used by the large-deflection tests reproduces the tabulated values
//! of Bisshopp & Drucker (1945): P·L²/EI = 1 → δ/L = 0.3017, Δ/L = 0.0564.

use crate::common::*;

#[test]
fn elastica_reference() {
    let (d, s) = elastica_tip(1.0);
    assert!((d - 0.3017).abs() < 5e-4 && (s - 0.0564).abs() < 5e-4, "{d} {s}");
    // small loads: Euler-Bernoulli δ/L = α/3
    let (d, _) = elastica_tip(1e-3);
    assert_rel_below(d, 1e-3 / 3.0, 1e-3, "small-load tip deflection vs alpha/3");
}

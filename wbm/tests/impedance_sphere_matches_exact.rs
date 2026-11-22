//! WBM validation: impedance sphere matches exact.

mod common;
use common::*;

#[test]
fn impedance_sphere_matches_exact() {
    let e = rel_error("impedance_sphere", 400.0, 1.5);
    assert!(e < 1e-4, "{e}");
}

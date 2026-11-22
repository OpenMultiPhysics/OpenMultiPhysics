//! WBM validation: radiators and multidomain duct are exact.

mod common;
use common::*;

#[test]
fn radiators_and_multidomain_duct_are_exact() {
    assert!(rel_error("pulsating_cyl", 300.0, 1.0) < 1e-10);
    assert!(rel_error("pulsating_sphere", 500.0, 1.0) < 1e-10);
    assert!(rel_error("duct2d", 400.0, 2.0) < 1e-10);
}

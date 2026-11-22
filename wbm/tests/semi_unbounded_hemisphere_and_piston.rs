//! WBM validation: semi unbounded hemisphere and piston.

mod common;
use common::*;

#[test]
fn semi_unbounded_hemisphere_and_piston() {
    let e = rel_error("hemisphere_baffle", 400.0, 1.5);
    assert!(e < 1e-4, "{e}");
    let e = rel_error("piston_baffle", 500.0, 2.0);
    assert!(e < 1e-2, "{e}");
}

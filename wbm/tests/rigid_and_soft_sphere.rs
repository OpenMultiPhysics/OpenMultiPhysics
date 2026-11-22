//! WBM validation: rigid and soft sphere.

mod common;
use common::*;

#[test]
fn rigid_and_soft_sphere() {
    assert!(rel_error("sphere_rigid", 400.0, 2.0) < 1e-4);
    assert!(rel_error("sphere_soft", 400.0, 2.0) < 1e-4);
}

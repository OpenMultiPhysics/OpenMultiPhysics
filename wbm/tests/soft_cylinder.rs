//! WBM validation: soft cylinder.

mod common;
use common::*;

#[test]
fn soft_cylinder() {
    assert!(rel_error("cyl_soft", 500.0, 2.0) < 1e-4);
}

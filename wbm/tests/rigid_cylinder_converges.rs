//! WBM validation: rigid cylinder converges.

mod common;
use common::*;

#[test]
fn rigid_cylinder_converges() {
    let e1 = rel_error("cyl_rigid", 500.0, 1.0);
    let e3 = rel_error("cyl_rigid", 500.0, 3.0);
    assert!(e3 < 1e-6 && e3 < e1, "e1={e1} e3={e3}");
}

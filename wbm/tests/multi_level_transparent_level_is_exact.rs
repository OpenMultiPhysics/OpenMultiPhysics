//! WBM validation: multi level transparent level is exact.

mod common;
use common::*;

#[test]
fn multi_level_transparent_level_is_exact() {
    let e = rel_error("ml_transparent", 400.0, 2.0);
    assert!(e < 1e-3, "{e}");
}

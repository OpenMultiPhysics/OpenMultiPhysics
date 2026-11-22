//! WBM validation: hybrid fe wb matches exact.

mod common;
use common::*;

#[test]
fn hybrid_fe_wb_matches_exact() {
    let e = rel_error("fe_monopole", 250.0, 1.5);
    assert!(e < 1e-2, "monopole {e}");
    let e = rel_error("fe_sphere", 300.0, 1.5);
    assert!(e < 1e-2, "sphere {e}");
}

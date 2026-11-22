//! static tet beam deflection.

mod common;
use common::*;

#[test]
fn static_tet_beam_deflection() {
    // demo_FEA_basic: tetrahedral cantilever, δ = FL³/(3EI) (linear tets are stiffer)
    let r = run(&demo("Tetrahedral beam"), 0);
    let d = channel(&r, "Bar", "tip mean displacement z");
    let ei = 2.1e11 * 0.1f64.powi(4) / 12.0;
    let exact = -1e4 / (3.0 * ei);
    let got = *d.last().unwrap();
    assert!(got < 0.0 && got / exact > 0.5 && got / exact < 1.05, "{got} vs {exact}");
}

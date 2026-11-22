//! elastic block keeps degenerate bending pairs.

mod common;
use common::*;

#[test]
fn elastic_block_keeps_degenerate_bending_pairs() {
    let r = run(&demo("Elastic block"), 0);
    assert!(r.modes.len() >= 4);
    assert!((r.modes[0].freq - r.modes[1].freq).abs() / r.modes[0].freq < 1e-6);
    // coarse hexahedra are stiffer than Euler-Bernoulli (22.8 Hz)
    assert!(r.modes[0].freq > 22.0 && r.modes[0].freq < 27.0, "{}", r.modes[0].freq);
}

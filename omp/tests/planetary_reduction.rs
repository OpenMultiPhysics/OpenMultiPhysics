//! planetary reduction.

mod common;
use common::*;

#[test]
fn planetary_reduction() {
    let r = run(&demo("Planetary gear"), 0);
    let carrier = channel(&r, "Carrier", "speed");
    let sun = channel(&r, "Sun", "speed");
    // ring held by the brake: ω_carrier = ω_sun / (1 − t0), t0 = −2.5
    let (wc, ws) = (*carrier.last().unwrap(), *sun.last().unwrap());
    assert!((wc - ws / 3.5).abs() < 1e-3 * ws, "{wc} vs {}", ws / 3.5);
}

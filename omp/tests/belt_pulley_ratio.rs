//! Belt pulley (ChLinkLockPulley) of the gear-train example: gear B (r = 0.2 m) turning at −3 rad/s
//! drives wheel C (r = 0.15 m) through an inextensible belt at ω_C = (r_B/r_C)·ω_B = −4 rad/s.

mod common;
use common::*;

#[test]
fn belt_pulley_ratio() {
    let r = run(&demo_id("gears"), 0);
    let (wb, wc) = (last(&r, "GearB", "angular velocity z"), last(&r, "WheelC", "angular velocity z"));
    assert!(rel(wb, -3.0) < 1e-3, "gear B: {wb}");
    assert!(rel(wc, 0.2 / 0.15 * wb) < 1e-3, "wheel C: {wc} vs {}", 0.2 / 0.15 * wb);
}

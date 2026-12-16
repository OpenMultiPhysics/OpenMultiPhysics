//! A roller (partial support) on the translational nodes of an FE part reports the force the support exerts on the
//! part, like a full support: + along the support direction.
//!
//! Model: the Warren truss example (`truss`: ChElementBar bars, pinned at the left joint by a Fixed Support, held by
//! a roller at the right joint that leaves x free, 10 kN downward at mid-span, static, no gravity). The truss is
//! statically determinate and the load is at mid-span, so by symmetry of the moments about either support
//!     R_left = R_right = F / 2 = 5 kN, both upward (+z),
//! and the sum of the vertical reactions equals the load (equilibrium). The in-plane guide only holds the joints in
//! y, which carries no load. Source: statics of a simply supported truss.
//!
//! Tolerance: 1e-3 of the load. The reactions come from the bar forces at the supported nodes, the statics is linear
//! (`static_nonlinear = false`), so only solver precision remains (the example's own check, Σ N²L/(E·A·F), gives
//! 1.05 mm at mid-span).
//!
//! Before the bridge fix (`omp_item_get` reading GetReaction1 for node links of subtype 2, ChLinkNodeFrameGeneric) the
//! roller reported −F/2 (obtained with the binary built before the fix: Roller Fz = −5.000e3 N, left support
//! +5.000e3 N), so this test fails without the fix.

use crate::common::*;

#[test]
fn support_reaction_sign_roller() {
    let p = demo_id("truss");
    let load = 1e4;
    let r = run(&p, 0);
    let applied = last(&r, "Load", "applied force");
    assert!(rel(applied, load) < 1e-9, "applied load {applied} N");
    // the pin at the left joint is the Fixed Support that is neither the roller nor the in-plane guide
    let pin = p
        .components
        .iter()
        .find(|c| c.kind == "fixed_support" && c.name != "Roller" && c.name != "In-plane guide")
        .expect("left support")
        .name
        .clone();
    let (fl, fr) = (last(&r, &pin, "reaction Fz"), last(&r, "Roller", "reaction Fz"));
    assert!((fl - 0.5 * load).abs() < 1e-3 * load, "left support: Fz = {fl} N vs +{} N", 0.5 * load);
    assert!(
        (fr - 0.5 * load).abs() < 1e-3 * load,
        "roller: Fz = {fr} N vs +{} N (the sign was reversed before the fix)",
        0.5 * load
    );
    assert!((fl + fr - load).abs() < 1e-3 * load, "vertical equilibrium: {fl} + {fr} N vs {load} N");
    // the roller leaves x free: no horizontal force; the guide carries nothing
    assert!(last(&r, "Roller", "reaction Fx").abs() < 1e-3 * load, "roller Fx = {}", last(&r, "Roller", "reaction Fx"));
    assert!(last(&r, "In-plane guide", "reaction Fy").abs() < 1e-3 * load);
}

//! Support reaction of a simply supported BST thin-shell square plate: linear static, a = 0.5 m, element size
//! 0.02 m, h = 2 mm, E = 2.1e11 Pa, ν = 0.3, uniform pressure q = 0.02 Pa on the whole surface and one fixed support
//! on all four edges (translations fixed, rotations free). The support reaction balances the applied load,
//! R_z = q·a² = 0.02·0.25 = 5e-3 N (the share of the pressure on the edge nodes included). The load is small so that
//! the geometrically nonlinear element forces used for the reaction stay linear. Reference: static equilibrium of
//! Kirchhoff plate theory (Timoshenko & Woinowsky-Krieger). Tolerances: the load resultant is exact (1e-9) and the
//! reaction balances it to 1e-6 relative (equilibrium of the linear solve).

use crate::common::*;

#[test]
fn bst_plate_support_reaction_balances_load() {
    // small load: the reaction is evaluated from the (geometrically nonlinear) element forces
    let (a, q) = (0.5, 0.02);
    let r = bst_square_plate(a, q, false);
    let load = last(&r, "Load", "resultant force z");
    let reaction = last(&r, "Support", "reaction Fz");
    println!("load {load:.9e} N, reaction {reaction:.9e} N");
    assert!(rel(load, -q * a * a) < 1e-9, "applied load {load}");
    assert!((reaction + load).abs() < 1e-6 * load.abs(), "reaction {reaction:.9e} vs load {load:.9e}");
}

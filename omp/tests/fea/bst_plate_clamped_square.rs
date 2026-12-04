//! Square BST thin-shell plate clamped on its four edges under a uniform pressure: linear static, a = 0.5 m, element
//! size 0.02 m, h = 2 mm, E = 2.1e11 Pa, ν = 0.3, q = 0.02 Pa (a fixed support with fixed rotations clamps the BST
//! edges). Kirchhoff plate theory (Timoshenko & Woinowsky-Krieger), D = E·h³/(12(1 − ν²)) = 153.85 N·m: centre
//! deflection w = 0.00126·q·a⁴/D = 1.024e-8 m, and the support reaction equals the applied load q·a² = 5e-3 N. The load
//! is small so that the geometrically nonlinear element forces used for the reaction stay linear. Tolerances: 3 % on
//! the deflection (discretization error of the coarse triangle mesh), 1e-6 on the reaction (equilibrium).

use crate::common::*;

#[test]
fn bst_plate_clamped_square() {
    let (a, q) = (0.5, 0.02);
    let r = bst_square_plate(a, q, true);
    let exact = 0.00126 * q * a.powi(4) / bst_plate_stiffness(0.3);
    let w = last(&r, "Plate", "part max displacement |u|");
    println!("clamped square plate: w = {w:.6e} ({:.4}× plate theory)", w / exact);
    assert!(rel(w, exact) < 0.03, "{w:.6e} vs {exact:.6e}");
    let reaction = last(&r, "Support", "reaction Fz");
    assert!(rel(reaction, q * a * a) < 1e-6, "reaction {reaction:.9e}");
}

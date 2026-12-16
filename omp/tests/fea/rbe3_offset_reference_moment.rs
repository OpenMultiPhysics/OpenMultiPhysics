//! Distributing coupling (RBE3) with a reference point off the face: the force on the reference body reaches the face as
//! the force through the centroid of the face plus the couple of the offset (static equivalence).
//!
//! A steel cantilever (1 x 0.05 x 0.05 m, Hexa 8 corotational, E = 210 GPa, nu = 0.3) is loaded by F = 1 kN in -z at a
//! reference body placed at r = (a, d, 0) from the centroid of its tip face. The statics of the face give
//! * the force F = 1 kN through the coupling and the support (z),
//! * the couple M = r x F = (-F d, F a, 0): the coupling reports the reaction on the reference with the opposite
//!   sign, (+F d, -F a, 0), about the face centroid. For (a, d) = (0.1, 0.08) m: 80 N m about x (torsion) and 100 N m
//!   about y (bending), none about z.
//! Mirroring the offset reverses both torques; a reference at the centroid (a = d = 0) carries no torque. The moment
//! also bends the beam: with the offset a along x only, the reference point sags by
//! F (L^3/3 + a L^2 + a^2 L) / (E I) (Euler beam: tip load plus the tip moment F a), I = h^4/12; the Hexa 8 mesh is
//! 3.5 to 4 % too stiff for this slender bar (see rbe3_cantilever_matches_nodal_load), so 6 % is allowed, while a
//! coupling that dropped the moment would sag by F L^3 / (3 E I), 54 % less.
//! Tolerances: 1e-3 on forces and torques (the constraint reaction is accurate to 2e-5 in the static solve), 1 % of
//! |T| for the torque about z (a small tilt of the reference turns the x torque into it).

use crate::common::*;

const L: f64 = 1.0;
const H: f64 = 0.05;
const P: f64 = 1e3;

/// The example with the reference body and its force moved to the offset (a, d) from the centroid of the tip face.
fn offset_run(a: f64, d: f64) -> CaseResult {
    let mut p = demo_id("tie_rbe3_offset_moment");
    let at = v3(L + a, H / 2.0 + d, H / 2.0);
    for (name, key) in [("Reference", "pos"), ("TipLoad", "point")] {
        let id = p.components.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("component {name}")).id;
        p.set(id, key, at.clone());
    }
    run(&p, 0)
}

#[test]
fn rbe3_offset_reference_transfers_force_and_couple() {
    let (a, d) = (0.1, 0.08);
    let r = offset_run(a, d);
    let (fz, tx, ty, tz) = (
        last(&r, "RBE3", "reaction Fz"),
        last(&r, "RBE3", "reaction Tx"),
        last(&r, "RBE3", "reaction Ty"),
        last(&r, "RBE3", "reaction Tz"),
    );
    assert!(rel(fz, P) < 1e-3, "force through the coupling {fz} N vs {P} N");
    assert!(rel(tx, P * d) < 1e-3, "torque about x {tx} N m vs F d = {}", P * d);
    assert!(rel(ty, -P * a) < 1e-3, "torque about y {ty} N m vs -F a = {}", -P * a);
    assert!(tz.abs() < 1e-2 * P * a.hypot(d), "torque about z {tz} N m");
    // the support carries the whole force
    let support = r
        .channels
        .iter()
        .find(|c| c.name == "reaction Fz" && c.comp.starts_with("Support"))
        .map(|c| c.comp.clone())
        .expect("support channel");
    assert!(rel(last(&r, &support, "reaction Fz"), P) < 1e-3, "support reaction vs the load");

    // mirrored offset: both torques change sign
    let m = offset_run(-a, -d);
    let (mtx, mty) = (last(&m, "RBE3", "reaction Tx"), last(&m, "RBE3", "reaction Ty"));
    assert!(rel(mtx, -P * d) < 1e-3, "mirrored torque about x {mtx} N m vs {}", -P * d);
    assert!(rel(mty, P * a) < 1e-3, "mirrored torque about y {mty} N m vs {}", P * a);
    assert!(rel(last(&m, "RBE3", "reaction Fz"), P) < 1e-3, "mirrored force");

    // reference at the centroid: no couple
    let c = offset_run(0.0, 0.0);
    for ch in ["reaction Tx", "reaction Ty", "reaction Tz"] {
        let t = last(&c, "RBE3", ch);
        assert!(t.abs() < 1e-6 * P * L, "centred reference: {ch} = {t} N m");
    }
}

#[test]
fn rbe3_offset_reference_bends_the_beam_by_the_couple() {
    let (e, i) = (2.1e11f64, H.powi(4) / 12.0);
    let a = 0.3;
    let r = offset_run(a, 0.0);
    let sag = H / 2.0 - last(&r, "Reference", "position z");
    let with_moment = P * (L.powi(3) / 3.0 + a * L * L + a * a * L) / (e * i);
    let without_moment = P * L.powi(3) / (3.0 * e * i);
    assert!(rel(sag, with_moment) < 0.06, "sag of the reference {sag} m vs beam with the couple {with_moment} m");
    assert!(
        sag > 1.5 * without_moment,
        "sag {sag} m is no larger than the tip-force deflection {without_moment} m: the couple is missing"
    );
    assert!(rel(last(&r, "RBE3", "reaction Ty"), -P * a) < 1e-3, "torque about y");
}

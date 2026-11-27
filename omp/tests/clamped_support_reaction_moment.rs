//! Reactions of a fully clamped edge (Fixed Support on the rotational nodes of a shell edge): a
//! cantilever plate (length L) loaded by a total force P along −z on its free edge needs the
//! support force Fz = P and the moment My = −P·(L + u_x) ≈ −P·L about the clamped edge (static
//! equilibrium; the small deflection changes the lever arm by u_x only).

mod common;
use common::*;

#[test]
fn clamped_support_reaction_moment() {
    let (l, w, p) = (0.6f64, 0.4f64, 5.0f64);
    let mut bld = B::new("plate", "");
    let pl = bld.add("plate", "Plate", 300.0, 200.0, &[("lx", n(l)), ("ly", n(w)), ("nx", i(12)), ("ny", i(8)), ("t", n(0.004))]);
    let clamp = bld.add("fixed_support", "Clamp", 100.0, 200.0, &[]);
    bld.con(clamp, "to", pl, "edge x0");
    let ld = bld.add("force", "Load", 500.0, 200.0, &[("dir", v3(0.0, 0.0, -p)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(ld, "to", pl, "edge x1");
    let mut prj = bld.p;
    // nonlinear statics: equilibrium of the (corotational) element forces in the deformed state
    static_study(&mut prj);
    let r = run(&prj, 0);
    let fz = last(&r, "Clamp", "reaction Fz");
    let my = last(&r, "Clamp", "reaction Ty");
    let (mx, mz) = (last(&r, "Clamp", "reaction Tx"), last(&r, "Clamp", "reaction Tz"));
    assert!(rel(fz, p) < 1e-3, "Fz = {fz} vs {p}");
    assert!(rel(my, -p * l) < 1e-2, "My = {my} vs {}", -p * l);
    assert!(mx.abs() < 1e-3 * p * l && mz.abs() < 1e-3 * p * l, "Mx = {mx}, Mz = {mz}");
}

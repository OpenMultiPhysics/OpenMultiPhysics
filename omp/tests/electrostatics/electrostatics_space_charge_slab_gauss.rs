//! Space charge in a parallel-plate gap (scalar Tetra 4_P field, static, `space_charge` kind): a dielectric slab
//! (thickness d, cross section A = w², ε = 3 ε0, insulating side faces) with a uniform free charge density ρ between an
//! electrode at V0 (x = 0) and a grounded one (x = d). Poisson's equation −ε V″ = ρ gives
//!     V(x) = ρ x (d − x) / (2 ε) + V0 (1 − x / d),
//! and Gauss's law at the electrodes (charge of an electrode = the flux of D into it, here with the sign convention of
//! the plate-capacitor tests, Q+ = +C V0 without space charge):
//!     Q+ = C V0 − ρ A d / 2,   Q0 = −C V0 − ρ A d / 2,   Q+ + Q0 = −ρ A d,   C = ε A / d.
//! The part's free charge (total) balances the electrodes, Q+ + Q0 + Q_free = 0, so it equals +ρ A d, and the source's
//! 'total charge' is ρ times the region volume.
//! Tolerance 1e-6 of the largest charge: all of these are exact for linear tetrahedra on any mesh. The unit-potential
//! function φ of the electrode is exactly 1 − x/d (as in the plate capacitor), the lumped nodal load of ρ integrates a
//! linear function exactly, and the residual charge of the electrode is Q+ = φᵀ(K V − f) = C V0 − ρ ∫φ dV with
//! ∫φ dV = A d / 2; the same with φ = x/d for the ground electrode. Only the solver tolerance remains.

use crate::common::*;

#[test]
fn electrostatics_space_charge_slab_gauss() {
    let e0 = 8.8541878128e-12;
    let (d, w, v0, rho) = (0.01f64, 0.003f64, 50.0f64, 1e-5f64);
    let eps = 3.0 * e0;
    let area = w * w;
    let mut bld = B::new("space charge slab", "");
    let bl = bld.add(
        "fe_solid",
        "Dielectric",
        300.0,
        100.0,
        &[
            ("physics", ch("Scalar field: electrostatics (Tetra 4_P)")),
            ("element", ch("Tetra 4_P (scalar field)")),
            ("size", n(0.001)),
            ("min_size", n(0.001)),
            ("eps", n(eps)),
        ],
    );
    let slab = fe::Area {
        name: "slab".into(),
        sel: vec![fe::Selector::Box { min: [-1.0; 3], max: [1.0; 3] }],
        surface_only: false,
    };
    bld.set_fe(
        bl,
        solid_box(
            [0.0; 3],
            [d, w, w],
            vec![
                plane_area("plus", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("zero", [d, 0.0, 0.0], [1.0, 0.0, 0.0]),
                slab,
            ],
        ),
    );
    let v1 = bld.add("voltage_bc", "Plus", 100.0, 100.0, &[("V", f(FnSpec::Const { v: v0 }))]);
    bld.con(v1, "surface", bl, "plus");
    let v2 = bld.add("voltage_bc", "Ground", 500.0, 100.0, &[("V", f(FnSpec::Const { v: 0.0 }))]);
    bld.con(v2, "surface", bl, "zero");
    let cloud = bld.add("space_charge", "Cloud", 300.0, 0.0, &[("rho", f(FnSpec::Const { v: rho }))]);
    bld.con(cloud, "region", bl, "slab");
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.static_nonlinear = false;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    let c = eps * area / d;
    let (q_plus, q_zero) = (c * v0 - rho * area * d / 2.0, -c * v0 - rho * area * d / 2.0);
    let scale = c * v0 + rho * area * d;
    let tol = 1e-6 * scale;
    let got_plus = last(&r, "Plus", "charge Q");
    let got_zero = last(&r, "Ground", "charge Q");
    assert!((got_plus - q_plus).abs() < tol, "Q+ = {got_plus} C, expected C V0 − ρ A d/2 = {q_plus} C");
    assert!((got_zero - q_zero).abs() < tol, "Q0 = {got_zero} C, expected −C V0 − ρ A d/2 = {q_zero} C");
    // Gauss: the electrodes carry minus the free charge of the cloud
    let sum = got_plus + got_zero;
    assert!((sum + rho * area * d).abs() < tol, "Q+ + Q0 = {sum} C, expected −ρ A d = {} C", -rho * area * d);
    let free = last(&r, "Dielectric", "free charge (total)");
    assert!((free - rho * area * d).abs() < tol, "free charge {free} C, expected ρ A d = {} C", rho * area * d);
    let injected = last(&r, "Cloud", "total charge");
    assert!(
        (injected - rho * area * d).abs() < tol,
        "total charge of the cloud {injected} C, expected ρ A d = {} C",
        rho * area * d
    );
    assert!(rel(last(&r, "Cloud", "applied charge density"), rho) < 1e-12);
    // the two-terminal capacitance is that of the charge-free gap
    let got_c = last(&r, "Dielectric", "capacitance C");
    assert!(rel(got_c, c) < 1e-6, "C = {got_c} F, expected ε A / d = {c} F");
}

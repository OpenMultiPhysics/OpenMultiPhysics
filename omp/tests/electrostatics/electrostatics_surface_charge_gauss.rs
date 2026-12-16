//! Surface charge on a free face (scalar Tetra 4_P field, static, `surface_charge` kind): a dielectric slab (thickness
//! d, cross section A = w², ε = 3 ε0, insulating side faces) with a grounded electrode at x = 0 and the face x = d free
//! (no electrode) carrying the free surface charge σ_s. Gauss's law over a pillbox on the free face with no field
//! outside (the face is an insulating boundary) gives D·n = −σ_s inside, so the field is uniform and points from the
//! charge to the ground:
//!     E_x = −σ_s / ε,   V(x) = σ_s x / ε,   |E| = σ_s / ε,
//!     Q_ground = −σ_s A (the induced charge),   W = ½ ε E² A d = σ_s² A d / (2 ε),
//! and the part's free charge (total), which balances the electrode (Q_ground + Q_free = 0), is +σ_s A; the source's
//! 'total charge' is σ_s times the area of its face.
//! Tolerance 1e-6 relative: the solution V = σ_s x / ε is linear, which linear tetrahedra reproduce exactly on any
//! mesh, and the face load (lumped equally on the facet nodes) is exact for it. With a single electrode the unit
//! potential function is φ = 1 everywhere, so the residual charge of the electrode is Q = φᵀ(K V − f) = −Σf = −σ_s A
//! (the rows of K sum to zero). Only the solver tolerance remains.

use crate::common::*;

#[test]
fn electrostatics_surface_charge_gauss() {
    let e0 = 8.8541878128e-12;
    let (d, w, sigma_s) = (0.01f64, 0.003f64, 1e-7f64);
    let eps = 3.0 * e0;
    let area = w * w;
    let mut bld = B::new("surface charge slab", "");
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
    bld.set_fe(
        bl,
        solid_box(
            [0.0; 3],
            [d, w, w],
            vec![
                plane_area("ground", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("free face", [d, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ],
        ),
    );
    let g = bld.add("voltage_bc", "Ground", 100.0, 100.0, &[("V", f(FnSpec::Const { v: 0.0 }))]);
    bld.con(g, "surface", bl, "ground");
    let sc = bld.add("surface_charge", "Film", 500.0, 100.0, &[("sigma_s", f(FnSpec::Const { v: sigma_s }))]);
    bld.con(sc, "surface", bl, "free face");
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.static_nonlinear = false;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    let q_charge = sigma_s * area;
    let q_ground = last(&r, "Ground", "charge Q");
    assert!(
        q_ground < 0.0,
        "a positive surface charge must induce a negative charge on the ground electrode: {q_ground} C"
    );
    assert!(rel(q_ground, -q_charge) < 1e-6, "Q_ground = {q_ground} C, expected −σ_s A = {} C", -q_charge);
    let free = last(&r, "Dielectric", "free charge (total)");
    assert!(rel(free, q_charge) < 1e-6, "free charge {free} C, expected σ_s A = {q_charge} C");
    let injected = last(&r, "Film", "total charge");
    assert!(rel(injected, q_charge) < 1e-6, "total charge of the film {injected} C, expected σ_s A = {q_charge} C");
    assert!(rel(last(&r, "Film", "applied charge density"), sigma_s) < 1e-12);
    let e = sigma_s / eps;
    for stat in ["max", "mean"] {
        let got = last(&r, "Dielectric", &format!("electric field |E| {stat}"));
        assert!(rel(got, e) < 1e-6, "|E| {stat} = {got} V/m, expected σ_s/ε = {e} V/m");
    }
    let w_exact = sigma_s * sigma_s * area * d / (2.0 * eps);
    let w_got = last(&r, "Dielectric", "stored energy W");
    assert!(rel(w_got, w_exact) < 1e-6, "W = {w_got} J, expected σ_s² A d / (2 ε) = {w_exact} J");
}

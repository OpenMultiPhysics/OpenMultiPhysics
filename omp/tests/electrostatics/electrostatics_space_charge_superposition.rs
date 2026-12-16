//! Superposition and energy of the space-charge slab (scalar Tetra 4_P field, static, `space_charge` kind): the same
//! slab as in `electrostatics_space_charge_slab_gauss` (d = 10 mm, A = 3 × 3 mm², ε = 3 ε0, electrode at V0 = 50 V at
//! x = 0, ground at x = d, uniform ρ = 1e-5 C/m³) is solved three times: voltage only, charge only (both electrodes
//! grounded) and both together. The problem is linear, so the electrode charges add,
//!     Q(V0, ρ) = Q(V0, 0) + Q(0, ρ),
//! and so do the stored energies W = ½∫ε|E|², because the cross term vanishes for linear tetrahedra: with the voltage
//! solution V0·φ (φ = 1 − x/d, exact) and the stiffness matrix K, f the nodal charge load and r the residuals at the
//! electrode nodes (K V_ρ = f + r), ∫ε∇φ·∇V_ρ dV = φᵀK V_ρ = φᵀf + φᵀr = ρ A d/2 − ρ A d/2 = 0 (see the Gauss test):
//! W(V0, ρ) = W(V0, 0) + W(0, ρ) to the solver tolerance 1e-6.
//! Closed forms: W(V0, 0) = ½ C V0² (C = ε A / d, exact for linear tetrahedra) and, from E(x) = ρ (2x − d) / (2ε),
//!     W(0, ρ) = ½ ε A ∫ E² dx = ρ² A d³ / (24 ε).
//! The charge-only energy is not exact on a mesh: the field of each element is the secant slope of the parabola, i.e.
//! the exact field at the element midpoint, so the integral of E² is underestimated by (h/d)² (midpoint rule of a
//! convex function; h = 1 mm, d = 10 mm: 1 %). Tolerance 3 % on that energy (an unstructured mesh gives the same order),
//! 1e-6 on the others.

use crate::common::*;

fn slab(v0: f64, rho: f64) -> Project {
    let e0 = 8.8541878128e-12;
    let (d, w) = (0.01f64, 0.003f64);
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
            ("eps", n(3.0 * e0)),
        ],
    );
    let all = fe::Area {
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
                all,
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
    p
}

#[test]
fn electrostatics_space_charge_superposition() {
    let e0 = 8.8541878128e-12;
    let (d, w, v0, rho) = (0.01f64, 0.003f64, 50.0f64, 1e-5f64);
    let (eps, area) = (3.0 * e0, w * w);
    let r_v = run(&slab(v0, 0.0), 0);
    let r_q = run(&slab(0.0, rho), 0);
    let r_b = run(&slab(v0, rho), 0);
    let q = |r: &CaseResult, comp: &str| last(r, comp, "charge Q");
    let scale = eps * area / d * v0 + rho * area * d;
    for comp in ["Plus", "Ground"] {
        let (sum, both) = (q(&r_v, comp) + q(&r_q, comp), q(&r_b, comp));
        assert!((both - sum).abs() < 1e-6 * scale, "{comp}: Q(V0, ρ) = {both} C vs Q(V0, 0) + Q(0, ρ) = {sum} C");
    }
    // charge only: symmetric gap, both electrodes grounded, each takes half of the cloud's image charge
    let qq = q(&r_q, "Plus");
    assert!(
        qq < 0.0 && (qq - q(&r_q, "Ground")).abs() < 1e-6 * rho * area * d,
        "grounded electrodes: {qq} C and {} C, expected both −ρ A d / 2",
        q(&r_q, "Ground")
    );
    // energies: voltage only ½ C V0², charge only ρ² A d³ / (24 ε), together the sum
    let (w_v, w_q, w_b) = (
        last(&r_v, "Dielectric", "stored energy W"),
        last(&r_q, "Dielectric", "stored energy W"),
        last(&r_b, "Dielectric", "stored energy W"),
    );
    let c = eps * area / d;
    assert!(rel(w_v, 0.5 * c * v0 * v0) < 1e-6, "W(V0, 0) = {w_v} J, expected ½ C V0² = {} J", 0.5 * c * v0 * v0);
    let wq_exact = rho * rho * area * d.powi(3) / (24.0 * eps);
    assert!(rel(w_q, wq_exact) < 0.03, "W(0, ρ) = {w_q} J, expected ρ² A d³ / (24 ε) = {wq_exact} J");
    assert!(rel(w_b, w_v + w_q) < 1e-6, "W(V0, ρ) = {w_b} J vs W(V0, 0) + W(0, ρ) = {} J (no cross term)", w_v + w_q);
}

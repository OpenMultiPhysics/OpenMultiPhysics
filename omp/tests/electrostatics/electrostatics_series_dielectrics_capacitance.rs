//! Two dielectric layers in series (scalar Tetra 4_P field, static, `dielectric_region` kind with no conductivity): a
//! parallel-plate gap d = 20 mm, A = 5 × 5 mm², left half ε1 = 2 ε0 (the base material), right half ε2 = 6 ε0 (a
//! Dielectric Region), plates at V = 100 V and 0. The displacement D is continuous across the interface, so
//!     C = A / (d1/ε1 + d2/ε2),   D = C V / A,   E1 = D/ε1,   E2 = D/ε2,
//!     Q = C V,   W = ½ C V² = ½ ∫ ε E² dV,   volume mean of |E| = (E1 d1 + E2 d2) / d = V/d,
//! the largest field is that of the layer of smaller permittivity, |E|max = E1 (Schwarz / Jackson, Classical
//! Electrodynamics §4.4; Haus & Melcher §6.5).
//! The layer thickness d2 is taken from the region volume ('region volume' of the region / A), as in the two-material
//! relaxation test; with this mesh (16 element layers, a node plane at d/2) the region is the exact half and the
//! solution is a piecewise linear potential with a kink on the node plane, which linear tetrahedra reproduce
//! exactly. Tolerance 1e-5 relative (solver tolerance); the test checks that the region is the exact half.

use crate::common::*;

#[test]
fn electrostatics_series_dielectrics_capacitance() {
    let e0 = 8.8541878128e-12;
    let (d, w, v) = (0.02f64, 0.005f64, 100.0f64);
    let (eps1, eps2) = (2.0 * e0, 6.0 * e0);
    let area = w * w;
    let mut bld = B::new("two-layer capacitor, static", "");
    let bl = bld.add(
        "fe_solid",
        "Slab",
        300.0,
        200.0,
        &[
            ("physics", ch("Scalar field: electrostatics (Tetra 4_P)")),
            ("element", ch("Tetra 4_P (scalar field)")),
            ("size", n(0.00125)),
            ("min_size", n(0.00125)),
            ("eps", n(eps1)),
        ],
    );
    let right = fe::Area {
        name: "layer 2".into(),
        sel: vec![fe::Selector::Box { min: [0.5 * d, -1.0, -1.0], max: [2.0 * d, 1.0, 1.0] }],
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
                right,
            ],
        ),
    );
    let v1 = bld.add("voltage_bc", "Plus", 100.0, 200.0, &[("V", f(FnSpec::Const { v }))]);
    bld.con(v1, "surface", bl, "plus");
    let vg = bld.add("voltage_bc", "Ground", 500.0, 200.0, &[("V", f(FnSpec::Const { v: 0.0 }))]);
    bld.con(vg, "surface", bl, "zero");
    let ins = bld.add("dielectric_region", "Layer2", 300.0, 60.0, &[("eps", n(eps2))]);
    bld.con(ins, "region", bl, "layer 2");
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.static_nonlinear = false;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    let d2 = last(&r, "Layer2", "region volume") / area;
    let d1 = d - d2;
    assert!(
        (d2 - 0.5 * d).abs() < 1e-6 * d,
        "the region must be the exact half of the gap (interface on a node plane): d2 = {d2} m"
    );
    let c = area / (d1 / eps1 + d2 / eps2);
    let tol = 1e-5;
    let got_c = last(&r, "Slab", "capacitance C");
    assert!(rel(got_c, c) < tol, "C = {got_c} F, expected A / (d1/ε1 + d2/ε2) = {c} F");
    let q_plus = last(&r, "Plus", "charge Q");
    let q_zero = last(&r, "Ground", "charge Q");
    assert!(rel(q_plus, c * v) < tol, "Q+ = {q_plus} C, expected C V = {} C", c * v);
    assert!((q_plus + q_zero).abs() < tol * q_plus.abs(), "electrode charges not opposite: {q_plus} C, {q_zero} C");
    let w_got = last(&r, "Slab", "stored energy W");
    assert!(rel(w_got, 0.5 * c * v * v) < tol, "W = {w_got} J, expected ½ C V² = {} J", 0.5 * c * v * v);
    // D continuous: E1 = D/ε1 in the layer of smaller ε is the largest field; the volume mean of |E| is V/d
    let dd = c * v / area;
    let e1 = dd / eps1;
    let emax = last(&r, "Slab", "electric field |E| max");
    assert!(rel(emax, e1) < tol, "|E| max = {emax} V/m, expected D/ε1 = {e1} V/m");
    let emean = last(&r, "Slab", "electric field |E| mean");
    assert!(rel(emean, v / d) < tol, "|E| mean = {emean} V/m, expected V/d = {} V/m", v / d);
}

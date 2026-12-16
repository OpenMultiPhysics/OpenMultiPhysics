//! Coaxial capacitor (scalar Tetra 4_P field, static): a tube between r = a (inner conductor, 1 V) and r = b
//! (outer conductor, grounded), insulating end faces. The field is radial, so the capacitance of the length L is
//! C = 2π ε L / ln(b/a) and the field at the inner conductor E(a) = V / (a ln(b/a)) (e.g. Jackson, Classical
//! Electrodynamics, ch. 1). The residual charge converges at second order in h (independent Python replica: +0.53 % with
//! 8 radial layers); the facets of the circles lie on the exact surfaces. The
//! field is checked by its volume mean (3 %: piecewise-constant element gradients, faceted circles), not by its
//! maximum, which does not converge at the vertices of the faceted inner conductor.

use crate::common::*;

#[test]
fn electrostatics_coax_capacitance() {
    let (a, b_, l, eps_r, v) = (1e-3f64, 3.5e-3f64, 2e-3f64, 2.25f64, 1.0f64);
    let eps = eps_r * 8.8541878128e-12;
    let mut bld = B::new("coaxial capacitor", "");
    let bl = bld.add(
        "fe_solid",
        "Dielectric",
        300.0,
        100.0,
        &[
            ("physics", ch("Scalar field: electrostatics (Tetra 4_P)")),
            ("element", ch("Tetra 4_P (scalar field)")),
            ("size", n(2e-4)),
            ("min_size", n(1e-4)),
            ("growth", n(1.3)),
            ("eps", n(eps)),
        ],
    );
    let tangent = |name: &str, r: f64| fe::Area {
        name: name.into(),
        sel: vec![fe::Selector::Tangent { seed: [r, 0.0, 0.5 * l], angle: 40.0 }],
        surface_only: true,
    };
    let part = FePart {
        dim: PartDim::Solid,
        features: vec![
            union(Shape::Cylinder { a: [0.0; 3], b: [0.0, 0.0, l], r: b_ }),
            subtract(Shape::Cylinder { a: [0.0, 0.0, -l], b: [0.0, 0.0, 2.0 * l], r: a }),
        ],
        plane: Plane::default(),
        areas: vec![tangent("inner", a), tangent("outer", b_)],
    };
    bld.set_fe(bl, part);
    let vi = bld.add("voltage_bc", "Inner", 100.0, 100.0, &[("V", f(FnSpec::Const { v }))]);
    bld.con(vi, "surface", bl, "inner");
    let vo = bld.add("voltage_bc", "Outer", 500.0, 100.0, &[("V", f(FnSpec::Const { v: 0.0 }))]);
    bld.con(vo, "surface", bl, "outer");
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.static_nonlinear = false;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    let c = 2.0 * std::f64::consts::PI * eps * l / (b_ / a).ln();
    let got = last(&r, "Dielectric", "capacitance C");
    assert!(rel(got, c) < 0.01, "C = {got} F, expected 2π ε L / ln(b/a) = {c} F");
    // Gauss: the charges of the two conductors are opposite (no space charge)
    let (qi, qo) = (last(&r, "Inner", "charge Q"), last(&r, "Outer", "charge Q"));
    assert!((qi + qo).abs() < 1e-6 * qi.abs(), "charges {qi} C and {qo} C are not opposite");
    // volume mean of |E| = V/(r ln(b/a)) over the annulus: 2 V / ((a + b) ln(b/a)). An integral quantity, it converges
    // with the mesh. The largest element field does not: the faceted inner conductor is a polygon whose vertices are
    // re-entrant corners of the dielectric (singular field), so |E| max lies above E(a) by an amount set by the mesh
    // (+5.5 % at this size) and is only checked to be at least of the order of E(a).
    let e_a = v / (a * (b_ / a).ln());
    let e_mean = 2.0 * v / ((a + b_) * (b_ / a).ln());
    let got_mean = last(&r, "Dielectric", "electric field |E| mean");
    assert!(rel(got_mean, e_mean) < 0.03, "|E| mean = {got_mean} V/m, expected 2 V / ((a + b) ln(b/a)) = {e_mean} V/m");
    let emax = last(&r, "Dielectric", "electric field |E| max");
    assert!(emax > 0.8 * e_a, "|E| max = {emax} V/m, E(a) = {e_a} V/m");
}

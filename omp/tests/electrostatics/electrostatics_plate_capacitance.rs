//! Parallel-plate capacitor (scalar Tetra 4_P field, static): with insulating side faces the field between
//! the electrodes is uniform, E = V/d, which linear tetrahedra reproduce exactly on any mesh. So the
//! capacitance from the residual charges is C = ε A / d, the electrode charges are ±C V and the stored
//! energy is W = ½ C V², all to solver precision.

use crate::common::*;

#[test]
fn electrostatics_plate_capacitance() {
    let (d, w, v, eps_r) = (0.01f64, 0.05f64, 100.0f64, 4.0f64);
    let eps = eps_r * 8.8541878128e-12;
    let mut bld = B::new("plate capacitor", "");
    let bl = bld.add(
        "fe_solid",
        "Dielectric",
        300.0,
        100.0,
        &[
            ("physics", ch("Scalar field: electrostatics (Tetra 4_P)")),
            ("element", ch("Tetra 4_P (scalar field)")),
            ("size", n(0.004)),
            ("min_size", n(0.004)),
            ("eps", n(eps)),
        ],
    );
    bld.set_fe(
        bl,
        solid_box(
            [0.0; 3],
            [d, w, w],
            vec![plane_area("plus", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("zero", [d, 0.0, 0.0], [1.0, 0.0, 0.0])],
        ),
    );
    let v1 = bld.add("voltage_bc", "Plus", 100.0, 100.0, &[("V", f(FnSpec::Const { v }))]);
    bld.con(v1, "surface", bl, "plus");
    let v0 = bld.add("voltage_bc", "Ground", 500.0, 100.0, &[("V", f(FnSpec::Const { v: 0.0 }))]);
    bld.con(v0, "surface", bl, "zero");
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.static_nonlinear = false;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    let c = eps * w * w / d;
    let tol = 1e-6;
    let got_c = last(&r, "Dielectric", "capacitance C");
    assert!(rel(got_c, c) < tol, "C = {got_c} F, expected ε A/d = {c} F");
    let q_plus = last(&r, "Plus", "charge Q");
    let q_zero = last(&r, "Ground", "charge Q");
    assert!(rel(q_plus, c * v) < tol, "Q+ = {q_plus} C, expected C V = {} C", c * v);
    assert!((q_plus + q_zero).abs() < tol * q_plus.abs(), "charges not opposite: {q_plus} C, {q_zero} C");
    let w_got = last(&r, "Dielectric", "stored energy W");
    assert!(rel(w_got, 0.5 * c * v * v) < tol, "W = {w_got} J, expected ½ C V² = {} J", 0.5 * c * v * v);
    for stat in ["max", "mean"] {
        let e = last(&r, "Dielectric", &format!("electric field |E| {stat}"));
        assert!(rel(e, v / d) < tol, "|E| {stat} = {e} V/m, expected V/d = {} V/m", v / d);
    }
}

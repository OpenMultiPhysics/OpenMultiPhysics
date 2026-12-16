//! Mooney-Rivlin multiphysics solid (ChMaterial3DStressOgden with α = (2, −2), μ = (2 C10, −2 C01)) in uniaxial
//! tension, against the incompressible solution P = 2 (λ − λ⁻²)(C10 + C01/λ).
//!
//! A rubber strip (L = 0.1 m, 0.01 × 0.01 m, Hexa 8, C10 = 0.4 MPa, C01 = 0.1 MPa, bulk modulus 200 MPa = 200 times the
//! shear modulus 2 (C10 + C01), ν ≈ 0.4975) is clamped at one end and pulled by the nominal stress P in a nonlinear
//! static study (dead load on the reference area):
//! * P = 0.3 MPa: λ = 1.11320, tip displacement 11.32 mm;
//! * P = 0.6 MPa: λ = 1.25777, tip displacement 25.78 mm.
//!
//! Tolerance 2 %: with Q1P0 mean-dilatation Hexa 8 volumetric locking is eliminated, leaving only the clamped-end
//! lateral restraint (~1 % over L / w = 10) and minor compressibility (K / G = 200).

use crate::common::*;

fn stretch(p: f64, c10: f64, c01: f64) -> f64 {
    let f = |l: f64| 2.0 * (l - l.powi(-2)) * (c10 + c01 / l) - p;
    let (mut a, mut b) = (1.0, 3.0);
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        if f(m) < 0.0 {
            a = m;
        } else {
            b = m;
        }
    }
    0.5 * (a + b)
}

#[test]
fn mooney_rivlin_strip_uniaxial() {
    let (l, c10, c01) = (0.1f64, 0.4e6f64, 0.1e6f64);
    for p in [0.3e6, 0.6e6] {
        let mut bld = B::new("strip", "");
        let bar = bld.add(
            "fe_solid",
            "Strip",
            300.0,
            100.0,
            &[
                ("physics", ch("Hyperelastic Mooney-Rivlin (multiphysics)")),
                ("element", ch("Hexa 8 (corotational)")),
                ("size", n(0.0025)),
                ("min_size", n(0.0025)),
                ("c10", n(c10)),
                ("c01", n(c01)),
                ("kappa", n(200e6)),
                ("rho", n(1100.0)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(
            bar,
            solid_box(
                [0.0; 3],
                [l, 0.01, 0.01],
                vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0])],
            ),
        );
        bld.fix(bar, "root", 100.0, 100.0);
        let pl = bld.add("pressure", "Pull", 500.0, 100.0, &[("p", n(p)), ("flip", b(true))]);
        bld.con(pl, "surface", bar, "tip");
        let mut pr = bld.p;
        static_study(&mut pr);
        let r = run(&pr, 0);
        let ux = last(&r, "Strip", "tip mean displacement x");
        let exact = (stretch(p, c10, c01) - 1.0) * l;
        assert!(rel(ux, exact) < 0.02, "P = {p}: {ux} vs {exact}");
    }
}

#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Mooney-Rivlin rubber strip (multiphysics)",
        "A rubber strip (0.1 × 0.01 × 0.01 m, Hexa 8, Mooney-Rivlin C10 = 0.4 MPa, C01 = 0.1 MPa, bulk modulus 50 MPa, i.e. ν ≈ 0.49) clamped at one end is pulled by a nominal stress of 0.6 MPa in a nonlinear static study. Check: incompressible uniaxial Mooney-Rivlin, P = 2 (λ − λ⁻²)(C10 + C01/λ), gives λ = 1.2578, a tip displacement of 25.8 mm (the linear estimate P L / (6 (C10 + C01)) is 20 mm). The clamped end and the slight compressibility change it by a few per cent.",
    );
    let bar = b.add(
        "fe_solid",
        "Strip",
        360.0,
        200.0,
        &[
            ("physics", ch("Hyperelastic Mooney-Rivlin (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("c10", n(0.4e6)),
            ("c01", n(0.1e6)),
            ("kappa", n(50e6)),
            ("rho", n(1100.0)),
            ("gravity", Value::Bool(false)),
        ],
    );
    b.set_geom_mesh(
        bar,
        solid_box_asset([0.0; 3], [0.1, 0.01, 0.01], vec![plane_iface("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("tip", [0.1, 0.0, 0.0], [1.0, 0.0, 0.0])], 0.0025),
        ElemShape::Hex8,
        0.0025,
        0.0025,
        1.3,
    );
    b.fix(bar, "root", 140.0, 200.0);
    let p = b.add("pressure", "Pull", 580.0, 200.0, &[("p", n(0.6e6)), ("flip", Value::Bool(true))]);
    b.con(p, "surface", bar, "tip");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = true;
    s.gravity = [0.0; 3];
    b.p
}

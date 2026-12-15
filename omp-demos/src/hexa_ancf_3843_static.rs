#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// Static tip load on an ANCF 3843 brick cantilever, compared with beam theory.
pub fn build() -> Project {
    let mut b = B::new(
        "ANCF 3843 brick cantilever - static tip load",
        "A 0.5 m x 50 mm x 50 mm cantilever of ANCF 3843 bricks (E = 100 MPa, nu = 0, 10 elements along the length, no self weight) carries a 10 N total load on its free end face (shared equally by the face nodes), solved as a static nonlinear problem. Check, Euler-Bernoulli beam theory with I = b h^3 / 12 = 5.208e-7 m4: tip deflection P L^3 / (3 E I) = 8.00 mm; shear flexibility (kappa = 5/6, G = E / 2) adds P L / (kappa G A) = 0.05 mm. Run: 7.76 mm (3.6 % below the Timoshenko value 8.05 mm, as expected from a coarse one-element-deep mesh of bricks).",
    );
    let bar = b.add(
        "fe_solid",
        "Bar",
        320.0,
        200.0,
        &[("element", ch("Hexa ANCF 3843")), ("E", n(1e8)), ("nu", n(0.0)), ("rho", n(500.0)), ("beta", n(0.0)), ("gravity", Value::Bool(false))],
    );
    b.set_geom_mesh(
        bar,
        solid_box_asset([0.0; 3], [0.5, 0.05, 0.05], vec![plane_iface("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("tip", [0.5, 0.0, 0.0], [1.0, 0.0, 0.0])], 0.05),
        ElemShape::Hex8,
        0.05,
        0.05,
        1.3,
    );
    b.fix(bar, "root", 120.0, 200.0);
    let load = b.add("force", "Tip", 520.0, 200.0, &[("dir", v3(0.0, 0.0, -10.0))]);
    b.con(load, "to", bar, "tip");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = true;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

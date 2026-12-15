#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Hyperelastic block", "A rubber block (multiphysics ChFEModelDeformation with a Neo-Hookean material) clamped at its base is compressed by a pressure pulse on its top face. Check: for a free neo-Hookean block (mu = E / (2 (1 + nu)) = 1.72 MPa, nominal stress mu (lambda - lambda^-2) = -0.5 MPa) the 0.5 MPa load gives a stretch lambda = 0.912, i.e. -8.8 mm on the 0.1 m cube (the linear estimate p L / E is -10 mm). The clamped base restrains the lateral expansion and stiffens it: the run settles (quasi-static from 0.2 s on) at -8.13 mm of the top face.");
    let bl = b.add("fe_solid", "Rubber", 360.0, 200.0, &[("physics", ch("Hyperelastic Neo-Hookean (multiphysics)")), ("element", ch("Hexa 8 (corotational)")), ("E", n(5e6)), ("nu", n(0.45)), ("rho", n(1100.0)), ("gravity", Value::Bool(false))]);
    b.set_geom_mesh(
        bl,
        solid_box_asset([0.0; 3], [0.1, 0.1, 0.1], vec![plane_iface("base", [0.0; 3], [0.0, 0.0, 1.0]), plane_iface("top", [0.0, 0.0, 0.1], [0.0, 0.0, 1.0])], 0.02),
        ElemShape::Hex8,
        0.02,
        0.02,
        1.3,
    );
    b.fix(bl, "base", 140.0, 200.0);
    let p = b.add("pressure", "Press", 580.0, 200.0, &[("p", n(5e5)), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.2, y1: 1.0 }))]);
    b.con(p, "surface", bl, "top");
    let s = &mut b.p.study;
    s.t_end = 0.5;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::EulerImplicit;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

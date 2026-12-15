#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Elastoplastic ANCF brick bar",
        "After demo_FEA_hexaANCF_3813_9, with the finite-strain J2 plasticity of the ANCF 3813_9 brick (Hencky strain, return mapping): a clamped bar (0.5 x 0.05 x 0.05 m, E = 100 MPa, yield 0.2 MPa, linear hardening H = 10 MPa) is pulled by 600 N, which is 1.2 times its yield force sigma_y A = 500 N, held, and released slowly. Uniaxial analytic check: stress 0.24 MPa gives the elastic strain 0.24/100 = 0.24 % and the plastic strain (0.24 - 0.2)/10 = 0.4 %, so the tip peaks at (0.0024 + 0.004) * 0.5 = 3.2 mm and keeps the permanent elongation 0.004 * 0.5 = 2.0 mm after the load is removed (the elastic part 1.2 mm springs back). (A bending load is a poor check here: the stress is largest at the outer fibre, but the Gauss points of a coarse brick mesh lie inside the section, so the plastic zone is under-resolved.)",
    );
    let bar = b.add(
        "fe_solid",
        "Bar",
        320.0,
        200.0,
        &[
            ("element", ch("Hexa ANCF 3813_9")),
            ("E", n(1e8)),
            ("nu", n(0.3)),
            ("rho", n(500.0)),
            ("beta", n(0.002)),
            ("gravity", Value::Bool(false)),
            ("plasticity", ch("J2 (von Mises)")),
            ("yield", n(2e5)),
            ("hardening_slope", n(1e7)),
        ],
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
    let ld = b.add(
        "force",
        "Tip load",
        520.0,
        200.0,
        &[("dir", v3(600.0, 0.0, 0.0)), ("fn", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.5, 1.0], [1.0, 1.0], [1.5, 0.0], [2.5, 0.0]] }))],
    );
    b.con(ld, "to", bar, "tip");
    let s = &mut b.p.study;
    s.t_end = 2.5;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

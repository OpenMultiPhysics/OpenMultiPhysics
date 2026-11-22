#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Elastoplastic ANCF brick cantilever",
        "After demo_FEA_hexaANCF_3813_9: a cantilever of ANCF 3813_9 bricks with finite-strain J2 plasticity (Hencky strain, return mapping) is loaded beyond yield at its tip and keeps a permanent deflection after the load is removed.",
    );
    let bar = b.add(
        "fe_solid",
        "Bar",
        320.0,
        200.0,
        &[
            ("element", ch("Hexa ANCF 3813_9")),
            ("size", n(0.05)),
            ("min_size", n(0.05)),
            ("E", n(1e7)),
            ("nu", n(0.3)),
            ("rho", n(500.0)),
            ("beta", n(0.0)),
            ("gravity", Value::Bool(false)),
            ("plasticity", ch("J2 (von Mises)")),
            ("yield", n(2e5)),
            ("hardening_slope", n(0.0)),
        ],
    );
    b.set_fe(bar, solid_box([0.0; 3], [0.5, 0.05, 0.05], vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [0.5, 0.0, 0.0], [1.0, 0.0, 0.0])]));
    b.fix(bar, "root", 120.0, 200.0);
    let ld = b.add(
        "force",
        "Tip load",
        520.0,
        200.0,
        &[("dir", v3(0.0, 0.0, -12.0)), ("fn", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.4, 1.0], [0.6, 1.0], [0.8, 0.0], [1.5, 0.0]] }))],
    );
    b.con(ld, "to", bar, "tip");
    let s = &mut b.p.study;
    s.t_end = 1.5;
    s.dt = 2e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

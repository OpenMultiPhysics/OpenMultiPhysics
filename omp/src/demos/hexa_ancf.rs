#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("ANCF brick cantilever", "After demo_FEA_hexaANCF_3813: a soft cantilever of ANCF 3813 bricks (enhanced assumed strain) bends under its own weight.");
    let bar = b.add("fe_solid", "Bar", 320.0, 200.0, &[("element", ch("Hexa ANCF 3813")), ("size", n(0.05)), ("min_size", n(0.05)), ("E", n(1e7)), ("nu", n(0.3)), ("rho", n(500.0)), ("beta", n(0.0))]);
    b.set_fe(bar, solid_box([0.0; 3], [0.5, 0.05, 0.05], vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0])]));
    b.fix(bar, "root", 120.0, 200.0);
    let s = &mut b.p.study;
    s.t_end = 0.5;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}

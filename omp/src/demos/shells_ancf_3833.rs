#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("ANCF 3833 shell", "After demo_FEA_shellsANCF_3833: a cantilever plate of 8-node (quadratic) ANCF shell elements under a tip load.");
    let sh = b.add("fe_shell", "Plate", 320.0, 200.0, &[("element", ch("ANCF shell 3833 (8-node)")), ("size", n(0.1)), ("min_size", n(0.1)), ("t", n(0.01)), ("E", n(2e9)), ("nu", n(0.3)), ("rho", n(1000.0)), ("damping", n(0.05)), ("gravity", Value::Bool(false))]);
    b.set_fe(sh, shell(vec![union(Shape::Rect { center: [0.5, 0.1], size: [1.0, 0.2], angle: 0.0 })], vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [1.0, 0.0, 0.0], [1.0, 0.0, 0.0])]));
    b.fix(sh, "root", 120.0, 200.0);
    let fz = b.add("force", "TipLoad", 520.0, 200.0, &[("dir", v3(0.0, 0.0, -100.0)), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.2, y1: 1.0 }))]);
    b.con(fz, "to", sh, "tip");
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}

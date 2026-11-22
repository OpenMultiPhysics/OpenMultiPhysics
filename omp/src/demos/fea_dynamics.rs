#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Solid under a force pulse", "After demo_FEA_dynamics: a quadratic-tetrahedron (Tetra 10) bar clamped at one end is hit by a lateral force pulse and vibrates.");
    let bar = b.add("fe_solid", "Bar", 320.0, 200.0, &[("element", ch("Tetra 10 (corotational)")), ("size", n(0.05)), ("min_size", n(0.05)), ("E", n(2e9)), ("rho", n(1000.0)), ("beta", n(1e-3)), ("gravity", Value::Bool(false))]);
    b.set_fe(bar, solid_box([0.0; 3], [0.8, 0.1, 0.1], vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [0.8, 0.0, 0.0], [1.0, 0.0, 0.0])]));
    b.fix(bar, "root", 120.0, 200.0);
    let ld = b.add("force", "Hammer", 520.0, 200.0, &[("dir", v3(0.0, 2000.0, 0.0)), ("fn", f(FnSpec::Pulse { t_on: 0.0, t_off: 0.002, value: 1.0 }))]);
    b.con(ld, "to", bar, "tip");
    let s = &mut b.p.study;
    s.t_end = 0.2;
    s.dt = 2e-4;
    s.out_dt = 2e-3;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

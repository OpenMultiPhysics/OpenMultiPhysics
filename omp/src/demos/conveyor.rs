#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Conveyor", "After demo_MBS_conveyor: boxes dropped on a ChConveyor belt are carried along and fall off its end onto the floor.");
    b.add("floor", "Floor", 300.0, 420.0, &[("height", n(-0.5)), ("size", n(4.0))]);
    b.add("conveyor", "Belt", 300.0, 280.0, &[("pos", v3(0.0, 0.0, 0.0)), ("lx", n(2.0)), ("ly", n(0.05)), ("lz", n(0.5)), ("rot", v3(90.0, 0.0, 0.0)), ("speed", n(0.8))]);
    for k in 0..4 {
        b.add("body", &format!("Box{}", k + 1), 120.0 + 120.0 * k as f32, 100.0, &[("size", v3(0.1, 0.1, 0.1)), ("density", n(500.0)), ("pos", v3(-0.8 + 0.3 * k as f64, 0.0, 0.2 + 0.1 * k as f64)), ("collide", Value::Bool(true)), ("friction", n(0.6))]);
    }
    let s = &mut b.p.study;
    s.t_end = 4.0;
    s.dt = 1e-3;
    s.out_dt = 0.02;
    // as in the Chrono demo: non-smooth contact with an iterative VI solver
    s.contact_method = crate::model::ContactMethod::Nsc;
    s.solver = Some(crate::model::LinearSolver::BarzilaiBorwein);
    s.solver_qr = false;
    b.p
}

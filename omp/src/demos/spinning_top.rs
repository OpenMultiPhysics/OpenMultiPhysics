#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Spinning top", "After demo_MBS_spinning_tops: a fast-spinning, slightly tilted ellipsoidal top on a contact floor precesses.");
    b.add("floor", "Floor", 300.0, 420.0, &[("size", n(1.0)), ("friction", n(0.2))]);
    b.add("body", "Top", 300.0, 160.0, &[("shape", ch("Ellipsoid")), ("semi", v3(0.05, 0.05, 0.03)), ("density", n(2000.0)), ("pos", v3(0.0, 0.0, 0.032)), ("rot", v3(10.0, 0.0, 0.0)), ("angvel", v3(0.0, -10.0, 60.0)), ("collide", Value::Bool(true)), ("friction", n(0.2))]);
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 5e-4;
    s.out_dt = 0.01;
    // as in the Chrono demo: non-smooth contact with an iterative VI solver
    s.contact_method = crate::model::ContactMethod::Nsc;
    s.solver = Some(crate::model::LinearSolver::BarzilaiBorwein);
    s.solver_qr = false;
    b.p
}

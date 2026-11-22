#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Friction", "After demo_MBS_friction: spheres launched with the same speed on a floor with different friction coefficients slide, then roll.");
    b.add("floor", "Floor", 300.0, 420.0, &[("size", n(5.0)), ("friction", n(0.5))]);
    for (k, mu) in [0.05, 0.2, 0.6].iter().enumerate() {
        b.add("body", &format!("Ball_mu{mu}"), 120.0 + 200.0 * k as f32, 120.0, &[("shape", ch("Sphere")), ("radius", n(0.1)), ("density", n(1000.0)), ("pos", v3(-2.0, 0.5 * k as f64 - 0.5, 0.1)), ("vel", v3(3.0, 0.0, 0.0)), ("collide", Value::Bool(true)), ("friction", n(*mu)), ("restitution", n(0.0))]);
    }
    let s = &mut b.p.study;
    s.t_end = 2.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    // as in the Chrono demo: non-smooth contact with an iterative VI solver
    s.contact_method = crate::model::ContactMethod::Nsc;
    s.solver = Some(crate::model::LinearSolver::Apgd);
    s.solver_qr = false;
    b.p
}

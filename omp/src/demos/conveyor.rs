#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Conveyor", "After demo_MBS_conveyor: boxes dropped on a ChConveyor belt are carried along and fall off its end onto the floor. Checks: a box on the belt moves at the belt speed 0.8 m/s (run: 0.800 m/s) with its centre 0.075 m above the belt axis; the box starting at x = 0.1 m reaches the belt end at x = 1 m after about 0.5 s + (1 - 0.266) / 0.8 = 1.4 s and the box at x = -0.8 m after about 2.4 s (run), then they fall to the floor and rest there (centre z = -0.45 m, 0.05 m above the floor at -0.5 m).");
    let floor = b.add("floor", "Floor", 300.0, 420.0, &[]);
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.6], [8.0, 8.0, 0.2], [0.0; 3]));
    let belt = b.add("conveyor", "Belt", 300.0, 280.0, &[("pos", v3(0.0, 0.0, 0.0)), ("rot", v3(90.0, 0.0, 0.0)), ("speed", n(0.8))]);
    b.set_geom(belt, box_asset("Belt", [0.0; 3], [2.0, 0.05, 0.5], [0.0; 3]));
    let box_geom = b.add_geom(box_asset("Box", [0.0; 3], [0.1, 0.1, 0.1], [0.0; 3]));
    for k in 0..4 {
        let bx = b.add("body", &format!("Box{}", k + 1), 120.0 + 120.0 * k as f32, 100.0, &[("density", n(500.0)), ("pos", v3(-0.8 + 0.3 * k as f64, 0.0, 0.2 + 0.1 * k as f64)), ("collide", Value::Bool(true)), ("friction", n(0.6))]);
        b.bind_geom(bx, box_geom);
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

#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Falling bricks", "After demo_MBS_bricks: a stack of contact-enabled bricks is knocked over by a ball (non-smooth NSC contact with the projected SOR solver, as in the Chrono demo). Checks: the stack stands undisturbed (position drift below 2e-6 m) until the 16 kg ball, flying at 4 m/s, reaches it at (0.8 - 0.1 - 0.08) / 4 = 0.155 s (run: first velocity change between 0.15 and 0.17 s); after the collapse everything has come to rest by 2 s (all speeds 0, ball on the floor at z = 0.08 m = its radius).");
    let floor = b.add("floor", "Floor", 300.0, 420.0, &[]);
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.1], [6.0, 6.0, 0.2], [0.0; 3]));
    let brick_geom = b.add_geom(box_asset("Brick", [0.0; 3], [0.2, 0.1, 0.1], [0.0; 3]));
    for k in 0..6 {
        let brick = b.add("body", &format!("Brick{}", k + 1), 120.0 + 90.0 * k as f32, 120.0, &[("density", n(1500.0)), ("pos", v3(0.0, 0.0, 0.05 + 0.1 * k as f64)), ("collide", Value::Bool(true)), ("friction", n(0.6)), ("restitution", n(0.1))]);
        b.bind_geom(brick, brick_geom);
    }
    let ball = b.add("body", "Ball", 700.0, 260.0, &[("density", n(7800.0)), ("pos", v3(-0.8, 0.0, 0.45)), ("vel", v3(4.0, 0.0, 0.0)), ("collide", Value::Bool(true))]);
    b.set_geom(ball, sphere_asset("Ball", [0.0; 3], 0.08));
    let s = &mut b.p.study;
    s.t_end = 2.0;
    s.dt = 2e-3;
    s.out_dt = 0.01;
    // as in the Chrono demo: non-smooth contact with an iterative VI solver
    s.contact_method = omp_core::model::ContactMethod::Nsc;
    s.solver = Some(omp_core::model::LinearSolver::Psor);
    s.solver_qr = false;
    b.p
}

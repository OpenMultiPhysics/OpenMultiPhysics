#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Friction", "After demo_MBS_friction: spheres launched with the same speed on a floor with different friction coefficients (the floor has μ = 1; a contact pair uses the smaller value) slide, then roll at 5/7 of the launch speed, 2.14 m/s, from t* = 2·v0/(7·μ·g) = 1.75, 0.44 and 0.15 s (smooth contact, ChSystemSMC Hertz).");
    let floor = b.add("floor", "Floor", 300.0, 420.0, &[("friction", n(1.0))]);
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.1], [10.0, 10.0, 0.2], [0.0; 3]));
    let ball_geom = b.add_geom(sphere_asset("Ball", [0.0; 3], 0.1));
    for (k, mu) in [0.05, 0.2, 0.6].iter().enumerate() {
        let ball = b.add("body", &format!("Ball_mu{mu}"), 120.0 + 200.0 * k as f32, 120.0, &[("density", n(1000.0)), ("pos", v3(-2.0, 0.5 * k as f64 - 0.5, 0.1)), ("vel", v3(3.0, 0.0, 0.0)), ("collide", Value::Bool(true)), ("friction", n(*mu)), ("restitution", n(0.0))]);
        b.bind_geom(ball, ball_geom);
    }
    let s = &mut b.p.study;
    s.t_end = 2.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    // smooth contact follows Coulomb's law exactly while sliding (non-smooth contact lets a ball launched sliding hop: μ·v0/(1 + 3.5·μ²))
    s.contact_method = omp_core::model::ContactMethod::Smc;
    s.solver_qr = false;
    b.p
}

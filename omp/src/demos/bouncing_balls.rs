#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Bouncing balls", "Three spheres with different restitution and spin hit a floor (Chrono SMC smooth contact with Bullet collision detection, after demo_MBS_collisionSMC).");
    b.add("floor", "Floor", 300.0, 380.0, &[("height", n(0.0)), ("size", n(3.0))]);
    let mk = |b: &mut B, name: &str, x: f32, px: f64, e: f64, vx: f64, wy: f64| {
        b.add(
            "body",
            name,
            x,
            120.0,
            &[
                ("shape", ch("Sphere")),
                ("radius", n(0.1)),
                ("density", n(1000.0)),
                ("pos", v3(px, 0.0, 1.0)),
                ("vel", v3(vx, 0.0, 0.0)),
                ("angvel", v3(0.0, wy, 0.0)),
                ("collide", Value::Bool(true)),
                ("restitution", n(e)),
                ("friction", n(0.5)),
            ],
        )
    };
    mk(&mut b, "Rubber", 120.0, -1.0, 0.8, 0.0, 0.0);
    mk(&mut b, "Clay", 300.0, 0.0, 0.2, 0.0, 0.0);
    mk(&mut b, "Spinning", 480.0, 1.0, 0.6, -0.5, 20.0);
    b.add("energy_probe", "Energy", 640.0, 380.0, &[]);
    let s = &mut b.p.study;
    s.t_end = 2.5;
    s.dt = 2e-4;
    s.out_dt = 0.01;
    s.solver_qr = false;
    b.p
}

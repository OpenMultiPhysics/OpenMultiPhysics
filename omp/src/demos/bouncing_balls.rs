#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Bouncing balls", "Three spheres with different restitution and spin hit a floor of restitution 1, so each ball bounces with its own coefficient (a contact pair uses the smaller value) (Chrono SMC Hertz contact with Bullet collision detection, after demo_MBS_collisionSMC). First rebound peaks of the centre: 0.673 m (Rubber, e = 0.8), 0.129 m (Clay, e = 0.2), 0.418 m (Spinning, e = 0.6); with an instantaneous impact they would be r + e²·h₀ = 0.676 / 0.136 / 0.424 m. The clay is lower because its weight acts during the soft 12 ms contact.");
    b.add("floor", "Floor", 300.0, 380.0, &[("height", n(0.0)), ("size", n(3.0)), ("friction", n(0.5)), ("restitution", n(1.0))]);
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

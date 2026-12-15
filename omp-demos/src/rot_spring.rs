#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Rotational spring", "After demo_MBS_rot_spring: a bar on a revolute joint with a rotational spring-damper (ChLinkRSDA) oscillates about its rest angle: started at 3 rad/s (with the matching hinge-consistent velocity), it swings ±0.27 rad at √(k/J)/2π = 1.74 Hz (J = 0.0835 kg·m² about the hinge).");
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let bar = b.add("body", "Bar", 380.0, 80.0, &[("mass", n(1.0)), ("pos", v3(0.25, 0.0, 0.0)), ("vel", v3(0.0, 0.75, 0.0)), ("angvel", v3(0.0, 0.0, 3.0))]);
    b.set_geom(bar, box_asset("Bar", [0.0; 3], [0.5, 0.05, 0.05], [0.0; 3]));
    let rv = b.add("revolute", "Hinge", 240.0, 240.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let rs = b.add("rsda", "TorsionSpring", 520.0, 240.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0)), ("k", n(10.0)), ("c", n(0.05))]);
    b.con(rv, "A", bar, "frame");
    b.con(rv, "B", gnd, "frame");
    b.con(rs, "A", bar, "frame");
    b.con(rs, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 5.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    b.p
}

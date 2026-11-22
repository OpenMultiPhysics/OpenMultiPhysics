#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Revolute-translational joint", "After demo_MBS_rev_trans: a pendulum hinged to a slider by a ChLinkRevoluteTranslational: revolute on the pendulum, translation along X on the ground side.");
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let pend = b.add("body", "Pendulum", 400.0, 80.0, &[("size", v3(0.04, 0.04, 0.6)), ("mass", n(1.0)), ("pos", v3(0.0, 0.0, -0.3))]);
    let rt = b.add("rev_trans", "RevTrans", 300.0, 220.0, &[("pa", v3(0.0, 0.0, 0.0)), ("pb", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0)), ("dir_x", v3(1.0, 0.0, 0.0))]);
    b.con(rt, "A", pend, "frame");
    b.con(rt, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}

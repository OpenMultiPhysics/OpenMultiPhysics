#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Revolute limits", "After demo_MBS_rev_limits: a pendulum on a revolute joint with angle limits of ±45° (ChLinkLockRevolute with LimitRz).");
    let gnd = b.add("ground", "Ground", 80.0, 300.0, &[]);
    let rod = b.add("body", "Pendulum", 380.0, 120.0, &[("size", v3(0.04, 0.04, 0.8)), ("density", n(1000.0)), ("pos", v3(0.4, 0.0, 0.0)), ("rot", v3(0.0, 90.0, 0.0))]);
    let j = b.add("revolute", "LimitedHinge", 230.0, 200.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0)), ("limits", Value::Bool(true)), ("lim_min", n(-0.785)), ("lim_max", n(0.785))]);
    b.con(j, "A", rod, "frame");
    b.con(j, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 4.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::EulerImplicitLinearized;
    b.p
}

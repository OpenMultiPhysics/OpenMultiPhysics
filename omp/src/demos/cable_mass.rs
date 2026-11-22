#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Hanging cable", "An ANCF cable pinned to the ground at one end carries a 2 kg sphere that swings down from a horizontal start (after demo_FEA_cables).");
    let gnd = b.add("ground", "Anchor", 80.0, 200.0, &[]);
    let cable = b.add("cable", "Cable", 300.0, 200.0, &[("a", v3(0.0, 0.0, 0.0)), ("b", v3(1.0, 0.0, 0.0)), ("nel", i(20)), ("d", n(0.005)), ("E", n(2e9)), ("rho", n(1500.0))]);
    let ball = b.add("body", "Mass", 520.0, 200.0, &[("shape", ch("Sphere")), ("radius", n(0.04)), ("mass", n(2.0)), ("pos", v3(1.0, 0.0, 0.0))]);
    b.con(cable, "end A", gnd, "frame");
    b.con(cable, "end B", ball, "frame");
    let s = &mut b.p.study;
    s.t_end = 1.5;
    s.dt = 5e-4;
    s.out_dt = 0.01;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.solver_qr = false;
    b.p
}

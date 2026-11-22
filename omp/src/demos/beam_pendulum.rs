#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Flexible beam pendulum", "A slender aluminium beam hinged at one end (revolute joint on a beam node) falls under gravity and whips.");
    let gnd = b.add("ground", "Ground", 80.0, 280.0, &[]);
    let rev = b.add("revolute", "Hinge", 240.0, 160.0, &[("axis", v3(0.0, 1.0, 0.0))]);
    let beam = b.add(
        "beam",
        "Beam",
        420.0,
        160.0,
        &[("a", v3(0.0, 0.0, 0.0)), ("b", v3(1.0, 0.0, 0.0)), ("nel", i(12)), ("section", ch("Circular")), ("wy", n(0.01)), ("E", n(7e10)), ("rho", n(2700.0)), ("beta", n(2e-4))],
    );
    b.con(rev, "A", beam, "end A");
    b.con(rev, "B", gnd, "frame");
    b.note(80.0, 40.0, "The hinge location is 'Auto': it sits on the beam node wired to it.");
    let s = &mut b.p.study;
    s.t_end = 1.5;
    s.dt = 5e-4;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}

#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Four-bar linkage", "After demo_MBS_fourbar: crank, coupler and rocker joined by revolute joints at their overlapping ends (Auto locations); a speed motor drives the crank.");
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let crank = b.add("body", "Crank", 280.0, 80.0, &[("size", v3(0.2, 0.02, 0.02)), ("density", n(2700.0)), ("pos", v3(0.1, 0.0, 0.0))]);
    let coupler = b.add("body", "Coupler", 520.0, 80.0, &[("size", v3(0.5, 0.02, 0.02)), ("density", n(2700.0)), ("pos", v3(0.45, 0.0, 0.0))]);
    let rocker = b.add("body", "Rocker", 760.0, 80.0, &[("size", v3(0.02, 0.02, 0.4)), ("density", n(2700.0)), ("pos", v3(0.7, 0.0, -0.2))]);
    let mot = b.add("motor_rot", "Motor", 280.0, 240.0, &[("mode", ch("Speed")), ("loc_mode", ch("Relative to A")), ("offset", v3(-0.1, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0)), ("fn", f(FnSpec::Const { v: 2.0 }))]);
    let j1 = b.add("revolute", "J1", 400.0, 200.0, &[("axis", v3(0.0, 1.0, 0.0))]);
    let j2 = b.add("revolute", "J2", 640.0, 200.0, &[("loc_mode", ch("Relative to B")), ("offset", v3(0.0, 0.0, 0.2)), ("axis", v3(0.0, 1.0, 0.0))]);
    let j3 = b.add("revolute", "J3", 760.0, 300.0, &[("loc_mode", ch("Relative to A")), ("offset", v3(0.0, 0.0, -0.2)), ("axis", v3(0.0, 1.0, 0.0))]);
    b.con(mot, "rotor", crank, "frame");
    b.con(mot, "stator", gnd, "frame");
    b.con(j1, "A", crank, "frame");
    b.con(j1, "B", coupler, "frame");
    b.con(j2, "A", coupler, "frame");
    b.con(j2, "B", rocker, "frame");
    b.con(j3, "A", rocker, "frame");
    b.con(j3, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 6.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}

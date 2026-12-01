#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Gearbox on a housing", "After demo_CH_powertrain: a motor drives an input shaft; a ChShaftsGearbox transmits the motion to an output shaft and its reaction torque to a 3D housing body suspended on a rotational spring, which therefore rocks.");
    let gs = b.add("shaft_ground", "Stator", 60.0, 340.0, &[]);
    let m = b.add("motor_speed", "Motor", 160.0, 200.0, &[("speed", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.5, y1: 50.0 }))]);
    let sin = b.add("shaft", "InputShaft", 300.0, 100.0, &[("inertia", n(0.01))]);
    let gb = b.add("gearbox", "Gearbox", 460.0, 200.0, &[("ratio", n(-0.25)), ("teeth_in", i(20)), ("teeth_out", i(80)), ("dir", v3(1.0, 0.0, 0.0))]);
    let sout = b.add("shaft", "OutputShaft", 620.0, 100.0, &[("inertia", n(0.5))]);
    let drag = b.add("torque_source", "Load", 780.0, 100.0, &[("torque", f(FnSpec::Const { v: -5.0 }))]);
    let housing = b.add("body", "Housing", 460.0, 380.0, &[("size", v3(0.3, 0.3, 0.3)), ("mass", n(20.0))]);
    let gnd = b.add("ground", "Ground", 760.0, 400.0, &[]);
    let rev = b.add("revolute", "Mount", 620.0, 300.0, &[("axis", v3(1.0, 0.0, 0.0))]);
    let rs = b.add("rsda", "MountSpring", 620.0, 460.0, &[("axis", v3(1.0, 0.0, 0.0)), ("k", n(500.0)), ("c", n(5.0))]);
    b.con(m, "out", sin, "shaft");
    b.con(m, "stator", gs, "shaft");
    b.con(gb, "in", sin, "shaft");
    b.con(gb, "out", sout, "shaft");
    b.con(gb, "housing", housing, "frame");
    b.con(drag, "out", sout, "shaft");
    b.con(rev, "A", housing, "frame");
    b.con(rev, "B", gnd, "frame");
    b.con(rs, "A", housing, "frame");
    b.con(rs, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    b.p
}

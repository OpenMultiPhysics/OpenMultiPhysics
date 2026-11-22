#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Shaft line to 3D flywheel",
        "Coupled 0D/3D model: a speed-controlled motor (ChShaftsMotorSpeed) drives a 1D shaft line with a compliant coupling; ChShaftBodyRotation transmits the shaft rotation to a 3D flywheel turning on a revolute hinge, with an unbalance mass.",
    );
    let g = b.add("shaft_ground", "MotorHousing", 60.0, 340.0, &[]);
    let m = b.add("motor_speed", "Motor", 120.0, 160.0, &[("speed", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1.0, y1: 30.0 }))]);
    let s1 = b.add("shaft", "MotorShaft", 280.0, 80.0, &[("inertia", n(0.01))]);
    let c = b.add("torsion_spring", "Coupling", 420.0, 160.0, &[("k", n(200.0)), ("c", n(0.5))]);
    let s2 = b.add("shaft", "OutputShaft", 560.0, 80.0, &[("inertia", n(0.01))]);
    let sb = b.add("shaft_body", "ShaftToFlywheel", 700.0, 160.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let fw = b.add("body", "Flywheel", 860.0, 80.0, &[("shape", ch("Cylinder")), ("radius", n(0.3)), ("length", n(0.05)), ("density", n(7800.0)), ("pos", v3(0.0, 0.0, 0.0))]);
    let gnd = b.add("ground", "Frame", 1000.0, 340.0, &[]);
    let rev = b.add("revolute", "Bearing", 860.0, 280.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let ub = b.add("body", "Unbalance", 1040.0, 80.0, &[("shape", ch("Sphere")), ("radius", n(0.03)), ("mass", n(1.0)), ("pos", v3(0.25, 0.0, 0.05))]);
    let fj = b.add("fixed_joint", "Bolt", 960.0, 180.0, &[("loc_mode", ch("Relative to A"))]);
    b.con(m, "out", s1, "shaft");
    b.con(m, "stator", g, "shaft");
    b.con(c, "A", s1, "shaft");
    b.con(c, "B", s2, "shaft");
    b.con(sb, "shaft", s2, "shaft");
    b.con(sb, "body", fw, "frame");
    b.con(rev, "A", fw, "frame");
    b.con(rev, "B", gnd, "frame");
    b.con(fj, "A", ub, "frame");
    b.con(fj, "B", fw, "frame");
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}

#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Universal joint", "After demo_MBS_ujoint: a driving shaft turned by a speed motor drives an inclined shaft through a Cardan joint; with the shafts 30° apart the output speed fluctuates twice per revolution between π·cos 30° = 2.72 rad/s and π/cos 30° = 3.63 rad/s (Cardan law).");
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let s1 = b.add("body", "InputShaft", 280.0, 80.0, &[("shape", ch("Cylinder")), ("radius", n(0.03)), ("length", n(1.0)), ("cyl_axis", ch("X")), ("density", n(7800.0)), ("pos", v3(-0.5, 0.0, 0.0))]);
    let s2 = b.add("body", "OutputShaft", 560.0, 80.0, &[("shape", ch("Cylinder")), ("radius", n(0.03)), ("length", n(1.0)), ("cyl_axis", ch("X")), ("density", n(7800.0)), ("pos", v3(0.433, 0.0, 0.25)), ("rot", v3(0.0, -30.0, 0.0))]);
    let mot = b.add("motor_rot", "Drive", 280.0, 240.0, &[("mode", ch("Speed")), ("pos", v3(-1.0, 0.0, 0.0)), ("axis", v3(1.0, 0.0, 0.0)), ("fn", f(FnSpec::Const { v: std::f64::consts::PI }))]);
    let uj = b.add("universal", "Cardan", 420.0, 200.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(1.0, 0.0, 0.0)), ("axis_b", v3(0.866, 0.0, 0.5))]);
    let br = b.add("cylindrical", "Bearing", 560.0, 260.0, &[("pos", v3(0.866, 0.0, 0.5)), ("axis", v3(0.866, 0.0, 0.5))]);
    b.con(mot, "rotor", s1, "frame");
    b.con(mot, "stator", gnd, "frame");
    b.con(uj, "A", s1, "frame");
    b.con(uj, "B", s2, "frame");
    b.con(br, "A", s2, "frame");
    b.con(br, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 4.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    b.p
}

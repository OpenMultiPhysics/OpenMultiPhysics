#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Helical spring", "A coil spring of Euler beams (FE Line Part with a Helix geometry, 6 turns) carrying a 1 kg mass on its axis. Wire d = 4 mm, mean coil diameter D = 60 mm, n = 6 turns, G = E / (2 (1 + ν)) = 80.8 GPa: the axial stiffness is G d⁴/(8 D³ n) = 1.99 kN/m, so the weight, released with the spring unstretched, oscillates about the static deflection m g / k = 4.9 mm (plus 0.3 mm from the coil's own weight) at about 7 Hz (the mesh of 19 beams per turn is 2 % too stiff).");
    let sp = b.add("fe_line", "Coil", 320.0, 200.0, &[("element", ch("Euler beam")), ("section", ch("Circular")), ("wy", n(0.004)), ("size", n(0.01)), ("min_size", n(0.01)), ("E", n(2.1e11)), ("beta", n(1e-3))]);
    let part = crate::fe::FePart {
        dim: crate::fe::PartDim::Line,
        features: vec![union(Shape::Helix { center: [0.0; 3], axis: [0.0, 0.0, -1.0], radius: 0.03, pitch: 0.02, turns: 6.0 })],
        plane: Default::default(),
        areas: vec![near_area("top", [0.03, 0.0, 0.0]), near_area("bottom", [0.03, 0.0, -0.12])],
    };
    b.set_fe(sp, part);
    b.fix(sp, "top", 120.0, 200.0);
    let m = b.add("body", "Weight", 520.0, 200.0, &[("shape", ch("Cylinder")), ("radius", n(0.035)), ("length", n(0.02)), ("mass", n(1.0)), ("pos", v3(0.0, 0.0, -0.13))]);
    b.con(sp, "bottom", m, "frame");
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 5e-4;
    s.out_dt = 0.005;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}

#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Planar joint", "After demo_MBS_planar: a block constrained to slide and rotate in the XY plane (ChLinkMatePlanar), pulled by two springs.");
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let blk = b.add("body", "Puck", 400.0, 80.0, &[("size", v3(0.2, 0.1, 0.05)), ("mass", n(1.0)), ("pos", v3(0.3, 0.0, 0.0)), ("vel", v3(0.0, 0.5, 0.0)), ("angvel", v3(0.0, 0.0, 3.0))]);
    let pj = b.add("planar", "Plane", 260.0, 200.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let sp1 = b.add("tsda", "SpringA", 560.0, 160.0, &[("pa", v3(0.3, 0.0, 0.0)), ("pb", v3(-0.3, 0.0, 0.0)), ("k", n(50.0)), ("c", n(0.5)), ("l0", n(0.4))]);
    b.con(pj, "A", blk, "frame");
    b.con(pj, "B", gnd, "frame");
    b.con(sp1, "A", blk, "frame");
    b.con(sp1, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 5.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    b.p
}

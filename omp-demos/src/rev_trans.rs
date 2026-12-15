#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Revolute-translational joint", "After demo_MBS_rev_trans: a pendulum hinged to a slider by a ChLinkRevoluteTranslational: revolute on the pendulum, a 0.2 m massless link, translation along X on the ground side (the line z = 0.2 m). Released 30° from the vertical, it swings while its pivot slides: no horizontal force acts, so the center of mass keeps its x = −0.15 m and only the pivot moves.");
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let pend = b.add("body", "Pendulum", 400.0, 80.0, &[("mass", n(1.0)), ("pos", v3(-0.15, 0.0, -0.259_807_621_135_331_6)), ("rot", v3(0.0, 30.0, 0.0))]);
    b.set_geom(pend, box_asset("Pendulum", [0.0; 3], [0.04, 0.04, 0.6], [0.0; 3]));
    let rt = b.add("rev_trans", "RevTrans", 300.0, 220.0, &[("pa", v3(0.0, 0.0, 0.0)), ("pb", v3(0.0, 0.0, 0.2)), ("axis", v3(0.0, 1.0, 0.0)), ("dir_x", v3(1.0, 0.0, 0.0))]);
    b.con(rt, "A", pend, "frame");
    b.con(rt, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}

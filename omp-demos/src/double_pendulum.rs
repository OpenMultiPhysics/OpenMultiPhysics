#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Double pendulum", "Two rigid links in a vertical plane, hinged with revolute joints, released from a horizontal position — a chaotic system. The shoulder is placed relative to Link1, the elbow automatically between the two links.");
    let gnd = b.add("ground", "Ground", 80.0, 300.0, &[]);
    let link_geom = b.add_geom(box_asset("Link", [0.0; 3], [0.5, 0.04, 0.04], [0.0; 3]));
    let l1 = b.add("body", "Link1", 340.0, 100.0, &[("density", n(2700.0)), ("pos", v3(0.25, 0.0, 0.0))]);
    b.bind_geom(l1, link_geom);
    let l2 = b.add("body", "Link2", 620.0, 100.0, &[("density", n(2700.0)), ("pos", v3(0.75, 0.0, 0.0))]);
    b.bind_geom(l2, link_geom);
    let r1 = b.add("revolute", "Shoulder", 200.0, 200.0, &[("loc_mode", ch("Relative to A")), ("offset", v3(-0.25, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    let r2 = b.add("revolute", "Elbow", 480.0, 200.0, &[("axis", v3(0.0, 1.0, 0.0))]);
    b.con(r1, "A", l1, "frame");
    b.con(r1, "B", gnd, "frame");
    b.con(r2, "A", l2, "frame");
    b.con(r2, "B", l1, "frame");
    let s = &mut b.p.study;
    s.t_end = 5.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    b.p
}

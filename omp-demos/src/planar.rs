#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Planar joint", "After demo_MBS_planar: a block constrained to slide and rotate in the XY plane (ChLinkMatePlanar), pulled by a spring (k = 50 N/m, c = 0.5 N s/m, free length 0.4 m) between the puck and a ground anchor 0.6 m away. Checks: the spring force is central about its ground anchor and the joint is frictionless, so the puck's angular momentum about the anchor m (x vy - y vx) stays 0.5 m/s * 0.6 m * 1 kg = 0.3 kg m^2/s (run: 0.30000 over the 5 s), the spin stays 3 rad/s, the puck stays in the plane (z = 0), and the energy, 1.125 J at the start (spring 1.0 J, kinetic 0.125 J), only falls through the spring damper (0.34 J at 5 s).");
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let blk = b.add("body", "Puck", 400.0, 80.0, &[("mass", n(1.0)), ("pos", v3(0.3, 0.0, 0.0)), ("vel", v3(0.0, 0.5, 0.0)), ("angvel", v3(0.0, 0.0, 3.0))]);
    b.set_geom(blk, box_asset("Puck", [0.0; 3], [0.2, 0.1, 0.05], [0.0; 3]));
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

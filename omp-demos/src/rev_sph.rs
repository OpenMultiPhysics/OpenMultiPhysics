#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Revolute-spherical joint", "After demo_MBS_rev_sph: a crank on a revolute joint is linked to a pendulum by a ChLinkRevoluteSpherical (massless rod with a revolute end on the crank and a spherical end on the pendulum). Checks: the link keeps its length, so the pendulum centre stays 0.600 m from the crank tip (run: error below 6e-5 m) and in the x-z plane (|y| < 1e-15 m); the total mechanical energy, -11.77 J at the start, stays within 0.04 J over the 4 s.");
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let crank = b.add("body", "Crank", 300.0, 80.0, &[("density", n(1000.0)), ("pos", v3(0.2, 0.0, 0.0))]);
    b.set_geom(crank, box_asset("Crank", [0.0; 3], [0.4, 0.04, 0.04], [0.0; 3]));
    let pend = b.add("body", "Pendulum", 600.0, 80.0, &[("mass", n(2.0)), ("pos", v3(0.4, 0.0, -0.6))]);
    b.set_geom(pend, sphere_asset("Pendulum", [0.0; 3], 0.08));
    let h = b.add("revolute", "CrankHinge", 300.0, 240.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    let rs = b.add("rev_sph", "Link", 450.0, 200.0, &[("pa", v3(0.4, 0.0, 0.0)), ("pb", v3(0.4, 0.0, -0.6)), ("axis", v3(0.0, 1.0, 0.0))]);
    b.con(h, "A", crank, "frame");
    b.con(h, "B", gnd, "frame");
    b.con(rs, "A", crank, "frame");
    b.con(rs, "B", pend, "frame");
    let s = &mut b.p.study;
    s.t_end = 4.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}

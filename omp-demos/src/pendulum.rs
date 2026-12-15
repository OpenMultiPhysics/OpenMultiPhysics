#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Simple pendulum", "After demo_MBS_pendulum: a rod hinged to the ground at its top end; the hinge is placed 'Relative to A' (half a rod length from the rod's center), so moving the rod moves the hinge with it. Check: the 1 m, 2.5 kg rod (0.05 m square section) has I = m (L^2 + a^2) / 12 + m (L / 2)^2 = 0.834 kg m^2 about the hinge, so the small-angle period is 2 pi sqrt(I / (m g L / 2)) = 1.638 s; the 30 deg release amplitude lengthens it by 1 + theta0^2 / 16 + 11 theta0^4 / 3072 = 1.0174 to 1.667 s (run: successive extremes of the pitch angle, +-30 deg, are 0.834 s apart, period 1.667 s).");
    let gnd = b.add("ground", "Ground", 80.0, 300.0, &[]);
    let rod = b.add("body", "Rod", 380.0, 120.0, &[("density", n(1000.0)), ("pos", v3(0.0, 0.0, -0.5)), ("rot", v3(0.0, 30.0, 0.0))]);
    b.set_geom(rod, box_asset("Rod", [0.0; 3], [0.05, 0.05, 1.0], [0.0; 3]));
    let hinge = b.add("revolute", "Hinge", 230.0, 200.0, &[("loc_mode", ch("Relative to A")), ("offset", v3(0.0, 0.0, 0.5)), ("axis", v3(0.0, 1.0, 0.0))]);
    b.con(hinge, "A", rod, "frame");
    b.con(hinge, "B", gnd, "frame");
    let pp = b.add("point_probe", "TipProbe", 560.0, 120.0, &[("point", v3(0.0, 0.0, -0.5))]);
    b.con(pp, "at", rod, "frame");
    b.add("energy_probe", "Energy", 560.0, 300.0, &[]);
    let s = &mut b.p.study;
    s.t_end = 4.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    b.p
}

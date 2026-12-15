#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Revolute limits", "After demo_MBS_rev_limits: a pendulum on a revolute joint with angle limits of ±45° (ChLinkLockRevolute with LimitRz). Check: the 0.8 m, 1.28 kg rod released horizontally falls against the lower limit and rests there at 45 deg below the horizontal, its centre at z = -0.4 sin 45 deg = -0.283 m (run: 45.02 deg and -0.2827 m) with the full weight 12.56 N at the hinge (run: 12.557 N); the hinge torque is m g * 0.283 m = 3.553 N m from statics.");
    let gnd = b.add("ground", "Ground", 80.0, 300.0, &[]);
    let rod = b.add("body", "Pendulum", 380.0, 120.0, &[("density", n(1000.0)), ("pos", v3(0.4, 0.0, 0.0)), ("rot", v3(0.0, 90.0, 0.0))]);
    b.set_geom(rod, box_asset("Pendulum", [0.0; 3], [0.04, 0.04, 0.8], [0.0; 3]));
    let j = b.add("revolute", "LimitedHinge", 230.0, 200.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0)), ("limits", Value::Bool(true)), ("lim_min", n(-0.785)), ("lim_max", n(0.785))]);
    b.con(j, "A", rod, "frame");
    b.con(j, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 4.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::EulerImplicitLinearized;
    b.p
}

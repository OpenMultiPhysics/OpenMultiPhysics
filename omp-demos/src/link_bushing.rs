#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Bushings", "After demo_MBS_link_bushing: two identical pendulums, one on a kinematic revolute joint and one on a compliant bushing (ChLoadBodyBodyBushingGeneric) that is soft about the hinge axis and stiff otherwise. Check: released horizontally, the 1 kg, 0.6 m rod (I = m (L^2 + a^2) / 12 + m (L / 2)^2 = 0.1202 kg m^2 about the hinge) reaches the bottom with omega = sqrt(m g L / I) = 7.00 rad/s after T/4 = 0.375 s (T = 1.499 s, large-amplitude pendulum); run: 6.997 rad/s at 0.375 s for the revolute pendulum, 6.94 rad/s at 0.373 s for the bushing pendulum, which then drifts from it as the bushing (1e5 N/m) gives slightly.");
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let pend_geom = b.add_geom(box_asset("Pendulum", [0.0; 3], [0.6, 0.05, 0.05], [0.0; 3]));
    let p1 = b.add("body", "KinematicPendulum", 340.0, 80.0, &[("mass", n(1.0)), ("pos", v3(0.3, 0.0, 0.0))]);
    b.bind_geom(p1, pend_geom);
    let p2 = b.add("body", "BushingPendulum", 640.0, 80.0, &[("mass", n(1.0)), ("pos", v3(0.3, 0.5, 0.0))]);
    b.bind_geom(p2, pend_geom);
    let r = b.add("revolute", "Revolute", 340.0, 240.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    let bu = b.add("bushing", "Bushing", 640.0, 240.0, &[("pos", v3(0.0, 0.5, 0.0)), ("axis", v3(0.0, 1.0, 0.0)), ("kt", v3(1e5, 1e5, 1e5)), ("ct", v3(100.0, 100.0, 100.0)), ("kr", v3(1e3, 1e3, 0.0)), ("cr", v3(1.0, 1.0, 0.0))]);
    b.con(r, "A", p1, "frame");
    b.con(r, "B", gnd, "frame");
    b.con(bu, "A", p2, "frame");
    b.con(bu, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}

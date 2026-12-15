#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Spring-dampers", "After demo_MBS_spring: two masses hang on spring-dampers on vertical guides, one with a linear law and one with a nonlinear force table F(deflection). Checks: the linear mass (1 kg, k = 50 N/m, c = 0.5 N s/m) oscillates with period 2 pi sqrt(m / k) = 0.889 s (run: 0.889 s) about the static stretch m g / k = 0.196 m, i.e. z = -1.196 m. The table spring balances the weight where F(deflection) = 9.81 N, between the points (0.1 m, 3 N) and (0.5 m, 40 N): a stretch of 0.1 + (9.81 - 3) / 92.5 = 0.174 m, so the nonlinear mass oscillates about z = -1.174 m (run: first extremes -1.314 and -1.033 m, centred on -1.174 m).");
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let mass_geom = b.add_geom(sphere_asset("Mass", [0.0; 3], 0.05));
    let m1 = b.add("body", "LinearMass", 340.0, 80.0, &[("mass", n(1.0)), ("pos", v3(-0.5, 0.0, -1.0))]);
    b.bind_geom(m1, mass_geom);
    let m2 = b.add("body", "NonlinearMass", 640.0, 80.0, &[("mass", n(1.0)), ("pos", v3(0.5, 0.0, -1.0))]);
    b.bind_geom(m2, mass_geom);
    let s1 = b.add("tsda", "LinearSpring", 340.0, 240.0, &[("pa", v3(-0.5, 0.0, 0.0)), ("pb", v3(-0.5, 0.0, -1.0)), ("k", n(50.0)), ("c", n(0.5)), ("l0", n(1.0))]);
    let s2 = b.add("tsda", "NonlinearSpring", 640.0, 240.0, &[("pa", v3(0.5, 0.0, 0.0)), ("pb", v3(0.5, 0.0, -1.0)), ("law", ch("Nonlinear table")), ("c", n(0.5)), ("l0", n(1.0)), ("f_defl", f(FnSpec::Table { pts: vec![[-0.5, -100.0], [-0.1, -8.0], [0.0, 0.0], [0.1, 3.0], [0.5, 40.0]] }))]);
    let g1 = b.add("prismatic", "Guide1", 220.0, 120.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let g2 = b.add("prismatic", "Guide2", 820.0, 120.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    b.con(s1, "A", gnd, "frame");
    b.con(s1, "B", m1, "frame");
    b.con(s2, "A", gnd, "frame");
    b.con(s2, "B", m2, "frame");
    b.con(g1, "A", m1, "frame");
    b.con(g1, "B", gnd, "frame");
    b.con(g2, "A", m2, "frame");
    b.con(g2, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 5.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}

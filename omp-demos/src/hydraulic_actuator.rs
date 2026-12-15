#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Hydraulic actuator", "After demo_MBS_hydraulic_actuator: a ChHydraulicActuator2 (pump, tank, valve, cylinder) lifts a 500 kg mass along a vertical guide following a valve command history. The initial load f0 = m·g sets the initial chamber pressures, so the mass rests until the valve opens; it then rises by 9.5 cm.");
    let gnd = b.add("ground", "Ground", 80.0, 320.0, &[]);
    let m = b.add("body", "Mass", 420.0, 120.0, &[("mass", n(500.0)), ("pos", v3(0.0, 0.0, 0.5))]);
    b.set_geom(m, box_asset("Mass", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let pr = b.add("prismatic", "Guide", 260.0, 120.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let act = b.add("hydraulic_actuator", "Cylinder", 260.0, 320.0, &[("pa", v3(0.0, 0.0, 0.0)), ("pb", v3(0.0, 0.0, 0.5)), ("f0", n(4905.0)), ("input", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.5, 0.0], [1.0, 0.5], [3.0, 0.5], [3.5, -0.5], [5.0, -0.5], [5.5, 0.0]] }))]);
    b.con(pr, "A", m, "frame");
    b.con(pr, "B", gnd, "frame");
    b.con(act, "A", gnd, "frame");
    b.con(act, "B", m, "frame");
    let s = &mut b.p.study;
    s.t_end = 6.0;
    s.dt = 1e-3;
    s.out_dt = 0.02;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 50;
    s.tol = 1e-4;
    b.p
}

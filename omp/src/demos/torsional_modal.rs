#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Torsional vibration",
        "Three inertias connected by torsion springs, the first one grounded through a flexible coupling. Chrono::Modal computes the torsional natural frequencies; switch the study to Transient to see the response to a torque step.",
    );
    let g = b.add("shaft_ground", "Ground", 60.0, 300.0, &[]);
    let k0 = b.add("torsion_spring", "Coupling", 180.0, 200.0, &[("k", n(5.0e4)), ("c", n(2.0))]);
    let j1 = b.add("shaft", "Flywheel", 320.0, 120.0, &[("inertia", n(1.2))]);
    let k1 = b.add("torsion_spring", "Shaft1", 460.0, 200.0, &[("k", n(2.0e4)), ("c", n(1.0))]);
    let j2 = b.add("shaft", "Gear", 600.0, 120.0, &[("inertia", n(0.4))]);
    let k2 = b.add("torsion_spring", "Shaft2", 740.0, 200.0, &[("k", n(1.0e4)), ("c", n(1.0))]);
    let j3 = b.add("shaft", "Rotor", 880.0, 120.0, &[("inertia", n(0.8))]);
    let t = b.add("torque_source", "Excitation", 1020.0, 200.0, &[("torque", f(FnSpec::Step { t0: 0.05, y0: 0.0, t1: 0.06, y1: 100.0 }))]);
    b.con(k0, "A", g, "shaft");
    b.con(k0, "B", j1, "shaft");
    b.con(k1, "A", j1, "shaft");
    b.con(k1, "B", j2, "shaft");
    b.con(k2, "A", j2, "shaft");
    b.con(k2, "B", j3, "shaft");
    b.con(t, "out", j3, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Modal;
    s.n_modes = 3;
    s.t_end = 1.0;
    s.dt = 2e-4;
    s.out_dt = 1e-3;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0; 3];
    b.p
}

#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Plate under pressure", "A steel plate clamped on all four edges is hit by a 5 ms pressure pulse of 2 kPa (Pressure Load component on the plate surface) and rings down.");
    let pl = b.add(
        "plate",
        "Panel",
        300.0,
        200.0,
        &[("lx", n(0.5)), ("ly", n(0.5)), ("nx", i(10)), ("ny", i(10)), ("t", n(0.002)), ("E", n(2.1e11)), ("nu", n(0.3)), ("rho", n(7800.0)), ("damping", n(1e-4))],
    );
    b.fix(pl, "edge x0", 120.0, 200.0);
    b.fix(pl, "edge x1", 480.0, 200.0);
    b.fix(pl, "edge y0", 300.0, 360.0);
    b.fix(pl, "edge y1", 300.0, 60.0);
    let pr = b.add("pressure", "Blast", 480.0, 340.0, &[("p", n(2000.0)), ("flip", Value::Bool(true)), ("fn", f(FnSpec::Pulse { t_on: 0.0, t_off: 0.005, value: 1.0 }))]);
    b.con(pr, "surface", pl, "surface");
    let s = &mut b.p.study;
    s.t_end = 0.1;
    s.dt = 2e-4;
    s.out_dt = 1e-3;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

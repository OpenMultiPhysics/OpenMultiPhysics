#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Timoshenko cantilever (static)", "After demo_FEA_beams_static: a 1 m steel cantilever of tapered Timoshenko elements under a 1 kN tip load. (50 × 50 mm section). Euler-Bernoulli: δ = FL³/(3EI) = 3.05 mm; shear adds FL/(κGA) ≈ 0.006 mm.");
    let c = b.add("fe_line", "Cantilever", 320.0, 200.0, &[("element", ch("Tapered Timoshenko beam")), ("size", n(0.05)), ("min_size", n(0.05)), ("wy", n(0.05)), ("wz", n(0.05)), ("E", n(2.1e11)), ("beta", n(0.0)), ("gravity", Value::Bool(false))]);
    b.set_fe(c, line(vec![[0.0; 3], [1.0, 0.0, 0.0]], vec![]));
    b.fix(c, "end A", 120.0, 200.0);
    let fz = b.add("force", "TipLoad", 520.0, 200.0, &[("dir", v3(0.0, 0.0, -1000.0))]);
    b.con(fz, "to", c, "end B");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

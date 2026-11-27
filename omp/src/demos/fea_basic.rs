#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Tetrahedral beam (static)", "After demo_FEA_basic: a 1 × 0.1 × 0.1 m steel bar meshed with corotational tetrahedra, clamped at x = 0 with 10 kN pulling down on its free end (static). Beam theory: δ = FL³/(3EI) = 1.9 mm; linear tetrahedra with four elements across the section are too stiff in bending (shear locking) and deflect ≈ 1.5 mm — switch the element to Tetra 10 to get close to it.");
    let bar = b.add("fe_solid", "Bar", 320.0, 200.0, &[("element", ch("Tetra 4 (corotational)")), ("size", n(0.025)), ("min_size", n(0.025)), ("gravity", Value::Bool(false))]);
    b.set_fe(bar, solid_box([0.0; 3], [1.0, 0.1, 0.1], vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [1.0, 0.0, 0.0], [1.0, 0.0, 0.0])]));
    b.fix(bar, "root", 120.0, 200.0);
    let ld = b.add("force", "TipLoad", 520.0, 200.0, &[("dir", v3(0.0, 0.0, -1e4))]);
    b.con(ld, "to", bar, "tip");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

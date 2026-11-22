#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Electrostatics (Tetra 4_P)", "After demo_FEA_electrostatics: the electric potential between two electrodes (21 V and 0 V) in a dielectric block with a hole (ChContinuumElectrostatics, static).");
    let bl = b.add("fe_solid", "Dielectric", 360.0, 200.0, &[("physics", ch("Scalar field: electrostatics (Tetra 4_P)")), ("element", ch("Tetra 4_P (scalar field)")), ("size", n(0.01)), ("min_size", n(0.005)), ("growth", n(1.3))]);
    let part = crate::fe::FePart {
        dim: crate::fe::PartDim::Solid,
        features: vec![union(Shape::Box { center: [0.05, 0.05, 0.01], size: [0.1, 0.1, 0.02], rot: [0.0; 3] }), subtract(Shape::Cylinder { a: [0.05, 0.05, -0.01], b: [0.05, 0.05, 0.03], r: 0.02 })],
        plane: Default::default(),
        areas: vec![plane_area("electrode +", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("electrode 0", [0.1, 0.0, 0.0], [1.0, 0.0, 0.0])],
    };
    b.set_fe(bl, part);
    let v1 = b.add("voltage_bc", "Plus21V", 140.0, 200.0, &[("V", n(21.0))]);
    b.con(v1, "surface", bl, "electrode +");
    let v0 = b.add("voltage_bc", "Ground0V", 580.0, 200.0, &[("V", n(0.0))]);
    b.con(v0, "surface", bl, "electrode 0");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

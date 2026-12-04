#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("CSG bracket", "A bracket made with boolean operations (box ∪ box ∖ two bolt holes ∖ cylinder) and meshed with a graded tetrahedral mesh (8 mm near the surface, growing to 20 mm). The bolt holes are connection areas: one is clamped, the other carries a bolt load (2 kN down, 0.5 kN along x) spread over the hole surface in proportion to the face areas (total force, uniform traction). Check: equilibrium. The clamp must carry the bolt load: reaction (-500, 0, +2000) N against the applied (500, 0, -2000) N (run: -500.000, -0.000, 2000.000 N, resultant 2061.55 N = sqrt(2000^2 + 500^2)).");
    let br = b.add("fe_solid", "Bracket", 360.0, 200.0, &[("element", ch("Tetra 4 (corotational)")), ("size", n(0.02)), ("min_size", n(0.008)), ("growth", n(1.4)), ("E", n(7e10)), ("nu", n(0.33)), ("rho", n(2700.0)), ("gravity", Value::Bool(false))]);
    let part = crate::fe::FePart {
        dim: crate::fe::PartDim::Solid,
        features: vec![
            union(Shape::Box { center: [0.1, 0.0, 0.01], size: [0.2, 0.08, 0.02], rot: [0.0; 3] }),
            union(Shape::Box { center: [0.01, 0.0, 0.08], size: [0.02, 0.08, 0.16], rot: [0.0; 3] }),
            subtract(Shape::Cylinder { a: [0.15, 0.0, -0.01], b: [0.15, 0.0, 0.03], r: 0.012 }),
            subtract(Shape::Cylinder { a: [-0.01, 0.0, 0.12], b: [0.03, 0.0, 0.12], r: 0.012 }),
        ],
        plane: Default::default(),
        areas: vec![
            // spheres about the hole centres reaching the whole bore (√(12² + 10²) mm = 15.6 mm) but
            // no face of the plate around it
            crate::fe::Area { name: "base hole".into(), sel: vec![Selector::Sphere { center: [0.15, 0.0, 0.01], r: 0.0162 }], surface_only: true },
            crate::fe::Area { name: "wall hole".into(), sel: vec![Selector::Sphere { center: [0.01, 0.0, 0.12], r: 0.0162 }], surface_only: true },
        ],
    };
    b.set_fe(br, part);
    b.fix(br, "base hole", 140.0, 200.0);
    let ld = b.add("force", "BoltLoad", 580.0, 200.0, &[("dir", v3(500.0, 0.0, -2000.0))]);
    b.con(ld, "to", br, "wall hole");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

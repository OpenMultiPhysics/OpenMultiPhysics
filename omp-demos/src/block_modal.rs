#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Elastic block modes", "A 1 m × 0.1 m × 0.1 m polymer bar (FE Solid Part, corotational 8-node hexahedra) clamped at x = 0 by a Fixed Support. Beam theory: f1 = 1.875²/(2πL²)·√(EI/ρA) ≈ 22.8 Hz; the coarse mesh is stiffer.");
    let bar = b.add("fe_solid", "Bar", 300.0, 200.0, &[("element", ch("Hexa 8 (corotational)")), ("E", n(2e9)), ("nu", n(0.3)), ("rho", n(1000.0)), ("beta", n(1e-3))]);
    b.set_geom_mesh(
        bar,
        solid_box_asset([0.0; 3], [1.0, 0.1, 0.1], vec![plane_iface("face x0", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("face x1", [1.0, 0.0, 0.0], [1.0, 0.0, 0.0])], 0.05),
        ElemShape::Hex8,
        0.05,
        0.05,
        1.3,
    );
    b.fix(bar, "face x0", 100.0, 200.0);
    let s = &mut b.p.study;
    s.kind = StudyKind::Modal;
    s.n_modes = 8;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

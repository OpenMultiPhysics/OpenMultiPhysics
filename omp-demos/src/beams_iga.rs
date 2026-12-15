#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::geom::{GeomDim, GeomOp, GeometryAsset};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("IGA curved rod", "After demo_FEA_beamsIGA: a quarter-circle Cosserat rod (ChElementBeamIGA, cubic B-spline) clamped at one end and loaded at the other. Check (out-of-plane tip load P = 20 N on a quarter circle of radius R = 0.5 m, Castigliano with bending and torsion): w = P R^3 (pi / 4 / EI + (3 pi / 4 - 2) / GJ) = 3.88 mm for the 12 x 25 mm section (thickness 12 mm out of plane, E = 200 GPa, nu = 0.3); run: 3.875 mm.");
    let r = b.add("fe_line", "Rod", 320.0, 200.0, &[("element", ch("IGA beam (Cosserat rod)")), ("order", i(3)), ("wy", n(0.012)), ("wz", n(0.025)), ("ydir", v3(0.0, 0.0, 1.0)), ("E", n(2e11))]);
    let asset = GeometryAsset {
        name: "Rod".into(),
        dim: GeomDim::D1,
        features: vec![geom_union(GeomOp::Arc { center: pv3([0.0; 3]), start: pv3([0.5, 0.0, 0.0]), axis: pv3([0.0, 0.0, 1.0]), angle_deg: pnum(90.0) })],
        interfaces: vec![near_iface("root", [0.5, 0.0, 0.0]), near_iface("tip", [0.0, 0.5, 0.0])],
        ..Default::default()
    };
    b.set_geom_mesh(r, asset, ElemShape::Seg2, 0.05, 0.05, 1.3);
    b.fix(r, "root", 120.0, 200.0);
    let fz = b.add("force", "TipLoad", 520.0, 200.0, &[("dir", v3(0.0, 0.0, -20.0))]);
    b.con(fz, "to", r, "tip");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

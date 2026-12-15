#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::geom::{GeomDim, GeomOp, GeometryAsset};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Helical spring", "A coil spring of Euler beams (FE Line Part with a Helix geometry, 6 turns) carrying a 1 kg mass on its axis. Wire d = 4 mm, mean coil diameter D = 60 mm, n = 6 turns, G = E / (2 (1 + ν)) = 80.8 GPa: the axial stiffness is G d⁴/(8 D³ n) = 1.99 kN/m, so the weight, released with the spring unstretched, oscillates about the static deflection m g / k = 4.9 mm (plus 0.3 mm from the coil's own weight) at about 7 Hz (the mesh of 19 beams per turn is 2 % too stiff).");
    let sp = b.add("fe_line", "Coil", 320.0, 200.0, &[("element", ch("Euler beam")), ("section", ch("Circular")), ("wy", n(0.004)), ("E", n(2.1e11)), ("beta", n(1e-3))]);
    let asset = GeometryAsset {
        name: "Coil".into(),
        dim: GeomDim::D1,
        features: vec![geom_union(GeomOp::Helix { center: pv3([0.0; 3]), axis: pv3([0.0, 0.0, -1.0]), radius: pnum(0.03), pitch: pnum(0.02), turns: pnum(6.0) })],
        interfaces: vec![near_iface("top", [0.03, 0.0, 0.0]), near_iface("bottom", [0.03, 0.0, -0.12])],
        ..Default::default()
    };
    b.set_geom_mesh(sp, asset, ElemShape::Seg2, 0.01, 0.01, 1.3);
    b.fix(sp, "top", 120.0, 200.0);
    let m = b.add("body", "Weight", 520.0, 200.0, &[("mass", n(1.0)), ("pos", v3(0.0, 0.0, -0.13))]);
    b.set_geom(m, cyl_asset("Weight", [0.0, 0.0, -0.01], [0.0, 0.0, 0.01], 0.035));
    b.con(sp, "bottom", m, "frame");
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 5e-4;
    s.out_dt = 0.005;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}

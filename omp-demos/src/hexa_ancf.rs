#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("ANCF brick cantilever", "After demo_FEA_hexaANCF_3813: a soft cantilever of ANCF 3813 bricks (enhanced assumed strain) bends under its own weight. Check: the self weight w = rho A g = 12.26 N/m on the 0.5 m cantilever with EI = 5.21 N m^2 gives the static tip deflection w L^4 / (8 EI) = 18.4 mm; released from rest without damping the tip swings to twice that, 36.8 mm (run: 37.2 mm at 0.109 s), with period 0.219 s = 1 / 4.57 Hz, the first bending frequency 0.5596 / L^2 sqrt(EI / (rho A)) (run: 0.219 s).");
    let bar = b.add("fe_solid", "Bar", 320.0, 200.0, &[("element", ch("Hexa ANCF 3813")), ("E", n(1e7)), ("nu", n(0.3)), ("rho", n(500.0)), ("beta", n(0.0))]);
    b.set_geom_mesh(bar, solid_box_asset([0.0; 3], [0.5, 0.05, 0.05], vec![plane_iface("root", [0.0; 3], [1.0, 0.0, 0.0])], 0.05), ElemShape::Hex8, 0.05, 0.05, 1.3);
    b.fix(bar, "root", 120.0, 200.0);
    let s = &mut b.p.study;
    s.t_end = 0.5;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}

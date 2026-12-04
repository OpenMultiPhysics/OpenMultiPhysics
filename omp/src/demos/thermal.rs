#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Heat conduction (Tetra 4_P)", "After demo_FEA_thermal: a 1 × 0.5 × 0.1 m slab of scalar-field tetrahedra (ChElementTetraCorot_4_P, ChContinuumThermal) held at 300 K on one side, heated on the other (static). Check: one-dimensional conduction along the 1 m length (k = 200 W/(m K)) with the flux q = 20 kW/m^2 gives a hot-face temperature 300 K + q L / k = 400 K (run: 400.0 K) and the heat flow q A = 20000 * 0.5 * 0.1 = 1000 W (run: 1000 W).");
    let sl = b.add("fe_solid", "Slab", 360.0, 200.0, &[("physics", ch("Scalar field: heat conduction (Tetra 4_P)")), ("element", ch("Tetra 4_P (scalar field)")), ("size", n(0.05)), ("min_size", n(0.05)), ("k", n(200.0)), ("cp", n(900.0)), ("rho", n(2700.0)), ("T0", n(300.0))]);
    b.set_fe(sl, solid_box([0.0; 3], [1.0, 0.5, 0.1], vec![plane_area("cold", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("hot", [1.0, 0.0, 0.0], [1.0, 0.0, 0.0])]));
    let t = b.add("temperature_bc", "ColdSide", 140.0, 200.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    b.con(t, "surface", sl, "cold");
    let q = b.add("heat_flux_bc", "Heater", 580.0, 200.0, &[("q", f(FnSpec::Const { v: 2e4 }))]);
    b.con(q, "surface", sl, "hot");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

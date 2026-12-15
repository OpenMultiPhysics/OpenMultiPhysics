#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Hexa 20 cantilever modes", "Quadratic 20-node hexahedra (ChElementHexaCorot_20) capture bending with only two elements through the thickness: modes of a 1 m clamped aluminium bar (0.1 m square section). Analytic check: first bending pair 82.2 Hz (Euler-Bernoulli 0.5596·√(E·h²/(12·ρ))/L² = 82.25 Hz), second bending pair 490 Hz (Euler-Bernoulli 515 Hz; shear deformation and rotary inertia lower it by 5 % at this slenderness), first axial mode 1278 Hz (c/(4·L) = 1273 Hz, effective mass 82 % against 8/π² = 81 %).");
    let bar = b.add("fe_solid", "Bar", 320.0, 200.0, &[("element", ch("Hexa 20 (corotational)")), ("E", n(7e10)), ("nu", n(0.33)), ("rho", n(2700.0)), ("gravity", Value::Bool(false))]);
    b.set_geom_mesh(bar, solid_box_asset([0.0; 3], [1.0, 0.1, 0.1], vec![plane_iface("root", [0.0; 3], [1.0, 0.0, 0.0])], 0.05), ElemShape::Hex20, 0.05, 0.05, 1.3);
    b.fix(bar, "root", 120.0, 200.0);
    let s = &mut b.p.study;
    s.kind = StudyKind::Modal;
    s.n_modes = 6;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

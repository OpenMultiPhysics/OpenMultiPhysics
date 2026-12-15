#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Solid under a force pulse", "After demo_FEA_dynamics: a quadratic-tetrahedron (Tetra 10) bar clamped at one end is hit by a lateral force pulse and vibrates. Check: the 0.8 m bar (0.1 m square, E = 2 GPa, rho = 1000 kg/m^3: EI = 16.7 kN m^2, rho A = 10 kg/m) rings at the first bending frequency 0.5596 / L^2 sqrt(EI / (rho A)) = 35.7 Hz (run: half period 14.1 ms, 35.3 Hz) and the Rayleigh damping beta = 1e-3 (zeta = beta omega / 2 = 0.11) makes successive peaks fall by exp(-pi zeta / sqrt(1 - zeta^2)) = 0.70 (run: 6.7, -4.7, 3.3, -2.3 mm, ratio 0.70).");
    let bar = b.add("fe_solid", "Bar", 320.0, 200.0, &[("element", ch("Tetra 10 (corotational)")), ("E", n(2e9)), ("rho", n(1000.0)), ("beta", n(1e-3)), ("gravity", Value::Bool(false))]);
    b.set_geom_mesh(
        bar,
        solid_box_asset([0.0; 3], [0.8, 0.1, 0.1], vec![plane_iface("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("tip", [0.8, 0.0, 0.0], [1.0, 0.0, 0.0])], 0.05),
        ElemShape::Tet10,
        0.05,
        0.05,
        1.3,
    );
    b.fix(bar, "root", 120.0, 200.0);
    let ld = b.add("force", "Hammer", 520.0, 200.0, &[("dir", v3(0.0, 2000.0, 0.0)), ("fn", f(FnSpec::Pulse { t_on: 0.0, t_off: 0.002, value: 1.0 }))]);
    b.con(ld, "to", bar, "tip");
    let s = &mut b.p.study;
    s.t_end = 0.2;
    s.dt = 2e-4;
    s.out_dt = 2e-3;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

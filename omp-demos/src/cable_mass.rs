#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Hanging cable", "An ANCF cable pinned to the ground at one end carries a 2 kg sphere that swings down from a horizontal start (after demo_FEA_cables). Check: a 2 kg point mass on a rigid 1 m string reaches the bottom with sqrt(2 g L) = 4.43 m/s after T/4 = 1.854 sqrt(L / g) = 0.592 s. The 5 mm cable (E = 2 GPa, EI = 6 N m^2) is not a string: it resists bending and shortens the swing slightly, giving 4.25 m/s at 0.573 s (-4 %) with the mass 0.977 m below the pin; a 2 mm cable gives 4.36 m/s at 0.587 s and 0.995 m.");
    let gnd = b.add("ground", "Anchor", 80.0, 200.0, &[]);
    let cable = b.add("fe_line", "Cable", 300.0, 200.0, &[("element", ch("ANCF cable")), ("d", n(0.005)), ("E", n(2e9)), ("rho", n(1500.0))]);
    b.set_geom(cable, line_asset(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], vec![], 1.0 / 20.0));
    let ball = b.add("body", "Mass", 520.0, 200.0, &[("mass", n(2.0)), ("pos", v3(1.0, 0.0, 0.0))]);
    b.set_geom(ball, sphere_asset("Mass", [0.0; 3], 0.04));
    b.con(cable, "end A", gnd, "frame");
    b.con(cable, "end B", ball, "frame");
    let s = &mut b.p.study;
    s.t_end = 1.5;
    s.dt = 5e-4;
    s.out_dt = 0.01;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.solver_qr = false;
    b.p
}

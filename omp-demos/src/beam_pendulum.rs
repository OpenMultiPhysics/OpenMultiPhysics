#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Flexible beam pendulum", "A slender aluminium beam hinged at one end (revolute joint on a beam node) falls under gravity and whips. Check: released horizontally, a rigid uniform 1 m rod reaches the bottom after T/4 = 0.483 s (large-amplitude pendulum, T = 2 pi sqrt(2 L / (3 g)) * 2 K(sin 45 deg) / pi = 1.933 s) with a tip speed sqrt(3 g L) = 5.42 m/s. The stiff beam (E = 70 GPa) behaves almost rigidly: run 5.41 m/s at 0.488 s, and it is back at the horizontal after 0.971 s (half period).");
    let gnd = b.add("ground", "Ground", 80.0, 280.0, &[]);
    let rev = b.add("revolute", "Hinge", 240.0, 160.0, &[("axis", v3(0.0, 1.0, 0.0))]);
    let beam = b.add(
        "fe_line",
        "Beam",
        420.0,
        160.0,
        &[("element", ch("Euler beam")), ("section", ch("Circular")), ("wy", n(0.01)), ("E", n(7e10)), ("rho", n(2700.0)), ("beta", n(2e-4))],
    );
    b.set_geom(beam, line_asset(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], vec![], 1.0 / 12.0));
    b.con(rev, "A", beam, "end A");
    b.con(rev, "B", gnd, "frame");
    b.note(80.0, 40.0, "The hinge location is 'Auto': it sits on the beam node wired to it.");
    let s = &mut b.p.study;
    s.t_end = 1.5;
    s.dt = 5e-4;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}

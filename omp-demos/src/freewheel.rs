#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Freewheel", "A sinusoidal angle motor drives a ratcheting freewheel (ChShaftsFreewheel): the output only turns forward. Uses the iterative ChSolverBB, which enforces the freewheel's one-sided limits. Checks: the output never turns backwards (speed minimum 0); the first forward stroke of the driver (peak speed 2 pi rad/s) carries it to 6.28 rad/s, and afterwards it coasts down against the brake at tmax / J = 0.05 / 0.2 = 0.25 rad/s^2, so at 4 s its speed is 2 pi - 0.25 * 4 = 5.283 rad/s (run: 5.283 rad/s). The driver (+-1 rad) never catches up with the output again, so the pawl engages only during that first stroke.");
    let g = b.add("shaft_ground", "Ground", 60.0, 340.0, &[]);
    let m = b.add("motor_angle", "Oscillator", 160.0, 200.0, &[("angle", f(FnSpec::Sine { amp: 1.0, freq: 1.0, phase: 0.0, offset: 0.0 }))]);
    let s1 = b.add("shaft", "Driver", 300.0, 100.0, &[("inertia", n(0.01))]);
    let fw = b.add("freewheel", "Freewheel", 460.0, 200.0, &[("mode", ch("Ratcheting")), ("teeth", i(24)), ("reverse", Value::Bool(true))]);
    let s2 = b.add("shaft", "Output", 620.0, 100.0, &[("inertia", n(0.2))]);
    let fr = b.add("brake", "Friction", 780.0, 100.0, &[("tmax", n(0.05)), ("modulation", f(FnSpec::Const { v: 1.0 }))]);
    b.con(m, "out", s1, "shaft");
    b.con(m, "stator", g, "shaft");
    b.con(fw, "A", s1, "shaft");
    b.con(fw, "B", s2, "shaft");
    b.con(fr, "shaft", s2, "shaft");
    let s = &mut b.p.study;
    // iterative VI solver: clutch / brake friction limits allow slip
    s.solver = Some(omp_core::model::LinearSolver::BarzilaiBorwein);
    s.t_end = 4.0;
    s.dt = 5e-4;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    b.p
}

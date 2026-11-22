#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Rotating blade", "After demo_FEA_beams_rotor: a hub driven by a speed motor spins a blade of tapered Timoshenko (FPM) elements; centrifugal stiffening raises the blade frequencies.");
    let gnd = b.add("ground", "Ground", 80.0, 320.0, &[]);
    let hub = b.add("body", "Hub", 260.0, 160.0, &[("shape", ch("Cylinder")), ("radius", n(0.2)), ("length", n(0.1)), ("density", n(7800.0))]);
    let mot = b.add("motor_rot", "Drive", 260.0, 320.0, &[("mode", ch("Speed")), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 2.0, y1: 20.0 })), ("axis", v3(0.0, 0.0, 1.0))]);
    let blade = b.add("fe_line", "Blade", 480.0, 160.0, &[("element", ch("Tapered Timoshenko beam (FPM)")), ("size", n(0.25)), ("min_size", n(0.25)), ("wy", n(0.3)), ("wz", n(0.02)), ("E", n(7e10)), ("rho", n(2700.0)), ("beta", n(1e-3)), ("ydir", v3(0.0, 0.0, 1.0)), ("gravity", Value::Bool(false))]);
    b.set_fe(blade, line(vec![[0.2, 0.0, 0.0], [3.2, 0.0, 0.0]], vec![]));
    b.con(mot, "rotor", hub, "frame");
    b.con(mot, "stator", gnd, "frame");
    b.con(blade, "end A", hub, "frame");
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

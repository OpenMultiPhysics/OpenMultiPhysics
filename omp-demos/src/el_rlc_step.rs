#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Series RLC, R = 10 Ω, L = 1 mH, C = 10 µF: ζ = 0.5, f_d = 1378 Hz, 10 V step on the capacitor.
pub fn build() -> Project {
    let mut b = B::new("RLC step response", "Electrical circuit: a 10 V step applied to a series RLC circuit (R = 10 Ω, L = 1 mH, C = 10 µF): underdamped (ζ = 0.5) ringing of the capacitor voltage at f_d = f0·√(1 − ζ²) = 1378 Hz with 16.3 % overshoot, compared with the closed-form solution in the tests.");
    let v = b.add("el_vsource", "V1", 80.0, 120.0, &[("wave", ch("Pulse")), ("v1", n(0.0)), ("v2", n(10.0)), ("width", n(1.0)), ("period", n(0.0))]);
    let r = b.add("el_resistor", "R1", 240.0, 60.0, &[("r", n(10.0))]);
    let l = b.add("el_inductor", "L1", 400.0, 60.0, &[("l", n(1e-3))]);
    let c = b.add("el_capacitor", "C1", 560.0, 120.0, &[("c", n(1e-5))]);
    let g = b.add("el_ground", "GND", 320.0, 220.0, &[]);
    b.con(v, "p", r, "p");
    b.con(r, "n", l, "p");
    b.con(l, "n", c, "p");
    b.con(c, "n", g, "p");
    b.con(v, "n", g, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 4e-3;
    s.dt = 2e-6;
    s.out_dt = 2e-5;
    b.p
}

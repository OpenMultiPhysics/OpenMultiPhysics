#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// R = 1 kΩ, C = 1 µF (τ = 1 ms), 5 V step: v_C(t) = 5·(1 − e^(−t/τ)).
pub fn build() -> Project {
    let mut b = B::new("RC step response", "Electrical circuit: a 5 V step charges a capacitor through a resistor. The capacitor voltage follows v_C(t) = V·(1 − exp(−t/RC)) with τ = RC = 1 ms (analytic check: 3.16 V at t = τ, 4.75 V at 3τ).");
    let v = b.add("el_vsource", "V1", 80.0, 120.0, &[("wave", ch("Pulse")), ("v1", n(0.0)), ("v2", n(5.0)), ("width", n(1.0)), ("period", n(0.0))]);
    let r = b.add("el_resistor", "R1", 260.0, 60.0, &[("r", n(1e3))]);
    let c = b.add("el_capacitor", "C1", 440.0, 120.0, &[("c", n(1e-6))]);
    let g = b.add("el_ground", "GND", 260.0, 220.0, &[]);
    b.con(v, "p", r, "p");
    b.con(r, "n", c, "p");
    b.con(c, "n", g, "p");
    b.con(v, "n", g, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 5e-3;
    s.dt = 1e-5;
    s.out_dt = 5e-5;
    b.p
}

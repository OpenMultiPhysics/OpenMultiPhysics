#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind, Value};

/// NTC inrush-current limiter in series with a 12 Ω load on 24 V.
pub fn build() -> Project {
    let mut b = B::new(
        "NTC inrush limiter: self-heating lowers the resistance",
        "Electro-thermal feedback with a negative temperature coefficient: a 10 Ω NTC thermistor (α = −0.012 /K, heat capacity 8 J/K, 4 K/W to the 25 °C ambient) limits the switch-on current of a 12 Ω load on 24 V. Cold, the circuit draws 24 V / 22 Ω = 1.09 A. The NTC dissipates ≈ 12 W, heats up with τ = 32 s, its resistance falls and the current rises: after about two minutes the NTC sits at ≈ 65 °C / 5.2 Ω and the circuit draws ≈ 1.40 A. Compare the NTC temperature, resistance and the load current (Ammeter).",
    );
    let v = b.add("el_vsource", "Supply", 60.0, 140.0, &[("dc", n(24.0))]);
    let ntc = b.add("el_resistor", "NTC", 260.0, 40.0, &[("r", n(10.0)), ("thermal", Value::Bool(true)), ("c_th", n(8.0)), ("r_th", n(4.0)), ("alpha_r", n(-0.012))]);
    let am = b.add("el_ammeter", "Iload", 420.0, 40.0, &[]);
    let load = b.add("el_resistor", "Load", 580.0, 140.0, &[("r", n(12.0))]);
    let g = b.add("el_ground", "GND", 320.0, 260.0, &[]);
    b.con(v, "p", ntc, "p");
    b.con(ntc, "n", am, "p");
    b.con(am, "n", load, "p");
    b.con(load, "n", g, "p");
    b.con(v, "n", g, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 150.0;
    s.dt = 0.05;
    s.out_dt = 0.5;
    b.p
}

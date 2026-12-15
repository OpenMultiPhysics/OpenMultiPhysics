#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// NTC inrush-current limiter in front of a 470 µF capacitor-input load on a 325 V DC bus.
pub fn build() -> Project {
    let mut b = B::new(
        "NTC inrush limiter - self-heating lowers the resistance",
        "Electro-thermal feedback with a negative temperature coefficient: a 325 V DC bus (rectified 230 V mains) is switched onto a capacitor-input load (470 µF bulk capacitor with a 330 Ω load, ≈ 1 A) through an inrush-current limiting NTC thermistor (10 Ω at 25 °C, B = 2800 K: R = R25·exp(B·(1/T − 1/T25)); 0.6 J/K, 90 K/W to the 25 °C ambient, like a small 10 Ω disc). Cold, the NTC limits the switch-on current to 325 V / 10 Ω = 32.5 A (the empty capacitor charges with τ = R·C ≈ 4.7 ms), instead of the hundreds of amperes the capacitor would draw directly. The charging pulse itself heats the small NTC by ≈ 40 K within milliseconds (½·C·V² ≈ 25 J), so the sampled peak is ≈ 35 A. The load current then keeps the NTC hot: after a minute it sits at ≈ 116 °C and ≈ 1.1 Ω, dissipating ≈ 1.1 W instead of the ≈ 10 W a fixed 10 Ω resistor would waste, and the bus delivers ≈ 0.98 A. See the NTC temperature, resistance and power channels and the bus current (Ammeter).",
    );
    let v = b.add("el_vsource", "Bus", 60.0, 140.0, &[("dc", n(325.0))]);
    let ntc = b.add("el_resistor", "NTC", 260.0, 40.0, &[("r", n(10.0)), ("thermal", Value::Bool(true)), ("c_th", n(0.6)), ("r_th", n(90.0)), ("ntc_b", n(2800.0))]);
    let am = b.add("el_ammeter", "Iload", 420.0, 40.0, &[]);
    let cap = b.add("el_capacitor", "Cbulk", 580.0, 140.0, &[("c", n(470e-6))]);
    let load = b.add("el_resistor", "Load", 720.0, 140.0, &[("r", n(330.0))]);
    let g = b.add("el_ground", "GND", 320.0, 260.0, &[]);
    b.con(v, "p", ntc, "p");
    b.con(ntc, "n", am, "p");
    b.con(am, "n", cap, "p");
    b.con(cap, "p", load, "p");
    b.con(cap, "n", g, "p");
    b.con(load, "n", g, "p");
    b.con(v, "n", g, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 60.0;
    s.dt = 1e-3;
    s.out_dt = 1e-3;
    b.p
}

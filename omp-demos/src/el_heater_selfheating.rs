#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Two identical 120 W wire-wound heaters on a 24 V supply: natural convection (0.6 K/W) vs a fan (0.2 K/W).
pub fn build() -> Project {
    let mut b = B::new(
        "Resistive heaters - self-heating and cooling",
        "Heat transfer driven by an electrical load: two identical wire-wound heaters (R = 4.8 Ω at 25 °C, 120 W at 24 V, copper-like α = +0.004 /K, heat capacity 60 J/K) are connected to the same 24 V supply. The dissipated power v²/R heats each element, the heat leaves through a thermal resistance to the 25 °C ambient: 0.6 K/W with natural convection, 0.2 K/W with a fan. The temperature rises with the time constant τ = R_th·C (36 s / 12 s) towards T = T_amb + R_th·P; because the resistance grows with temperature the power sags (≈ 97 W and ≈ 110 W instead of 120 W) and the steady states are ≈ 83 °C and ≈ 47 °C. Compare the temperature, resistance and power channels; the metrics list the average dissipation and the peak temperature.",
    );
    let v = b.add("el_vsource", "Supply", 60.0, 140.0, &[("dc", n(24.0))]);
    let hn = b.add("el_resistor", "HeaterNatural", 280.0, 40.0, &[("r", n(4.8)), ("thermal", Value::Bool(true)), ("c_th", n(60.0)), ("r_th", n(0.6)), ("alpha_r", n(0.004))]);
    let hf = b.add("el_resistor", "HeaterFan", 280.0, 240.0, &[("r", n(4.8)), ("thermal", Value::Bool(true)), ("c_th", n(60.0)), ("r_th", n(0.2)), ("alpha_r", n(0.004))]);
    let g = b.add("el_ground", "GND", 160.0, 340.0, &[]);
    b.con(v, "p", hn, "p");
    b.con(v, "p", hf, "p");
    b.con(hn, "n", g, "p");
    b.con(hf, "n", g, "p");
    b.con(v, "n", g, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 200.0;
    s.dt = 0.05;
    s.out_dt = 0.5;
    b.p
}

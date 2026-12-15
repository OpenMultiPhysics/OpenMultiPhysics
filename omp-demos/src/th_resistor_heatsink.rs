#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// 24 V / 4.8 Ω power resistor on an aluminium heat sink: conduction, convection and radiation (lumped).
pub fn build() -> Project {
    let mut b = B::new(
        "Power resistor on a heat sink (lumped heat transfer)",
        "Heat dissipation without finite elements: a 4.8 Ω power resistor (self-heating model: 5 J/K, α = +0.004 /K) on 24 V dissipates ≈ 120 W cold. Its heat interface is wired to a Conduction (thermal interface, 0.1 K/W) into a Thermal Mass (0.3 kg aluminium heat sink, 270 J/K), which loses heat by Convection (h = 25 W/m²K over 0.12 m² to 20 °C air) and Radiation (ε = 0.85, 0.12 m², 20 °C surroundings). After a few time constants (≈ 75 s) the heat sink settles near 49 °C and the resistor near 59 °C; the resistance has grown, so the power settles near 105 W, of which ≈ 86 W leave by convection and ≈ 19 W by radiation. Compare the heat-flow channels of the three paths and the temperatures.",
    );
    let v = b.add("el_vsource", "Supply", 60.0, 140.0, &[("dc", n(24.0))]);
    let r = b.add("el_resistor", "PowerResistor", 240.0, 140.0, &[("r", n(4.8)), ("thermal", Value::Bool(true)), ("c_th", n(5.0)), ("alpha_r", n(0.004))]);
    let g = b.add("el_ground", "GND", 160.0, 280.0, &[]);
    let tim = b.add("th_conduction", "ThermalPad", 240.0, 320.0, &[("mode", ch("Thermal resistance")), ("r", n(0.1))]);
    let hs = b.add("th_mass", "HeatSink", 420.0, 320.0, &[("mode", ch("Mass × specific heat")), ("m", n(0.3)), ("cp", n(900.0)), ("T0", n(293.15))]);
    let conv = b.add("th_convection", "AirCooling", 600.0, 260.0, &[("h", n(25.0)), ("area", n(0.12)), ("Tf", f(FnSpec::Const { v: 293.15 }))]);
    let rad = b.add("th_radiation", "Radiation", 600.0, 400.0, &[("emissivity", n(0.85)), ("area", n(0.12)), ("Tenv", f(FnSpec::Const { v: 293.15 }))]);
    b.con(v, "p", r, "p");
    b.con(r, "n", g, "p");
    b.con(v, "n", g, "p");
    b.con(r, "heat", tim, "a");
    b.con(tim, "b", hs, "node");
    b.con(conv, "surface", hs, "node");
    b.con(rad, "surface", hs, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 600.0;
    s.dt = 0.5;
    s.out_dt = 2.0;
    s.gravity = [0.0; 3];
    b.p
}

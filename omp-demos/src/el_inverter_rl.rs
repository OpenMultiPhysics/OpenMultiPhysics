#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Open-loop three-phase inverter, 400 V link, m = 0.8, 50 Hz, star R-L load: I = m·Vdc/2 / |R + jωL|.
pub fn build() -> Project {
    let mut b = B::new(
        "Three-phase inverter with RL load",
        "Power electronics: two-level three-phase inverter (switching model, generic 600 V IGBTs with free-wheeling diodes, 5 kHz carrier, SPWM, 3 µs dead time) from a 400 V DC link into a star-connected R-L load (10 Ω + 20 mH). Fundamental phase current without dead time: m·Vdc/2 / |R + jωL| = 13.5 A peak at 50 Hz; the dead time removes about (4/π)·t_d·f_sw·V_dc ≈ 7.6 V of the 160 V fundamental (≈ 5 %), and the IGBT and diode drops a little more. Device losses and junction temperatures are channels of the inverter.",
    );
    let vdc = b.add("el_vsource", "Vdc", 60.0, 140.0, &[("dc", n(400.0))]);
    let inv = b.add(
        "el_inverter3",
        "Inverter",
        260.0,
        140.0,
        &[("model", ch("Switching (PWM, power devices)")), ("device", ch("IGBT")), ("igbt", ch("Generic 600 V / 50 A IGBT")), ("fsw", n(5e3)), ("dead", n(3e-6)), ("modulation", ch("SPWM (sinusoidal)")), ("m", n(0.8)), ("f_out", n(50.0))],
    );
    let g = b.add("el_ground", "GND", 60.0, 300.0, &[]);
    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", g, "p");
    b.con(inv, "dcn", g, "p");
    let mut phases = vec![];
    for (k, ph) in ["a", "b", "c"].iter().enumerate() {
        let y = 40.0 + 100.0 * k as f32;
        let r = b.add("el_resistor", &format!("R{ph}"), 460.0, y, &[("r", n(10.0))]);
        let l = b.add("el_inductor", &format!("L{ph}"), 600.0, y, &[("l", n(20e-3))]);
        b.con(inv, ph, r, "p");
        b.con(r, "n", l, "p");
        phases.push(l);
    }
    // star point
    b.con(phases[0], "n", phases[1], "n");
    b.con(phases[1], "n", phases[2], "n");
    let s = &mut b.p.study;
    s.circuit.sw_points = 20.0;
    s.kind = StudyKind::Transient;
    s.t_end = 0.06;
    s.dt = 1e-5;
    s.out_dt = 1e-4;
    b.p
}

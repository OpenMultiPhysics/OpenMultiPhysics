#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Single-phase full-bridge rectifier with a 2.2 mF capacitor filter, 230 V RMS, 50 Hz.
pub fn build() -> Project {
    let mut b = B::new(
        "Bridge rectifier with capacitor filter",
        "Power electronics: 230 V RMS / 50 Hz source, a small source resistance, a four-diode bridge (piecewise-linear diodes, V_f = 0.9 V) and a 2.2 mF / 100 Ω output (≈ 0.9 kW). The DC output settles near 300 V: the 325 V peak minus two diode drops, the drop across the 1 Ω source resistance during the short charging pulses (tens of amperes; the first one, into the empty capacitor, ≈ 130 A) and half the ripple ΔV ≈ I/(2·f·C) ≈ 14 V peak-to-peak. A smaller capacitor (e.g. 470 µF) raises the ripple to ≈ 65 V.",
    );
    let v = b.add("el_vsource", "Vac", 60.0, 140.0, &[("wave", ch("Sine")), ("amp", n(325.3)), ("freq", n(50.0))]);
    let rs = b.add("el_resistor", "Rsource", 200.0, 40.0, &[("r", n(1.0))]);
    let spec = [("preset", ch("Custom")), ("vf", n(0.9)), ("rd", n(0.02))];
    let d1 = b.add("el_diode", "D1", 360.0, 40.0, &spec);
    let d2 = b.add("el_diode", "D2", 360.0, 240.0, &spec);
    let d3 = b.add("el_diode", "D3", 480.0, 40.0, &spec);
    let d4 = b.add("el_diode", "D4", 480.0, 240.0, &spec);
    let c = b.add("el_capacitor", "C1", 620.0, 140.0, &[("c", n(2.2e-3))]);
    let r = b.add("el_resistor", "Rload", 740.0, 140.0, &[("r", n(100.0))]);
    let g = b.add("el_ground", "GND", 360.0, 340.0, &[]);
    b.con(v, "p", rs, "p");
    // bridge: AC nodes X (after Rsource) and Y (source n); DC+ node P, DC− node N (ground)
    b.con(rs, "n", d1, "p");
    b.con(rs, "n", d2, "n");
    b.con(v, "n", d3, "p");
    b.con(v, "n", d4, "n");
    b.con(d1, "n", c, "p");
    b.con(d3, "n", c, "p");
    b.con(d2, "p", g, "p");
    b.con(d4, "p", g, "p");
    b.con(c, "p", r, "p");
    b.con(c, "n", g, "p");
    b.con(r, "n", g, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.2;
    s.dt = 5e-5;
    s.out_dt = 5e-4;
    b.p
}

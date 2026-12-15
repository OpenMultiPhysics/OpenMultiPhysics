#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// DC operating point (Static study): Wheatstone bridge and a diode branch.
pub fn build() -> Project {
    let mut b = B::new(
        "Wheatstone bridge and diode - DC operating point",
        "Electrical circuit, Static study (DC operating point): a 10 V Wheatstone bridge with R1 = R2 = R3 = 1 kΩ and the measuring arm Rx = 1.1 kΩ gives a bridge voltage of 10·(1.1/2.1 − 0.5) = 0.238 V (voltmeter between the mid points). A second branch from the same source, 470 Ω in series with an exponential (Shockley) diode, needs Newton iterations: the diode settles at ≈ 0.61 V (I_s = 1 pA) and carries ≈ 20 mA. Capacitors are open and inductors short in the operating point.",
    );
    let v = b.add("el_vsource", "V10", 60.0, 160.0, &[("dc", n(10.0))]);
    let r1 = b.add("el_resistor", "R1", 220.0, 60.0, &[("r", n(1e3))]);
    let r2 = b.add("el_resistor", "R2", 220.0, 220.0, &[("r", n(1e3))]);
    let r3 = b.add("el_resistor", "R3", 400.0, 60.0, &[("r", n(1e3))]);
    let rx = b.add("el_resistor", "Rx", 400.0, 220.0, &[("r", n(1.1e3))]);
    let vb = b.add("el_voltmeter", "Bridge", 560.0, 140.0, &[]);
    let rd = b.add("el_resistor", "Rd", 220.0, 360.0, &[("r", n(470.0))]);
    let d = b.add("el_diode", "D1", 400.0, 360.0, &[("mode", ch("Shockley (exponential)"))]);
    let vd = b.add("el_voltmeter", "Vdiode", 560.0, 360.0, &[]);
    let g = b.add("el_ground", "GND", 60.0, 320.0, &[]);
    b.con(v, "n", g, "p");
    b.con(v, "p", r1, "p");
    b.con(r1, "n", r2, "p");
    b.con(r2, "n", g, "p");
    b.con(v, "p", r3, "p");
    b.con(r3, "n", rx, "p");
    b.con(rx, "n", g, "p");
    b.con(vb, "p", rx, "p");
    b.con(vb, "n", r2, "p");
    b.con(v, "p", rd, "p");
    b.con(rd, "n", d, "p");
    b.con(d, "n", g, "p");
    b.con(vd, "p", d, "p");
    b.con(vd, "n", g, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

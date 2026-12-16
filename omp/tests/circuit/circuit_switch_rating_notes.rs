//! Rating notes in the run log: a power device whose peak current exceeds its rated current or whose blocking voltage
//! exceeds `v_max` is listed with its peak values. Q1 (generic 100 V / 40 A Si MOSFET, gate on) carries 60 A from a
//! current source; Q2 (same device, gate off) blocks a 150 V source behind 1 Ω. Expected notes: "Q1: current 60 A exceeds
//! the rated current 40 A" and "Q2: blocking voltage 150 V exceeds the rating 100 V". A device within its ratings gets no
//! note: Q3 carries 20 A and blocks nothing above 40 V.

use crate::common::*;

#[test]
fn run_log_lists_devices_beyond_their_ratings() {
    let preset = ("preset", ch("Generic 100 V / 40 A Si MOSFET"));
    let mut m = B::new("ratings", "");
    let g = m.add("el_ground", "GND", 0.0, 0.0, &[]);
    let vg = m.add("el_vsource", "Vg", 0.0, 100.0, &[("dc", n(10.0))]);
    m.con(vg, "n", g, "p");
    // Q1: 60 A through a 40 A device
    let i1 = m.add("el_isource", "I1", 100.0, 0.0, &[("dc", n(60.0))]);
    let q1 = m.add("el_mosfet", "Q1", 200.0, 0.0, &[preset.clone()]);
    m.con(i1, "p", q1, "d");
    m.con(i1, "n", g, "p");
    m.con(q1, "s", g, "p");
    m.con(vg, "p", q1, "g");
    // Q2: blocks 150 V
    let vb = m.add("el_vsource", "Vb", 100.0, 200.0, &[("dc", n(150.0))]);
    let rb = m.add("el_resistor", "Rb", 200.0, 200.0, &[("r", n(1.0))]);
    let q2 = m.add("el_mosfet", "Q2", 300.0, 200.0, &[preset.clone()]);
    m.con(vb, "p", rb, "p");
    m.con(rb, "n", q2, "d");
    m.con(q2, "s", g, "p");
    m.con(q2, "g", g, "p");
    m.con(vb, "n", g, "p");
    // Q3: 20 A, within the rating
    let i3 = m.add("el_isource", "I3", 100.0, 300.0, &[("dc", n(20.0))]);
    let q3 = m.add("el_mosfet", "Q3", 200.0, 300.0, &[preset]);
    m.con(i3, "p", q3, "d");
    m.con(i3, "n", g, "p");
    m.con(q3, "s", g, "p");
    m.con(vg, "p", q3, "g");
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1e-4;
    p.study.dt = 1e-5;
    p.study.out_dt = 1e-5;
    let r = run(&p, 0);
    let log = r.log.join("\n");
    assert!(
        log.contains("Q1: current 60.0000 A exceeds the rated current 40.0000 A"),
        "no current note for Q1:\n{log}"
    );
    assert!(
        log.contains("Q2: blocking voltage 150.0000 V exceeds the rating 100.0000 V"),
        "no voltage note for Q2:\n{log}"
    );
    assert!(!log.contains("Q3:"), "note for a device within its ratings:\n{log}");
}

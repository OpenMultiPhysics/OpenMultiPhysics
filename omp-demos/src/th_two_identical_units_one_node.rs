#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Two identical units on one heat node: two resistors dissipating into a thermal mass, and two convections leaving a held plate.
/// Everything is linear, so the exchange is twice that of a single unit at every instant: 20 W instead of 10 W (rise 20 K instead of
/// 10 K) and 2 x 250 W instead of 250 W.
pub fn build() -> Project {
    let mut b = B::new(
        "Two identical units on one heat node - resistors into a thermal mass, convections from a held plate",
        "Upper chain: two identical resistors (10 ohm, temperature coefficient 0) on 10 V dissipate 10 W each into the same Thermal Mass (C = 20 J/K, initially 300 K), \
which is joined by a Conduction of 1 K/W to a 300 K ambient. Analytic check: the node receives 20 W, so T = 300 K + 20 K (1 - exp(-t / 20 s)) (twice the 10 K rise of a single resistor at every time) \
and the Conduction carries 20 W in the end (twice the 10 W of a single unit). Lower chain: a Fixed Temperature plate at 350 K feeds two identical Convections (h = 10 W/(m^2 K), 0.5 m^2, fluid at 300 K), each carrying \
h A (T - T_f) = 250 W, 500 W in total (the plate gives out 500 W, twice the single-unit exchange). Comparing the model with one of the two units removed shows that nothing is shared or \
indexed wrongly between the units wired to the same node.",
    );
    let v = b.add("el_vsource", "Supply", 60.0, 100.0, &[("dc", n(10.0))]);
    let r1 = b.add("el_resistor", "R1", 240.0, 60.0, &[("r", n(10.0)), ("alpha_r", n(0.0))]);
    let r2 = b.add("el_resistor", "R2", 240.0, 140.0, &[("r", n(10.0)), ("alpha_r", n(0.0))]);
    let g = b.add("el_ground", "GND", 150.0, 220.0, &[]);
    let node = b.add("th_mass", "CaseNode", 440.0, 100.0, &[("c", n(20.0)), ("T0", n(300.0))]);
    let rth = b.add("th_conduction", "Rth", 620.0, 100.0, &[("r", n(1.0))]);
    let amb = b.add("th_temperature", "Ambient", 800.0, 100.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    b.con(v, "p", r1, "p");
    b.con(v, "p", r2, "p");
    b.con(r1, "n", g, "p");
    b.con(r2, "n", g, "p");
    b.con(v, "n", g, "p");
    b.con(r1, "heat", node, "node");
    b.con(r2, "heat", node, "node");
    b.con(rth, "a", node, "node");
    b.con(rth, "b", amb, "node");
    let plate = b.add("th_temperature", "Plate", 300.0, 380.0, &[("T", f(FnSpec::Const { v: 350.0 }))]);
    let ca = b.add("th_convection", "ConvA", 520.0, 340.0, &[("h", n(10.0)), ("area", n(0.5)), ("Tf", f(FnSpec::Const { v: 300.0 }))]);
    let cb = b.add("th_convection", "ConvB", 520.0, 420.0, &[("h", n(10.0)), ("area", n(0.5)), ("Tf", f(FnSpec::Const { v: 300.0 }))]);
    b.con(ca, "surface", plate, "node");
    b.con(cb, "surface", plate, "node");
    b.note(440.0, 20.0, "Two units on one node: 2 x 10 W into the mass (T rises 20 K), 2 x 250 W through the convections.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 200.0;
    s.dt = 0.25;
    s.out_dt = 5.0;
    s.gravity = [0.0; 3];
    b.p
}

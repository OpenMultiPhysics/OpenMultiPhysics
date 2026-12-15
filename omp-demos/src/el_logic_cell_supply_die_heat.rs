#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// A 4-input NAND gate, a transparent D latch and a D flip-flop on one 1.8 V rail, their supply (vdd / vss) interfaces wired
/// explicitly, all three heat interfaces on one thermal mass (the die). A 4-bit counting pattern drives the inputs.
pub fn build() -> Project {
    let mut b = B::new(
        "Logic cells on one die - supply rails, truth tables and heat into a thermal mass",
        "A 4-bit pattern source counts the words 0x0 … 0xF at 1 MHz (1 µs per word; A = b0, B = b1, C = b2, D = b3) on a 1.8 V rail and drives three behavioral cells whose vdd / vss interfaces are wired to a 1.8 V source and ground: a NAND4 gate (a, b, c, d = b0 … b3), a transparent-high D latch (d = A, en = B, reset = D) and a rising-edge D flip-flop (d = A, set = C, asynchronous-high reset = D, clock 1 MHz with 25 % duty delayed by 0.5 µs, so it rises in the middle of every word). The outputs drive 500 Ω loads to ground. The heat interfaces of the three cells are wired to one thermal mass ('Die', 1 µJ/K, 298.15 K); the energy the cells dissipate (supply power minus the power delivered to the loads) is collected by it. Expected, word k = 0 … 15 sampled 0.9 µs into the word: NAND4 = 0 only for k = 15, otherwise 1; the latch (reset D has priority) outputs q = 0 while D = 1 (k ≥ 8), follows A while B = 1 and holds its value while B = 0; the flip-flop (reset priority over set) outputs 0 while D = 1, 1 while C = 1 and D = 0, otherwise A sampled at the clock edge; qn is the complement of q; no setup / hold violations occur. Energy balance: C · ΔT(Die) equals the sum over the three cells of (average heat dissipation · 16 µs).",
    );
    let vdd = b.add("el_vsource", "Vdd", 680.0, 20.0, &[("dc", n(1.8))]);
    let words = b.add("el_pattern", "Words", 680.0, 150.0, &[("width", i(4)), ("f_bit", n(1e6)), ("pattern", txt("0x0,0x1,0x2,0x3,0x4,0x5,0x6,0x7,0x8,0x9,0xA,0xB,0xC,0xD,0xE,0xF")), ("repeat", yes()), ("v_lo", n(0.0)), ("v_hi", n(1.8)), ("tr", n(5e-9)), ("tf", n(5e-9))]);
    let clk = b.add("el_clock", "Clk", 1120.0, 180.0, &[("freq", n(1e6)), ("duty", n(0.25)), ("delay", n(0.5e-6)), ("v_lo", n(0.0)), ("v_hi", n(1.8)), ("tr", n(5e-9)), ("tf", n(5e-9))]);
    let nand4 = b.add("el_gate", "Nand4", 240.0, 320.0, &[("func", ch("NAND")), ("n_in", i(4)), ("tp_lh", n(10e-9)), ("tp_hl", n(10e-9))]);
    let latch = b.add("el_dlatch", "Latch", 680.0, 320.0, &[("active_high", yes()), ("tp_dq", n(10e-9)), ("tp_enq", n(10e-9))]);
    let ff = b.add("el_dff", "FF", 1120.0, 320.0, &[("edge", ch("Rising")), ("reset_mode", ch("Async High")), ("tp_cq", n(20e-9))]);
    let rg = b.add("el_resistor", "Rg", 380.0, 320.0, &[("r", n(500.0))]);
    let rlq = b.add("el_resistor", "Rlq", 820.0, 270.0, &[("r", n(500.0))]);
    let rlqn = b.add("el_resistor", "Rlqn", 820.0, 360.0, &[("r", n(500.0))]);
    let rq = b.add("el_resistor", "Rq", 1260.0, 270.0, &[("r", n(500.0))]);
    let rqn = b.add("el_resistor", "Rqn", 1260.0, 360.0, &[("r", n(500.0))]);
    let die = b.add("th_mass", "Die", 680.0, 540.0, &[("c", n(1e-6)), ("T0", n(298.15))]);
    let mut k = 0;
    let mut gnd = |b: &mut B, x: f32, y: f32, comp: u32, iface: &str| {
        let g = b.add("el_ground", &format!("GND{}", k), x, y, &[]);
        b.con(comp, iface, g, "p");
        k += 1;
    };
    gnd(&mut b, 800.0, 20.0, vdd, "n");
    gnd(&mut b, 560.0, 150.0, words, "vss");
    gnd(&mut b, 1240.0, 180.0, clk, "vss");
    for (cell, gx) in [(nand4, 200.0), (latch, 640.0), (ff, 1080.0)] {
        b.con(vdd, "p", cell, "vdd");
        gnd(&mut b, gx, 420.0, cell, "vss");
        b.con(cell, "heat", die, "node");
    }
    b.con(words, "b0", nand4, "a");
    b.con(words, "b1", nand4, "b");
    b.con(words, "b2", nand4, "c");
    b.con(words, "b3", nand4, "d");
    b.con(nand4, "out", rg, "p");
    gnd(&mut b, 470.0, 320.0, rg, "n");
    b.con(words, "b0", latch, "d");
    b.con(words, "b1", latch, "en");
    b.con(words, "b3", latch, "rst");
    b.con(latch, "q", rlq, "p");
    gnd(&mut b, 920.0, 270.0, rlq, "n");
    b.con(latch, "qn", rlqn, "p");
    gnd(&mut b, 920.0, 360.0, rlqn, "n");
    b.con(words, "b0", ff, "d");
    b.con(clk, "out", ff, "clk");
    b.con(words, "b3", ff, "rst");
    b.con(words, "b2", ff, "set");
    b.con(ff, "q", rq, "p");
    gnd(&mut b, 1360.0, 270.0, rq, "n");
    b.con(ff, "qn", rqn, "p");
    gnd(&mut b, 1360.0, 360.0, rqn, "n");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 16e-6;
    s.dt = 1e-8;
    s.out_dt = 1e-8;
    s.circuit.dc_init = true;
    b.p
}

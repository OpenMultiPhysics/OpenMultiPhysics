#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Behavioral digital blocks on a 1.8 V rail at MHz time scale: a 3-bit counting pattern (A = b0, B = b1, C = b2, 1 us per word) drives
/// XNOR, BUF, MUX2 (out = C ? B : A) and a tri-state buffer (A enabled by B, bus pulled low through 10 kOhm), a transparent-high D latch
/// (d = A, en = B), a transparent-low D latch (d = B, en = C), a rising-edge flip-flop with asynchronous-high reset (d = MUX2, reset = C) and a
/// falling-edge flip-flop (d = XNOR). The flip-flop clock is a 1 MHz clock delayed by 0.5 us with 25 % duty (rises at k + 0.5 us, falls at k + 0.75 us).
pub fn build() -> Project {
    let mut b = B::new(
        "Digital building blocks - D latch, edge-triggered flip-flops and gate functions (truth tables)",
        "Behavioral digital blocks on an internal 1.8 V rail at MHz time scale. A 3-bit pattern source counts 0 … 7 at 1 µs per word (A = b0, B = b1, C = b2, repeating every 8 µs) and drives four gate functions: XNOR (out = 1 when A = B), BUF (out = A), MUX2 (out = C ? B : A) and a tri-state buffer TRI (A passed while B = 1, otherwise high impedance - the bus is pulled to ground through 10 kΩ). A transparent-high D latch (d = A, en = B) and a transparent-low D latch (d = B, en = C, active_high off) show level-sensitive storage; a rising-edge D flip-flop with asynchronous-high reset (d = MUX2 output, reset = C) and a falling-edge D flip-flop (d = XNOR output) show edge-triggered storage. Their clock is a 1 MHz clock delayed by 0.5 µs with 25 % duty, so it rises at k·1 µs + 0.5 µs and falls at k·1 µs + 0.75 µs, always in the middle of a data word (no setup / hold conflicts). Expected (word k = 0…7, A = k mod 2, B = (k >> 1) mod 2, C = k >> 2): XNOR = 1 0 0 1 1 0 0 1; TRI bus = A·B = 0 0 0 1 0 0 0 1; the rising-edge flip-flop holds A while C = 0 (words 0 … 3: 0 1 0 1) and is held at 0 by the reset during words 4 … 7; the falling-edge flip-flop shows the XNOR word of the current word (1 0 0 1 1 0 0 1); the transparent-high latch follows A while B = 1 and holds it while B = 0 (0 0 0 1 | 1 1 0 1 …); the transparent-low latch follows B while C = 0 (0 0 1 1) and holds 1 while C = 1. Propagation delays are 10 ns for gates and latches and 20 ns for the flip-flops, so every output settles within 0.05 µs of its word boundary or clock edge.",
    );
    let pattern = b.add("el_pattern", "Pattern", 60.0, 200.0, &[("width", i(3)), ("f_bit", n(1000000.0)), ("pattern", txt("0,1,2,3,4,5,6,7")), ("repeat", yes()), ("v_lo", n(0.0)), ("v_hi", n(1.8)), ("tr", n(5e-09)), ("tf", n(5e-09))]);
    let clk = b.add("el_clock", "Clk", 60.0, 420.0, &[("freq", n(1000000.0)), ("duty", n(0.25)), ("delay", n(5e-07)), ("v_lo", n(0.0)), ("v_hi", n(1.8)), ("tr", n(5e-09)), ("tf", n(5e-09))]);
    let xnor2 = b.add("el_gate", "XNOR2", 300.0, 60.0, &[("func", ch("XNOR")), ("n_in", i(2)), ("internal_rails", yes()), ("vdd_nom", n(1.8)), ("tp_lh", n(1e-08)), ("tp_hl", n(1e-08))]);
    let buf1 = b.add("el_gate", "BUF1", 300.0, 160.0, &[("func", ch("BUF")), ("n_in", i(1)), ("internal_rails", yes()), ("vdd_nom", n(1.8)), ("tp_lh", n(1e-08)), ("tp_hl", n(1e-08))]);
    let mux2 = b.add("el_gate", "MUX2", 300.0, 260.0, &[("func", ch("MUX2")), ("n_in", i(3)), ("internal_rails", yes()), ("vdd_nom", n(1.8)), ("tp_lh", n(1e-08)), ("tp_hl", n(1e-08))]);
    let tri1 = b.add("el_gate", "TRI1", 300.0, 360.0, &[("func", ch("TRI")), ("n_in", i(1)), ("internal_rails", yes()), ("vdd_nom", n(1.8)), ("tp_lh", n(1e-08)), ("tp_hl", n(1e-08))]);
    let rpull = b.add("el_resistor", "Rpull", 480.0, 360.0, &[("r", n(10000.0))]);
    let latchhigh = b.add("el_dlatch", "LatchHigh", 300.0, 480.0, &[("active_high", yes()), ("tp_dq", n(1e-08)), ("tp_enq", n(1e-08)), ("internal_rails", yes()), ("vdd_nom", n(1.8))]);
    let latchlow = b.add("el_dlatch", "LatchLow", 300.0, 580.0, &[("active_high", no()), ("tp_dq", n(1e-08)), ("tp_enq", n(1e-08)), ("internal_rails", yes()), ("vdd_nom", n(1.8))]);
    let ffrise = b.add("el_dff", "FFrise", 560.0, 260.0, &[("edge", ch("Rising")), ("reset_mode", ch("Async High")), ("tp_cq", n(2e-08)), ("internal_rails", yes()), ("vdd_nom", n(1.8))]);
    let fffall = b.add("el_dff", "FFfall", 560.0, 100.0, &[("edge", ch("Falling")), ("reset_mode", ch("None")), ("tp_cq", n(2e-08)), ("internal_rails", yes()), ("vdd_nom", n(1.8))]);
    let vbuf = b.add("el_voltmeter", "VBuf", 560.0, 160.0, &[]);
    let vtri = b.add("el_voltmeter", "VTri", 640.0, 360.0, &[]);
    let vrise = b.add("el_voltmeter", "VRise", 760.0, 260.0, &[]);
    let vfall = b.add("el_voltmeter", "VFall", 760.0, 100.0, &[]);
    let vlatchh = b.add("el_voltmeter", "VLatchH", 560.0, 480.0, &[]);
    let vlatchl = b.add("el_voltmeter", "VLatchL", 560.0, 580.0, &[]);
    let gnd = b.add("el_ground", "GND", 300.0, 700.0, &[]);
    b.con(pattern, "vss", gnd, "p");
    b.con(clk, "vss", gnd, "p");
    b.con(pattern, "b0", xnor2, "a");
    b.con(pattern, "b1", xnor2, "b");
    b.con(pattern, "b0", buf1, "a");
    b.con(pattern, "b0", mux2, "a");
    b.con(pattern, "b1", mux2, "b");
    b.con(pattern, "b2", mux2, "c");
    b.con(pattern, "b0", tri1, "a");
    b.con(pattern, "b1", tri1, "en");
    b.con(tri1, "out", rpull, "p");
    b.con(rpull, "n", gnd, "p");
    b.con(tri1, "out", vtri, "p");
    b.con(vtri, "n", gnd, "p");
    b.con(pattern, "b0", latchhigh, "d");
    b.con(pattern, "b1", latchhigh, "en");
    b.con(latchhigh, "q", vlatchh, "p");
    b.con(vlatchh, "n", gnd, "p");
    b.con(pattern, "b1", latchlow, "d");
    b.con(pattern, "b2", latchlow, "en");
    b.con(latchlow, "q", vlatchl, "p");
    b.con(vlatchl, "n", gnd, "p");
    b.con(mux2, "out", ffrise, "d");
    b.con(clk, "out", ffrise, "clk");
    b.con(pattern, "b2", ffrise, "rst");
    b.con(ffrise, "q", vrise, "p");
    b.con(vrise, "n", gnd, "p");
    b.con(xnor2, "out", fffall, "d");
    b.con(clk, "out", fffall, "clk");
    b.con(fffall, "q", vfall, "p");
    b.con(vfall, "n", gnd, "p");
    b.con(buf1, "out", vbuf, "p");
    b.con(vbuf, "n", gnd, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.6e-05;
    s.dt = 1e-08;
    s.out_dt = 1e-08;
    b.p
}

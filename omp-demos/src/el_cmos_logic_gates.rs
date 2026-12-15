#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Behavioral CMOS logic gates (NAND2, NOR2, XOR2, NOT) driven by a 2-bit pattern source and clock.
///
/// 4-state input sequence `0,1,2,3` at 500 MHz (`2 ns/word`) exercises the full 2-input truth table
/// for `NAND2`, `NOR2`, and `XOR2` at `V_DD = 1.8 V`, while a 500 MHz clock drives a `NOT` gate.
/// Each gate has `t_pLH = t_pHL = 100 ps` and `C_L = 20 fF` (`tau_RC = 100 Ω * 20 fF = 2 ps << 100 ps`),
/// so 50% propagation delay matches `100 ps` within 5% and dynamic rail spikes integrate to
/// `Q_step = C_L * V_DD = 36 fC` per rising transition (`I_avg ~ C_L * V_DD * f`).
pub fn build() -> Project {
    let mut b = B::new(
        "CMOS logic gates - truth table, propagation delay and rail current",
        "Behavioral CMOS logic gates (NAND2, NOR2, XOR2, NOT) at V_DD = 1.8 V driven by a 2-bit digital pattern generator (500 MHz, sequence 0,1,2,3 covering all 4 input combinations) and a 500 MHz clock. Configured delays t_pLH = t_pHL = 100 ps with 20 fF loads (τ_RC = 2 ps ≪ 100 ps). Analytic check: 50% propagation delay matches 100 ps within 5%, truth tables appear cleanly in the Logic Analyzer, and each rising load transition draws Q = C_L·V_DD = 36 fC from Vdd (measured via Idd).",
    );

    let vdd = b.add("el_vsource", "Vdd", 80.0, 60.0, &[("wave", ch("DC")), ("dc", n(1.8))]);
    let idd = b.add("el_ammeter", "Idd", 240.0, 60.0, &[]);
    let gnd_src = b.add("el_ground", "GND1", 80.0, 500.0, &[]);

    let pat = b.add(
        "el_pattern",
        "PatAB",
        100.0,
        220.0,
        &[
            ("width", i(2)),
            ("f_bit", n(500e6)),
            ("pattern", txt("0,1,2,3")),
            ("repeat", yes()),
            ("v_lo", n(0.0)),
            ("v_hi", n(1.8)),
            ("tr", n(50e-12)),
            ("tf", n(50e-12)),
        ],
    );
    let clk = b.add(
        "el_clock",
        "Clk",
        100.0,
        390.0,
        &[
            ("freq", n(500e6)),
            ("duty", n(0.5)),
            ("v_lo", n(0.0)),
            ("v_hi", n(1.8)),
            ("tr", n(50e-12)),
            ("tf", n(50e-12)),
        ],
    );

    let gate_params = |func: &str| {
        [
            ("func", ch(func)),
            ("n_in", i(2)),
            ("tp_lh", n(100e-12)),
            ("tp_hl", n(100e-12)),
            ("rout_p", n(100.0)),
            ("rout_n", n(100.0)),
        ]
    };

    let u_nand = b.add("el_gate", "NAND2", 380.0, 140.0, &gate_params("NAND"));
    let u_nor = b.add("el_gate", "NOR2", 380.0, 260.0, &gate_params("NOR"));
    let u_xor = b.add("el_gate", "XOR2", 380.0, 380.0, &gate_params("XOR"));
    let u_inv = b.add("el_gate", "NOT1", 380.0, 500.0, &gate_params("NOT"));

    let c_nand = b.add("el_capacitor", "Cnand", 560.0, 140.0, &[("c", n(20e-15))]);
    let c_nor = b.add("el_capacitor", "Cnor", 560.0, 260.0, &[("c", n(20e-15))]);
    let c_xor = b.add("el_capacitor", "Cxor", 560.0, 380.0, &[("c", n(20e-15))]);
    let c_inv = b.add("el_capacitor", "Cinv", 560.0, 500.0, &[("c", n(20e-15))]);

    let v_nand = b.add("el_voltmeter", "Ynand", 720.0, 140.0, &[]);
    let v_nor = b.add("el_voltmeter", "Ynor", 720.0, 260.0, &[]);
    let v_xor = b.add("el_voltmeter", "Yxor", 720.0, 380.0, &[]);
    let v_inv = b.add("el_voltmeter", "Yinv", 720.0, 500.0, &[]);

    let gnd_out = b.add("el_ground", "GND2", 560.0, 620.0, &[]);

    // Supply and ground
    b.con(vdd, "p", idd, "p");
    b.con(vdd, "n", gnd_src, "p");
    b.con(pat, "vss", gnd_src, "p");
    b.con(clk, "vss", gnd_src, "p");

    for u in [u_nand, u_nor, u_xor, u_inv] {
        b.con(idd, "n", u, "vdd");
        b.con(u, "vss", gnd_out, "p");
    }

    // Inputs
    for u in [u_nand, u_nor, u_xor] {
        b.con(pat, "b0", u, "a");
        b.con(pat, "b1", u, "b");
    }
    b.con(clk, "out", u_inv, "a");

    // Loads & probes
    for (u, c, v) in [(u_nand, c_nand, v_nand), (u_nor, c_nor, v_nor), (u_xor, c_xor, v_xor), (u_inv, c_inv, v_inv)] {
        b.con(u, "out", c, "p");
        b.con(c, "p", v, "p");
        b.con(c, "n", gnd_out, "p");
        b.con(v, "n", gnd_out, "p");
    }

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 8e-9;
    s.dt = 10e-12;
    s.out_dt = 10e-12;
    s.gravity = [0.0; 3];
    b.p
}

#![allow(unused_imports)]
use super::*;
use omp_core::circuit::stdcells;
use omp_core::model::{FnSpec, Project, StudyKind, Value};
use omp_core::subassembly as sub;

/// 4-bit CMOS ripple-carry adder built from four `cmos_fa` 1-bit full-adder subassemblies.
///
/// Two 4-bit pattern sources (`PatA`, `PatB` at `100 MHz`, `10 ns/word`) drive operands
/// `A = {0x3, 0x5, 0xF, 0x9, 0xA}` and `B = {0x4, 0x6, 0x1, 0x7, 0x5}` with `Cin = 0`:
/// `0x3+0x4 = 0x7 (Cout=0)`, `0x5+0x6 = 0xB (Cout=0)`, `0xF+0x1 = 0x0 (Cout=1)`,
/// `0x9+0x7 = 0x0 (Cout=1)`, `0xA+0x5 = 0xF (Cout=0)`.
/// Each `cmos_fa` carry path traverses `AND2 -> OR1` (`2 * 100 ps = 200 ps`), giving critical-path
/// 4-bit ripple-carry delay `~ 4 * t_carry = 800 ps` on the `0xF + 0x1` transition.
pub fn build() -> Project {
    let mut b = B::new(
        "4-bit CMOS ripple-carry adder (hierarchical subassemblies)",
        "4-bit ripple-carry adder composed of four cascaded cmos_fa 1-bit full-adder subassemblies (each 2×XOR + 2×AND + OR, t_p = 100 ps/gate, V_DD = 1.8 V) driven by 4-bit digital pattern generators PatA (0x3,0x5,0xF,0x9,0xA) and PatB (0x4,0x6,0x1,0x7,0x5) at 100 MHz. Analytic check: exact binary sums S[3:0] and Cout in the Logic Analyzer (0x3+0x4=0x7, 0x5+0x6=0xB, 0xF+0x1=0x0 with Cout=1, 0x9+0x7=0x0 with Cout=1, 0xA+0x5=0xF), and 4-bit ripple-carry critical-path delay ≈ 4 × t_carry ≈ 800 ps.",
    );

    stdcells::ensure_stdcell(&mut b.p, "cmos_fa").expect("cmos_fa stdcell");

    let vdd = b.add("el_vsource", "Vdd", 80.0, 60.0, &[("wave", ch("DC")), ("dc", n(1.8))]);
    let idd = b.add("el_ammeter", "Idd", 240.0, 60.0, &[]);
    let pat_a = b.add(
        "el_pattern",
        "PatA",
        100.0,
        220.0,
        &[
            ("width", i(4)),
            ("f_bit", n(100e6)),
            ("pattern", txt("0x3, 0x5, 0xF, 0x9, 0xA")),
            ("repeat", yes()),
            ("v_lo", n(0.0)),
            ("v_hi", n(1.8)),
        ],
    );
    let pat_b = b.add(
        "el_pattern",
        "PatB",
        100.0,
        460.0,
        &[
            ("width", i(4)),
            ("f_bit", n(100e6)),
            ("pattern", txt("0x4, 0x6, 0x1, 0x7, 0x5")),
            ("repeat", yes()),
            ("v_lo", n(0.0)),
            ("v_hi", n(1.8)),
        ],
    );
    let gnd_in = b.add("el_ground", "GND1", 80.0, 640.0, &[]);

    let mut fas = Vec::with_capacity(4);
    let mut caps = Vec::with_capacity(4);
    let mut vms = Vec::with_capacity(4);
    for k in 0..4 {
        let y = 140.0 + 150.0 * k as f32;
        let fa = sub::add_instance(&mut b.p, "cmos_fa", [420.0, y], Some(&format!("FA{k}"))).expect("add cmos_fa");
        let c = b.add("el_capacitor", &format!("Cs{k}"), 600.0, y, &[("c", n(20e-15))]);
        let vm = b.add("el_voltmeter", &format!("S{k}"), 760.0, y, &[]);
        fas.push(fa);
        caps.push(c);
        vms.push(vm);
    }
    let c_cout = b.add("el_capacitor", "Ccout", 600.0, 720.0, &[("c", n(20e-15))]);
    let vm_cout = b.add("el_voltmeter", "Cout", 760.0, 720.0, &[]);
    let gnd_out = b.add("el_ground", "GND2", 600.0, 840.0, &[]);

    b.con(vdd, "p", idd, "p");
    b.con(vdd, "n", gnd_in, "p");
    b.con(pat_a, "vss", gnd_in, "p");
    b.con(pat_b, "vss", gnd_in, "p");
    b.con(fas[0], "cin", gnd_in, "p");

    for k in 0..4 {
        let pin = format!("b{k}");
        b.con(pat_a, &pin, fas[k], "a");
        b.con(pat_b, &pin, fas[k], "b");
        b.con(idd, "n", fas[k], "vdd");
        b.con(fas[k], "vss", gnd_out, "p");
        b.con(fas[k], "sum", caps[k], "p");
        b.con(caps[k], "p", vms[k], "p");
        b.con(caps[k], "n", gnd_out, "p");
        b.con(vms[k], "n", gnd_out, "p");
        if k < 3 {
            b.con(fas[k], "cout", fas[k + 1], "cin");
        }
    }
    b.con(fas[3], "cout", c_cout, "p");
    b.con(c_cout, "p", vm_cout, "p");
    b.con(c_cout, "n", gnd_out, "p");
    b.con(vm_cout, "n", gnd_out, "p");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 50e-9;
    s.dt = 25e-12;
    s.out_dt = 25e-12;
    s.gravity = [0.0; 3];
    b.p
}

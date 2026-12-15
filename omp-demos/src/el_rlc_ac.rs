#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Series RLC low-pass: f0 = 1/(2π√LC) = 1592 Hz, Q = 1/R·√(L/C) = 1.
pub fn build() -> Project {
    let mut b = B::new("RLC filter - AC sweep (Bode)", "Electrical circuit, Steady State study: AC sweep of a series RLC low-pass (R = 10 Ω, L = 1 mH, C = 10 µF; f0 = 1592 Hz, Q = 1) from 100 Hz to 20 kHz. The voltmeter across the capacitor gives the transfer function (amplitude, dB, phase); the impedance probe gives the input impedance seen by the source (minimum |Z| = R at resonance).");
    let v = b.add("el_vsource", "Vin", 80.0, 120.0, &[("wave", ch("Sine")), ("ac_mag", n(1.0)), ("ac_phase", n(0.0))]);
    let r = b.add("el_resistor", "R1", 240.0, 60.0, &[("r", n(10.0))]);
    let l = b.add("el_inductor", "L1", 400.0, 60.0, &[("l", n(1e-3))]);
    let c = b.add("el_capacitor", "C1", 560.0, 120.0, &[("c", n(1e-5))]);
    let vm = b.add("el_voltmeter", "Vout", 560.0, 240.0, &[]);
    let z = b.add("el_zprobe", "Zin", 240.0, 200.0, &[]);
    let g = b.add("el_ground", "GND", 320.0, 320.0, &[]);
    b.con(v, "p", r, "p");
    b.con(r, "n", l, "p");
    b.con(l, "n", c, "p");
    b.con(c, "n", g, "p");
    b.con(v, "n", g, "p");
    b.con(vm, "p", c, "p");
    b.con(z, "p", v, "p");
    b.con(z, "n", g, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.f_min = 100.0;
    s.f_max = 20e3;
    s.n_freq = 200;
    s.freq_log = true;
    b.p
}

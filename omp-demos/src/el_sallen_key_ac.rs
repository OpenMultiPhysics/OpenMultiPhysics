#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Unity-gain Sallen–Key low-pass (op amp as a voltage-controlled voltage source): AC sweep.
pub fn build() -> Project {
    let mut b = B::new(
        "Sallen-Key active low-pass - AC sweep",
        "Electrical circuit, Steady State study: a unity-gain Sallen–Key second-order low-pass, the op amp modeled as an ideal voltage follower (VCVS, gain 1). R1 = R2 = 10 kΩ, C1 = 22 nF (feedback), C2 = 10 nF: f0 = 1/(2π·√(R1·R2·C1·C2)) = 1073 Hz, Q = √(R1·R2·C1·C2)/(C2·(R1 + R2)) = 0.74. The voltmeter at the output gives the Bode plot (0 dB passband, −40 dB/decade above f0, −90° at f0).",
    );
    let v = b.add("el_vsource", "Vin", 60.0, 140.0, &[("ac_mag", n(1.0))]);
    let r1 = b.add("el_resistor", "R1", 200.0, 60.0, &[("r", n(1e4))]);
    let r2 = b.add("el_resistor", "R2", 360.0, 60.0, &[("r", n(1e4))]);
    let c1 = b.add("el_capacitor", "C1", 360.0, 0.0, &[("c", n(22e-9))]);
    let c2 = b.add("el_capacitor", "C2", 500.0, 160.0, &[("c", n(10e-9))]);
    let op = b.add("el_vcvs", "OpAmp", 640.0, 60.0, &[("mu", n(1.0))]);
    let vm = b.add("el_voltmeter", "Vout", 780.0, 60.0, &[]);
    let g = b.add("el_ground", "GND", 360.0, 300.0, &[]);
    b.con(v, "p", r1, "p");
    b.con(v, "n", g, "p");
    b.con(r1, "n", r2, "p");
    b.con(r1, "n", c1, "p");
    b.con(r2, "n", c2, "p");
    b.con(c2, "n", g, "p");
    b.con(op, "cp", r2, "n");
    b.con(op, "cn", g, "p");
    b.con(op, "n", g, "p");
    b.con(c1, "n", op, "p");
    b.con(vm, "p", op, "p");
    b.con(vm, "n", g, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.f_min = 10.0;
    s.f_max = 1e5;
    s.n_freq = 200;
    s.freq_log = true;
    b.p
}

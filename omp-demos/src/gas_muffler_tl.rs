#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Expansion chamber muffler transmission loss, plane-wave network.
pub fn build() -> Project {
    let mut b = B::new(
        "Expansion chamber muffler - transmission loss",
        "Frequency-domain (plane-wave) acoustic analysis of a simple expansion chamber: an anechoic Acoustic Source feeds a 40 mm inlet pipe (0.5 m), a 120 mm × 0.3 m expansion chamber (area ratio m = 9) and a 40 mm outlet pipe (0.5 m) that ends in an anechoic termination, all in air at 25 °C. The transmission loss of the Acoustic Source channel follows TL = 10·log10(1 + ¼(m − 1/m)²·sin²(kL)): maxima 13.2 dB at kL = π/2, 3π/2 … (f = 286, 858, 1430 Hz), zero where the chamber is a half-wavelength multiple (572, 1144 Hz). Valid below the cut-on of the first cross mode of the chamber (≈ 1.7 kHz).",
    );
    let src = b.add("gas_source", "Source", 100.0, 100.0, &[("q_amp", n(1e-4)), ("anechoic", Value::Bool(true))]);
    let inlet = b.add("gas_pipe", "Inlet", 280.0, 100.0, &[("length", n(0.5)), ("d_a", n(0.04)), ("d_b", n(0.04)), ("ncells", i(10)), ("losses", Value::Bool(true))]);
    let mu = b.add("gas_muffler", "Chamber", 460.0, 100.0, &[("length", n(0.3)), ("d", n(0.12)), ("dx", n(0.01)), ("losses", Value::Bool(true))]);
    let outlet = b.add("gas_pipe", "Outlet", 640.0, 100.0, &[("length", n(0.5)), ("d_a", n(0.04)), ("d_b", n(0.04)), ("ncells", i(10)), ("losses", Value::Bool(true))]);
    let amb = b.add("gas_ambient", "Open end", 820.0, 100.0, &[("term", ch("Anechoic"))]);
    b.con(src, "node", inlet, "a");
    b.con(inlet, "b", mu, "in");
    b.con(mu, "out", outlet, "a");
    b.con(outlet, "b", amb, "node");
    b.add("gas_setup", "GasSetup", 460.0, 260.0, &[]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    s.f_min = 20.0;
    s.f_max = 1500.0;
    s.n_freq = 297;
    s.freq_log = false;
    b.p
}

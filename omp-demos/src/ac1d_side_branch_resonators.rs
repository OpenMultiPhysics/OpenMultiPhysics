#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Helmholtz resonator and quarter-wave side tube on a 50 mm duct (transfer-matrix method).
///
/// Helmholtz: neck 20 mm × 30 mm (l_eff = l + 1.7·a = 47 mm), cavity 1 litre:
/// f0 = c/(2π)·sqrt(S_n/(V·l_eff)) = 141.2 Hz. Quarter-wave tube 20 mm × 0.25 m: f = c/(4L) = 343.2 Hz.
pub fn build() -> Project {
    let mut b = B::new(
        "Duct side branches - Helmholtz resonator and quarter-wave tube (transfer matrices)",
        "A 50 mm duct (three 0.3 m lengths) carries a Helmholtz resonator (neck 20 mm × 30 mm, end correction 1.7 neck radii, cavity 1 litre, viscous neck resistance on) and a closed 20 mm × 0.25 m quarter-wave side tube, in air at 20 °C (c = 343.24 m/s). Anechoic source and termination: the transmission loss of the Steady State sweep peaks at the resonances of the branches. Analytic check: Helmholtz f0 = c/(2π)·sqrt(S_n/(V·l_eff)) = 141.2 Hz with l_eff = 0.03 + 1.7·0.01 = 0.047 m (TL peak 30 dB, limited by the neck resistance); quarter-wave f = c/(4·0.25 m) = 343.2 Hz (TL peak ≈ 37 dB, the tube is a short circuit of the duct there). Plane-wave model, valid below the cut-on of the 50 mm duct (≈ 4 kHz).",
    );
    let src = b.add("duct_source", "Source", 100.0, 200.0, &[("T", n(293.15))]);
    let p1 = b.add("duct_pipe", "Duct 1", 260.0, 200.0, &[("d", n(0.05)), ("len", n(0.3))]);
    let hh = b.add("duct_helmholtz", "Helmholtz", 440.0, 200.0, &[("neck_d", n(0.02)), ("neck_len", n(0.03)), ("volume", n(1.0e-3)), ("end_corr", n(1.7)), ("visc", yes())]);
    let p2 = b.add("duct_pipe", "Duct 2", 620.0, 200.0, &[("d", n(0.05)), ("len", n(0.3))]);
    let qw = b.add("duct_stub", "Quarter-wave tube", 800.0, 200.0, &[("d", n(0.02)), ("len", n(0.25)), ("end_corr", n(0.0)), ("end", ch("Closed (quarter-wave resonator)"))]);
    let p3 = b.add("duct_pipe", "Duct 3", 980.0, 200.0, &[("d", n(0.05)), ("len", n(0.3))]);
    let end = b.add("duct_end", "Open end", 1140.0, 200.0, &[("end", ch("Anechoic"))]);
    b.con(src, "out", p1, "in");
    b.con(p1, "out", hh, "in");
    b.con(hh, "out", p2, "in");
    b.con(p2, "out", qw, "in");
    b.con(qw, "out", p3, "in");
    b.con(p3, "out", end, "in");
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    s.f_min = 20.0;
    s.f_max = 1000.0;
    s.n_freq = 981;
    s.freq_log = false;
    b.p
}

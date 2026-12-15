#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Expansion chamber muffler, transfer-matrix method (1D duct acoustics).
///
/// Inlet and outlet tube 40 mm × 0.5 m, chamber 120 mm × 0.3 m (area ratio m = 9), air at 20 °C
/// (c = 343.24 m/s): TL = 10·log10(1 + ¼(m − 1/m)²·sin²(kL)), kL = 2πf·0.3/c.
/// Maxima 13.17 dB at f = c/(4L)·(1, 3, 5, …) = 286, 858, 1430 Hz; zero at f = c/(2L)·(1, 2) = 572, 1144 Hz.
pub fn build() -> Project {
    let mut b = B::new(
        "Expansion chamber muffler - transfer-matrix transmission loss (analytic)",
        "Duct acoustics (transfer-matrix method, plane waves, e^{jwt}): an anechoic Duct Source feeds a 40 mm inlet duct (0.5 m), a 120 mm × 0.3 m expansion chamber (area ratio m = 9) and a 40 mm outlet duct (0.5 m) that ends in an anechoic termination, in air at 20 °C (c = 343.24 m/s). The sweep of the Steady State study gives the curves 'transmission loss', 'insertion loss' and 'noise reduction' of the source. Analytic check: TL = 10·log10(1 + ¼(m − 1/m)²·sin²(kL)) with m = 9 and L = 0.3 m: maxima of 13.17 dB at 286, 858 and 1430 Hz, zeros at 572 and 1144 Hz; with anechoic source and termination the insertion loss equals the transmission loss. Valid below the first cross mode of the chamber (≈ 1.7 kHz).",
    );
    let src = b.add("duct_source", "Source", 100.0, 120.0, &[("T", n(293.15))]);
    let inlet = b.add("duct_pipe", "Inlet", 260.0, 120.0, &[("d", n(0.04)), ("len", n(0.5))]);
    let chamber = b.add("duct_chamber", "Chamber", 440.0, 120.0, &[("d_in", n(0.04)), ("d_c", n(0.12)), ("d_out", n(0.04)), ("len", n(0.3))]);
    let outlet = b.add("duct_pipe", "Outlet", 620.0, 120.0, &[("d", n(0.04)), ("len", n(0.5))]);
    let end = b.add("duct_end", "Open end", 780.0, 120.0, &[("end", ch("Anechoic"))]);
    b.con(src, "out", inlet, "in");
    b.con(inlet, "out", chamber, "in");
    b.con(chamber, "out", outlet, "in");
    b.con(outlet, "out", end, "in");
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    s.f_min = 20.0;
    s.f_max = 1500.0;
    s.n_freq = 297;
    s.freq_log = false;
    b.p
}

#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Two silencers on 50 mm ducts: an expansion chamber with extended inlet / outlet tubes (chain A) and a
/// perforated tube in a concentric cavity with a flanged open end (chain B).
///
/// Chain A: chamber 200 mm × 0.4 m, tubes extended 0.1 m into it: the annuli are quarter-wave side branches, TL peak
/// at f = c/(4·0.1 m) = 858 Hz (lossless: unbounded, > 100 dB on the grid) and 19.6 dB at 252 Hz (the plain
/// chamber has 18.1 dB peaks at 214 and 644 Hz).
pub fn build() -> Project {
    let mut b = B::new(
        "Silencers - extended-tube chamber and perforated concentric resonator (transfer matrices)",
        "Chain A: 50 mm duct, expansion chamber 200 mm × 0.4 m whose inlet and outlet tubes extend 0.1 m into the chamber (extended inlet / outlet), 50 mm duct; air at 20 °C (c = 343.24 m/s), anechoic ends. The annulus around each extension is a closed quarter-wave branch of length 0.1 m: the transmission loss peaks at f = c/(4·0.1 m) = 858 Hz (a short circuit of the duct, lossless: unbounded) and has a 19.6 dB peak at 252 Hz, where the plain chamber of the same size peaks at 18.1 dB at 214 and 644 Hz. Chain B: 50 mm duct, perforated 50 mm tube (0.3 m, 3 mm holes, 1 mm wall, 10 % porosity, Sullivan-Crocker wall impedance) in a closed concentric cavity of 150 mm diameter, 50 mm duct, flanged open end, constant-pressure source: reactive and dissipative attenuation with transmission-loss peaks of 13.5 dB at 292 Hz and 14.1 dB at 875 Hz (never negative: a passive element does not amplify), insertion loss and noise reduction with the radiation impedance of the flanged end (piston: R1(2ka) + jX1(2ka)). Plane waves, valid below ≈ 1 kHz (cut-on of the 200 mm chamber).",
    );
    // chain A
    let sa = b.add("duct_source", "Source A", 100.0, 120.0, &[("T", n(293.15))]);
    let a1 = b.add("duct_pipe", "Duct A1", 260.0, 120.0, &[("d", n(0.05)), ("len", n(0.3))]);
    let ext = b.add("duct_chamber", "Extended chamber", 460.0, 120.0, &[("d_in", n(0.05)), ("d_c", n(0.2)), ("d_out", n(0.05)), ("len", n(0.4)), ("ext_in", n(0.1)), ("ext_out", n(0.1))]);
    let a2 = b.add("duct_pipe", "Duct A2", 660.0, 120.0, &[("d", n(0.05)), ("len", n(0.3))]);
    let ea = b.add("duct_end", "End A", 820.0, 120.0, &[("end", ch("Anechoic"))]);
    b.con(sa, "out", a1, "in");
    b.con(a1, "out", ext, "in");
    b.con(ext, "out", a2, "in");
    b.con(a2, "out", ea, "in");
    // chain B
    let sb = b.add("duct_source", "Source B", 100.0, 320.0, &[("T", n(293.15)), ("source", ch("Constant pressure (Zs = 0)"))]);
    let b1 = b.add("duct_pipe", "Duct B1", 260.0, 320.0, &[("d", n(0.05)), ("len", n(0.3))]);
    let pf = b.add("duct_perforated", "Perforated tube", 460.0, 320.0, &[("d_in", n(0.05)), ("d_out", n(0.15)), ("len", n(0.3)), ("hole_d", n(0.003)), ("wall_t", n(0.001)), ("porosity", n(0.1))]);
    let b2 = b.add("duct_pipe", "Duct B2", 660.0, 320.0, &[("d", n(0.05)), ("len", n(0.3))]);
    let eb = b.add("duct_end", "End B", 820.0, 320.0, &[("end", ch("Flanged open end"))]);
    b.con(sb, "out", b1, "in");
    b.con(b1, "out", pf, "in");
    b.con(pf, "out", b2, "in");
    b.con(b2, "out", eb, "in");
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    s.f_min = 20.0;
    s.f_max = 1000.0;
    s.n_freq = 981;
    s.freq_log = false;
    b.p
}

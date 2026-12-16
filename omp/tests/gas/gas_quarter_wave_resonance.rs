//! Quarter-wave side branch: a closed tube of length L on a duct blocks the transmission at f = (2n − 1)·c/(4L)
//! (the branch input impedance −j·ρc·cot(kL)/S_b vanishes there; Kinsler et al., Fundamentals of Acoustics, ch. 10,
//! and the component description). Frequency-domain plane-wave study: an anechoic Acoustic Source feeds a 0.5 m inlet
//! pipe (d = 40 mm), at its end a closed branch tube (d = 30 mm), a 0.5 m outlet pipe and an anechoic termination; the
//! transmission loss of the Acoustic Source channel peaks at the branch resonances (c = 347.9 m/s at 300 K, air).
//!
//! * L = 0.30 m: first notch c/(4L) = 289.9 Hz and the second, 3c/(4L) = 869.7 Hz.
//! * L = 0.15 m: first notch 579.8 Hz, twice the first notch of the long branch (f ∝ 1/L).
//!
//! The model has no end correction on the branch. The viscothermal losses of the solver slow the wave (Kirchhoff /
//! Zwikker–Kosten: phase speed c/(1 + α·c/ω) with α·c/ω ≈ 0.6 % for the 15 mm radius) and the frequency grid is 1 Hz
//! (0.35 % at 290 Hz), so the peaks are accepted within 1.5 % of the lossless formula (the computed ones lie 0.4–0.7 %
//! below it). The notch must also be deep: the transmission loss of the peak exceeds 20 dB (it is ≈ 25–32 dB with the
//! losses), against the 0.2–1 dB of the off-resonance duct.

use crate::common::*;

fn model(branch_len: f64) -> Project {
    let mut b = B::new("quarter-wave branch", "");
    let src = b.add("gas_source", "Source", 0.0, 0.0, &[("q_amp", n(1e-4)), ("anechoic", Value::Bool(true))]);
    let inlet = b.add(
        "gas_pipe",
        "Inlet",
        150.0,
        0.0,
        &[("length", n(0.5)), ("d_a", n(0.04)), ("d_b", n(0.04)), ("ncells", i(10)), ("losses", Value::Bool(true))],
    );
    let outlet = b.add(
        "gas_pipe",
        "Outlet",
        450.0,
        0.0,
        &[("length", n(0.5)), ("d_a", n(0.04)), ("d_b", n(0.04)), ("ncells", i(10)), ("losses", Value::Bool(true))],
    );
    let qw = b.add(
        "gas_quarter_wave",
        "Branch",
        300.0,
        150.0,
        &[("length", n(branch_len)), ("d", n(0.03)), ("dx", n(0.01))],
    );
    let amb = b.add("gas_ambient", "Open end", 600.0, 0.0, &[("term", ch("Anechoic"))]);
    b.con(src, "node", inlet, "a");
    b.con(inlet, "b", outlet, "a");
    b.con(inlet, "b", qw, "node");
    b.con(outlet, "b", amb, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    (s.f_min, s.f_max, s.n_freq, s.freq_log) = (100.0, 1100.0, 1001, false);
    b.p
}

/// Frequency and value of the largest transmission loss in [lo, hi] Hz.
fn notch(r: &CaseResult, lo: f64, hi: f64) -> (f64, f64) {
    let s = r
        .spectra
        .iter()
        .find(|s| s.comp == "Source" && s.name == "transmission loss")
        .expect("transmission loss spectrum of the Acoustic Source");
    s.freq
        .iter()
        .zip(&s.data)
        .filter(|(fr, _)| **fr >= lo && **fr <= hi)
        .fold((0.0, f64::MIN), |a, (fr, v)| if *v > a.1 { (*fr, *v) } else { a })
}

#[test]
fn quarter_wave_branch_blocks_the_duct_at_c_over_4l() {
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let c = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap()).sound(300.0);
    let l = 0.30;
    let r = run(&model(l), 0);
    let f1 = c / (4.0 * l);
    let (fp1, tl1) = notch(&r, 0.75 * f1, 1.25 * f1);
    assert!(rel(fp1, f1) < 0.015, "first notch at {fp1} Hz vs c/(4L) = {f1} Hz");
    assert!(tl1 > 20.0, "TL at the first notch {tl1} dB");
    let f3 = 3.0 * f1;
    let (fp3, tl3) = notch(&r, 0.8 * f3, 1.15 * f3);
    assert!(rel(fp3, f3) < 0.015, "second notch at {fp3} Hz vs 3c/(4L) = {f3} Hz");
    assert!(tl3 > 20.0, "TL at the second notch {tl3} dB");
    // half the length: twice the frequency
    let r2 = run(&model(0.5 * l), 0);
    let (fq, tlq) = notch(&r2, 0.75 * 2.0 * f1, 1.25 * 2.0 * f1);
    assert!(rel(fq, 2.0 * f1) < 0.015, "notch of the half-length branch at {fq} Hz vs {} Hz", 2.0 * f1);
    assert!(rel(fq / fp1, 2.0) < 0.01, "frequency ratio {} vs 2", fq / fp1);
    assert!(tlq > 20.0, "TL at the notch of the short branch {tlq} dB");
}

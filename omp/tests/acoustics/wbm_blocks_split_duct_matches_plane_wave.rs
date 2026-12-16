//! Acoustic Block components (`ac_block`) forming a bounded 3D cavity: a rigid box of 2 × 0.4 × 0.3 m driven by a piston at x = 0 (normal
//! velocity v = 1 mm/s) has only plane waves below its first transverse cut-on c/(2·0.4 m) = 425 Hz, so the pressure is the one-dimensional
//! solution of a closed duct (Kinsler et al., Fundamentals of Acoustics, sec. 9.2)
//!     |p(x)| = ρ c v |cos(k (L − x)) / sin(k L)|,   SPL = 20 log10(|p| / √2 / 20 µPa),   ρ = 1.225 kg/m³, c = 340 m/s, L = 2 m.
//! The same box is built twice on the model map: as one block, and as two touching blocks of 1 m (their faces are split and coupled by the
//! model builder). Both must give the closed form at microphones at x = 0.1, 1.0 and 1.9 m (y = 0.2 m, z = 0.15 m), sweep 60 … 300 Hz in
//! five lines (60, 120, 180, 240, 300 Hz: between the resonances at 85, 170 and 255 Hz, so the pressure is not resonance-sensitive).
//! Tolerances: 0.05 dB against the closed form (0.6 % of the pressure; the 2D version of this duct in the example
//! `wbm_duct_end_rigid_soft_cases` reproduces the closed form to 0.001 dB with the same truncation), and 0.02 dB between the one-block and
//! the two-block model, which differ only by the interface coupling.

use crate::common::*;
use omp::demos::wbm::{ac_cavity, box_cavity_asset};

const RHO: f64 = 1.225;
const C0: f64 = 340.0;
const LEN: f64 = 2.0;
const V: f64 = 1e-3;
const MICS: [f64; 3] = [0.1, 1.0, 1.9];

/// Rigid 2 × 0.4 × 0.3 m box made of blocks with the given x limits, piston on the "x min" face of the first block.
fn model(cuts: &[f64]) -> Project {
    let mut b = B::new("block duct", "");
    let mut dom_params = ac_cavity("3D");
    dom_params.push(("rho", n(RHO)));
    dom_params.push(("c", n(C0)));
    let dom = b.add("ac_domain", "Fluid", 380.0, 320.0, &dom_params);
    let mut blocks = vec![];
    for (k, w) in cuts.windows(2).enumerate() {
        let name = format!("Block {}", k + 1);
        let id = b.add("ac_block", &name, 120.0 + 200.0 * k as f32, 120.0, &[]);
        b.set_geom(id, box_cavity_asset(&name, [w[0], 0.0, 0.0], [w[1], 0.4, 0.3]));
        b.con(id, "domain", dom, "boundaries");
        blocks.push(id);
    }
    let piston = b.add("ac_wall", "Piston", 60.0, 260.0, &[("bc", ch("Normal velocity (vibrating)")), ("vn", n(V))]);
    b.con(piston, "domain", blocks[0], "x min");
    let pts = MICS.iter().map(|x| format!("{x} 0.2 0.15")).collect::<Vec<_>>().join("; ");
    let mic =
        b.add("ac_mic", "Microphones", 380.0, 120.0, &[("layout", ch("Point list")), ("points", Value::Text(pts))]);
    b.con(mic, "domain", dom, "boundaries");
    let ac = b.add(
        "wbm_acoustics",
        "Acoustics",
        640.0,
        320.0,
        &[("mode", ch("Acoustic model built on the map")), ("n_trunc", n(1.5))],
    );
    b.con(ac, "model", dom, "boundaries");
    let mut p = b.p;
    p.study.kind = StudyKind::Frequency;
    p.study.gravity = [0.0; 3];
    p.study.f_min = 60.0;
    p.study.f_max = 300.0;
    p.study.n_freq = 5;
    p.study.freq_log = false;
    p
}

/// SPL of the closed duct at distance `x` from the piston and frequency `f`.
fn exact_spl(x: f64, f: f64) -> f64 {
    let k = 2.0 * std::f64::consts::PI * f / C0;
    let amp = RHO * C0 * V * ((k * (LEN - x)).cos() / (k * LEN).sin()).abs();
    20.0 * (amp / 2f64.sqrt() / 2e-5).log10()
}

fn spectra(r: &CaseResult) -> Vec<(Vec<f64>, Vec<f64>)> {
    let s: Vec<_> =
        r.spectra.iter().filter(|s| s.name.starts_with("SPL at (")).map(|s| (s.freq.clone(), s.data.clone())).collect();
    assert_eq!(s.len(), MICS.len(), "spectra {:?}", r.spectra.iter().map(|s| s.name.clone()).collect::<Vec<_>>());
    s
}

#[test]
fn blocks_split_duct_match_the_plane_wave_solution() {
    let single = spectra(&run(&model(&[0.0, 2.0]), 0));
    let split = spectra(&run(&model(&[0.0, 1.0, 2.0]), 0));
    for (m, x) in MICS.iter().enumerate() {
        assert_eq!(single[m].0.len(), 5, "five sweep frequencies");
        for (i, f) in single[m].0.iter().enumerate() {
            let exact = exact_spl(*x, *f);
            let (a, b) = (single[m].1[i], split[m].1[i]);
            assert!(
                (a - exact).abs() < 0.05,
                "one block, x = {x} m, {f:.0} Hz: SPL {a:.3} dB vs closed form {exact:.3} dB"
            );
            assert!(
                (b - exact).abs() < 0.05,
                "two blocks, x = {x} m, {f:.0} Hz: SPL {b:.3} dB vs closed form {exact:.3} dB"
            );
            assert!((a - b).abs() < 0.02, "x = {x} m, {f:.0} Hz: one block {a:.3} dB, two blocks {b:.3} dB");
        }
    }
}

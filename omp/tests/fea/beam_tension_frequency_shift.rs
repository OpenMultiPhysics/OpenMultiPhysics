//! Geometric stiffness of a pre-loaded beam: the first bending frequency of a pinned-pinned Euler beam under an axial
//! force N is f = f0·sqrt(1 + N / Ncr), f0 = (π / (2 L²))·sqrt(E I / (ρ A)), Ncr = π² E I / L² (tension N > 0 stiffens,
//! compression softens; Bokaian, J. Sound Vib. 142, 1990, or any text on beam vibration under axial load).
//!
//! Beam L = 4 m, 0.04 × 0.04 m (L / h = 100), E = 200 GPa, ρ = 7800 kg/m³: f0 = 5.7403 Hz, Ncr = 26.32 kN, 20 elements.
//! Modal study with the static pre-load (`modal_preload`: the static equilibrium under the end force is solved first and
//! the modes are linearised about it). Load levels N / Ncr = −0.75, −0.25, 0, +1 and +3 (0.5, 0.866, 1.0, 1.414, 2.0 f0).
//! With artificial rotary inertia disabled (`SetArtificialJyyJzzFactor(0.0)`), zero-tension f0 matches the Euler-Bernoulli
//! closed form to < 0.05 % (lumped-mass 20-element discretization error is ~4e-7), and every loaded level matches within
//! 0.5 %. Mode 2 is the degenerate partner of mode 1 (square section) and must agree with it.

use crate::common::*;

const L: f64 = 4.0;
const W: f64 = 0.04;
const E: f64 = 2e11;
const RHO: f64 = 7800.0;

/// First two bending frequencies [Hz] under the end force `axial` (N, positive = tension).
fn bending_frequencies(axial: f64) -> (f64, f64) {
    let mut bld = B::new("pre-loaded beam", "");
    let bm = bld.add(
        "fe_line",
        "Beam",
        300.0,
        100.0,
        &[
            ("element", ch("Euler beam")),
            ("size", n(L / 20.0)),
            ("min_size", n(L / 20.0)),
            ("wy", n(W)),
            ("wz", n(W)),
            ("E", n(E)),
            ("nu", n(0.3)),
            ("rho", n(RHO)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(bm, line(vec![[0.0; 3], [L, 0.0, 0.0]], vec![]));
    let pin = bld.add("fixed_support", "Pin", 100.0, 100.0, &[("cry", b(false)), ("crz", b(false))]);
    bld.con(pin, "to", bm, "end A");
    let roller = bld.add(
        "fixed_support",
        "Roller",
        100.0,
        200.0,
        &[("cx", b(false)), ("crx", b(false)), ("cry", b(false)), ("crz", b(false))],
    );
    bld.con(roller, "to", bm, "end B");
    let ld =
        bld.add("force", "Axial", 500.0, 100.0, &[("dir", v3(axial, 0.0, 0.0)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(ld, "to", bm, "end B");
    let mut p = bld.p;
    p.study.kind = StudyKind::Modal;
    p.study.gravity = [0.0; 3];
    p.study.n_modes = 4;
    p.study.modal_preload = true;
    p.study.static_nonlinear = true;
    let r = run(&p, 0);
    (r.modes[0].freq, r.modes[1].freq)
}

#[test]
fn beam_tension_frequency_shift() {
    let (i, a) = (W.powi(4) / 12.0, W * W);
    let f0 = std::f64::consts::PI / (2.0 * L * L) * (E * i / (RHO * a)).sqrt();
    let ncr = std::f64::consts::PI.powi(2) * E * i / (L * L);
    let mut fails = vec![];
    let mut previous = f64::NEG_INFINITY;
    for ratio in [-0.75, -0.25, 0.0, 1.0, 3.0] {
        let (f1, f2) = bending_frequencies(ratio * ncr);
        let exact = f0 * (1.0 + ratio).sqrt();
        println!("N = {ratio} Ncr: f1 = {f1:.5} Hz vs {exact:.5} Hz ({:+.4} %)", 100.0 * (f1 / exact - 1.0));
        let tol = if ratio == 0.0 { 5e-4 } else { 5e-3 };
        if rel(f1, exact) >= tol {
            fails.push(format!("N = {ratio}·Ncr: {f1:.5} Hz vs {exact:.5} Hz (tol {tol})"));
        }
        if rel(f1, f2) >= 1e-6 {
            fails.push(format!("N = {ratio}·Ncr: bending pair {f1} / {f2} Hz not degenerate"));
        }
        if f1 <= previous {
            fails.push(format!("N = {ratio}·Ncr: frequency {f1} Hz does not rise with the tension"));
        }
        previous = f1;
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

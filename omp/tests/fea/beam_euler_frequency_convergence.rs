//! Mesh refinement of the Euler beam: first bending frequency of a clamped-free square bar against the Euler-Bernoulli
//! closed form f1 = (1.875104)² / (2π L²) · sqrt(E I / (ρ A)) (Rao, Mechanical Vibrations; Blevins, Formulas for
//! Natural Frequency and Mode Shape).
//!
//! Bar L = 12 m, 0.1 × 0.1 m (L / h = 120, so the shear and rotary-inertia corrections of the Timoshenko beam are below
//! 0.005 %), E = 200 GPa, ρ = 7800 kg/m³: f1 = 0.5680 Hz, each bending frequency twice (square section). Meshes of
//! 4, 8 and 16 elements.
//!
//! Expected order: 2. With artificial rotary inertia disabled (`SetArtificialJyyJzzFactor(0.0)`), the lumped-mass
//! Euler-Bernoulli cantilever converges from below with errors −2.787 / −0.712 / −0.179 % at 4 / 8 / 16 elements
//! (observed orders 1.97 and 1.99; test requires >= 1.9). After Richardson extrapolation for p = 2,
//! f16 + (f16 − f8) / 3 lies within 0.01 % (1e-4) of the closed form (analytic lumped-mass limit error −0.0013 %).
//! The modes are degenerate pairs: both of the pair are compared to 1e-6.

use crate::common::*;

const L: f64 = 12.0;
const W: f64 = 0.1;
const E: f64 = 2e11;
const RHO: f64 = 7800.0;

/// First two bending frequencies [Hz] of the cantilever with `n_el` elements.
fn bending_frequencies(n_el: usize) -> (f64, f64) {
    let size = L / n_el as f64;
    let mut bld = B::new("cantilever", "");
    let bm = bld.add(
        "fe_line",
        "Beam",
        300.0,
        100.0,
        &[
            ("element", ch("Euler beam")),
            ("size", n(size)),
            ("min_size", n(size)),
            ("wy", n(W)),
            ("wz", n(W)),
            ("E", n(E)),
            ("nu", n(0.3)),
            ("rho", n(RHO)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(bm, line(vec![[0.0; 3], [L, 0.0, 0.0]], vec![]));
    bld.fix(bm, "end A", 100.0, 100.0);
    let mut p = bld.p;
    p.study.kind = StudyKind::Modal;
    p.study.gravity = [0.0; 3];
    p.study.n_modes = 6;
    let r = run(&p, 0);
    (r.modes[0].freq, r.modes[1].freq)
}

#[test]
fn beam_euler_frequency_convergence() {
    let f_exact = 1.875104068711961f64.powi(2) / (2.0 * std::f64::consts::PI * L * L)
        * (E * W.powi(4) / 12.0 / (RHO * W * W)).sqrt();
    let mut f = vec![];
    for n_el in [4usize, 8, 16] {
        let (f1, f2) = bending_frequencies(n_el);
        assert!(rel(f1, f2) < 1e-6, "{n_el} elements: the bending pair {f1} / {f2} Hz is not degenerate");
        f.push(f1);
    }
    let err: Vec<f64> = f.iter().map(|v| v / f_exact - 1.0).collect();
    let p01 = (err[0] / err[1]).abs().log2();
    let p12 = (err[1] / err[2]).abs().log2();
    let limit = f[2] + (f[2] - f[1]) / 3.0;
    println!(
        "f1 / closed form ({f_exact:.5} Hz) − 1 = {:+.5} / {:+.5} / {:+.5} at 4 / 8 / 16 elements, observed order {p01:.2} and {p12:.2}, extrapolated {:+.6}",
        err[0],
        err[1],
        err[2],
        limit / f_exact - 1.0
    );
    assert!(err[1].abs() < err[0].abs() && err[2].abs() < err[1].abs(), "error not decreasing: {err:?}");
    assert!(p01 >= 1.9 && p12 >= 1.9, "observed order {p01:.2} / {p12:.2} below 1.9 (errors {err:?})");
    assert!(rel(limit, f_exact) < 1e-4, "extrapolated f1 = {limit:.6} Hz vs closed form {f_exact:.6} Hz");
}

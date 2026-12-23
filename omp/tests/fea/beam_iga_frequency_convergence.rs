//! Mesh refinement of the IGA Cosserat rod (`ChElementBeamIGA`, consistent mass matrix
//! `ChElementBeamIGA::lumped_mass = false`): first bending frequency of a clamped-free slender
//! square cantilever against the Euler-Bernoulli closed form
//!   f1 = (1.875104068711961)^2 / (2 * pi * L^2) * sqrt(E * I / (rho * A))
//! (Rao, Mechanical Vibrations; Blevins, Formulas for Natural Frequency and Mode Shape).
//!
//! Slender bar L = 4 m, 0.04 x 0.04 m (L/h = 100, shear and rotary inertia corrections < 0.01 %),
//! E = 200 GPa, nu = 0.3, rho = 7800 kg/m^3, cubic B-spline spans N = 4, 8, 16.
//! With consistent mass, the observed error must decrease monotonically under h-refinement, the
//! degenerate bending pair must agree to 1e-5, and the 16-span mesh must match the closed form
//! within 0.2 %.

use crate::common::*;

const L: f64 = 4.0;
const W: f64 = 0.04;
const E: f64 = 2e11;
const RHO: f64 = 7800.0;

fn iga_first_pair(n_el: usize) -> (f64, f64) {
    let size = L / n_el as f64;
    let mut bld = B::new("iga cantilever", "");
    let bm = bld.add(
        "fe_line",
        "Beam",
        300.0,
        100.0,
        &[
            ("element", ch("IGA beam (Cosserat rod)")),
            ("order", n(3.0)),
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
    p.study.n_modes = 4;
    let r = run(&p, 0);
    (r.modes[0].freq, r.modes[1].freq)
}

#[test]
fn beam_iga_frequency_convergence() {
    let f_exact = 1.875104068711961_f64.powi(2) / (2.0 * std::f64::consts::PI * L * L)
        * (E * W.powi(4) / 12.0 / (RHO * W * W)).sqrt();
    let mut freqs = Vec::new();
    for n_el in [4usize, 8, 16] {
        let (f1, f2) = iga_first_pair(n_el);
        assert_rel_below(f1, f2, 1e-5, &format!("IGA {n_el} spans: bending pair f1 vs f2 not degenerate"));
        freqs.push(f1);
    }
    let errs: Vec<f64> = freqs.iter().map(|f| f / f_exact - 1.0).collect();
    println!(
        "IGA cantilever f1 / exact ({f_exact:.5} Hz) - 1 = {:+.5} / {:+.5} / {:+.5} at 4 / 8 / 16 spans",
        errs[0], errs[1], errs[2]
    );
    assert!(
        errs[1].abs() < errs[0].abs() && errs[2].abs() < errs[1].abs(),
        "IGA frequency error did not decrease monotonically under refinement: {errs:?}"
    );
    assert!(
        errs[2].abs() < 2e-3,
        "IGA 16-span f1 = {:.6} Hz vs closed form {f_exact:.6} Hz (err {:+.4} %)",
        freqs[2],
        100.0 * errs[2]
    );
}

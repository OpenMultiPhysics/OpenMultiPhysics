//! Longitudinal waves in a bar: the axial modes of a fixed-free bar are f_n = (2n − 1)/(4L)·√(E/ρ)
//! (wave speed √(E/ρ)), independent of the section; the torsional ones f_n = (2n − 1)/(4L)·√(G/ρ)
//! for a circular shaft. Euler beam part, modal study: the modes nearest these values are checked.

use crate::common::*;

#[test]
fn axial_bar_modes() {
    let (l, e, nu, rho) = (1.0f64, 2e11f64, 0.3f64, 7800.0f64);
    let g = e / (2.0 * (1.0 + nu));
    let mut bld = B::new("bar", "");
    let bm = bld.add(
        "fe_line",
        "Bar",
        300.0,
        100.0,
        &[
            ("element", ch("Euler beam")),
            ("section", ch("Circular")),
            ("size", n(0.02)),
            ("min_size", n(0.02)),
            ("wy", n(0.1)),
            ("E", n(e)),
            ("nu", n(nu)),
            ("rho", n(rho)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(bm, line(vec![[0.0; 3], [l, 0.0, 0.0]], vec![]));
    bld.fix(bm, "end A", 100.0, 100.0);
    let mut p = bld.p;
    p.study.kind = StudyKind::Modal;
    p.study.gravity = [0.0; 3];
    p.study.n_modes = 16;
    let r = run(&p, 0);
    let freqs: Vec<f64> = r.modes.iter().map(|m| m.freq).collect();
    let nearest =
        |f: f64| freqs.iter().copied().min_by(|a, b| (a - f).abs().partial_cmp(&(b - f).abs()).unwrap()).unwrap();
    let mut fails = vec![];
    for (what, c) in [("axial", (e / rho).sqrt()), ("torsional", (g / rho).sqrt())] {
        for nn in [1.0, 2.0] {
            let exact = (2.0 * nn - 1.0) / (4.0 * l) * c;
            let got = nearest(exact);
            if rel(got, exact) >= 2e-3 {
                fails.push(format!("{what} mode {nn}: {got:.2} Hz vs {exact:.2} Hz (modes {freqs:.1?})"));
            }
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

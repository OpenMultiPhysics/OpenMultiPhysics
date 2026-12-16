//! Natural frequencies of a pinned-pinned Euler beam: f_n = (n²·π / (2·L²))·√(EI / ρA).

use crate::common::*;

#[test]
fn beam_simply_supported_modes() {
    let (l, w, e, rho) = (2.0f64, 0.02f64, 2e11f64, 7800.0f64);
    let mut bld = B::new("ss beam", "");
    let bm = bld.add(
        "fe_line",
        "Beam",
        300.0,
        100.0,
        &[
            ("element", ch("Euler beam")),
            ("size", n(0.05)),
            ("min_size", n(0.05)),
            ("wy", n(w)),
            ("wz", n(w)),
            ("E", n(e)),
            ("nu", n(0.3)),
            ("rho", n(rho)),
        ],
    );
    bld.set_fe(bm, line(vec![[0.0; 3], [l, 0.0, 0.0]], vec![]));
    let a = bld.add("fixed_support", "PinA", 100.0, 100.0, &[("cry", b(false)), ("crz", b(false))]);
    bld.con(a, "to", bm, "end A");
    let c = bld.add(
        "fixed_support",
        "PinB",
        500.0,
        100.0,
        &[("cx", b(false)), ("crx", b(false)), ("cry", b(false)), ("crz", b(false))],
    );
    bld.con(c, "to", bm, "end B");
    let mut p = bld.p;
    p.study.kind = StudyKind::Modal;
    p.study.gravity = [0.0; 3];
    p.study.n_modes = 6;
    let r = run(&p, 0);
    let fe = |k: f64| k * k * std::f64::consts::PI / (2.0 * l * l) * (e * w.powi(4) / 12.0 / (rho * w * w)).sqrt();
    // square section: each bending frequency appears twice (y and z planes)
    let f: Vec<f64> = r.modes.iter().map(|m| m.freq).collect();
    for (k, idx) in [(1.0, 0usize), (2.0, 2usize)] {
        assert!(
            rel(f[idx], fe(k)) < 0.01 && rel(f[idx + 1], fe(k)) < 0.01,
            "mode {k}: {:?} vs {}",
            &f[idx..idx + 2],
            fe(k)
        );
    }
}

//! Geometric stiffness of a pre-loaded beam (modal study with the static pre-load): a pinned-pinned
//! Euler beam under an axial force N has the bending frequencies
//! f_n = f_n0·√(1 + N·L²/(n²·π²·E·I)), f_n0 = (n²·π/(2·L²))·√(E·I/(ρ·A)): tension raises them,
//! compression lowers them and they vanish at the Euler buckling load N = −π²·E·I/L².

use crate::common::*;

fn first_mode(axial: f64) -> f64 {
    let mut bld = B::new("pre-loaded beam", "");
    let bm = bld.add(
        "fe_line",
        "Beam",
        300.0,
        100.0,
        &[
            ("element", ch("Euler beam")),
            ("size", n(0.05)),
            ("min_size", n(0.05)),
            ("wy", n(0.01)),
            ("wz", n(0.01)),
            ("E", n(2e11)),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(bm, line(vec![[0.0; 3], [1.0, 0.0, 0.0]], vec![]));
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
    r.modes[0].freq
}

#[test]
fn prestressed_beam_modes() {
    let (l, w, e, rho) = (1.0f64, 0.01f64, 2e11f64, 7800.0f64);
    let (a, i) = (w * w, w.powi(4) / 12.0);
    let f0 = std::f64::consts::PI / (2.0 * l * l) * (e * i / (rho * a)).sqrt();
    let ncr = std::f64::consts::PI.powi(2) * e * i / (l * l);
    let mut fails = vec![];
    for ratio in [0.0, 1.0, -0.5] {
        let got = first_mode(ratio * ncr);
        let exact = f0 * (1.0 + ratio).sqrt();
        if rel(got, exact) >= 0.02 {
            fails.push(format!("N = {ratio}·Ncr: {got:.4} Hz vs {exact:.4} Hz"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

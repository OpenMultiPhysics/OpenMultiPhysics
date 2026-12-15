//! Modal verification of ANCF director-slope body attachment (`omp_node_attach`) and rotational
//! boundary-condition masks (`omp_node_slope_support_add`):
//! 1. Body-attached ANCF cantilever (ANCF beam 3243, ANCF beam 3333, ANCF cable): wiring the root
//!    node directly to a fixed rigid body must constrain both position and director slopes, leaving
//!    zero rigid-body modes and reproducing the clamped-free first bending frequency
//!      f1 = (1.875104)^2 / (2 pi L^2) * sqrt(E I / (rho A)).
//! 2. Pinned-pinned ANCF beams (ANCF beam 3243, ANCF beam 3333): a pin support with `crx = true`
//!    and `cry = crz = false` must lock cross-section twist while leaving bending rotations free,
//!    eliminating the spurious ~0 Hz rigid twist mode and reproducing the simply-supported first
//!    bending frequency
//!      f1 = pi / (2 L^2) * sqrt(E I / (rho A)).

use crate::common::*;

const L: f64 = 2.0;
const W: f64 = 0.02;
const E: f64 = 2e11;
const RHO: f64 = 7800.0;

#[test]
fn ancf_body_attached_cantilever_no_rigid_modes() {
    let i_sq = W.powi(4) / 12.0;
    let a_sq = W * W;
    let i_circ = std::f64::consts::PI * W.powi(4) / 64.0;
    let a_circ = std::f64::consts::PI * W * W / 4.0;
    let c_cant = 1.875104068711961_f64.powi(2) / (2.0 * std::f64::consts::PI * L * L);

    for (element, f_exact, params) in [
        (
            "ANCF beam 3243",
            c_cant * (E * i_sq / (RHO * a_sq)).sqrt(),
            vec![("wy", n(W)), ("wz", n(W)), ("nu", n(0.0))],
        ),
        (
            "ANCF beam 3333",
            c_cant * (E * i_sq / (RHO * a_sq)).sqrt(),
            vec![("wy", n(W)), ("wz", n(W)), ("nu", n(0.0))],
        ),
        (
            "ANCF cable",
            c_cant * (E * i_circ / (RHO * a_circ)).sqrt(),
            vec![("d", n(W))],
        ),
    ] {
        let mut bld = B::new("ancf body cantilever", "");
        let mut bm_params = vec![
            ("element", ch(element)),
            ("size", n(0.2)),
            ("min_size", n(0.2)),
            ("E", n(E)),
            ("rho", n(RHO)),
            ("gravity", b(false)),
        ];
        bm_params.extend(params);
        let bm = bld.add("fe_line", "Beam", 300.0, 100.0, &bm_params);
        bld.set_fe(bm, line(vec![[0.0; 3], [L, 0.0, 0.0]], vec![]));
        let base = bld.add("body", "Base", 100.0, 100.0, &[("fixed", b(true)), ("pos", v3(0.0, 0.0, 0.0))]);
        bld.set_geom(base, box_asset("Base", [0.0; 3], [0.1, 0.1, 0.1], [0.0; 3]));
        bld.con(bm, "end A", base, "frame");
        let mut p = bld.p;
        p.study.kind = StudyKind::Modal;
        p.study.gravity = [0.0; 3];
        p.study.n_modes = 4;
        let r = run(&p, 0);
        let f1 = r.modes[0].freq;
        let f2 = r.modes[1].freq;
        println!("{element} body-attached cantilever: f1 = {f1:.5} Hz, f2 = {f2:.5} Hz vs exact {f_exact:.5} Hz");
        assert!(f1 > 0.5 * f_exact, "{element}: spurious rigid-body mode at {f1:.6} Hz (expected {f_exact:.4} Hz)");
        assert!(rel(f1, f_exact) < 0.03, "{element}: f1 = {f1:.5} Hz vs cantilever closed form {f_exact:.5} Hz");
        assert!(rel(f1, f2) < 1e-4, "{element}: bending pair {f1:.5} / {f2:.5} Hz not degenerate");
    }
}

#[test]
fn ancf_pinned_pinned_twist_locked_no_rigid_modes() {
    let i_sq = W.powi(4) / 12.0;
    let a_sq = W * W;
    let f_ss = std::f64::consts::PI / (2.0 * L * L) * (E * i_sq / (RHO * a_sq)).sqrt();

    for element in ["ANCF beam 3243", "ANCF beam 3333"] {
        let mut bld = B::new("ancf pinned-pinned", "");
        let bm = bld.add(
            "fe_line",
            "Beam",
            300.0,
            100.0,
            &[
                ("element", ch(element)),
                ("size", n(0.2)),
                ("min_size", n(0.2)),
                ("wy", n(W)),
                ("wz", n(W)),
                ("E", n(E)),
                ("nu", n(0.3)),
                ("rho", n(RHO)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(bm, line(vec![[0.0; 3], [L, 0.0, 0.0]], vec![]));
        // Pin at end A: translations fixed and axial twist (crx) locked; bending rotations (cry, crz) free.
        let pin = bld.add("fixed_support", "Pin", 100.0, 100.0, &[("cry", b(false)), ("crz", b(false))]);
        bld.con(pin, "to", bm, "end A");
        // Roller at end B: y, z fixed; x and all rotations free.
        let roller = bld.add(
            "fixed_support",
            "Roller",
            500.0,
            100.0,
            &[("cx", b(false)), ("crx", b(false)), ("cry", b(false)), ("crz", b(false))],
        );
        bld.con(roller, "to", bm, "end B");
        let mut p = bld.p;
        p.study.kind = StudyKind::Modal;
        p.study.gravity = [0.0; 3];
        p.study.n_modes = 4;
        let r = run(&p, 0);
        let f1 = r.modes[0].freq;
        let f2 = r.modes[1].freq;
        println!("{element} pinned-pinned: f1 = {f1:.5} Hz, f2 = {f2:.5} Hz vs exact {f_ss:.5} Hz");
        assert!(f1 > 0.5 * f_ss, "{element}: spurious rigid twist/body mode at {f1:.6} Hz (expected {f_ss:.4} Hz)");
        assert!(rel(f1, f_ss) < 0.03, "{element}: f1 = {f1:.5} Hz vs simply-supported closed form {f_ss:.5} Hz");
        assert!(rel(f1, f2) < 1e-4, "{element}: bending pair {f1:.5} / {f2:.5} Hz not degenerate");
    }
}

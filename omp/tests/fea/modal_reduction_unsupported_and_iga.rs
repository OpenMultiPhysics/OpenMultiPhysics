//! Modal (Craig-Bampton) reduction works on parts with 6-DOF nodes only. Chrono::Modal's ChModalAssembly assumes six
//! velocity coordinates per node: reducing a part of another element type used to crash or give garbage. And the IGA
//! beam, whose builder put all control points into the internal mesh, had no boundary nodes left.
//!
//! * Unsupported element types (ANCF beam 3243 on the beam of `modal_reduction`, Tetra 4 solid) with `reduce = true`
//!   are a model-check error that names the modal reduction, and a run refuses them with the same error.
//! * The IGA beam of the `modal_reduction` example (10 m, 0.1 × 0.2 m section, E = 1 GPa, ρ = 1000 kg/m³, clamped at
//!   one end, boundary nodes at both ends, 6 retained modes) gives the frequencies of the unreduced beam, and its first
//!   bending mode the Euler-Bernoulli value f1 = 1.8751²/(2π)·√(E·I/(ρ·A·L⁴)) = 0.1615 Hz (I = 0.2·0.1³/12 for the
//!   weaker direction). The runs gave reduced / unreduced 0.16181 / 0.16181, 0.32354 / 0.32352, 1.01481 / 1.01465 and
//!   2.02840 / 2.02589 Hz. Tolerance 1 % between reduced and unreduced (Craig-Bampton with 6 modes, 0.1 % observed),
//!   1 % against the closed form (the beam is slender: shear and rotary inertia are 0.1 %, the 40-element mesh
//!   0.2 %).

use crate::common::*;

#[test]
fn modal_reduction_unsupported_and_iga() {
    // unsupported element: error at the model check and at the run
    let mut anc = demo_id("modal_reduction");
    for c in anc.components.iter_mut().filter(|c| c.kind == "fe_line") {
        c.params.insert("element".into(), Value::Choice("ANCF beam 3243".into()));
    }
    let errs = validation_errors(&anc);
    assert!(errs.iter().any(|e| e.to_lowercase().contains("modal reduction")), "ANCF beam: {errs:?}");
    let r = run_case(&anc, 0, &AtomicBool::new(false), &mut |_| {});
    assert!(
        r.error.as_deref().map(|e| e.to_lowercase().contains("reduction") || e.contains("not valid")).unwrap_or(false),
        "ANCF beam run: {:?}",
        r.error
    );

    let mut bld = B::new("reduced solid", "");
    let blk = bld.add(
        "fe_solid",
        "Block",
        300.0,
        100.0,
        &[
            ("element", ch("Tetra 4 (corotational)")),
            ("size", n(0.1)),
            ("min_size", n(0.1)),
            ("reduce", b(true)),
            ("n_modes", i(4)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        blk,
        solid_box(
            [0.0; 3],
            [0.4, 0.2, 0.2],
            vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [0.4, 0.0, 0.0], [1.0, 0.0, 0.0])],
        ),
    );
    bld.fix(blk, "root", 100.0, 100.0);
    let mut tet = bld.p;
    tet.study.kind = StudyKind::Modal;
    let errs = validation_errors(&tet);
    assert!(errs.iter().any(|e| e.to_lowercase().contains("modal reduction")), "Tetra 4: {errs:?}");

    // IGA beam: reduced against unreduced
    let mut reduced = demo_id("modal_reduction");
    for c in reduced.components.iter_mut().filter(|c| c.kind == "fe_line") {
        c.params.insert("element".into(), Value::Choice("IGA beam (Cosserat rod)".into()));
    }
    let mut full = reduced.clone();
    for c in full.components.iter_mut().filter(|c| c.kind == "fe_line") {
        c.params.insert("reduce".into(), Value::Bool(false));
    }
    let (rr, rf) = (run(&reduced, 0), run(&full, 0));
    assert!(rr.modes.len() >= 4 && rf.modes.len() >= 4, "{} reduced / {} full modes", rr.modes.len(), rf.modes.len());
    for k in 0..4 {
        assert!(
            rel(rr.modes[k].freq, rf.modes[k].freq) < 0.01,
            "mode {}: {} (reduced) vs {} Hz (full)",
            k + 1,
            rr.modes[k].freq,
            rf.modes[k].freq
        );
    }
    let (e, rho, l) = (1e9f64, 1000.0f64, 10.0f64);
    let (i_, a) = (0.2 * 0.1f64.powi(3) / 12.0, 0.1 * 0.2);
    let f1 = 1.8751f64.powi(2) / (2.0 * std::f64::consts::PI) * (e * i_ / (rho * a * l.powi(4))).sqrt();
    assert!(rel(rr.modes[0].freq, f1) < 0.01, "first bending mode {} Hz vs Euler-Bernoulli {f1}", rr.modes[0].freq);
}

//! Springs act in static and modal analyses: a mass on a vertical guide hung on a spring sags by
//! m·g/k and oscillates at √(k/m)/2π, and a shaft on a torsion spring to ground turns to the
//! spring's rest phase.

use crate::common::*;
use omp::model::LinearSolver;

#[test]
fn spring_static_modal() {
    let (m, k) = (5.0, 100.0);
    let mut bld = B::new("hanging mass", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let blk = bld.add(
        "body",
        "Block",
        200.0,
        0.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(m)), ("pos", v3(0.0, 0.0, 1.0))],
    );
    bld.set_geom(blk, box_asset("Block", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let rail = bld.add("prismatic", "Rail", 100.0, 0.0, &[("pos", v3(0.0, 0.0, 1.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let spring = bld.add(
        "tsda",
        "Spring",
        100.0,
        100.0,
        &[("pa", v3(0.0, 0.0, 1.0)), ("pb", v3(0.0, 0.0, 0.0)), ("k", n(k)), ("c", n(0.5)), ("l0", n(1.0))],
    );
    for c in [rail, spring] {
        bld.con(c, "A", blk, "frame");
        bld.con(c, "B", gnd, "frame");
    }
    let mut p = bld.p;
    for solver in [LinearSolver::SparseQR, LinearSolver::BarzilaiBorwein] {
        p.study.solver = Some(solver);
        p.study.kind = StudyKind::Static;
        for nonlinear in [true, false] {
            p.study.static_nonlinear = nonlinear;
            let z = last(&run(&p, 0), "Rail", "relative displacement z (joint frame)");
            assert_rel_below(z, -m * p.study.gravity[2].abs() / k, 1e-3, &format!("{solver:?} sag"));
        }
        p.study.kind = StudyKind::Modal;
        p.study.n_modes = 1;
        let r = run(&p, 0);
        let f = (k / m).sqrt() / (2.0 * std::f64::consts::PI);
        assert_rel_below(r.modes[0].freq, f, 1e-3, &format!("{solver:?}: first mode frequency [Hz]"));
    }

    let mut bld = B::new("torsion spring", "");
    let gnd = bld.add("shaft_ground", "Fix", 0.0, 0.0, &[]);
    let disc = bld.add("shaft", "Disc", 200.0, 0.0, &[("inertia", n(0.1)), ("angle0", n(0.2))]);
    let ts = bld.add("torsion_spring", "Spring", 100.0, 0.0, &[("k", n(1000.0)), ("c", n(5.0)), ("phase", n(0.1))]);
    bld.con(ts, "A", disc, "shaft");
    bld.con(ts, "B", gnd, "shaft");
    let mut p = bld.p;
    p.study.t_end = 1.0;
    let a = last(&run(&p, 0), "Disc", "angle");
    assert_rel_below(a, 0.1, 1e-3, "transient rest angle");
    p.study.kind = StudyKind::Static;
    let a = last(&run(&p, 0), "Disc", "angle");
    assert_rel_below(a, 0.1, 1e-3, "static angle");
    // damped modes of the one-DOF model, with more modes requested than it has: ω₀ = √(k/J),
    // ζ = c / (2 J ω₀)
    p.study.kind = StudyKind::Modal;
    p.study.damped_modal = true;
    p.study.n_modes = 3;
    let r = run(&p, 0);
    let w0 = (1000.0_f64 / 0.1).sqrt();
    assert_eq!(r.modes.len(), 1);
    assert_rel_below(r.modes[0].freq, w0 / (2.0 * std::f64::consts::PI), 1e-3, "first mode frequency [Hz]");
    assert_rel_below(r.modes[0].damping, 5.0 / (2.0 * 0.1 * w0), 1e-3, "damping ratio");
}

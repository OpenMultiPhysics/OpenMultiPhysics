//! A torsion spring with a rest phase φ0 holds a damped shaft at φ0 also with the iterative VI
//! solvers (where the spring is an explicit ChShaftsTorsionSpring): J·φ'' + c·φ' + k·(φ − φ0) = 0.

use crate::common::*;
use omp::model::LinearSolver;

#[test]
fn torsion_spring_phase_vi() {
    let mut bld = B::new("torsion spring", "");
    let gnd = bld.add("shaft_ground", "Fix", 0.0, 0.0, &[]);
    let disc = bld.add("shaft", "Disc", 200.0, 0.0, &[("inertia", n(0.1)), ("angle0", n(0.2))]);
    let ts = bld.add("torsion_spring", "Spring", 100.0, 0.0, &[("k", n(1000.0)), ("c", n(5.0)), ("phase", n(0.1))]);
    bld.con(ts, "A", disc, "shaft");
    bld.con(ts, "B", gnd, "shaft");
    let mut p = bld.p;
    p.study.t_end = 1.0;
    for solver in [LinearSolver::BarzilaiBorwein, LinearSolver::Psor, LinearSolver::SparseQR] {
        p.study.solver = Some(solver);
        let r = run(&p, 0);
        let a = last(&r, "Disc", "angle");
        let t = last(&r, "Spring", "torque");
        assert_rel_below(a, 0.1, 1e-3, &format!("{solver:?}: rest angle"));
        assert_abs_below(t, 0.0, 0.1, &format!("{solver:?}: spring torque at rest"));
    }
}

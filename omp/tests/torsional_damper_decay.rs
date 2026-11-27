//! A shaft spinning against a pure torsional damper c to ground slows down as
//! ω(t) = ω0·exp(−c·t/J), with the direct solvers (damper as a ChLoad with its Jacobian) and with
//! the iterative VI solvers (explicit damper torque).

mod common;
use common::*;
use omp::model::LinearSolver;

#[test]
fn torsional_damper_decay() {
    let (j, c, w0) = (1.0, 1.0, 10.0);
    let mut bld = B::new("damper", "");
    let disc = bld.add("shaft", "Disc", 0.0, 0.0, &[("inertia", n(j)), ("speed0", n(w0))]);
    let d = bld.add("torsion_spring", "Damper", 100.0, 0.0, &[("k", n(0.0)), ("c", n(c)), ("phase", n(0.0))]);
    bld.con(d, "A", disc, "shaft");
    let mut p = bld.p;
    p.study.t_end = 1.0;
    p.study.dt = 1e-4;
    for solver in [LinearSolver::SparseQR, LinearSolver::SparseLU, LinearSolver::BarzilaiBorwein] {
        p.study.solver = Some(solver);
        let w = last(&run(&p, 0), "Disc", "speed");
        let exact = w0 * (-c / j * 1.0f64).exp();
        assert!(rel(w, exact) < 1e-2, "{solver:?}: ω(1 s) = {w} vs {exact}");
    }
}

//! Joint limits are one-sided end stops: a limited joint moves freely between them, comes to rest
//! on the stop gravity drives it into, and that stop carries the weight. Run with the direct
//! solvers (active-set iteration in the bridge) and the iterative VI solvers.

use crate::common::*;
use omp::model::LinearSolver;

#[test]
fn joint_limits() {
    let g = 9.81;
    let all = [
        LinearSolver::SparseQR,
        LinearSolver::SparseLU,
        LinearSolver::Psor,
        LinearSolver::BarzilaiBorwein,
        LinearSolver::Apgd,
        LinearSolver::Admm,
    ];
    for solver in all {
        // 5 kg block on a rail inclined at 45°, travel limited to ±0.5 m
        let mut p = demo_id("prismatic_limits");
        p.study.solver = Some(solver);
        let r = run(&p, 0);
        let q = channel(&r, "Rail", "relative displacement z (joint frame)");
        assert!(q.iter().all(|v| *v > -1e-3 && *v < 0.501), "{solver:?}: leaves the range");
        assert_rel_below(*q.last().unwrap(), 0.5, 1e-3, &format!("{solver:?}: rest position"));
        let f = last(&r, "Rail", "reaction |F|");
        assert_rel_below(f, 5.0 * g, 1e-2, &format!("{solver:?}: reaction"));

        // pendulum limited to ±0.785 rad
        let mut p = demo_id("rev_limits");
        p.study.solver = Some(solver);
        let r = run(&p, 0);
        let a = last(&r, "LimitedHinge", "relative rotation z (joint frame)");
        assert_rel_below(a, 0.785, 1e-3, &format!("{solver:?}: rest at"));
    }
}

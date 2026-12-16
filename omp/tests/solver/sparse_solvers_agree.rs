//! Mirrors Chrono's btest_FEA_sparse_solver: an ANCF 3423 shell strip under gravity is integrated
//! with every available direct sparse solver (SparseLU, SparseQR, Pardiso MKL / Apple
//! Accelerate, MUMPS); all give the same response.

use crate::common::*;
use omp::model::LinearSolver;

#[test]
fn sparse_solvers_agree() {
    let mut results = vec![];
    for sol in [LinearSolver::SparseLU, LinearSolver::SparseQR, LinearSolver::PardisoMkl, LinearSolver::Mumps] {
        if !sol.available() {
            continue;
        }
        let mut bld = B::new("strip", "");
        let sh = bld.add(
            "fe_shell",
            "Strip",
            300.0,
            100.0,
            &[
                ("element", ch("ANCF shell 3423 (4-node)")),
                ("size", n(0.05)),
                ("min_size", n(0.05)),
                ("t", n(0.01)),
                ("E", n(2e8)),
                ("nu", n(0.3)),
                ("rho", n(500.0)),
            ],
        );
        bld.set_fe(
            sh,
            shell(
                vec![union(Shape::Rect { center: [0.5, 0.05], size: [1.0, 0.1], angle: 0.0 })],
                vec![
                    plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]),
                    plane_area("tip", [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                ],
            ),
        );
        bld.fix(sh, "root", 100.0, 100.0);
        let mut p = bld.p;
        p.study.t_end = 0.2;
        p.study.dt = 1e-3;
        p.study.out_dt = 0.01;
        p.study.integrator = Integrator::Hht;
        p.study.solver = Some(sol);
        let r = run(&p, 0);
        results.push((sol, channel(&r, "Strip", "tip mean displacement z")));
    }
    assert!(results.len() >= 2);
    let (_, base) = &results[0];
    assert!(base.last().unwrap().abs() > 1e-3, "the strip must deflect");
    for (sol, z) in &results[1..] {
        for (a, c) in z.iter().zip(base) {
            assert!((a - c).abs() < 1e-6 + 1e-5 * c.abs(), "{sol:?}: {a} vs {c}");
        }
    }
}

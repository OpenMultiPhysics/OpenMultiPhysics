//! A chain of five pendulum links falling from the horizontal: the joint reactions of the iterative
//! VI solvers agree with the direct solver (a warm start, or too few iterations, made them diverge).

use crate::common::*;
use omp::model::LinearSolver;

#[test]
fn vi_solver_joint_chain() {
    let mut bld = B::new("chain", "");
    let mut prev = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    for k in 0..5 {
        let x = 0.8 * k as f64;
        let link = bld.add(
            "body",
            &format!("Link{k}"),
            200.0,
            100.0 * k as f32,
            &[("density", n(1000.0)), ("pos", v3(x + 0.4, 0.0, 0.0)), ("rot", v3(0.0, 90.0, 0.0))],
        );
        bld.set_geom(link, box_asset(&format!("Link{k}"), [0.0; 3], [0.04, 0.04, 0.8], [0.0; 3]));
        let j = bld.add(
            "revolute",
            &format!("J{k}"),
            100.0,
            100.0 * k as f32,
            &[("pos", v3(x, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))],
        );
        bld.con(j, "A", link, "frame");
        bld.con(j, "B", prev, "frame");
        prev = link;
    }
    let mut p = bld.p;
    p.study.t_end = 0.5;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.01;
    p.study.solver = Some(LinearSolver::SparseQR);
    let reference = channel(&run(&p, 0), "J0", "reaction |F|");
    for solver in [LinearSolver::Psor, LinearSolver::BarzilaiBorwein, LinearSolver::Apgd, LinearSolver::Admm] {
        p.study.solver = Some(solver);
        let f = channel(&run(&p, 0), "J0", "reaction |F|");
        for (a, b) in f.iter().zip(&reference).skip(1) {
            assert_rel_below(*a, *b, 1e-2, &format!("{solver:?}"));
        }
    }
}

//! Direct linear solver swap on a hanging spring chain: ten springs of 5000 N/m in series (an FE line part) carry a
//! 5 kg mass. SparseQR, SparseLU and, where compiled in, the Pardiso and MUMPS solvers must give the same motion, and
//! it must be the closed-form motion.
//!
//! Reference: the chain has the stiffness `k = 5000 / 10 = 500 N/m`, so the mass released at the unstretched length
//! oscillates about the static sag `m g / k = 5 * 9.81 / 500 = 0.0981 m` with the period `2 pi sqrt(m / k) = 0.6283 s`
//! and swings down to twice the sag, 0.1962 m. The nodes of a massless chain are spread linearly, so the mean nodal
//! displacement `part mean displacement z` is half the end displacement: its minimum is `-0.0981 m`. The light
//! damping of the springs (2 N.s/m each) only lowers the first peak: measured -0.0970 m (1.1 % below the closed form),
//! so the check is that the minimum lies between -0.0981 (1 + 1e-3) and -0.0981 * 0.975.
//! The solvers solve the same linear system with different factorizations, so the whole history agrees to rounding
//! of the factorization: measured differences between SparseQR and SparseLU are 1.5e-15 m; the check is 1e-6 m (1e-5 of the amplitude), which
//! also leaves room for the Pardiso and MUMPS factorizations.
//! A solver that silently drops the singular lateral rows of the chain (the chain has no stiffness sideways) would
//! return a zero or a wrong motion and fail the closed form. Run time: under 1 s.

use crate::common::*;
use omp::model::LinearSolver;

#[test]
fn direct_solvers_give_the_same_spring_chain_motion() {
    let sag = 5.0 * 9.81 / 500.0;
    let mut base: Option<(LinearSolver, Vec<f64>)> = None;
    for solver in [LinearSolver::SparseQR, LinearSolver::SparseLU, LinearSolver::PardisoMkl, LinearSolver::Mumps] {
        if !solver.available() {
            continue;
        }
        let mut p = demo_id("spring_chain");
        p.study.solver = Some(solver);
        p.study.solver_qr = solver == LinearSolver::SparseQR;
        let r = run(&p, 0);
        let u = channel(&r, "Chain", "part mean displacement z");
        let u_min = u.iter().cloned().fold(f64::MAX, f64::min);
        assert!(
            u_min < -0.975 * sag && u_min > -sag * (1.0 + 1e-3),
            "{solver:?}: first peak of the mean displacement {u_min:.5} m vs -{sag:.5} m (damping may lower it by up to 2.5 %)"
        );
        // period of the motion: the mean displacement returns to the unstretched length about every 0.628 s
        let t_peak = r.time[u.iter().position(|v| *v == u_min).unwrap()];
        let half = std::f64::consts::PI * (5.0_f64 / 500.0).sqrt();
        assert!((t_peak - half).abs() < 0.02, "{solver:?}: first peak at {t_peak:.4} s vs half period {half:.4} s");
        match &base {
            None => base = Some((solver, u)),
            Some((s0, u0)) => {
                assert_eq!(u.len(), u0.len(), "{solver:?}: sample count differs from {s0:?}");
                let worst = u.iter().zip(u0).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
                assert!(worst < 1e-6, "{solver:?} differs from {s0:?} by {worst:.3e} m");
            }
        }
    }
    assert!(base.is_some());
}

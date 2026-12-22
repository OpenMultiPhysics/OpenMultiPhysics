//! SIMP 2D/3D continuum topology optimization: adjoint sensitivity vs centered finite differences,
//! MBB compliance reduction, and volume fraction conservation.

use crate::common::measure;
use omp::pde::topopt::{
    TopOptFilter, TopOptProblem, TopOptSolver, TopOptUpdater, eval_compliance_and_sensitivity, solve_topopt,
};

#[test]
fn simp_adjoint_sensitivity_matches_centered_fd_2d_and_3d() {
    // 2D Q4 check
    let p2 = TopOptProblem::mbb_beam_2d(8, 4, 0.5, 1.5);
    let x2: Vec<f64> = (0..p2.n_elems()).map(|i| 0.35 + 0.4 * ((i * 7 % 11) as f64) / 11.0).collect();
    let (_, dc2) = eval_compliance_and_sensitivity(&p2, &x2).expect("2d sensitivity");
    let eps = 1e-6;
    for idx in [0, p2.n_elems() / 2, p2.n_elems() - 1] {
        let mut xp = x2.clone();
        let mut xm = x2.clone();
        xp[idx] += eps;
        xm[idx] -= eps;
        let (cp, _) = eval_compliance_and_sensitivity(&p2, &xp).unwrap();
        let (cm, _) = eval_compliance_and_sensitivity(&p2, &xm).unwrap();
        let fd = (cp - cm) / (2.0 * eps);
        let rel = (dc2[idx] - fd).abs() / fd.abs().max(1e-12);
        assert!(rel < 1e-5, "2D adjoint vs FD mismatch at {idx}: adj={}, fd={fd}, rel={rel}", dc2[idx]);
    }

    // 3D H8 check
    let p3 = TopOptProblem::cantilever_3d(4, 3, 2, 0.4, 1.5);
    let x3 = vec![0.45; p3.n_elems()];
    let (_, dc3) = eval_compliance_and_sensitivity(&p3, &x3).expect("3d sensitivity");
    for idx in [0, p3.n_elems() - 1] {
        let mut xp = x3.clone();
        let mut xm = x3.clone();
        xp[idx] += eps;
        xm[idx] -= eps;
        let (cp, _) = eval_compliance_and_sensitivity(&p3, &xp).unwrap();
        let (cm, _) = eval_compliance_and_sensitivity(&p3, &xm).unwrap();
        let fd = (cp - cm) / (2.0 * eps);
        let rel = (dc3[idx] - fd).abs() / fd.abs().max(1e-12);
        assert!(rel < 1e-5, "3D adjoint vs FD mismatch at {idx}: adj={}, fd={fd}, rel={rel}", dc3[idx]);
    }
}

#[test]
fn simp_mbb_compliance_reduction_and_volume_constraint() {
    let mut prob = TopOptProblem::mbb_beam_2d(30, 10, 0.5, 1.5);
    prob.max_iter = 45;
    prob.filter = TopOptFilter::ConeSensitivity;
    prob.updater = TopOptUpdater::Oc;
    prob.solver = TopOptSolver::SparseCholesky;
    let res = solve_topopt(&prob).expect("solve MBB OC");

    let reduction = 1.0 - res.compliance / res.initial_compliance;
    // Independent consistency checks of the final design (no stored reference value is used):
    //  - work identity: compliance = F . U for the stored load vector and displacement field (linear elasticity with
    //    K symmetric, so c = F^T K^-1 F = F . U); both come from one solve, so they agree to the linear-solver
    //    tolerance (1e-6 relative is far above Cholesky rounding),
    //  - stiffness bound: removing material cannot make the structure stiffer than the fully solid design, so
    //    c_final > c(x = 1) (monotonic SIMP stiffness, E_min > 0).
    let work: f64 = prob.loads.iter().zip(&res.displacements).map(|(f, u)| f * u).sum();
    measure("mbb_work_identity_rel", (work - res.compliance).abs() / res.compliance, 0.0);
    assert!(
        (work - res.compliance).abs() <= 1e-9 * res.compliance,
        "MBB compliance {} differs from F.U = {work}",
        res.compliance
    );
    let (c_solid, _) = eval_compliance_and_sensitivity(&prob, &vec![1.0; prob.n_elems()]).expect("solid compliance");
    measure("mbb_final_over_solid_compliance", res.compliance / c_solid, f64::NAN);
    measure("mbb_reduction", reduction, 0.65);
    assert!(
        res.compliance > c_solid,
        "optimised compliance {} must exceed the fully solid design's {c_solid}",
        res.compliance
    );
    // Observed reduction 76.9 % (final / solid compliance 1.85); the bound 65 % keeps the check at the converged design.
    assert!(
        reduction > 0.65,
        "expected >65% compliance reduction on MBB beam, got {:.1}% ({} -> {})",
        reduction * 100.0,
        res.initial_compliance,
        res.compliance
    );
    assert!(
        (res.volume_fraction - prob.vol_frac).abs() < 5e-3,
        "volume constraint drift: {} vs {}",
        res.volume_fraction,
        prob.vol_frac
    );

    // Also verify density-filtered MMA + CG path on 2D cantilever
    let mut cprob = TopOptProblem::cantilever_2d(20, 10, 0.45, 1.5);
    cprob.max_iter = 35;
    cprob.filter = TopOptFilter::ConeDensity;
    cprob.updater = TopOptUpdater::Mma;
    cprob.solver = TopOptSolver::CgJacobi;
    let cres = solve_topopt(&cprob).expect("solve cantilever MMA");
    assert!(cres.compliance < 0.60 * cres.initial_compliance);
    assert!((cres.volume_fraction - cprob.vol_frac).abs() < 1e-2);
}

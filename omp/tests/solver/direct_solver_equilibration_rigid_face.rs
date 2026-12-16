//! The direct solver (Chrono SparseQR / SparseLU choices, both served by the equilibrating `OmpDirectCore` of the bridge)
//! solves a system with a rigid FE face: the cantilever of the example `fea_rbe3_cantilever` with its distributing coupling
//! replaced by a rigid one (`fe_rbe2`). The rigid constraints give the saddle-point matrix [H Cq^T; Cq 0] a row scaling
//! that the plain equilibration handles badly (stiffness 1e11 against unit constraint rows); the solve has to retry with
//! the saddle-point prescaling instead of reporting a singular system.
//!
//! Checks, for both solver choices:
//!  * the run has no error and the log never says "singular" (the LDL^T / QR fallback of the core is not needed);
//!  * the tip deflection equals that of the RBE3 variant of the same model within 1e-4 (a slender cantilever does not feel
//!    the rigid face: RBE2 and RBE3 differ by 1e-5, see rbe2_cantilever_rigid_end), and the Timoshenko beam
//!    delta = P L^3/(3EI) + P L/(kappa G A) = 3.054 mm within 6 % (Hexa 8 mesh, see solid_cantilever_tip_load);
//!  * statics: the reaction of the coupling carries the load, |Fz| = 1 kN within 1e-3 (the reference body weighs 0.01 kg).
//! Observed: tip -2.93878 mm (RBE2) and -2.93881 mm (RBE3), reaction 999.99 N.

use crate::common::*;
use omp::model::LinearSolver;

fn cantilever(rigid: bool, solver: LinearSolver) -> CaseResult {
    let mut p = demo_id("fea_rbe3_cantilever");
    if rigid {
        for c in p.components.iter_mut().filter(|c| c.kind == "fe_rbe3") {
            c.kind = "fe_rbe2".into();
        }
    }
    p.study.solver = Some(solver);
    // the component keeps its name "RBE3" after the kind swap
    run(&p, 0)
}

#[test]
fn direct_solver_equilibration_rigid_face() {
    let (l, h, e, nu, p) = (1.0f64, 0.05f64, 2.1e11f64, 0.3f64, 1e3f64);
    let g = e / (2.0 * (1.0 + nu));
    let timoshenko = p * l.powi(3) / (3.0 * e * h.powi(4) / 12.0) + p * l / (5.0 / 6.0 * g * h * h);
    for solver in [LinearSolver::SparseQR, LinearSolver::SparseLU] {
        let rbe3 = cantilever(false, solver);
        let rbe2 = cantilever(true, solver);
        // the 'settings:' line names the solver, and the name of SparseLU says that singular systems go to the QR path
        let log =
            rbe2.log.iter().filter(|l| !l.contains("settings:")).cloned().collect::<Vec<_>>().join("\n").to_lowercase();
        assert!(!log.contains("singular"), "{solver:?}: the solver reported a singular system:\n{log}");
        let (z2, z3) = (last(&rbe2, "Bar", "tip mean displacement z"), last(&rbe3, "Bar", "tip mean displacement z"));
        assert!(rel(z2, z3) < 1e-4, "{solver:?}: RBE2 tip {z2} m vs RBE3 {z3} m");
        assert!(rel(-z2, timoshenko) < 0.06, "{solver:?}: RBE2 tip {} m vs Timoshenko {timoshenko} m", -z2);
        let fz = last(&rbe2, "RBE3", "reaction Fz");
        assert!(rel(fz.abs(), p) < 1e-3, "{solver:?}: coupling reaction {fz} N vs load {p} N");
    }
}

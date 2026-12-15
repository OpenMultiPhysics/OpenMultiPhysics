#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = super::fea_contacts::build();
    b.name = "FEA contacts (NSC)".into();
    b.description = "The FEA contact scene with non-smooth contact (ChSystemNSC) solved by ChSolverADMM, which handles both the complementarity contacts and the stiffness of the finite elements (after demo_FEA_contacts_NSC). Check: the block falls 0.15 m (impact at sqrt(2 h / g) = 0.175 s with 1.72 m/s) onto the cube and rests on it, a mean displacement of -0.15 m (run: -0.148 m); the cube stays at z = 0.0500 m (run: 0.04999 m).".into();
    let s = &mut b.study;
    s.contact_method = omp_core::model::ContactMethod::Nsc;
    s.solver = Some(omp_core::model::LinearSolver::Admm);
    s.dt = 2e-3;
    s.t_end = 0.4;
    b
}

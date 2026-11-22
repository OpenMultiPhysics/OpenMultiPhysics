#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = super::fea_contacts::build();
    b.name = "FEA contacts (NSC)".into();
    b.description = "The FEA contact scene with non-smooth contact (ChSystemNSC) solved by ChSolverADMM, which handles both the complementarity contacts and the stiffness of the finite elements (after demo_FEA_contacts_NSC).".into();
    let s = &mut b.study;
    s.contact_method = crate::model::ContactMethod::Nsc;
    s.solver = Some(crate::model::LinearSolver::Admm);
    s.dt = 2e-3;
    s.t_end = 0.4;
    b
}

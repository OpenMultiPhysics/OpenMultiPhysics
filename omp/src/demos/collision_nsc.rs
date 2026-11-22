#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = super::bouncing_balls::build();
    b.name = "Bouncing balls (NSC contact)".into();
    b.description = "The bouncing-ball scene with non-smooth complementarity contact (ChSystemNSC, ChSolverPSOR, after demo_MBS_collisionNSC): impacts are instantaneous with the given restitution and exact Coulomb friction, so a much larger time step is possible than with smooth contact.".into();
    let s = &mut b.study;
    s.contact_method = crate::model::ContactMethod::Nsc;
    s.solver = Some(crate::model::LinearSolver::Psor);
    s.dt = 2e-3;
    b
}

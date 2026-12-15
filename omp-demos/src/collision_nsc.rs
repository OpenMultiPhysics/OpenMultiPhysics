#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = super::bouncing_balls::build();
    b.name = "Bouncing balls (NSC contact)".into();
    b.description = "The bouncing-ball scene with non-smooth complementarity contact (ChSystemNSC, ChSolverPSOR, after demo_MBS_collisionNSC): impacts are instantaneous with the given restitution and exact Coulomb friction, so a much larger time step is possible than with smooth contact. Check: the spheres fall 0.9 m (centre from 1.0 m to the contact height 0.1 m) and first touch at sqrt(2 * 0.9 / g) = 0.428 s (run: 0.428 s); with the floor restitution 1 they rebound to r + e^2 h0 = 0.676 m (Rubber, e = 0.8), 0.136 m (Clay, e = 0.2) and 0.424 m (Spinning, e = 0.6) (run: 0.679, 0.142 and 0.429 m, 0.4 to 4 % higher because of the 2 ms step).".into();
    let s = &mut b.study;
    s.contact_method = omp_core::model::ContactMethod::Nsc;
    s.solver = Some(omp_core::model::LinearSolver::Psor);
    s.dt = 2e-3;
    b
}

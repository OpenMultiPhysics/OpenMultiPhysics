#![allow(unused_imports)]
use super::*;
use omp_core::model::{ContactModel, FnSpec, Integrator, LinearSolver, Project, StudyKind, Value};

/// The same three balls with the linear Hooke contact model, stiff contact and Newmark with a direct solver.
pub fn build() -> Project {
    let mut p = super::bouncing_balls::build();
    p.name = "Drop and rebound - Hooke contact, stiff contact and Newmark".into();
    p.description = "Three frictionless spheres (r = 0.1 m, 4.19 kg) are released at rest 0.051 m above a floor with restitution coefficients 1.0, 0.9 and 0.8. The Hooke model is a linear spring-dashpot, so a contact is a damped linear oscillator and its rebound speed is e times the impact speed: a ball climbs back to e^2 h = 51.0 / 41.3 / 32.6 mm, a height ratio of 1.00 / 0.81 / 0.64 (run: 1.014 / 0.811 / 0.637). The contact is integrated implicitly: 'Stiff contact' adds the contact stiffness and damping to the Jacobian of the Newton iteration of the second-order Newmark rule (dt = 0.25 ms, sparse LU), so no tiny explicit step is needed. Newmark has no numerical damping, which is why the e = 1 ball gains 1.4 % in height instead of keeping it exactly; HHT (alpha = -0.2) is the damped choice.".into();
    let h0 = 0.051;
    for (name, x, e) in [("Rubber", -1.0, 1.0), ("Clay", 0.0, 0.9), ("Spinning", 1.0, 0.8)] {
        if let Some(c) = p.components.iter_mut().find(|c| c.name == name) {
            c.params.insert("pos".into(), v3(x, 0.0, 0.1 + h0));
            c.params.insert("vel".into(), v3(0.0, 0.0, 0.0));
            c.params.insert("angvel".into(), v3(0.0, 0.0, 0.0));
            c.params.insert("friction".into(), n(0.0));
            c.params.insert("restitution".into(), n(e));
        }
    }
    let s = &mut p.study;
    s.t_end = 1.2;
    s.dt = 2.5e-4;
    s.out_dt = 2e-3;
    s.contact_model = ContactModel::Hooke;
    s.integrator = Integrator::Newmark;
    s.solver = Some(LinearSolver::SparseLU);
    s.stiff_contact = true;
    p
}

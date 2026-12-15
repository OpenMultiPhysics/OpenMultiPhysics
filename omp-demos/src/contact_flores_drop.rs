#![allow(unused_imports)]
use super::*;
use omp_core::model::{ContactModel, FnSpec, Integrator, Project, StudyKind, Value};

/// Three frictionless balls dropped from 51 mm with restitution 1.0, 0.9 and 0.8 under the Flores contact model.
pub fn build() -> Project {
    let mut p = super::bouncing_balls::build();
    p.name = "Drop and rebound - Flores contact model".into();
    p.description = "Three frictionless spheres (r = 0.1 m, 4.19 kg) are released at rest 0.051 m above a floor and rebound with the restitution coefficients 1.0, 0.9 and 0.8 under the Flores model of the smooth-contact solver: a Hertz spring with a hysteresis damping factor chi = 8 (1 - e) / (5 e v0) set from the coefficient of restitution e and a characteristic impact velocity v0 = 1 m/s. The drop height gives an impact speed sqrt(2 g h) = 1.00 m/s, so the model is used at its design speed. Check: the rebound speed would be e v, so a ball climbs back to e^2 h = 51.0 / 41.3 / 32.6 mm, a height ratio of 1.00 / 0.81 / 0.64 (run: 1.000 / 0.780 / 0.590, which is 2 % and 4 % low in rebound speed: the Flores factor is derived for e close to 1). The floor has restitution 1, so each pair takes the ball's value. Reference: Flores, Machado, Silva and Martins, 'On the continuous contact force models for soft materials in multibody dynamics', Multibody System Dynamics 25, 2011.".into();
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
    s.dt = 1e-4;
    s.out_dt = 2e-3;
    s.contact_model = ContactModel::Flores;
    s.integrator = Integrator::EulerImplicitLinearized;
    p
}

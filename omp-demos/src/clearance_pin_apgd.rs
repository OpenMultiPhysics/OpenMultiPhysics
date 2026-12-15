#![allow(unused_imports)]
use super::*;
use omp_core::model::{ContactMethod, FnSpec, Integrator, LinearSolver, Project, StudyKind, Value};

/// A rod hanging on a pin that is loose in its hole (clearance joint), with non-smooth contact and the APGD solver.
pub fn build() -> Project {
    let mut b = B::new(
        "Clearance joint - pin dropping in a loose hole (NSC contact, APGD)",
        "A 1 kg, 1 m rod hangs from a pin of diameter 20 mm that is placed in the middle of a hole with 2 mm radial clearance (Clearance Joint, pin axis along y; friction 0.1, restitution 0.2) and is released from the centred position under gravity. The pin falls through the clearance, lands on the bottom of the hole and rests there with the rod's centre of mass lowered by the clearance. Check: the fall takes sqrt(2 c / g) = 20 ms and ends at z = -0.5 - c = -0.502 m (run: -0.5020 m within 0.03 s), the joint's relative displacement along the contact direction is the clearance, 2.00 mm (run: 2.000 mm), and at rest the joint carries the weight m g = 9.81 N (run: 9.81 N) after the impact peak (run: 44 N). The one-sided contact needs a complementarity solver: non-smooth contact (ChSystemNSC) with the APGD variational-inequality solver and the linearized Euler rule, dt = 0.5 ms.",
    );
    let rod = b.add(
        "body",
        "Rod",
        300.0,
        120.0,
        &[("mass_mode", ch("Given mass and inertia")), ("mass", n(1.0)), ("inertia", v3(1.0 / 12.0, 0.0005, 1.0 / 12.0)), ("pos", v3(0.0, 0.0, -0.5))],
    );
    b.set_geom(rod, box_asset("Rod", [0.0; 3], [0.04, 0.04, 1.0], [0.0; 3]));
    let hole = b.add(
        "clearance_joint",
        "Hole",
        560.0,
        120.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0)), ("clearance", n(0.002)), ("diameter", n(0.02)), ("friction", n(0.1)), ("restitution", n(0.2))],
    );
    b.con(hole, "A", rod, "frame");
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 5e-4;
    s.out_dt = 5e-3;
    s.solver = Some(LinearSolver::Apgd);
    s.contact_method = ContactMethod::Nsc;
    b.p
}

#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// The journal-bearing rotor with the finite-length film: the Reynolds equation solved by finite differences.
pub fn build() -> Project {
    let mut p = super::bearing_journal_rotor::build();
    p.name = "Rotor in finite-length journal bearings (Reynolds finite differences)".into();
    p.description = "The 200 kg rigid rotor of the short-bearing example (3000 rpm, D = 50 mm, L = 25 mm, c = 50 um, oil 0.01 Pa s, each bearing carries W = m g / 2 = 981 N), but the film force comes from a finite-difference solution of the Reynolds equation on a 36 x 8 (circumferential x axial) grid, so the circumferential flow that Ocvirk's short-bearing theory neglects is kept (L / D = 0.5 is the limit of that theory). Checks: the film force balances the load, F = 981 N (run: 981.0 N), and the minimum film is h_min = c (1 - eps) (run: eps = 0.728, h_min = 13.6 um, attitude angle 39.0 deg). For comparison, Ocvirk's formula gives eps = 0.673, h_min = 16.4 um and 40.8 deg for the same rotor: it overstates the load capacity at L / D = 0.5, so the finite-length bearing runs more eccentric. Friction torque 0.236 N m and power loss 74.1 W per bearing (run), against 0.219 N m and 68.9 W of the short-bearing film. The rotor settles on the film in 0.1 s. Reference: Pinkus and Sternlicht, Theory of Hydrodynamic Lubrication, 1961.".into();
    for c in p.components.iter_mut().filter(|c| c.kind == "bearing_journal") {
        c.params.insert("film".into(), ch("Finite length (Reynolds, finite differences)"));
        c.params.insert("n_theta".into(), i(36));
        c.params.insert("n_z".into(), i(8));
    }
    let s = &mut p.study;
    s.t_end = 0.15;
    s.dt = 5e-4;
    s.out_dt = 2e-3;
    s.max_iters = 20;
    p
}

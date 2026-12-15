#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// The undamped oscillator of the leapfrog example integrated with the explicit semi-implicit (symplectic) Euler rule.
pub fn build() -> Project {
    let mut p = super::mbs_leapfrog_oscillator::build();
    p.name = "Semi-implicit Euler oscillator - bounded energy error".into();
    p.description = "An undamped 1-DOF oscillator (m = 1 kg point mass released from rest at x0 = 0.1 m, k = 100 N/m, c = 0, no gravity) integrated with the explicit semi-implicit (symplectic) Euler rule, dt = 1 ms, t_end = 2 s. Analytic checks: omega_0 = sqrt(k / m) = 10 rad/s, period T = 2 pi sqrt(m / k) = 0.628319 s (run: 0.628316 s) and total energy E0 = k x0^2 / 2 = 0.500 J. The symplectic rule conserves a shadow energy: the total energy only oscillates, by +-omega_0 dt / 2 = 0.5 % around E0 (run: 0.4975 to 0.5025 J) without drift, while the explicit Euler II rule, the non-symplectic alternative of the Run Setup, multiplies the energy by (1 + (omega_0 dt)^2) every step, (1 + 1e-4)^2000 = 1.221 after 2 s (run with Euler explicit II: 0.611 J, amplitude 0.1099 m).".into();
    p.study.integrator = Integrator::EulerSemiImplicit;
    p
}

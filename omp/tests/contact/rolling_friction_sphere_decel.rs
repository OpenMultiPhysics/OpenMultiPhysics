//! Rolling friction of a contact material (SMC and NSC): a solid sphere (radius R, mass m,
//! I = 2/5 * m * R^2) rolls without slipping on a floor against rolling resistance torque
//! T = mu_r * N (N = m * g) and decelerates uniformly at |a| = (5/7) * mu_r * g / R.
//!
//! Data: R = 0.1 m, mu_r = 0.005 m, v0 = 1 m/s -> |a| = 0.3504 m/s^2, t_stop = 2.854 s, s = 1.427 m.
//! Tolerances: deceleration and stopping distance within 3 %, final speed < 0.01 m/s.

use crate::common::rolling_sphere::check;
use omp::model::ContactMethod;

#[test]
fn rolling_friction_sphere_decel_smc() {
    check(ContactMethod::Smc);
}

#[test]
fn rolling_friction_sphere_decel_nsc() {
    check(ContactMethod::Nsc);
}

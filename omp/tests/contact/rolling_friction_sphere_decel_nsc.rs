//! Rolling friction of a contact material: a solid sphere (radius R, mass m, I = 2/5·m·R²) that rolls without slipping
//! on a floor and meets a rolling resistance torque T = μ_r·N (μ_r: rolling friction coefficient, a length in m;
//! N = m·g the normal force) decelerates uniformly.
//!
//! Derivation. Rolling without slipping: v = ω·R. With the friction force f at the contact point (positive along the
//! direction of motion), the translation gives m·dv/dt = f, and the torque about the center, with ω positive for
//! rolling forward, gives I·dω/dt = −f·R − T. Using dω/dt = a/R and f = m·a:
//!     a·(I/R + m·R) = −T   →   a = −T·R / (I + m·R²) = −μ_r·m·g·R / (7/5·m·R²) = −(5/7)·μ_r·g / R.
//! The sphere stops after t = v0 / |a| = 7·R·v0 / (5·μ_r·g) and the distance s = v0² / (2·|a|) = 7·R·v0² / (10·μ_r·g).
//! The friction force needed, f = m·|a| = (5/7)·μ_r·m·g / R, stays below the Coulomb limit μ·m·g (here 0.1 · 0.5), so
//! the contact keeps rolling. Without rolling friction the sphere would keep rolling at v0 (4 m in the 4 s run).
//!
//! Data: R = 0.1 m, μ_r = 0.005 m, v0 = 1 m/s → |a| = 0.3504 m/s², t_stop = 2.854 s, s = 1.427 m. Both contact
//! surfaces (sphere and floor) carry μ_r: a contact pair uses the smaller coefficient of its two surfaces.
//!
//! Tolerances: the deceleration from the velocity slope between 0.3 s and 2.5 s (before it stops) and the stopping
//! distance 3 % (time-stepping error of the rolling friction cone ≈ v·dt, solver tolerance); the final speed below
//! 0.01 m/s.
//!
//! The NSC case uses the rolling friction cone constraint of Chrono's ChContactNSCrolling with the PSOR solver (which
//! overestimated the resistance, growing with the iteration count, until the solver applied the change that the
//! rolling cone projection makes to the normal multiplier). The SMC case is `rolling_friction_sphere_decel_smc`.

use crate::common::rolling_sphere::check;
use omp::model::ContactMethod;

#[test]
fn rolling_friction_sphere_decel_nsc() {
    check(ContactMethod::Nsc);
}

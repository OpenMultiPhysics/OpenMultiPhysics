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
//! rolling cone projection makes to the normal multiplier). The SMC case uses the rolling / spinning resistance torque
//! of Chrono's default SMC force model (which ignored the two coefficients before).

mod common;
use common::*;
use omp::model::{ContactMethod, LinearSolver};

const R: f64 = 0.1;
const MU_R: f64 = 0.005;
const V0: f64 = 1.0;
const G: f64 = 9.81;

fn model(method: ContactMethod) -> Project {
    let mut bld = B::new("rolling_resistance", "");
    bld.add("floor", "Floor", 0.0, 0.0, &[("size", n(20.0)), ("friction", n(0.5)), ("restitution", n(0.0)), ("young", n(1e8)), ("rolling_friction", n(MU_R))]);
    bld.add(
        "body",
        "Ball",
        200.0,
        0.0,
        &[
            ("shape", ch("Sphere")),
            ("radius", n(R)),
            ("density", n(1000.0)),
            ("pos", v3(0.0, 0.0, R)),
            // rolling forward along +x: ω_y = v / R
            ("vel", v3(V0, 0.0, 0.0)),
            ("angvel", v3(0.0, V0 / R, 0.0)),
            ("collide", b(true)),
            ("friction", n(0.5)),
            ("restitution", n(0.0)),
            ("young", n(1e8)),
            ("rolling_friction", n(MU_R)),
        ],
    );
    let mut p = bld.p;
    p.study.gravity = [0.0, 0.0, -G];
    p.study.contact_method = method;
    if method == ContactMethod::Nsc {
        p.study.solver = Some(LinearSolver::Psor);
    }
    p.study.t_end = 4.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.01;
    p
}

fn check(method: ContactMethod) {
    let r = run(&model(method), 0);
    let vx = channel(&r, "Ball", "velocity x");
    let x = channel(&r, "Ball", "position x");
    let at = |t: f64| r.time.iter().position(|v| *v >= t - 1e-9).unwrap();
    let a_exact = 5.0 / 7.0 * MU_R * G / R;
    let s_exact = V0 * V0 / (2.0 * a_exact);
    let (i0, i1) = (at(0.3), at(2.5));
    let a = (vx[i0] - vx[i1]) / (r.time[i1] - r.time[i0]);
    assert!(rel(a, a_exact) < 0.03, "{method:?}: deceleration {a} m/s² vs 5/7·μ_r·g/R = {a_exact}");
    let s = *x.last().unwrap() - x[0];
    assert!(rel(s, s_exact) < 0.03, "{method:?}: stopping distance {s} m vs 7·R·v0²/(10·μ_r·g) = {s_exact}");
    let v_end = vx.last().unwrap().abs();
    assert!(v_end < 0.01, "{method:?}: the sphere still moves at {v_end} m/s after {} s (stops at {:.2} s)", r.time.last().unwrap(), V0 / a_exact);
}

#[test]
fn rolling_friction_sphere_decel_nsc() {
    check(ContactMethod::Nsc);
}

#[test]
fn rolling_friction_sphere_decel_smc() {
    check(ContactMethod::Smc);
}

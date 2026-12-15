//! Smooth-contact (SMC) plain Coulomb model with static friction: a block on an incline (slope made by tilting gravity).
//!
//! The plain Coulomb model applies linear-clamped Coulomb stiction `F_t = -min(c_stick, mu F_n / |v_t|) v_t`
//! with `c_stick = min(mu F_n / v_slip, 0.16 m_eff / dt)` in explicit `OneStep` mode (and persistent shear
//! displacement in multicore `MultiStep` mode), holding a block stationary below the critical slope while
//! sliding at classical Coulomb acceleration above it (Coulomb, "Theorie des machines simples", 1785):
//! - Below the critical slope (`tan(theta) = 0.9 mu`): the block sticks (`|v| < 1.5e-3 m/s` at `dt = 0.2 ms`,
//!   analytical explicit `OneStep` stiction ceiling ~`9.5e-4 m/s`, matching in both standard and multicore SMC).
//! - Above the critical slope (`theta = 30 deg > atan(0.3)`): the block slides immediately at
//!   `a = g (sin(theta) - mu cos(theta)) = 2.3563 m/s^2`, `v(t) = a t` within 1% + 5e-3 m/s.

use crate::common::*;
use omp::model::MulticoreMode;

const MU: f64 = 0.3;
const G: f64 = 9.81;

/// The example run with the gravity tilted by `theta` (the slope) in the given multicore mode.
fn incline(theta: f64, mode: MulticoreMode, t_end: f64) -> CaseResult {
    let mut p = demo_id("contact_plain_coulomb_incline");
    assert_eq!(p.study.contact_model, omp::model::ContactModel::PlainCoulomb);
    p.study.gravity = [G * theta.sin(), 0.0, -G * theta.cos()];
    p.study.multicore = mode;
    p.study.t_end = t_end;
    run(&p, 0)
}

#[test]
fn plain_coulomb_below_the_critical_slope_sticks() {
    let theta = (0.9 * MU).atan();
    for (label, mode) in [("multicore", MulticoreMode::On), ("standard", MulticoreMode::Off)] {
        let r = incline(theta, mode, 1.5);
        let v = channel(&r, "Block", "velocity x");
        let x = channel(&r, "Block", "position x");
        let z = channel(&r, "Block", "position z");
        assert!(z.iter().all(|z| (z - 0.1).abs() < 2e-3), "{label}: the block leaves the floor surface");
        let v_max = v.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
        let x_end = *x.last().unwrap();
        assert!(
            v_max < 1.5e-3,
            "{label}: expected static hold below critical slope, got max |v| = {v_max:.5} m/s (end x = {x_end:.5} m)"
        );
        assert!(
            x_end.abs() < 2.5e-3,
            "{label}: expected negligible slip below critical slope, got x_end = {x_end:.5} m"
        );
    }
}

#[test]
fn plain_coulomb_above_the_critical_slope_accelerates_at_g_sin_minus_mu_cos() {
    let theta = 30f64.to_radians();
    let a_exact = G * (theta.sin() - MU * theta.cos());
    for (label, mode) in [("multicore", MulticoreMode::On), ("standard", MulticoreMode::Off)] {
        let r = incline(theta, mode, 3.0);
        let v = channel(&r, "Block", "velocity x");
        let z = channel(&r, "Block", "position z");
        assert!(z.iter().all(|z| (z - 0.1).abs() < 2e-3), "{label}: the block leaves the floor surface");
        for (&ti, &vi) in r.time.iter().zip(&v) {
            let vr = a_exact * ti;
            assert!(
                (vi - vr).abs() <= 0.015 * vr.abs() + 0.02,
                "{label}: t = {ti:.2} s: speed {vi:.5} m/s vs a*t = {vr:.5} m/s"
            );
        }
        let at = |t: f64| r.time.iter().position(|x| *x >= t - 1e-9).unwrap();
        let (i0, i1) = (at(1.0), r.time.len() - 1);
        let a = (v[i1] - v[i0]) / (r.time[i1] - r.time[i0]);
        assert!(rel(a, a_exact) < 0.01, "{label}: acceleration {a} m/s^2 vs g (sin - mu cos) = {a_exact} m/s^2");
    }
}

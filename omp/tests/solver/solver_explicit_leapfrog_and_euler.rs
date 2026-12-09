//! Explicit multibody timesteppers (`Integrator::Leapfrog`, `Integrator::EulerExplicitII`,
//! `Integrator::EulerSemiImplicit`) on an undamped 1-DOF harmonic oscillator.
//!
//! # Reference
//! Mass $m = 1.0\text{ kg}$ on a linear spring $k = 100.0\text{ N/m}$ ($c = 0$, $g = 0$),
//! released from rest at $x_0 = 0.1\text{ m}$:
//! - Exact angular frequency $\omega_0 = \sqrt{k/m} = 10.0\text{ rad/s}$
//! - Exact period $T = 2\pi\sqrt{m/k} = 0.6283185307\text{ s}$
//! - Exact conserved total mechanical energy $E_0 = \tfrac{1}{2} k x_0^2 = 0.5\text{ J}$
//!
//! Over $t_{\text{end}} = 2.5\text{ s}$ ($\approx 3.98$ full periods) at $\Delta t = 5\times 10^{-4}\text{ s}$
//! ($\omega_0 \Delta t = 0.005$):
//! 1. **Leapfrog (Velocity Verlet)**: 2nd-order symplectic. Theoretical phase error
//!    $(\omega_0\Delta t)^2/24 \approx 10^{-6}$, bounded energy oscillation $\sim (\omega_0\Delta t)^2/4 \approx 6\times 10^{-6}$.
//!    Checked against $T$ within `0.1%` and max $|E(t) - E_0|/E_0 < 0.5\%$.
//! 2. **EulerSemiImplicit (Symplectic Euler)** vs **EulerExplicitII (Forward Euler)**:
//!    - Both reproduce $T$ within `1%` (phase errors $O((\omega_0\Delta t)^2) \sim 10^{-5}$).
//!    - Symplectic Euler preserves a shadow Hamiltonian with zero secular drift: bounded energy
//!      oscillation $\le \omega_0\Delta t / 2 = 0.25\%$ (`< 0.5%`).
//!    - Forward Euler amplifies energy every step by $1 + (\omega_0\Delta t)^2$, growing to
//!      $E(t_{\text{end}})/E_0 \approx \exp(N (\omega_0\Delta t)^2) \approx e^{0.125} \approx 1.133$
//!      ($\sim 13.3\%$ drift), so semi-implicit Euler preserves energy by $> 10\times$ better.

use crate::common::*;
use std::f64::consts::PI;

const MASS: f64 = 1.0;
const STIFFNESS: f64 = 100.0;
const X0: f64 = 0.1;

/// Undamped 1-DOF mass-spring oscillator with the requested explicit integrator.
fn oscillator_project(integrator: Integrator, dt: f64, t_end: f64) -> Project {
    let mut proj = Project::default();
    proj.name = format!("Harmonic oscillator ({integrator:?})");
    proj.study.kind = StudyKind::Transient;
    proj.study.integrator = integrator;
    proj.study.gravity = [0.0, 0.0, 0.0];
    proj.study.t_end = t_end;
    proj.study.dt = dt;
    proj.study.out_dt = 2e-3;

    let g = proj.add("ground", [0.0, 0.0]);
    if let Some(c) = proj.comp_mut(g) {
        c.name = "Ground".into();
    }
    let m = proj.add("body", [320.0, 0.0]);
    if let Some(c) = proj.comp_mut(m) {
        c.name = "Mass".into();
        c.params.insert("mass_mode".into(), Value::Choice("Point mass".into()));
        c.params.insert("mass".into(), Value::Num(MASS));
        c.params.insert("pos".into(), Value::Vec3([X0, 0.0, 0.0]));
    }
    let sp = proj.add("tsda", [160.0, 0.0]);
    if let Some(c) = proj.comp_mut(sp) {
        c.name = "Spring".into();
        c.params.insert("k".into(), Value::Num(STIFFNESS));
        c.params.insert("c".into(), Value::Num(0.0));
        c.params.insert("l0".into(), Value::Num(0.0));
        c.params.insert("pa".into(), Value::Vec3([0.0, 0.0, 0.0]));
        c.params.insert("pb".into(), Value::Vec3([X0, 0.0, 0.0]));
    }
    proj.connect((g, "frame"), (sp, "A"));
    proj.connect((m, "frame"), (sp, "B"));
    proj
}

/// Computes `(measured_period, max_relative_energy_drift)` for an oscillator run.
fn measure_period_and_energy_drift(r: &CaseResult) -> (f64, f64) {
    let x = channel(r, "Mass", "position x");
    let vx = channel(r, "Mass", "velocity x");
    let t_meas = period(&r.time, &x, 0.0);
    let e0 = 0.5 * STIFFNESS * X0 * X0;
    let max_drift = x
        .iter()
        .zip(&vx)
        .map(|(&xi, &vi)| {
            let e = 0.5 * MASS * vi * vi + 0.5 * STIFFNESS * xi * xi;
            (e - e0).abs() / e0
        })
        .fold(0.0_f64, f64::max);
    (t_meas, max_drift)
}

#[test]
fn leapfrog_symplectic_energy_and_period() {
    let t_exact = 2.0 * PI * (MASS / STIFFNESS).sqrt();
    let proj = oscillator_project(Integrator::Leapfrog, 5e-4, 2.5);
    let r = run(&proj, 0);
    let (t_meas, max_drift) = measure_period_and_energy_drift(&r);

    assert!(
        rel(t_meas, t_exact) < 1e-3,
        "Leapfrog period: measured {t_meas:.6} s vs exact {t_exact:.6} s (rel err {:.4}%)",
        100.0 * rel(t_meas, t_exact)
    );
    assert!(
        max_drift < 5e-3,
        "Leapfrog max mechanical energy drift over 3.98 periods: {:.4}% (limit 0.5%)",
        100.0 * max_drift
    );
}

#[test]
fn euler_explicit_ii_and_semi_implicit_oscillator() {
    let t_exact = 2.0 * PI * (MASS / STIFFNESS).sqrt();
    let dt = 5e-4;
    let t_end = 2.5;

    let r_exp = run(&oscillator_project(Integrator::EulerExplicitII, dt, t_end), 0);
    let (t_exp, drift_exp) = measure_period_and_energy_drift(&r_exp);

    let r_semi = run(&oscillator_project(Integrator::EulerSemiImplicit, dt, t_end), 0);
    let (t_semi, drift_semi) = measure_period_and_energy_drift(&r_semi);

    assert!(
        rel(t_exp, t_exact) < 0.01,
        "EulerExplicitII period: measured {t_exp:.6} s vs exact {t_exact:.6} s (rel err {:.4}%)",
        100.0 * rel(t_exp, t_exact)
    );
    assert!(
        rel(t_semi, t_exact) < 0.01,
        "EulerSemiImplicit period: measured {t_semi:.6} s vs exact {t_exact:.6} s (rel err {:.4}%)",
        100.0 * rel(t_semi, t_exact)
    );

    // Symplectic Euler bounds energy oscillation to <= omega*dt/2 = 0.25% (< 0.5%), whereas
    // explicit Euler II exhibits secular exponential energy growth (~13.3% over 5000 steps).
    assert!(
        drift_semi < 5e-3,
        "EulerSemiImplicit max energy drift: {:.4}% (limit 0.5%)",
        100.0 * drift_semi
    );
    assert!(
        drift_semi * 10.0 < drift_exp,
        "expected EulerSemiImplicit energy drift ({:.4}%) to be >10x smaller than EulerExplicitII ({:.4}%)",
        100.0 * drift_semi,
        100.0 * drift_exp
    );
}

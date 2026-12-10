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
//! ($\omega_0 \Delta t = 0.005$), measuring zero crossings about the exact equilibrium $x_{\text{eq}} = 0$:
//! 1. **Leapfrog (Velocity Verlet)**: 2nd-order symplectic. Theoretical phase error
//!    $(\omega_0\Delta t)^2/24 \approx 1.04\times 10^{-6}$ (checked $< 5\times 10^{-5}$), bounded
//!    energy oscillation $(\omega_0\Delta t)^2/4 \approx 6.25\times 10^{-6}$ (checked $< 10^{-4}$,
//!    strictly separating it from 1st-order `EulerSemiImplicit`'s $\sim 2.5\times 10^{-3}$ energy
//!    oscillation). Halving $\Delta t$ from $10^{-3}\text{ s}$ to $5\times 10^{-4}\text{ s}$ reduces
//!    both trajectory error and energy oscillation by $4\times$ (checked $> 3.2\times$).
//! 2. **EulerSemiImplicit (Symplectic Euler)** vs **EulerExplicitII (Forward Euler)**:
//!    - Both reproduce $T$ within $2\times 10^{-4}$ (theoretical errors $1.04\times 10^{-6}$ and
//!      $8.33\times 10^{-6}$ respectively).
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

/// Period from linear interpolation of zero crossings about the exact equilibrium `x_eq = 0.0`.
fn zero_crossing_period(time: &[f64], x: &[f64]) -> f64 {
    let cross: Vec<f64> = time
        .iter()
        .copied()
        .zip(x.iter().copied())
        .collect::<Vec<_>>()
        .windows(2)
        .filter(|w| w[0].1 * w[1].1 < 0.0)
        .map(|w| w[0].0 + (w[1].0 - w[0].0) * (-w[0].1) / (w[1].1 - w[0].1))
        .collect();
    assert!(cross.len() >= 4, "too few zero crossings ({})", cross.len());
    2.0 * (cross[cross.len() - 1] - cross[0]) / (cross.len() - 1) as f64
}

/// Computes `(measured_period, max_relative_energy_drift, max_position_error)` for an oscillator run.
fn measure_period_energy_and_pos_err(r: &CaseResult) -> (f64, f64, f64) {
    let x = channel(r, "Mass", "position x");
    let vx = channel(r, "Mass", "velocity x");
    let t_meas = zero_crossing_period(&r.time, &x);
    let e0 = 0.5 * STIFFNESS * X0 * X0;
    let omega0 = (STIFFNESS / MASS).sqrt();
    let max_drift = x
        .iter()
        .zip(&vx)
        .map(|(&xi, &vi)| {
            let e = 0.5 * MASS * vi * vi + 0.5 * STIFFNESS * xi * xi;
            (e - e0).abs() / e0
        })
        .fold(0.0_f64, f64::max);
    let max_pos_err = r
        .time
        .iter()
        .zip(&x)
        .map(|(&ti, &xi)| (xi - X0 * (omega0 * ti).cos()).abs())
        .fold(0.0_f64, f64::max);
    (t_meas, max_drift, max_pos_err)
}

#[test]
fn leapfrog_symplectic_energy_and_period() {
    let t_exact = 2.0 * PI * (MASS / STIFFNESS).sqrt();
    let r_fine = run(&oscillator_project(Integrator::Leapfrog, 5e-4, 2.5), 0);
    let (t_meas, max_drift, err_fine) = measure_period_energy_and_pos_err(&r_fine);

    assert!(
        rel(t_meas, t_exact) < 5e-5,
        "Leapfrog period: measured {t_meas:.8} s vs exact {t_exact:.8} s (rel err {:.3e})",
        rel(t_meas, t_exact)
    );
    assert!(
        max_drift < 1e-4,
        "Leapfrog max mechanical energy drift over 3.98 periods: {:.3e} (limit 1e-4)",
        max_drift
    );

    // 2-step order-of-accuracy check (dt = 1e-3 s vs dt/2 = 5e-4 s): 2nd-order Leapfrog scales as O(dt^2) -> 4x.
    let r_coarse = run(&oscillator_project(Integrator::Leapfrog, 1e-3, 2.5), 0);
    let (_, drift_coarse, err_coarse) = measure_period_energy_and_pos_err(&r_coarse);
    let pos_ratio = err_coarse / err_fine.max(1e-15);
    let drift_ratio = drift_coarse / max_drift.max(1e-15);
    assert!(
        pos_ratio > 3.2,
        "Leapfrog 2nd-order trajectory error ratio err(dt)/err(dt/2) = {pos_ratio:.3} (expected ~4.0, > 3.2; coarse={err_coarse:.3e}, fine={err_fine:.3e})"
    );
    assert!(
        drift_ratio > 3.2,
        "Leapfrog 2nd-order energy drift ratio drift(dt)/drift(dt/2) = {drift_ratio:.3} (expected ~4.0, > 3.2; coarse={drift_coarse:.3e}, fine={max_drift:.3e})"
    );
}

#[test]
fn euler_explicit_ii_and_semi_implicit_oscillator() {
    let t_exact = 2.0 * PI * (MASS / STIFFNESS).sqrt();
    let dt = 5e-4;
    let t_end = 2.5;

    let r_exp = run(&oscillator_project(Integrator::EulerExplicitII, dt, t_end), 0);
    let (t_exp, drift_exp, _) = measure_period_energy_and_pos_err(&r_exp);

    let r_semi = run(&oscillator_project(Integrator::EulerSemiImplicit, dt, t_end), 0);
    let (t_semi, drift_semi, _) = measure_period_energy_and_pos_err(&r_semi);

    assert!(
        rel(t_exp, t_exact) < 2e-4,
        "EulerExplicitII period: measured {t_exp:.8} s vs exact {t_exact:.8} s (rel err {:.3e})",
        rel(t_exp, t_exact)
    );
    assert!(
        rel(t_semi, t_exact) < 2e-4,
        "EulerSemiImplicit period: measured {t_semi:.8} s vs exact {t_exact:.8} s (rel err {:.3e})",
        rel(t_semi, t_exact)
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

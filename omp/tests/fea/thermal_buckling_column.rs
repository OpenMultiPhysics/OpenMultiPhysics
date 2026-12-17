//! Thermal buckling of an axially restrained elastic column (Timoshenko & Gere, *Theory of Elastic
//! Stability*, §2.1).
//!
//! An initially stress-free column of length $L$, cross-sectional area $A$, second moment of area
//! $I$, elastic modulus $E$, and thermal expansion coefficient $\alpha$ has both ends prevented
//! from translating axially. A uniform temperature rise $\Delta T$ generates a compressive axial
//! force $P(\Delta T) = E A \alpha \Delta T$. Linear buckling occurs when $P(\Delta T)$ reaches
//! the Euler critical load $P_{\text{cr}} = \pi^2 E I / (K L)^2$, independent of $E$:
//! $$\Delta T_{\text{cr}} = \frac{\pi^2 I}{A (K L)^2 \alpha}.$$
//!
//! For a rectangular cross-section of depth $h$ with slenderness ratio $h / L = 0.01$
//! ($I / A = h^2 / 12$) and $\alpha = 12 \times 10^{-6}\,\text{K}^{-1}$:
//! - Pinned-pinned ($K = 1$):
//!   $\Delta T_{\text{cr}} = \frac{\pi^2 (0.01)^2}{12 \times 12 \times 10^{-6}} = 6.85389\,\text{K}$.
//! - Clamped-clamped ($K = 1/2$):
//!   $\Delta T_{\text{cr}} = 4 \times 6.85389 = 27.41557\,\text{K}$.
//!
//! Target tolerance: 1 %.
//!
//! **Current solver gap**: Neither Chrono `StudyKind::Buckling` nor the pure-Rust continuum
//! buckling solver `omp::topopt::eval_buckling_unstructured` currently supports thermal-strain
//! preload stress $\boldsymbol{\sigma}_0 = \mathbf{D}(\boldsymbol{\varepsilon}(\mathbf{u}) -
//! \alpha \Delta T\,\mathbf{I})$:
//! 1. `fe_line` beams have no thermal expansion coefficient $\alpha$ and cannot connect to
//!    `temperature_bc`.
//! 2. Multiphysics thermo-elastic `fe_solid` parts are rejected by `DoStaticLinear()` inside
//!    `omp_buckling_solve` and do not contribute a geometric stiffness matrix to
//!    `ChBucklingAnalysis`.
//! 3. `eval_buckling_unstructured` constructs the geometric stiffness $\mathbf{K}_G$ purely from
//!    the mechanical displacement strain $\mathbf{D}\boldsymbol{\varepsilon}(\mathbf{u})$ without
//!    subtracting the thermal eigenstrain $\mathbf{D}\boldsymbol{\varepsilon}_{\text{th}}$.
//!
//! Both tests are therefore marked `#[ignore]` until thermal-preload buckling is implemented,
//! rather than substituting a mechanical end force $P = E A \alpha \Delta T$.

use std::f64::consts::PI;

const H_OVER_L: f64 = 0.01;
const ALPHA: f64 = 12.0e-6;

/// Exact critical temperature rise [K] for an axially restrained rectangular column with
/// effective-length factor `k_eff` (`1.0` for pinned-pinned, `0.5` for clamped-clamped).
fn delta_t_cr_exact(k_eff: f64) -> f64 {
    let i_over_a_l2 = (H_OVER_L * H_OVER_L) / 12.0;
    PI * PI * i_over_a_l2 / (k_eff * k_eff * ALPHA)
}

#[test]
#[ignore = "blocked: neither Chrono StudyKind::Buckling (fe_line lacks alpha; thermo-elastic fe_solid is rejected by DoStaticLinear and has no geometric stiffness) nor eval_buckling_unstructured (build_unit_geom_stiffness omits thermal eigenstrain -D*eps_th) supports thermal-preload buckling"]
fn thermal_buckling_column_pinned_pinned() {
    let dt_cr = delta_t_cr_exact(1.0); // 6.85389 K
    assert!((dt_cr - 6.853891945200942).abs() < 1e-9);
    unimplemented!(
        "thermal buckling pinned-pinned target Delta T_cr = {dt_cr:.4} K (1 % tol) requires thermal-preload geometric stiffness"
    );
}

#[test]
#[ignore = "blocked: neither Chrono StudyKind::Buckling nor eval_buckling_unstructured supports thermal-preload geometric stiffness"]
fn thermal_buckling_column_clamped_clamped() {
    let dt_cr = delta_t_cr_exact(0.5); // 27.41557 K
    assert!((dt_cr - 27.415567780803768).abs() < 1e-9);
    unimplemented!(
        "thermal buckling clamped-clamped target Delta T_cr = {dt_cr:.4} K (1 % tol) requires thermal-preload geometric stiffness"
    );
}

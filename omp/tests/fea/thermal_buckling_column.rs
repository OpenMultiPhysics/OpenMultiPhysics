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
//! Both cases are verified against two solvers:
//! 1. The 1D Vlasov-Wagner beam buckling solver (`Sim::buckling_solve_vlasov`) with thermal preload
//!    $P_{\text{th}} = E A \alpha \Delta T$.
//! 2. The 2D continuum quadratic `Tri6` plane-stress thermal-preload buckling solver
//!    (`omp::topopt::eval_thermal_buckling_unstructured`) with $\boldsymbol{\sigma}_0 =
//!    \mathbf{D}(\mathbf{B}\mathbf{u} - \alpha \Delta T\,\mathbf{I})$ (using $\nu = 0$ so axial
//!    restraint produces exact uniaxial stress without Poisson end-clamping artifacts).

use crate::common::*;
use omp::fe::{ElemShape, Mesh};
use omp::pde::solid::mat::PlaneKind;
use omp::topopt::{
    BucklingAggregation, SolidFemWorkspace, SolidSolverCache, SolidSolverOptions, StiffnessInterpolation,
    eval_thermal_buckling_unstructured,
};
use std::f64::consts::PI;

const L_COL: f64 = 1.0;
const H_OVER_L: f64 = 0.01;
const B_COL: f64 = 0.01;
const E_COL: f64 = 200.0e9;
const NU_COL: f64 = 0.3;
const ALPHA: f64 = 12.0e-6;

/// Exact critical temperature rise [K] for an axially restrained rectangular column with
/// effective-length factor `k_eff` (`1.0` for pinned-pinned, `0.5` for clamped-clamped).
fn delta_t_cr_exact(k_eff: f64) -> f64 {
    let i_over_a_l2 = (H_OVER_L * H_OVER_L) / 12.0;
    PI * PI * i_over_a_l2 / (k_eff * k_eff * ALPHA)
}

fn build_column_tri6(nx: usize, ny: usize) -> Mesh {
    let h = H_OVER_L * L_COL;
    let nid = |ix: usize, iy: usize| (ix * (ny + 1) + iy) as u32;
    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
    for ix in 0..=nx {
        let x = L_COL * ix as f64 / nx as f64;
        for iy in 0..=ny {
            let y = -0.5 * h + h * iy as f64 / ny as f64;
            nodes.push([x, y, 0.0]);
        }
    }
    let mut elems = Vec::with_capacity(2 * nx * ny);
    for ex in 0..nx {
        for ey in 0..ny {
            elems.push(vec![nid(ex, ey), nid(ex + 1, ey), nid(ex + 1, ey + 1)]);
            elems.push(vec![nid(ex, ey), nid(ex + 1, ey + 1), nid(ex, ey + 1)]);
        }
    }
    let mut mesh =
        Mesh { nodes, elems, shape: ElemShape::Tri3, elem_region: vec![0; 2 * nx * ny], ..Default::default() };
    mesh.to_quadratic(ElemShape::Tri6, &|_| None);
    mesh.finalize();
    mesh
}

fn solve_vlasov_dt_cr(bc_kind: i32) -> f64 {
    let h = H_OVER_L * L_COL;
    let a = B_COL * h;
    let iyy = B_COL * h.powi(3) / 12.0;
    let izz = h * B_COL.powi(3) / 12.0;
    let j_tors = 0.1406 * h.powi(4);
    let g = E_COL / (2.0 * (1.0 + NU_COL));
    let mut sim = omp::chrono::Sim::new(false).expect("create Sim for Vlasov thermal buckling");
    let lf = sim
        .buckling_solve_vlasov([L_COL, E_COL, g, a, iyy, izz, j_tors, 0.0, 0.0], Some([0.0, 0.0, ALPHA, 1.0]), bc_kind, 32, 0.0, 2)
        .expect("buckling_solve_vlasov thermal");
    lf[0]
}

fn solve_tri6_dt_cr(clamped: bool) -> f64 {
    let mesh = build_column_tri6(60, 2);
    let ws = SolidFemWorkspace::new(&mesh, 0.0, PlaneKind::Stress, B_COL, 1.0).expect("Tri6 column workspace");
    let mut fixed = Vec::new();
    for (ni, p) in mesh.nodes.iter().enumerate() {
        let at_end = p[0].abs() < 1e-12 || (p[0] - L_COL).abs() < 1e-12;
        let at_mid = p[1].abs() < 1e-12;
        if clamped {
            if at_end {
                fixed.push((2 * ni, 0.0));
                if at_mid {
                    fixed.push((2 * ni + 1, 0.0));
                }
            }
        } else if at_end && at_mid {
            fixed.push((2 * ni, 0.0));
            fixed.push((2 * ni + 1, 0.0));
        }
    }
    let rho_phys = vec![1.0; ws.n_elems];
    let nodal_dt = vec![1.0; ws.n_nodes];
    let interp = StiffnessInterpolation::Simp { p: 1.0, e0: E_COL, e_min: 1.0 };
    let mut cache = SolidSolverCache::default();
    let res = eval_thermal_buckling_unstructured(
        &ws,
        &rho_phys,
        interp,
        None,
        &nodal_dt,
        ALPHA,
        None,
        &fixed,
        None,
        2,
        BucklingAggregation::MinMode,
        &SolidSolverOptions::default(),
        &mut cache,
    )
    .expect("eval_thermal_buckling_unstructured");
    res.load_factors[0]
}

#[test]
fn thermal_buckling_column_pinned_pinned() {
    let dt_cr = delta_t_cr_exact(1.0); // 6.85389 K
    assert!((dt_cr - 6.853891945200942).abs() < 1e-9);

    let dt_vlasov = solve_vlasov_dt_cr(0);
    let dt_tri6 = solve_tri6_dt_cr(false);
    println!(
        "Thermal buckling pinned-pinned: exact={dt_cr:.5} K, Vlasov={dt_vlasov:.5} K ({:.3}%), Tri6={dt_tri6:.5} K ({:.3}%)",
        rel(dt_vlasov, dt_cr) * 100.0,
        rel(dt_tri6, dt_cr) * 100.0
    );
    assert!(rel(dt_vlasov, dt_cr) < 0.005, "Vlasov pinned-pinned {dt_vlasov:.5} K vs {dt_cr:.5} K");
    assert!(rel(dt_tri6, dt_cr) < 0.01, "Tri6 pinned-pinned {dt_tri6:.5} K vs {dt_cr:.5} K");
}

#[test]
fn thermal_buckling_column_clamped_clamped() {
    let dt_cr = delta_t_cr_exact(0.5); // 27.41557 K
    assert!((dt_cr - 27.415567780803768).abs() < 1e-9);

    let dt_vlasov = solve_vlasov_dt_cr(1);
    let dt_tri6 = solve_tri6_dt_cr(true);
    println!(
        "Thermal buckling clamped-clamped: exact={dt_cr:.5} K, Vlasov={dt_vlasov:.5} K ({:.3}%), Tri6={dt_tri6:.5} K ({:.3}%)",
        rel(dt_vlasov, dt_cr) * 100.0,
        rel(dt_tri6, dt_cr) * 100.0
    );
    assert!(rel(dt_vlasov, dt_cr) < 0.005, "Vlasov clamped-clamped {dt_vlasov:.5} K vs {dt_cr:.5} K");
    assert!(rel(dt_tri6, dt_cr) < 0.01, "Tri6 clamped-clamped {dt_tri6:.5} K vs {dt_cr:.5} K");
}

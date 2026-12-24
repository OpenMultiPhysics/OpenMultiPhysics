//! Mixed Poisson problem with Raviart–Thomas RT0 fluxes and piecewise-constant potentials on the unit
//! square: σ = −∇u, ∇·σ = f, u = 0 on the boundary, u = sin(πx) sin(πy), f = 2π² u.
//!
//! Expected (Brezzi & Fortin 1991, §IV.1; prototype of the same discretization in parentheses):
//! * ‖u − u_h‖ = O(h) (0.995 → 0.999) and ‖σ − σ_h‖ = O(h) (1.002 → 1.000): rates between n = 16
//!   and 32 within 0.1 of 1;
//! * superconvergence at the centroids, O(h²) (1.981 → 1.995): rate within 0.15 of 2;
//! * local conservation: the net outflow of every cell equals ∫_T f evaluated with the same rule as the
//!   load, to 1e-10 of the largest cell source.

use crate::common::assert_abs_below;
use omp::pde::mesh::SimplexMesh;
use omp::pde::mixed::{cell_outflow, mixed_errors, solve_mixed_poisson};
use omp::pde::quad;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::weakform::{At, Coef};
use std::f64::consts::PI;

fn run(n: usize) -> (f64, f64, f64) {
    let m = SimplexMesh::rectangle(0.0, 0.0, 1.0, 1.0, n, n).unwrap();
    let sp = Space::new(&m, SpaceKind::Rt0);
    let f = Coef::field(|a: &At| 2.0 * PI * PI * (PI * a.x[0]).sin() * (PI * a.x[1]).sin());
    let bcs: Vec<(u32, Coef<f64>)> = (0..4).map(|t| (t, Coef::constant(0.0))).collect();
    let sol = solve_mixed_poisson(&m, &sp, &Coef::constant(1.0), &f, &bcs).unwrap();
    // local conservation with the load rule (degree 2)
    let out = cell_outflow(&m, &sp, &sol);
    let rule = quad::triangle(2);
    let mut worst = 0.0f64;
    let mut big = 0.0f64;
    for c in 0..m.n_cells() {
        let p = m.cell_points(c);
        let meas = m.measure(c);
        let mut s = 0.0;
        for (xi, w) in rule.pts.iter().zip(&rule.w) {
            let l = [1.0 - xi[0] - xi[1], xi[0], xi[1]];
            let x = [0, 1, 2].map(|i| l[0] * p[0][i] + l[1] * p[1][i] + l[2] * p[2][i]);
            s += w * 2.0 * meas * f.at(&At { x, region: 0, t: 0.0 });
        }
        worst = worst.max((out[c] - s).abs());
        big = big.max(s.abs());
    }
    assert!(worst < 1e-10 * big, "cell balance error {worst} (largest source {big})");
    mixed_errors(&m, &sp, &sol, &|x| (PI * x[0]).sin() * (PI * x[1]).sin(), &|x| {
        [-PI * (PI * x[0]).cos() * (PI * x[1]).sin(), -PI * (PI * x[0]).sin() * (PI * x[1]).cos(), 0.0]
    })
}

#[test]
fn pde_fe_rt0_mixed_poisson() {
    let (u16, s16, c16) = run(16);
    let (u32_, s32, c32) = run(32);
    let (ru, rs, rc) = ((u16 / u32_).log2(), (s16 / s32).log2(), (c16 / c32).log2());
    println!(
        "u {u16:.3e} → {u32_:.3e} ({ru:.3}), σ {s16:.3e} → {s32:.3e} ({rs:.3}), centroid {c16:.3e} → {c32:.3e} ({rc:.3})"
    );
    assert_abs_below(ru, 1.0, 0.1, "u rate");
    assert_abs_below(rs, 1.0, 0.1, "σ rate");
    assert_abs_below(rc, 2.0, 0.15, "centroid rate");
}

//! Coaxial annulus, r_i = 0.5 ≤ r ≤ r_o = 1, −∇²V = 0, V = 1 inside and 0 outside: the exact
//! potential is V = ln(r_o/r)/ln(r_o/r_i) and the inward flux through the inner circle (the charge per
//! unit length for ε = 1) is Q = 2π/ln(r_o/r_i) = 9.0647 (Jackson 1999, §1.13).
//!
//! Tri3 (P1, straight edges) against Tri6 (P2, mid-side nodes on the circles, isoparametric) on the
//! same structured polar meshes (nr rings × 4 nr sectors):
//! * L2 rates between nr = 8 and 16: P1 2 ± 0.15, P2 3 ± 0.15 (prototype 1.998 and 2.998);
//! * at nr = 8 the P2 error is at least 30 times smaller than the P1 error (prototype: 82×);
//! * the residual-recovered charge (`boundary_inflow`) is within 1e-5 of 2π/ln 2 for P2 at
//!   nr = 16 (prototype: 4e-6 at nr = 10) and within 1 % for P1; inner and outer charges cancel to
//!   round-off (no source).

use crate::common::assert_abs_below;
use omp::pde::assembly::{assemble_scalar, boundary_inflow, errors};
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::weakform::{Bc, Coef, ScalarPde};

fn solve(nr: usize, p2: bool) -> (f64, f64, f64) {
    let mut m = SimplexMesh::annulus(0.0, 0.0, 0.5, 1.0, nr, 4 * nr).unwrap();
    if !p2 {
        m.set_edge_mid(|_, _, m0| m0);
    }
    assert_eq!(m.curved, p2);
    let sp = Space::new(&m, if p2 { SpaceKind::P2 } else { SpaceKind::P1 });
    let pde = ScalarPde::<f64>::poisson(Coef::constant(1.0), Coef::constant(0.0))
        .with_bc(0, Bc::Dirichlet(Coef::constant(1.0)))
        .with_bc(1, Bc::Dirichlet(Coef::constant(0.0)));
    let sys = assemble_scalar(&m, &sp, &pde, 0.0, false).unwrap();
    let u = sys.solve().unwrap();
    let ex = |x: [f64; 3]| (1.0 / (x[0] * x[0] + x[1] * x[1]).sqrt()).ln() / 2f64.ln();
    let (e0, _) = errors(&m, &sp, &u, &ex, None, 8);
    let fl = boundary_inflow(&m, &sp, &sys, &u, None);
    (e0, fl[0], fl[1])
}

#[test]
fn pde_fe_tri6_vs_tri3_coax() {
    let q_exact = 2.0 * std::f64::consts::PI / 2f64.ln();
    let (p1a, q1, q1o) = solve(8, false);
    let (p1b, _, _) = solve(16, false);
    let (p2a, _, _) = solve(8, true);
    let (p2b, q2, q2o) = solve(16, true);
    let r1 = (p1a / p1b).log2();
    let r2 = (p2a / p2b).log2();
    println!(
        "P1 {p1a:.3e} → {p1b:.3e} rate {r1:.3}; P2 {p2a:.3e} → {p2b:.3e} rate {r2:.3}; Q P1 {q1:.6} P2 {q2:.8} exact {q_exact:.8}"
    );
    assert_abs_below(r1, 2.0, 0.15, "P1 rate");
    assert_abs_below(r2, 3.0, 0.15, "P2 rate");
    assert!(p2a * 30.0 < p1a, "P2 {p2a} not 30× better than P1 {p1a}");
    assert!(((q2 - q_exact) / q_exact).abs() < 1e-5, "P2 charge {q2}");
    assert!(((q1 - q_exact) / q_exact).abs() < 1e-2, "P1 charge {q1}");
    assert!((q2 + q2o).abs() < 1e-9 * q_exact && (q1 + q1o).abs() < 1e-9 * q_exact, "charges do not cancel");
}

//! Tetrahedral Lagrange elements: −Δu = 3π² u on the unit cube with u = sin(πx) sin(πy) sin(πz) and
//! u = 0 on the boundary (manufactured solution), Kuhn meshes of n³ cubes × 6 tetrahedra.
//!
//! Expected L2 rates (Ciarlet 1978): Tet4 (P1) 2, Tet10 (P2) 3. Checked between n = 8 and 16 (P1,
//! 4913 DOFs at n = 16) and n = 4 and 8 (P2, 4913 DOFs at n = 8): P1 rate within 0.15 of 2, P2 rate
//! within 0.25 of 3 (n = 4 is close to pre-asymptotic for P2 in 3D), and the P2 error at n = 8 below
//! the P1 error at n = 16 (same DOF count).

use crate::common::assert_abs_below;
use omp::pde::assembly::{assemble_scalar, errors};
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::weakform::{At, Bc, Coef, ScalarPde};
use std::f64::consts::PI;

fn solve(n: usize, kind: SpaceKind) -> f64 {
    let m = SimplexMesh::brick([0.0; 3], [1.0; 3], [n, n, n]).unwrap();
    let sp = Space::new(&m, kind);
    let f = Coef::field(|a: &At| 3.0 * PI * PI * (PI * a.x[0]).sin() * (PI * a.x[1]).sin() * (PI * a.x[2]).sin());
    let mut pde = ScalarPde::<f64>::poisson(Coef::constant(1.0), f);
    for tag in 0..6 {
        pde = pde.with_bc(tag, Bc::Dirichlet(Coef::constant(0.0)));
    }
    let sys = assemble_scalar(&m, &sp, &pde, 0.0, false).unwrap();
    let u = sys.solve().unwrap();
    errors(&m, &sp, &u, &|x| (PI * x[0]).sin() * (PI * x[1]).sin() * (PI * x[2]).sin(), None, 6).0
}

#[test]
fn pde_fe_tet_p1_p2_convergence() {
    let (a1, b1) = (solve(8, SpaceKind::P1), solve(16, SpaceKind::P1));
    let (a2, b2) = (solve(4, SpaceKind::P2), solve(8, SpaceKind::P2));
    let (r1, r2) = ((a1 / b1).log2(), (a2 / b2).log2());
    println!("Tet4: {a1:.3e} → {b1:.3e} rate {r1:.3}; Tet10: {a2:.3e} → {b2:.3e} rate {r2:.3}");
    assert_abs_below(r1, 2.0, 0.15, "P1 rate");
    assert_abs_below(r2, 3.0, 0.25, "P2 rate");
    assert!(b2 < b1, "P2 at n = 8 ({b2}) not better than P1 at n = 16 ({b1})");
}

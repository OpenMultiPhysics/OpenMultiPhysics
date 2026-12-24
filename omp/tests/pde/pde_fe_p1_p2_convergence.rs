//! Method of manufactured solutions for −Δu = f on the unit square with u = 0 on the boundary,
//! u = sin(πx) sin(πy), f = 2π² u, on uniform meshes of n × n squares (alternating diagonals),
//! Lagrange P1 (Tri3) and P2 (Tri6).
//!
//! A priori estimates (Ciarlet 1978, Thm 3.2.2 / Brenner & Scott 2008, Thm 5.4.8): ‖u − u_h‖_L2 =
//! O(h^{p+1}) and |u − u_h|_H1 = O(h^p). Observed rates between n = 16 and 32 must be within 0.1 of
//! the design order (prototype: P1 1.997 / 0.998, P2 2.994 / 1.997), and the errors at n = 16 must
//! match the numpy prototype of the same discretization (P1: L2 4.823e-3, H1 2.052e-1; P2: L2
//! 8.122e-5, H1 8.051e-3) to 1 %.

use crate::common::assert_abs_below;
use omp::pde::assembly::{assemble_scalar, errors};
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::weakform::{At, Bc, Coef, ScalarPde};
use std::f64::consts::PI;

fn solve(n: usize, kind: SpaceKind) -> (f64, f64) {
    let m = SimplexMesh::rectangle(0.0, 0.0, 1.0, 1.0, n, n).unwrap();
    let sp = Space::new(&m, kind);
    let f = Coef::field(|a: &At| 2.0 * PI * PI * (PI * a.x[0]).sin() * (PI * a.x[1]).sin());
    let mut pde = ScalarPde::<f64>::poisson(Coef::constant(1.0), f);
    for tag in 0..4 {
        pde = pde.with_bc(tag, Bc::Dirichlet(Coef::constant(0.0)));
    }
    let sys = assemble_scalar(&m, &sp, &pde, 0.0, false).unwrap();
    let u = sys.solve().unwrap();
    let ex = |x: [f64; 3]| (PI * x[0]).sin() * (PI * x[1]).sin();
    let gx =
        |x: [f64; 3]| [PI * (PI * x[0]).cos() * (PI * x[1]).sin(), PI * (PI * x[0]).sin() * (PI * x[1]).cos(), 0.0];
    errors(&m, &sp, &u, &ex, Some(&gx as &dyn Fn([f64; 3]) -> [f64; 3]), 8)
}

#[test]
fn pde_fe_p1_p2_convergence() {
    for (kind, p, l2_16, h1_16) in [(SpaceKind::P1, 1.0, 4.823e-3, 2.052e-1), (SpaceKind::P2, 2.0, 8.122e-5, 8.051e-3)]
    {
        let (a0, a1) = solve(16, kind);
        let (b0, b1) = solve(32, kind);
        let r0 = (a0 / b0).log2();
        let r1 = (a1 / b1).log2();
        println!("{kind:?}: L2 {a0:.4e} → {b0:.4e} (rate {r0:.3}), H1 {a1:.4e} → {b1:.4e} (rate {r1:.3})");
        assert_abs_below(r0, p + 1.0, 0.1, &format!("{kind:?} L2 rate"));
        assert!((r1 - p).abs() < 0.1, "{kind:?} H1 rate {r1}");
        assert_abs_below(a0 / l2_16, 1.0, 0.01, &format!("{kind:?} L2 error {a0} vs prototype {l2_16}"));
        assert_abs_below(a1 / h1_16, 1.0, 0.01, &format!("{kind:?} H1 error {a1} vs prototype {h1_16}"));
    }
}

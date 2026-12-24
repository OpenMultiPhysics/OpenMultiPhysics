//! Robin boundary condition: the harmonic function u = eˣ cos y on the unit square, Dirichlet data on
//! the left, bottom and top sides and n·∇u + q u = q u_∞ on the right side x = 1 with q = 5 and
//! q u_∞ = (1 + q) e cos y (so that u is the exact solution).
//!
//! Expected: L2 error rates 2 (P1) and 3 (P2) (prototype on the same meshes: P1 2.031e-3 → 5.083e-4
//! → 1.271e-4, P2 3.419e-5 → 4.306e-6 → 5.407e-7 for n = 8, 16, 32). Checked: rates between n = 16
//! and 32 within 0.1 of the design order, and the n = 16 errors within 1 % of the prototype.

use crate::common::assert_abs_below;
use omp::pde::assembly::{assemble_scalar, errors};
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::weakform::{At, Bc, Coef, ScalarPde};

const Q: f64 = 5.0;

fn solve(n: usize, kind: SpaceKind) -> f64 {
    let m = SimplexMesh::rectangle(0.0, 0.0, 1.0, 1.0, n, n).unwrap();
    let sp = Space::new(&m, kind);
    let exact = |a: &At| a.x[0].exp() * a.x[1].cos();
    let mut pde = ScalarPde::<f64>::poisson(Coef::constant(1.0), Coef::constant(0.0));
    for tag in [0, 2, 3] {
        pde = pde.with_bc(tag, Bc::Dirichlet(Coef::field(exact)));
    }
    // right (tag 1): n·∇u = q (u_∞ − u) with u_∞ = (1 + q)/q · e cos y
    pde = pde.with_bc(
        1,
        Bc::Robin {
            q: Coef::constant(Q),
            u_inf: Coef::field(|a: &At| (1.0 + Q) / Q * std::f64::consts::E * a.x[1].cos()),
        },
    );
    let sys = assemble_scalar(&m, &sp, &pde, 0.0, false).unwrap();
    let u = sys.solve().unwrap();
    errors(&m, &sp, &u, &|x| x[0].exp() * x[1].cos(), None, 8).0
}

#[test]
fn pde_fe_robin_bc_convergence() {
    for (kind, p, e16) in [(SpaceKind::P1, 1.0, 5.083e-4), (SpaceKind::P2, 2.0, 4.306e-6)] {
        let a = solve(16, kind);
        let b = solve(32, kind);
        let r = (a / b).log2();
        println!("{kind:?}: {a:.4e} → {b:.4e}, rate {r:.3}");
        assert_abs_below(r, p + 1.0, 0.1, &format!("{kind:?} rate"));
        assert_abs_below(a / e16, 1.0, 0.01, &format!("{kind:?} error {a} vs prototype {e16}"));
    }
}

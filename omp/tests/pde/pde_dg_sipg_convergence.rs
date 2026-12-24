//! Discontinuous Galerkin on triangles: SIPG diffusion and upwind advection with broken P1 / P2 spaces converge in the
//! L² norm as h^(p+1) (adjoint-consistent SIPG, Arnold, Brezzi, Cockburn & Marini 2002, *SIAM J. Numer. Anal.*
//! 39:1749; upwind advection–diffusion with moderate Péclet number in the asymptotic range).
//!
//! Manufactured solution on the unit square (alternating-diagonal meshes of `SimplexMesh::rectangle`),
//!     u = sin(πx) sin(πy) + x y²,
//! weak Dirichlet data on all four sides, source from −∇·(c∇u) + β·∇u + a u = f.
//! Cases and numpy-prototype L² errors / rates (same discretization, η = 3):
//! * Poisson c = 1: P1 5.23e-2, 1.43e-2, 3.70e-3, 9.36e-4 (rates 1.87, 1.95, 1.98) for n = 4 … 32;
//!   P2 3.91e-3, 5.21e-4, 6.68e-5 (rates 2.91, 2.97) for n = 4 … 16;
//! * c = 0.01, β = (1, 0.5): P1 rates 1.98, 2.03, 2.01; P2 2.71, 3.03;
//! * c = 0.001, β = (1, 0.5), a = 1: P1 rates 1.90, 1.97, 1.99; P2 2.88, 2.82.
//! Bounds asserted: finest-pair observed rate ≥ p + 1 − 0.15 (diffusion-dominated: Poisson, c = 0.01), errors within 2 %
//! of the prototype for Poisson, and the Poisson matrix symmetric. The c = 0.001 case has a mesh Péclet number
//! h|β|/c = 14 … 70 on n = 4 … 16: it is advection-dominated and still pre-asymptotic on the finest P2 pair, where the
//! prototype itself shows 2.82 < 2.85 (the upwind-DG theory for that regime only guarantees h^(p + 1/2) in L²). The rate
//! there is therefore required to be ≥ p + 1 − 0.25 (P2: 2.75, i.e. the prototype's 2.82 with a margin for the solver),
//! far above the 2.5 of the regime's worst case.

use crate::common::assert_abs_below;
use omp::pde::dg::{SipgOptions, assemble_sipg, errors};
use omp::pde::mesh::SimplexMesh;
use omp::pde::weakform::{At, Bc, Coef, ScalarPde};
use std::f64::consts::PI;

fn exact(x: [f64; 3]) -> f64 {
    (PI * x[0]).sin() * (PI * x[1]).sin() + x[0] * x[1] * x[1]
}

fn problem(c: f64, beta: [f64; 2], a: f64) -> ScalarPde<f64> {
    let f = move |at: &At| {
        let (x, y) = (at.x[0], at.x[1]);
        let lap = -2.0 * PI * PI * (PI * x).sin() * (PI * y).sin() + 2.0 * x;
        let gx = PI * (PI * x).cos() * (PI * y).sin() + y * y;
        let gy = PI * (PI * x).sin() * (PI * y).cos() + 2.0 * x * y;
        -c * lap + beta[0] * gx + beta[1] * gy + a * exact(at.x)
    };
    let mut pde = ScalarPde::poisson(Coef::constant(c), Coef::field(f));
    pde.a = Coef::constant(a);
    if beta != [0.0, 0.0] {
        pde.beta = Some([Coef::constant(beta[0]), Coef::constant(beta[1]), Coef::constant(0.0)]);
    }
    for tag in 0..4 {
        pde = pde.with_bc(tag, Bc::Dirichlet(Coef::field(|at: &At| exact(at.x))));
    }
    pde
}

#[test]
fn pde_dg_sipg_convergence() {
    // (name, c, β, a, allowed shortfall of the finest-pair rate below p + 1)
    let cases: [(&str, f64, [f64; 2], f64, f64); 3] = [
        ("poisson", 1.0, [0.0, 0.0], 0.0, 0.15),
        ("adv-diff", 0.01, [1.0, 0.5], 0.0, 0.15),
        ("adv-diff-react", 1e-3, [1.0, 0.5], 1.0, 0.25),
    ];
    let proto_p1 = [5.2324e-2, 1.4310e-2, 3.6954e-3, 9.3570e-4];
    let proto_p2 = [3.9138e-3, 5.2112e-4, 6.6763e-5];
    for (name, c, beta, a, slack) in cases {
        let pde = problem(c, beta, a);
        for order in [1usize, 2] {
            let ns: &[usize] = if order == 1 { &[4, 8, 16, 32] } else { &[4, 8, 16] };
            let mut errs = Vec::new();
            for &n in ns {
                let mesh = SimplexMesh::rectangle(0.0, 0.0, 1.0, 1.0, n, n).unwrap();
                let sys = assemble_sipg(&mesh, &pde, &SipgOptions { order, eta: 3.0 }).unwrap();
                if name == "poisson" && n == 4 {
                    let at = sys.a.transpose();
                    let asym =
                        sys.a.add_scaled(1.0, &at, -1.0).unwrap().values().iter().fold(0.0f64, |m, v| m.max(v.abs()));
                    assert!(asym < 1e-12, "SIPG Poisson matrix not symmetric: {asym}");
                }
                let u = sys.solve().unwrap();
                let (e0, _) = errors(&mesh, order, &u, &exact, None, 2 * order + 4);
                errs.push(e0);
            }
            let rates: Vec<f64> = errs.windows(2).map(|w| (w[0] / w[1]).log2()).collect();
            println!("{name} P{order}: L2 errors {errs:?}, rates {rates:?}");
            let last = *rates.last().unwrap();
            assert!(
                last >= order as f64 + 1.0 - slack,
                "{name} P{order}: rate {last} below {}",
                order as f64 + 1.0 - slack
            );
            if name == "poisson" {
                let proto: &[f64] = if order == 1 { &proto_p1 } else { &proto_p2 };
                for (e, p) in errs.iter().zip(proto) {
                    assert_abs_below(e / p, 1.0, 0.02, &format!("P{order}: error {e} vs prototype {p}"));
                }
            }
        }
    }
}

//! Forward sensitivities with `Dual64` coefficients against central finite differences.
//!
//! Steady conduction on the unit square (P2, 12 × 12): −∇·(k∇u) = q, u = 0 on the left side, Robin
//! n·(k∇u) = h (u_∞ − u) on the right side, insulated top and bottom, with k = 2, h = 7, q = 3 + x,
//! u_∞ = 1. Parameters p = (k, h) carried as `Dual64<2>` lanes; one factorization gives u and du/dp.
//! The functional J = ∫ u dΩ and the probe value u(0.7, 0.4) are compared with central differences of
//! step 1e-5 (truncation O(1e-10), round-off O(1e-11) relative): agreement to 1e-6 relative.
//! The value lane must equal a plain `f64` solve to 1e-12 (the dual assembly does not change the
//! value).

use omp::opt::ad::Dual64;
use omp::pde::assembly::{assemble_scalar, integrate, point_value, solve_with_sensitivity};
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::weakform::{At, Bc, Coef, FeScalar, ScalarPde};

fn problem<T: FeScalar>(k: T, h: T) -> ScalarPde<T> {
    ScalarPde::<T>::poisson(Coef::Const(k), Coef::field(|a: &At| T::from(3.0 + a.x[0])))
        .with_bc(0, Bc::Dirichlet(Coef::constant(0.0)))
        .with_bc(1, Bc::Robin { q: Coef::Const(h), u_inf: Coef::constant(1.0) })
}

#[test]
fn pde_fe_dual64_sensitivity() {
    let m = SimplexMesh::rectangle(0.0, 0.0, 1.0, 1.0, 12, 12).unwrap();
    let sp = Space::new(&m, SpaceKind::P2);
    let (k0, h0) = (2.0, 7.0);
    let [kd, hd] = Dual64::<2>::vars([k0, h0]);
    let sys = assemble_scalar(&m, &sp, &problem(kd, hd), 0.0, false).unwrap();
    let (u, du) = solve_with_sensitivity(&sys).unwrap();
    let jfun = |u: &[f64]| integrate(&m, &sp, u, &|_, v, _| v);
    let probe = |u: &[f64]| point_value(&m, &sp, u, [0.7, 0.4, 0.0]).unwrap();
    let plain = |k: f64, h: f64| assemble_scalar(&m, &sp, &problem(k, h), 0.0, false).unwrap().solve().unwrap();
    let u_plain = plain(k0, h0);
    assert!(u.iter().zip(&u_plain).all(|(a, b)| (a - b).abs() < 1e-12), "dual value differs from plain solve");
    let eps = 1e-5;
    for (lane, (dk, dh)) in [(eps, 0.0), (0.0, eps)].into_iter().enumerate() {
        let up = plain(k0 + dk, h0 + dh);
        let um = plain(k0 - dk, h0 - dh);
        let fd_j = (jfun(&up) - jfun(&um)) / (2.0 * eps);
        let fd_p = (probe(&up) - probe(&um)) / (2.0 * eps);
        let ad_j = jfun(&du[lane]);
        let ad_p = probe(&du[lane]);
        println!("lane {lane}: dJ AD {ad_j:.10e} FD {fd_j:.10e}; du(probe) AD {ad_p:.10e} FD {fd_p:.10e}");
        assert!(((ad_j - fd_j) / fd_j).abs() < 1e-6, "dJ lane {lane}");
        assert!(((ad_p - fd_p) / fd_p).abs() < 1e-6, "du lane {lane}");
        assert!(ad_j.abs() > 1e-6, "dJ/dp lane {lane} vanishes");
    }
}

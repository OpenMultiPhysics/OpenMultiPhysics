//! Complex-valued damped Helmholtz problem −Δu − k²(1 + iβ)u = δ(x − x₀) on the unit square (5-point stencil,
//! homogeneous Dirichlet, 127² unknowns, k = 20, kh = 0.156 ≈ 40 points per wavelength, β = 0.05 damping).
//! A is complex symmetric (A = Aᵀ, not Hermitian) and indefinite.
//!
//! Preconditioner: one AMG V-cycle on the complex shifted Laplacian M = −Δ − k²(1 + 0.5i) (Erlangga, Oosterlee &
//! Vuik 2006, *SIAM J. Sci. Comput.* 27:1471–1492), with real prolongators from the Laplacian (auxiliary matrix) and
//! the complex Galerkin product Pᵀ M P. Reference: `faer` sparse complex LU.
//! Prototype (release, rtol 1e-8): GMRES(50) 43 iterations with the shifted-Laplacian AMG vs 968 with ILU(0) and no
//! convergence in 3000 without preconditioner; BiCGStab 29; unpreconditioned COCG 311.
//!
//! Asserted: GMRES + shifted-Laplacian AMG ≤ 80 iterations and ≤ 1/5 of GMRES + ILU(0); BiCGStab ≤ 60;
//! COCG converges; every solution matches LU to a relative max error ≤ 1e-6 (κ(A) · rtol bound).

use omp::pde::{
    Amg, AmgOptions, C64, CsrMatrix, IdentityPrecond, Ilu, Preconditioner, SolverOptions, bicgstab, cocg, gmres,
    sparse::gallery,
};

fn rel_err(x: &[C64], xd: &[C64]) -> f64 {
    let e = x.iter().zip(xd).map(|(a, b)| (*a - *b).norm()).fold(0.0, f64::max);
    e / xd.iter().map(|v| v.norm()).fold(0.0, f64::max)
}

#[test]
fn pde_helmholtz_complex_shifted() {
    let n = 127usize;
    let k = 20.0f64;
    let h = 1.0 / (n as f64 + 1.0);
    let nn = n * n;
    let lap: CsrMatrix<f64> = gallery::poisson_2d(n, n);
    let lap_c: CsrMatrix<C64> = lap.map(|v| C64::new(v, 0.0));
    let shifted = |beta: f64| -> CsrMatrix<C64> {
        let d = CsrMatrix::from_diagonal(&vec![C64::new(-k * k * h * h, -k * k * h * h * beta); nn]);
        lap_c.add_scaled(C64::new(1.0, 0.0), &d, C64::new(1.0, 0.0)).unwrap()
    };
    let a = shifted(0.05);
    let m = shifted(0.5);
    let mut b = vec![C64::new(0.0, 0.0); nn];
    b[n / 2 + n * (n / 2)] = C64::new(1.0, 0.0);
    let xd = a.direct_solve(&b).expect("complex LU");

    let opts = SolverOptions { rtol: 1e-8, max_iter: 3000, restart: 50, ..Default::default() };
    let amg = Amg::with_aux(&m, &lap, &AmgOptions::default()).expect("AMG on shifted Laplacian");
    let ilu = Ilu::new(&a, 0).expect("ILU(0)");

    let mut x = vec![C64::new(0.0, 0.0); nn];
    let s_amg = gmres(&a, &b, &mut x, &amg, &opts);
    assert!(s_amg.converged, "GMRES+SL-AMG: {:?}", s_amg.reason);
    let e = rel_err(&x, &xd);
    assert!(e <= 1e-6, "GMRES+SL-AMG error {e:e}");

    let mut x = vec![C64::new(0.0, 0.0); nn];
    let s_ilu = gmres(&a, &b, &mut x, &ilu, &opts);
    assert!(s_ilu.converged, "GMRES+ILU(0): {:?}", s_ilu.reason);
    assert!(rel_err(&x, &xd) <= 1e-6);

    let mut x = vec![C64::new(0.0, 0.0); nn];
    let s_bi = bicgstab(&a, &b, &mut x, &amg, &opts);
    assert!(s_bi.converged, "BiCGStab+SL-AMG: {:?}", s_bi.reason);
    assert!(rel_err(&x, &xd) <= 1e-6);

    let mut x = vec![C64::new(0.0, 0.0); nn];
    let p: &dyn Preconditioner<C64> = &IdentityPrecond;
    let s_cocg = cocg(&a, &b, &mut x, p, &SolverOptions { max_iter: 3000, ..opts.clone() });
    assert!(s_cocg.converged, "COCG: {:?}", s_cocg.reason);
    assert!(rel_err(&x, &xd) <= 1e-6);

    println!(
        "GMRES: SL-AMG {} / ILU(0) {} it; BiCGStab SL-AMG {} it; COCG {} it",
        s_amg.iterations, s_ilu.iterations, s_bi.iterations, s_cocg.iterations
    );
    assert!(s_amg.iterations <= 80, "GMRES+SL-AMG took {} iterations", s_amg.iterations);
    assert!(5 * s_amg.iterations <= s_ilu.iterations, "SL-AMG {} vs ILU(0) {}", s_amg.iterations, s_ilu.iterations);
    assert!(s_bi.iterations <= 60, "BiCGStab+SL-AMG took {} iterations", s_bi.iterations);
}

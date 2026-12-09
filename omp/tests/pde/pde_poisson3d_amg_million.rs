//! 3D Poisson (7-point stencil, homogeneous Dirichlet) up to 100³ = 1e6 unknowns: CG + smoothed-aggregation AMG
//! with Gauss–Seidel (serial) and degree-2 Chebyshev (parallel) smoothing converges in an h-independent number of
//! iterations; CG + Jacobi grows like 1/h.
//!
//! Theory as in `pde_poisson2d_amg_h_independent` (κ = O(h⁻²) for the 7-point Laplacian). Prototype (release):
//! Gauss–Seidel AMG-PCG 9 / 10 / 11 / 12 iterations for n = 20 / 40 / 64 / 100, Chebyshev 14 / 15 / 16 / 16,
//! operator complexity 1.64–1.69, 1e6 unknowns in about 0.6 s (setup + solve). Jacobi-PCG 49 / 99 / 159 for
//! n = 20 / 40 / 64.
//!
//! Bounds asserted: Gauss–Seidel ≤ 15, Chebyshev ≤ 20 iterations on every grid, growth from 24³ to 100³ ≤ 4;
//! Jacobi ratio n = 48 / n = 24 ≥ 1.7 (theory 2).

use omp::pde::sparse::gallery;
use omp::pde::{Amg, AmgOptions, CsrMatrix, Jacobi, Smoother, SolverOptions, cg};

#[test]
fn pde_poisson3d_amg_million() {
    let opts = SolverOptions { rtol: 1e-8, max_iter: 2000, ..Default::default() };
    let mut gs_its = Vec::new();
    let mut ch_its = Vec::new();
    let mut jac_its = Vec::new();
    for &n in &[24usize, 48, 100] {
        let nn = n * n * n;
        let a: CsrMatrix<f64> = gallery::poisson_3d(n, n, n);
        assert_eq!(a.nnz(), 7 * nn - 6 * n * n, "7-point stencil nonzeros");
        let b: Vec<f64> = (0..nn).map(|i| 1.0 + ((i * 7919) % 13) as f64 / 13.0).collect();
        for smoother in [Smoother::GaussSeidel, Smoother::Chebyshev { degree: 2 }] {
            let o = AmgOptions { smoother: smoother.clone(), ..Default::default() };
            let amg = Amg::new(&a, &o).expect("AMG setup");
            let mut x = vec![0.0; nn];
            let s = cg(&a, &b, &mut x, &amg, &opts);
            assert!(s.converged, "n = {n}, {smoother:?}: {:?} after {} iterations", s.reason, s.iterations);
            assert!(s.relative_residual <= 1e-8, "n = {n}: relative residual {}", s.relative_residual);
            assert!(amg.info().operator_complexity < 2.2, "operator complexity {}", amg.info().operator_complexity);
            match smoother {
                Smoother::GaussSeidel => gs_its.push(s.iterations),
                _ => ch_its.push(s.iterations),
            }
        }
        if n <= 48 {
            let jac = Jacobi::new(&a).unwrap();
            let mut x = vec![0.0; nn];
            let s = cg(&a, &b, &mut x, &jac, &opts);
            assert!(s.converged);
            jac_its.push(s.iterations);
        }
    }
    println!("GS-AMG {gs_its:?}, Chebyshev-AMG {ch_its:?}, Jacobi {jac_its:?}");
    assert!(gs_its.iter().all(|&i| i <= 15), "Gauss-Seidel AMG iterations {gs_its:?} (bound 15)");
    assert!(ch_its.iter().all(|&i| i <= 20), "Chebyshev AMG iterations {ch_its:?} (bound 20)");
    assert!(gs_its[2] <= gs_its[0] + 4, "AMG growth {gs_its:?}");
    let ratio = jac_its[1] as f64 / jac_its[0] as f64;
    assert!(ratio >= 1.7, "Jacobi ratio {ratio} (theory 2)");
}

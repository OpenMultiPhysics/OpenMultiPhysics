//! 2D Poisson (5-point stencil, homogeneous Dirichlet, n × n interior grid up to 1024² ≈ 1.05e6 unknowns):
//! CG preconditioned with smoothed-aggregation AMG converges in an h-independent number of iterations, CG with
//! Jacobi does not.
//!
//! Theory: for the 5-point Laplacian κ(A) = cot²(πh/2) ≈ 4/(π² h²), so Jacobi-PCG needs O(√κ) = O(1/h)
//! iterations (Saad 2003, §6.11.3): doubling n doubles the count. A uniformly convergent V-cycle gives a
//! spectrally equivalent preconditioner, κ(M⁻¹A) = O(1), and an h-independent PCG count (Vaněk, Mandel & Brezina
//! 1996; Stüben 2001). Prototype (release build): AMG-PCG 10 / 11 / 12 / 12 / 12 iterations for n = 64 … 1000 at
//! rtol 1e-8, Jacobi-PCG 188 / 359 / 692 / 1296 for n = 64 … 512.
//!
//! Bounds asserted: AMG-PCG ≤ 16 iterations on every grid and at most 3 more on 1024² than on 64²; Jacobi-PCG
//! iteration ratio n = 512 / n = 128 ≥ 3 (theory 4.0 for √κ, measured 3.6).

use omp::pde::sparse::gallery;
use omp::pde::{Amg, AmgOptions, CsrMatrix, Jacobi, SolverOptions, cg};

fn rhs(n: usize) -> Vec<f64> {
    // deterministic pseudo-random load (not an eigenvector of A)
    (0..n).map(|i| ((i as u64).wrapping_mul(2654435761) % 10007) as f64 / 10007.0 - 0.3).collect()
}

#[test]
fn pde_poisson2d_amg_h_independent() {
    let opts = SolverOptions { rtol: 1e-8, max_iter: 4000, ..Default::default() };
    let mut amg_its = Vec::new();
    let mut jac_its = Vec::new();
    for &n in &[64usize, 128, 256, 512, 1024] {
        let a: CsrMatrix<f64> = gallery::poisson_2d(n, n);
        let b = rhs(n * n);
        let amg = Amg::new(&a, &AmgOptions::default()).expect("AMG setup");
        let info = amg.info();
        assert!(info.operator_complexity < 2.0, "n = {n}: operator complexity {}", info.operator_complexity);
        let mut x = vec![0.0; n * n];
        let s = cg(&a, &b, &mut x, &amg, &opts);
        assert!(s.converged, "n = {n}: CG+AMG did not converge: {:?}", s.reason);
        assert!(s.relative_residual <= 1e-8, "n = {n}: true relative residual {}", s.relative_residual);
        // independent residual check with the matrix itself
        let ax = a.mul_vec(&x);
        let r: f64 = ax.iter().zip(&b).map(|(p, q)| (p - q) * (p - q)).sum::<f64>().sqrt();
        let bn: f64 = b.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(r / bn <= 1.0001e-8, "n = {n}: residual {r} / {bn}");
        amg_its.push(s.iterations);
        if n <= 512 {
            let jac = Jacobi::new(&a).unwrap();
            let mut xj = vec![0.0; n * n];
            let sj = cg(&a, &b, &mut xj, &jac, &opts);
            assert!(sj.converged, "n = {n}: CG+Jacobi did not converge in {} iterations", sj.iterations);
            jac_its.push(sj.iterations);
        }
    }
    println!("AMG-PCG iterations {amg_its:?}, Jacobi-PCG iterations {jac_its:?}");
    for (k, &it) in amg_its.iter().enumerate() {
        assert!(it <= 16, "grid {k}: CG+AMG took {it} iterations (bound 16)");
    }
    assert!(amg_its[4] <= amg_its[0] + 3, "AMG iteration growth {amg_its:?} is not h-independent");
    let ratio = jac_its[3] as f64 / jac_its[1] as f64;
    assert!(ratio >= 3.0, "Jacobi-PCG ratio n=512/n=128 = {ratio} (theory 4 for O(1/h))");
    assert!(jac_its[3] > 20 * amg_its[3], "AMG should beat Jacobi by far at n = 512: {jac_its:?} vs {amg_its:?}");
}

//! Level-of-fill ILU(k) on the 2D 5-point Laplacian (50 × 50 interior grid):
//!
//! * ILU(0) keeps exactly the pattern of A, and (LU)_ij = a_ij on that pattern (Saad 2003, Prop. 10.4 / §10.3.2).
//! * ILU(1) adds exactly two fill entries per row whose west and south neighbours exist: eliminating with the south
//!   neighbour p−n fills (p, p−n+1) and with the west neighbour p−1 fills (p, p+n−1), both of level 1. Hence
//!   nnz(ILU(1)) = nnz(A) + 2 (n−1)² = 12300 + 4802 = 17102 (prototype: 17102).
//! * The fill grows with k and the remainder ‖A − LU‖_F decreases monotonically; CG+ILU(k) iteration counts drop
//!   (prototype: 42 / 29 / 24 / 19 for k = 0…3 at rtol 1e-8).

use omp::pde::sparse::gallery;
use omp::pde::{CsrMatrix, Ilu, SolverOptions, cg};

/// ‖A − L U‖_F and the largest |A − LU| on the pattern of A, from the combined factor (L unit lower, U upper).
fn remainder(a: &CsrMatrix<f64>, ilu: &Ilu<f64>) -> (f64, f64) {
    let n = a.nrows();
    let f = ilu.factors();
    let mut lt = Vec::new();
    let mut ut = Vec::new();
    for i in 0..n {
        lt.push((i, i, 1.0));
        let (c, v) = f.row(i);
        for (&j, &x) in c.iter().zip(v) {
            if j < i {
                lt.push((i, j, x));
            } else {
                ut.push((i, j, x));
            }
        }
    }
    let l = CsrMatrix::from_triplets(n, n, &lt).unwrap();
    let u = CsrMatrix::from_triplets(n, n, &ut).unwrap();
    let d = a.add_scaled(1.0, &l.matmul(&u), -1.0).unwrap();
    let frob = d.values().iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut on_pattern_max = 0.0f64;
    for i in 0..n {
        let (c, _) = a.row(i);
        for &j in c {
            on_pattern_max = on_pattern_max.max(d.get(i, j).abs());
        }
    }
    (frob, on_pattern_max)
}

#[test]
fn pde_iluk_fill_and_residual() {
    let m = 50usize;
    let a: CsrMatrix<f64> = gallery::poisson_2d(m, m);
    let n = m * m;
    let b = vec![1.0; n];
    let opts = SolverOptions::new(1e-8, 500);
    let mut prev_nnz = 0usize;
    let mut prev_rem = f64::INFINITY;
    let mut prev_it = usize::MAX;
    for k in 0..4 {
        let ilu = Ilu::new(&a, k).expect("ILU(k)");
        assert_eq!(ilu.replaced_pivots, 0, "M-matrix: no pivot replacement expected");
        let (rem, on_pattern) = remainder(&a, &ilu);
        let mut x = vec![0.0; n];
        let s = cg(&a, &b, &mut x, &ilu, &opts);
        assert!(s.converged, "k = {k}: CG+ILU did not converge");
        println!("ILU({k}): nnz {} fill {:.3} |A-LU|_F {rem:.4e} CG it {}", ilu.nnz(), ilu.fill_ratio(), s.iterations);
        match k {
            0 => {
                assert_eq!(ilu.nnz(), a.nnz(), "ILU(0) must keep the pattern of A");
                assert!(on_pattern < 1e-12, "ILU(0): (LU)_ij != a_ij on the pattern, max diff {on_pattern:e}");
            }
            1 => assert_eq!(ilu.nnz(), a.nnz() + 2 * (m - 1) * (m - 1), "ILU(1) fill count"),
            _ => {}
        }
        assert!(ilu.nnz() > prev_nnz, "fill must grow with k");
        assert!(rem < prev_rem, "k = {k}: remainder {rem} not below {prev_rem}");
        assert!(s.iterations < prev_it, "k = {k}: CG iterations {} not below {prev_it}", s.iterations);
        prev_nnz = ilu.nnz();
        prev_rem = rem;
        prev_it = s.iterations;
    }
}

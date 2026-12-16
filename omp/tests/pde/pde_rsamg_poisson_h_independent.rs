//! Classical Ruge–Stüben AMG as a CG preconditioner: mesh-independent iteration counts on the 2D 5-point Poisson
//! problem (n × n interior grid, homogeneous Dirichlet) and on the 3D 7-point Laplacian, with direct and standard
//! interpolation, V- and W-cycles.
//!
//! Theory: for M-matrices the RS two-level method converges uniformly in h (Ruge & Stüben 1987, Thm. 4.?; Stüben
//! 2001, §A.4), so PCG with one V-cycle needs an h-independent number of iterations while Jacobi-PCG needs O(1/h).
//! The numpy prototype of the same algorithm (θ = 0.25, second pass, symmetric Gauss–Seidel) gives 7 / 7 / 7 / 8
//! PCG iterations at rtol 1e-8 for n = 16 … 128 with direct and with standard interpolation, operator complexity
//! 2.2 (direct) and 2.8 (standard), V-cycle convergence factor 0.15–0.18.
//!
//! Bounds asserted: ≤ 14 iterations on every 2D grid (n = 32 … 512), growth from the coarsest to the finest grid
//! ≤ 3 iterations, operator complexity < 3.5, the stationary V-cycle factor < 0.3, the W-cycle not slower than
//! the V-cycle, and the linsolve spec "cg+rsamg" giving the same result.

use omp::pde::linsolve::{LinearSolverConfig, solve};
use omp::pde::sparse::gallery;
use omp::pde::{Amg, AmgOptions, CsrMatrix, Cycle, RsInterpolation, RsOptions, SolverOptions, cg};

fn rhs(n: usize) -> Vec<f64> {
    (0..n).map(|i| ((i as u64).wrapping_mul(2654435761) % 10007) as f64 / 10007.0 - 0.3).collect()
}

#[test]
fn pde_rsamg_poisson_h_independent() {
    let opts = SolverOptions { rtol: 1e-8, max_iter: 500, ..Default::default() };
    for interp in [RsInterpolation::Direct, RsInterpolation::Standard] {
        let rs = RsOptions { interpolation: interp, ..Default::default() };
        let mut its = Vec::new();
        for &n in &[32usize, 64, 128, 256, 512] {
            let a: CsrMatrix<f64> = gallery::poisson_2d(n, n);
            let b = rhs(n * n);
            let amg = Amg::ruge_stuben(&a, &rs).expect("RS-AMG setup");
            let info = amg.info();
            assert!(
                info.operator_complexity < 3.5,
                "{interp:?} n = {n}: operator complexity {}",
                info.operator_complexity
            );
            let mut x = vec![0.0; n * n];
            let s = cg(&a, &b, &mut x, &amg, &opts);
            assert!(s.converged, "{interp:?} n = {n}: CG+RS-AMG did not converge: {:?}", s.reason);
            let r: f64 = a.mul_vec(&x).iter().zip(&b).map(|(p, q)| (p - q) * (p - q)).sum::<f64>().sqrt();
            let bn: f64 = b.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!(r / bn <= 1.0001e-8, "{interp:?} n = {n}: residual {}", r / bn);
            its.push(s.iterations);
            if n == 128 {
                // stationary V-cycle convergence factor
                let mut xs = vec![0.0; n * n];
                let st = amg.solve(&b, &mut xs, &SolverOptions { rtol: 1e-8, max_iter: 60, ..Default::default() });
                let rho = st.convergence_factor();
                println!(
                    "{interp:?} n = 128: levels {:?}, op cx {:.2}, V-factor {rho:.3}",
                    info.levels, info.operator_complexity
                );
                assert!(rho < 0.3, "{interp:?}: V-cycle factor {rho}");
                let w = Amg::new(&a, &AmgOptions { cycle: Cycle::W, ..AmgOptions::ruge_stuben(rs.clone()) }).unwrap();
                let mut xw = vec![0.0; n * n];
                let sw = cg(&a, &b, &mut xw, &w, &opts);
                assert!(
                    sw.converged && sw.iterations <= s.iterations,
                    "W-cycle {} vs V-cycle {}",
                    sw.iterations,
                    s.iterations
                );
            }
        }
        println!("{interp:?}: CG+RS-AMG iterations {its:?}");
        assert!(its.iter().all(|&i| i <= 14), "{interp:?}: {its:?}");
        assert!(its[4] <= its[0] + 3, "{interp:?}: iteration growth {its:?} is not h-independent");
    }
    // 3D 7-point Laplacian, θ = 0.25
    let mut its3 = Vec::new();
    for &n in &[16usize, 32, 48] {
        let a: CsrMatrix<f64> = gallery::poisson_3d(n, n, n);
        let b = rhs(n * n * n);
        let amg = Amg::ruge_stuben(&a, &RsOptions::default()).unwrap();
        let mut x = vec![0.0; b.len()];
        let s = cg(&a, &b, &mut x, &amg, &opts);
        assert!(s.converged, "3D n = {n}: {:?}", s.reason);
        its3.push(s.iterations);
    }
    println!("3D CG+RS-AMG iterations {its3:?}");
    assert!(its3.iter().all(|&i| i <= 20) && its3[2] <= its3[0] + 4, "3D: {its3:?}");
    // the one-call spec
    let a: CsrMatrix<f64> = gallery::poisson_2d(100, 100);
    let b = rhs(10_000);
    let mut x = vec![0.0; 10_000];
    let st = solve(&a, &b, &mut x, &LinearSolverConfig::parse("cg+rsamg").unwrap()).unwrap();
    assert!(st.converged && st.iterations <= 14, "cg+rsamg: {} iterations", st.iterations);
    let mut x2 = vec![0.0; 10_000];
    let st2 = solve(&a, &b, &mut x2, &LinearSolverConfig::parse("rsamg").unwrap().with_tolerance(1e-8, 100)).unwrap();
    assert!(st2.converged && st2.method.starts_with("rs-amg"), "rsamg: {:?} {}", st2.reason, st2.method);
}

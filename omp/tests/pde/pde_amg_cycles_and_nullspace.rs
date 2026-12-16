//! AMG as a stand-alone solver and with user near-nullspace vectors:
//!
//! * Stationary V(1,1)- and W(1,1)-cycles with Gauss–Seidel on the 2D Poisson problem (256²) converge with a
//!   with a contraction factor ρ < 0.45 per V-cycle (prototype 0.36; SA prolongators are not as accurate as
//!   geometric interpolation, whose GS(1,1) V-cycle reaches ≈ 0.1–0.2, Trottenberg, Oosterlee & Schüller 2001, §4.6),
//!   and the W-cycle is at least as fast per cycle (prototype 0.29). Damped Jacobi smoothing with
//!   ω = 4/(3ρ(D⁻¹A)) also converges, more slowly (prototype 0.48, bound 0.6).
//! * Plain (unsmoothed) aggregation as a CG preconditioner converges, but needs more iterations than smoothed
//!   aggregation (Vaněk et al. 1996).
//! * Coupled two-component system A = L ⊗ K, K = [[2, −1], [−1, 2]] (unknowns (2p, 2p+1)): the smooth modes are
//!   const ⊗ (1, 1) and const ⊗ (1, −1). With the constant vector alone the coarse space misses the second one and
//!   CG+AMG degrades with h (prototype 99 / 175 iterations on 128² / 256²); with the two component indicators as
//!   near-nullspace it stays bounded (prototype 19 / 20). Asserted: ≤ 25 and at least 3× fewer than constants-only.
//! * MINRES with an AMG preconditioner built on L (SPD) solves the symmetric indefinite system (L − σI) x = b
//!   (100², σ = 0.05; prototype 253 iterations, error 2e-11 at rtol 1e-10), and CG reports a breakdown instead.
//!
//! Bounds are taken with margin from the numbers of an independent implementation of the same algorithm.

use omp::pde::sparse::gallery;
use omp::pde::{Amg, AmgOptions, CsrMatrix, Cycle, Prolongation, Smoother, SolverOptions, cg, minres};

#[test]
fn pde_amg_cycles_and_nullspace() {
    let n = 256usize;
    let nn = n * n;
    let a: CsrMatrix<f64> = gallery::poisson_2d(n, n);
    let b: Vec<f64> = (0..nn).map(|i| ((i * 7919) % 101) as f64 / 101.0 - 0.4).collect();
    let opts = SolverOptions::new(1e-8, 200);

    // stationary cycles
    let mut rho = Vec::new();
    for (cycle, smoother) in
        [(Cycle::V, Smoother::GaussSeidel), (Cycle::W, Smoother::GaussSeidel), (Cycle::V, Smoother::Jacobi)]
    {
        let amg = Amg::new(&a, &AmgOptions { cycle, smoother: smoother.clone(), ..Default::default() }).unwrap();
        let mut x = vec![0.0; nn];
        let s = amg.solve(&b, &mut x, &opts);
        assert!(s.converged, "{cycle:?}/{smoother:?}: {:?} after {} cycles", s.reason, s.iterations);
        rho.push(s.convergence_factor());
        println!("{cycle:?}-cycle {smoother:?}: {} cycles, factor {:.3}", s.iterations, s.convergence_factor());
    }
    assert!(rho[0] < 0.45, "V-cycle GS factor {}", rho[0]);
    assert!(rho[1] <= rho[0] * 1.05, "W-cycle factor {} vs V-cycle {}", rho[1], rho[0]);
    assert!(rho[2] < 0.6, "V-cycle Jacobi factor {}", rho[2]);

    // smoothed vs. plain aggregation as preconditioner
    let sa = Amg::new(&a, &AmgOptions::default()).unwrap();
    let ua = Amg::new(&a, &AmgOptions { prolongation: Prolongation::Unsmoothed, ..Default::default() }).unwrap();
    let mut x = vec![0.0; nn];
    let s_sa = cg(&a, &b, &mut x, &sa, &opts);
    let mut x = vec![0.0; nn];
    let s_ua = cg(&a, &b, &mut x, &ua, &opts);
    assert!(s_sa.converged && s_ua.converged);
    assert!(s_sa.iterations < s_ua.iterations, "SA {} vs UA {}", s_sa.iterations, s_ua.iterations);

    // coupled two-component system A = L ⊗ K, K = [[2, −1], [−1, 2]], unknowns (2p, 2p+1)
    let mut its = Vec::new();
    for m in [128usize, 256] {
        let l: CsrMatrix<f64> = gallery::poisson_2d(m, m);
        let mut t = Vec::new();
        for i in 0..l.nrows() {
            let (c, v) = l.row(i);
            for (&j, &val) in c.iter().zip(v) {
                t.push((2 * i, 2 * j, 2.0 * val));
                t.push((2 * i + 1, 2 * j + 1, 2.0 * val));
                t.push((2 * i, 2 * j + 1, -val));
                t.push((2 * i + 1, 2 * j, -val));
            }
        }
        let n2 = 2 * m * m;
        let a2 = CsrMatrix::from_triplets(n2, n2, &t).unwrap();
        let b2: Vec<f64> = (0..n2).map(|i| ((i * 31) % 17) as f64 / 17.0 - 0.5).collect();
        let ex: Vec<f64> = (0..n2).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
        let ey: Vec<f64> = (0..n2).map(|i| if i % 2 == 1 { 1.0 } else { 0.0 }).collect();
        let with_ns = Amg::new(&a2, &AmgOptions { near_nullspace: Some(vec![ex, ey]), ..Default::default() }).unwrap();
        let constant = Amg::new(&a2, &AmgOptions::default()).unwrap();
        let mut x = vec![0.0; n2];
        let s_ns = cg(&a2, &b2, &mut x, &with_ns, &SolverOptions::new(1e-8, 1000));
        let mut x = vec![0.0; n2];
        let s_c = cg(&a2, &b2, &mut x, &constant, &SolverOptions::new(1e-8, 1000));
        println!(
            "L ⊗ K, m = {m}: {} CG iterations with both component modes, {} with constants only",
            s_ns.iterations, s_c.iterations
        );
        assert!(s_ns.converged && s_c.converged);
        its.push((s_ns.iterations, s_c.iterations));
    }
    assert!(its.iter().all(|&(ns, _)| ns <= 25), "near-nullspace AMG iterations {its:?} (bound 25)");
    assert!(its[1].1 >= 3 * its[1].0, "constants-only AMG should degrade on the coupled system: {its:?}");

    // MINRES on the indefinite shifted Laplacian (100², σ = 0.05: about 40 negative eigenvalues), AMG(L)
    let n = 100usize;
    let nn = n * n;
    let l: CsrMatrix<f64> = gallery::poisson_2d(n, n);
    let ai = l.add_scaled(1.0, &CsrMatrix::identity(nn), -0.05).unwrap();
    let b: Vec<f64> = (0..nn).map(|i| ((i * 7919) % 101) as f64 / 101.0 - 0.4).collect();
    let xd = ai.direct_solve(&b).unwrap();
    let amg_l = Amg::new(&l, &AmgOptions::default()).unwrap();
    let mut x = vec![0.0; nn];
    let s = minres(&ai, &b, &mut x, &amg_l, &SolverOptions::new(1e-10, 2000));
    assert!(s.converged, "MINRES+AMG on indefinite system: {:?}", s.reason);
    assert!(s.iterations <= 400, "MINRES iterations {}", s.iterations);
    let e = x.iter().zip(&xd).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max)
        / xd.iter().map(|v| v.abs()).fold(0.0, f64::max);
    assert!(e < 1e-8, "MINRES error vs LU {e:e}");
    // CG must refuse the indefinite operator instead of returning garbage
    let mut x = vec![0.0; nn];
    let s = cg(&ai, &b, &mut x, &omp::pde::IdentityPrecond, &SolverOptions::new(1e-8, 2000));
    assert!(!s.converged, "CG on an indefinite matrix must report breakdown");
}

//! Nonsymmetric steady convection–diffusion −ε Δu + b·∇u = 1 on the unit square (first-order upwind, b = (1, 0.5),
//! n × n interior nodes) solved with restarted GMRES(30) and BiCGStab, both right-preconditioned with ILU(0),
//! ILU(1) and AMG, and compared with the `faer` sparse LU solution.
//!
//! Cases: n = 128, ε = 1e-2 (cell Péclet |b|h/ε ≈ 0.87) and n = 256, ε = 1e-3 (≈ 4.4, convection dominated; the
//! AMG switches to plain aggregation automatically). Upwinding makes A an M-matrix, so ILU(k) exists without pivot
//! breakdown (Meijerink & van der Vorst 1977). GMRES minimizes the true residual over the Krylov space (Saad &
//! Schultz 1986), so with rtol = 1e-10 the error against the direct solution is bounded by κ(A)·1e-10.
//! Prototype (release, rtol 1e-8): GMRES(30) iterations none / ILU(0) / ILU(1) / AMG = 364 / 146 / 60 / 15
//! (n = 128) and 547 / 93 / 29 / 41 (n = 256); BiCGStab 214 / 46 / 28 / 9 and 859 / 42 / 23 / 24.
//!
//! Asserted: every preconditioned solve converges, relative max error vs. LU ≤ 1e-7, ILU(1) needs fewer GMRES
//! iterations than ILU(0), and every preconditioner beats the unpreconditioned GMRES count.

use omp::pde::linsolve::build_preconditioner;
use omp::pde::sparse::gallery;
use omp::pde::{AmgOptions, IdentityPrecond, PrecondKind, SolverOptions, bicgstab, gmres};

fn rel_err(x: &[f64], xd: &[f64]) -> f64 {
    let e = x.iter().zip(xd).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    e / xd.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

#[test]
fn pde_convection_diffusion_gmres_bicgstab() {
    let opts = SolverOptions { rtol: 1e-10, max_iter: 3000, restart: 30, ..Default::default() };
    for &(n, eps) in &[(128usize, 1e-2f64), (256, 1e-3)] {
        let a = gallery::convection_diffusion_2d(n, eps, 1.0, 0.5);
        let nn = n * n;
        let h = 1.0 / (n as f64 + 1.0);
        let b = vec![h * h; nn];
        let xd = a.direct_solve(&b).expect("faer LU");
        let mut x0 = vec![0.0; nn];
        let s0 = gmres(&a, &b, &mut x0, &IdentityPrecond, &opts);
        let mut gm_its = Vec::new();
        for kind in [PrecondKind::Ilu { level: 0 }, PrecondKind::Ilu { level: 1 }, PrecondKind::Amg] {
            let p = build_preconditioner(&a, kind, &AmgOptions::default()).expect("preconditioner");
            let mut x = vec![0.0; nn];
            let sg = gmres(&a, &b, &mut x, p.as_ref(), &opts);
            assert!(sg.converged, "n = {n}, {kind:?}: GMRES {:?} after {}", sg.reason, sg.iterations);
            let eg = rel_err(&x, &xd);
            assert!(eg <= 1e-7, "n = {n}, {kind:?}: GMRES error {eg:e}");
            let mut x2 = vec![0.0; nn];
            let sb = bicgstab(&a, &b, &mut x2, p.as_ref(), &opts);
            assert!(sb.converged, "n = {n}, {kind:?}: BiCGStab {:?} after {}", sb.reason, sb.iterations);
            let eb = rel_err(&x2, &xd);
            assert!(eb <= 1e-7, "n = {n}, {kind:?}: BiCGStab error {eb:e}");
            println!(
                "n = {n}, eps = {eps:e}, {kind:?}: GMRES(30) {} it, BiCGStab {} it (unpreconditioned GMRES {})",
                sg.iterations, sb.iterations, s0.iterations
            );
            assert!(
                !s0.converged || sg.iterations < s0.iterations,
                "{kind:?} did not reduce GMRES iterations: {} vs {}",
                sg.iterations,
                s0.iterations
            );
            gm_its.push(sg.iterations);
        }
        assert!(gm_its[1] < gm_its[0], "n = {n}: ILU(1) {} vs ILU(0) {} GMRES iterations", gm_its[1], gm_its[0]);
    }
}

//! GPU-resident CG and BiCGStab with Jacobi preconditioning (`omp::pde::gpu::GpuCsr`), forced to single-precision
//! kernels so the `f64` iterative-refinement path runs on every adapter (Metal included), against the CPU solvers and
//! the `faer` direct solution.
//!
//! * CG: 2D Poisson, n = 128 (16 384 unknowns, cond ~ 7e3), rtol 1e-10. The refinement loop must reach the full
//!   double-precision tolerance (true residual re-evaluated here on the CPU), the solution must agree with the LU
//!   solution to cond * rtol <= 1e-6 (asserted 1e-5), and the total GPU iterations stay within 3x + 100 of the CPU
//!   Jacobi-CG count (refinement restarts add some).
//! * BiCGStab: upwind convection-diffusion, n = 128, eps = 1e-2 (M-matrix, diagonally dominant), rtol 1e-10;
//!   relative error vs LU <= 1e-7 (the bound used for the CPU Krylov test of the same matrix).
//!
//! Skips when no GPU adapter is available.

use omp::pde::gpu::{self, GpuCsr, Precision};
use omp::pde::sparse::{gallery, norm2};
use omp::pde::{Jacobi, SolverOptions, bicgstab, cg};

fn rel_err(x: &[f64], xd: &[f64]) -> f64 {
    let e = x.iter().zip(xd).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    e / xd.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

#[test]
fn gpu_cg_bicgstab_vs_cpu() {
    if let Err(e) = gpu::status() {
        eprintln!("skipping gpu_cg_bicgstab_vs_cpu: {e}");
        return;
    }
    let n = 128usize;
    let nn = n * n;
    let h = 1.0 / (n as f64 + 1.0);
    let b = vec![h * h; nn];
    let opts = SolverOptions { rtol: 1e-10, max_iter: 20_000, ..Default::default() };

    // ---- CG ----
    let a = gallery::poisson_2d::<f64>(n, n);
    let xd = a.direct_solve(&b).expect("faer LU");
    let mut xc = vec![0.0; nn];
    let cpu = cg(&a, &b, &mut xc, &Jacobi::new(&a).expect("jacobi"), &opts);
    assert!(cpu.converged);
    let g = GpuCsr::new(&a, Precision::F32).expect("upload");
    let mut x = vec![0.0; nn];
    let st = g.cg(&a, &b, &mut x, true, &opts).expect("gpu cg");
    println!(
        "CG: {} -> {} iterations (CPU Jacobi-CG {}), rel residual {:.2e}, {:.3} s",
        st.method, st.iterations, cpu.iterations, st.relative_residual, st.solve_time
    );
    assert!(st.converged, "GPU CG {:?} after {} iterations", st.reason, st.iterations);
    let mut r = vec![0.0; nn];
    a.residual(&b, &x, &mut r);
    assert!(norm2(&r) <= 1.0001 * opts.rtol * norm2(&b), "true residual {:.3e}", norm2(&r) / norm2(&b));
    let e = rel_err(&x, &xd);
    assert!(e <= 1e-5, "GPU CG error vs LU {e:.2e}");
    assert!(st.iterations <= 3 * cpu.iterations + 100, "GPU iterations {} vs CPU {}", st.iterations, cpu.iterations);
    assert!(
        st.history.len() >= 2 && st.history.windows(2).all(|w| w[1] < w[0]),
        "refinement history must decrease: {:?}",
        st.history
    );

    // unpreconditioned must agree as well (the Poisson diagonal is constant, so same iterates)
    let mut xn = vec![0.0; nn];
    let sn = g.cg(&a, &b, &mut xn, false, &opts).expect("gpu cg without preconditioner");
    assert!(sn.converged && rel_err(&xn, &xd) <= 1e-5);

    // ---- BiCGStab ----
    let a = gallery::convection_diffusion_2d(n, 1e-2, 1.0, 0.5);
    let xd = a.direct_solve(&b).expect("faer LU");
    let mut xc = vec![0.0; nn];
    let cpu = bicgstab(&a, &b, &mut xc, &Jacobi::new(&a).expect("jacobi"), &opts);
    assert!(cpu.converged);
    let g = GpuCsr::new(&a, Precision::F32).expect("upload");
    let mut x = vec![0.0; nn];
    let st = g.bicgstab(&a, &b, &mut x, true, &opts).expect("gpu bicgstab");
    println!(
        "BiCGStab: {} -> {} iterations (CPU {}), rel residual {:.2e}, {:.3} s",
        st.method, st.iterations, cpu.iterations, st.relative_residual, st.solve_time
    );
    assert!(st.converged, "GPU BiCGStab {:?} after {} iterations", st.reason, st.iterations);
    a.residual(&b, &x, &mut r);
    assert!(norm2(&r) <= 1.0001 * opts.rtol * norm2(&b), "true residual {:.3e}", norm2(&r) / norm2(&b));
    let e = rel_err(&x, &xd);
    assert!(e <= 1e-7, "GPU BiCGStab error vs LU {e:.2e}");
}

//! Native double-precision GPU kernels (adapters with `SHADER_F64`; wgpu exposes it on Vulkan only) on a 3D Poisson
//! system (24^3 = 13 824 unknowns): GPU CG + Jacobi to rtol 1e-12 without refinement passes beyond the final
//! verification, and the f64 GPU product used as a `LinearOperator` inside the CPU CG loop. Both must reproduce the CPU
//! Jacobi-CG solution (error <= cond * rtol, cond ~ 2e2, asserted 1e-8).
//!
//! Skips when there is no adapter or the adapter has no `SHADER_F64` (Metal and DirectX 12: the f32 refinement path is
//! covered by gpu_cg_bicgstab_vs_cpu).

use omp::pde::gpu::{self, GpuCsr, Precision};
use omp::pde::sparse::{gallery, norm2};
use omp::pde::{IdentityPrecond, Jacobi, SolverOptions, cg};

#[test]
fn gpu_f64_native() {
    match gpu::status() {
        Ok(info) if info.has_f64 => println!("adapter {} ({}) supports SHADER_F64", info.name, info.backend),
        Ok(info) => {
            eprintln!("skipping gpu_f64_native: adapter {} ({}) has no SHADER_F64", info.name, info.backend);
            return;
        }
        Err(e) => {
            eprintln!("skipping gpu_f64_native: {e}");
            return;
        }
    }
    let a = gallery::poisson_3d::<f64>(24, 24, 24);
    let n = a.nrows();
    let b: Vec<f64> = (0..n).map(|i| 1.0 + ((i % 17) as f64) / 17.0).collect();
    let opts = SolverOptions { rtol: 1e-12, max_iter: 5_000, ..Default::default() };
    let mut xc = vec![0.0; n];
    let cpu = cg(&a, &b, &mut xc, &Jacobi::new(&a).expect("jacobi"), &opts);
    assert!(cpu.converged);

    let g = GpuCsr::new(&a, Precision::Auto).expect("upload");
    assert_eq!(g.precision(), Precision::F64, "Auto must pick f64 on an adapter with SHADER_F64");
    let mut x = vec![0.0; n];
    let st = g.cg(&a, &b, &mut x, true, &opts).expect("gpu cg");
    println!(
        "{}: {} iterations (CPU {}), rel residual {:.2e}",
        st.method, st.iterations, cpu.iterations, st.relative_residual
    );
    assert!(st.converged, "{:?}", st.reason);
    assert!(st.method.contains("f64"));
    let err = x.iter().zip(&xc).fold(0.0f64, |m, (p, q)| m.max((p - q).abs()))
        / xc.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(err <= 1e-8, "GPU vs CPU CG solution differ by {err:.2e}");
    assert!(
        st.iterations <= cpu.iterations + 5 && cpu.iterations <= st.iterations + 5,
        "{} vs {} iterations",
        st.iterations,
        cpu.iterations
    );

    // the GPU product inside the CPU Krylov loop
    let mut xo = vec![0.0; n];
    let so =
        cg(&g, &b, &mut xo, &IdentityPrecond, &SolverOptions { rtol: 1e-10, max_iter: 5_000, ..Default::default() });
    assert!(so.converged, "CG on the GPU operator: {:?}", so.reason);
    let mut r = vec![0.0; n];
    a.residual(&b, &xo, &mut r);
    assert!(norm2(&r) <= 1.0001 * 1e-10 * norm2(&b));
}

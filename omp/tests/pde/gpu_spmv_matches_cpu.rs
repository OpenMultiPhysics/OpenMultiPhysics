//! GPU CSR SpMV against the CPU product (`omp::pde::gpu::GpuCsr::spmv`) on a symmetric 3D Poisson matrix (32^3 rows)
//! and a nonsymmetric convection-diffusion matrix (upwind, 100^2 rows).
//!
//! Tolerances: the f32 kernels round `x` and the matrix values to single precision (relative 6e-8 each) and sum at
//! most 7 products, so the error is a few 1e-7 of `max|y|`; asserted <= 5e-6. The f64 kernels (adapters with
//! `SHADER_F64`, Vulkan) agree with the CPU to rounding, asserted <= 1e-13 of `max|y|`. The product is
//! deterministic (no atomics): two calls return identical bits. `update_values` reuses the pattern buffers.
//! Skips when no GPU adapter is available.

use omp::pde::gpu::{self, GpuCsr, GpuError, Precision};
use omp::pde::sparse::{CsrMatrix, gallery};

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn check(a: &CsrMatrix<f64>, prec: Precision, tol: f64, label: &str) {
    let n = a.nrows();
    let x: Vec<f64> = (0..n).map(|i| ((i * 7919 + 13) % 1000) as f64 / 1000.0 - 0.5).collect();
    let want = a.mul_vec(&x);
    let mut g = GpuCsr::new(a, prec).expect("upload");
    assert_eq!(g.precision(), prec);
    let mut y = vec![0.0; n];
    g.spmv(&x, &mut y).expect("gpu spmv");
    let err = y.iter().zip(&want).fold(0.0f64, |m, (p, q)| m.max((p - q).abs())) / max_abs(&want);
    println!("{label} {prec:?}: n = {n}, nnz = {}, max error / max|y| = {err:.2e}", a.nnz());
    assert!(err <= tol, "{label} {prec:?}: relative error {err:.3e} > {tol:e}");
    let mut y2 = vec![0.0; n];
    g.spmv(&x, &mut y2).expect("second spmv");
    assert_eq!(y, y2, "{label} {prec:?}: the product must be deterministic");

    // new values on the same pattern: 2 A x
    let a2 = a.map(|v| 2.0 * v);
    g.update_values(&a2).expect("update_values");
    g.spmv(&x, &mut y2).expect("spmv after update");
    let err2 = y2.iter().zip(&want).fold(0.0f64, |m, (p, q)| m.max((p - 2.0 * q).abs())) / (2.0 * max_abs(&want));
    assert!(err2 <= tol, "{label} {prec:?}: after update_values {err2:.3e}");
}

#[test]
fn gpu_spmv_matches_cpu() {
    let info = match gpu::status() {
        Ok(i) => i,
        Err(e) => {
            eprintln!("skipping gpu_spmv_matches_cpu: {e}");
            return;
        }
    };
    println!("adapter {} ({}, f64 = {})", info.name, info.backend, info.has_f64);
    let sym = gallery::poisson_3d::<f64>(32, 32, 32);
    let nonsym = gallery::convection_diffusion_2d(100, 1e-2, 1.0, 0.5);
    for (a, label) in [(&sym, "poisson 3d"), (&nonsym, "convection-diffusion")] {
        check(a, Precision::F32, 5e-6, label);
        if info.has_f64 {
            check(a, Precision::F64, 1e-13, label);
        } else {
            assert!(
                matches!(GpuCsr::new(a, Precision::F64), Err(GpuError::Unsupported(_))),
                "an explicit f64 request without SHADER_F64 must be refused"
            );
        }
    }
}

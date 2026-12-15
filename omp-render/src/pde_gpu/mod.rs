//! Native `wgpu` GPU sparse CSR SpMV and CG/BiCGStab Krylov solvers (`omp-render::pde_gpu`).

mod native;
mod shaders;

pub use native::{GpuCsr, available, gpu_info, status, try_solve};
pub use omp_core::pde::gpu::{
    AUTO_MIN_NNZ, Device, GpuError, GpuInfo, GpuKrylov, Precision, auto_min_nnz, disabled_by_env, disabled_value,
    min_nnz_from, resolve_precision, wants_gpu,
};

fn try_solve_f64(
    a: &omp_core::pde::sparse::CsrMatrix<f64>,
    b: &[f64],
    x: &mut [f64],
    alg: GpuKrylov,
    jacobi: bool,
    opts: &omp_core::pde::krylov::SolverOptions,
    device: Device,
) -> Option<omp_core::pde::krylov::SolveStats> {
    native::try_solve(a, b, x, alg, jacobi, opts, device)
}

/// Registers the `wgpu` GPU PDE backend with `omp_core::pde::gpu`.
pub fn register() {
    omp_core::pde::gpu::register_backend(omp_core::pde::gpu::GpuBackend {
        status: native::status,
        try_solve_f64,
    });
}

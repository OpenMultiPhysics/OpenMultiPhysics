//! GPU sparse matrix-vector product and GPU-resident Krylov solvers (`wgpu`, WGSL).
//!
//! * [`GpuCsr`]: a square CSR matrix uploaded once; [`GpuCsr::spmv`] is the product, [`GpuCsr::cg`] and
//!   [`GpuCsr::bicgstab`] run the whole Krylov iteration on the GPU with an optional Jacobi preconditioner (all
//!   dot products, step lengths and vector updates stay on the device; the scalars are read back once per batch of
//!   iterations). [`GpuCsr`] also implements [`super::LinearOperator`] for the CPU Krylov loops.
//! * Precision: kernels run in `f64` where the adapter supports `SHADER_F64` (wgpu: Vulkan only) and in `f32`
//!   everywhere else (Metal, DirectX 12, GL). The `f32` solvers are wrapped in `f64` iterative refinement (true
//!   residual and update on the CPU), so they reach the requested tolerance as long as the matrix is not too
//!   ill-conditioned for single precision; otherwise they report a breakdown and [`try_solve`] hands the system back
//!   to the CPU.
//! * [`try_solve`]: the one-call hook used by [`super::linsolve`], with the [`Device`] policy (`Cpu`, `Gpu`, `Auto`
//!   with a size threshold) and silent fallback when there is no adapter (CI, headless machines, software
//!   rasterizers).
//!
//! Environment: `OMP_PDE_GPU=0` disables the GPU path, `OMP_PDE_GPU_PRECISION=f32|f64|auto`,
//! `OMP_PDE_GPU_MIN_NNZ=<n>` (the [`Device::Auto`] threshold), `OMP_PDE_GPU_ALLOW_CPU_ADAPTER=1` (accept a software
//! adapter such as lavapipe, for testing the GPU code path on machines without a GPU). The blocking device
//! initialisation uses `pollster` (no async runtime).
//!
//! The wgpu code is compiled on native targets only; on `wasm32` the module reduces to the policy types and
//! no-op [`available`] / [`try_solve`].

mod policy;
#[cfg(not(target_arch = "wasm32"))]
mod shaders;

#[cfg(not(target_arch = "wasm32"))]
mod native;

pub use policy::{
    AUTO_MIN_NNZ, Device, GpuError, GpuInfo, GpuKrylov, Precision, auto_min_nnz, disabled_by_env, disabled_value,
    min_nnz_from, resolve_precision, wants_gpu,
};

#[cfg(not(target_arch = "wasm32"))]
pub use native::{GpuCsr, available, gpu_info, status, try_solve};

#[cfg(target_arch = "wasm32")]
mod unavailable {
    use super::{Device, GpuError, GpuInfo, GpuKrylov};
    use crate::pde::krylov::{SolveStats, SolverOptions};
    use crate::pde::sparse::{CsrMatrix, Scalar};

    /// No GPU path on `wasm32`.
    pub fn status() -> Result<GpuInfo, GpuError> {
        Err(GpuError::NoAdapter("not available on wasm32".into()))
    }
    pub fn gpu_info() -> Option<GpuInfo> {
        None
    }
    pub fn available() -> bool {
        false
    }
    pub fn try_solve<T: Scalar>(
        _a: &CsrMatrix<T>,
        _b: &[T],
        _x: &mut [T],
        _alg: GpuKrylov,
        _jacobi: bool,
        _opts: &SolverOptions,
        _device: Device,
    ) -> Option<SolveStats> {
        None
    }
}
#[cfg(target_arch = "wasm32")]
pub use unavailable::{available, gpu_info, status, try_solve};

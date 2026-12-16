//! GPU sparse matrix-vector product and GPU-resident Krylov solver policy (`omp-core`).
//!
//! The `wgpu` compute implementation lives in `omp-render::pde_gpu` and registers itself via
//! [`register_backend`], keeping `omp-core` (and `omp-fmu`) free of `wgpu` and GPU shaders.

mod policy;

pub use policy::{
    AUTO_MIN_NNZ, Device, GpuError, GpuInfo, GpuKrylov, Precision, auto_min_nnz, disabled_by_env, disabled_value,
    min_nnz_from, resolve_precision, wants_gpu,
};

use crate::pde::krylov::{SolveStats, SolverOptions};
use crate::pde::sparse::{CsrMatrix, Scalar};
use std::any::{Any, TypeId};
use std::sync::OnceLock;

/// Native `wgpu` backend hooks registered by `omp-render::pde_gpu`.
pub struct GpuBackend {
    pub status: fn() -> Result<GpuInfo, GpuError>,
    pub try_solve_f64:
        fn(&CsrMatrix<f64>, &[f64], &mut [f64], GpuKrylov, bool, &SolverOptions, Device) -> Option<SolveStats>,
}

static BACKEND: OnceLock<GpuBackend> = OnceLock::new();

pub fn register_backend(backend: GpuBackend) {
    let _ = BACKEND.set(backend);
}

pub fn status() -> Result<GpuInfo, GpuError> {
    match BACKEND.get() {
        Some(b) => (b.status)(),
        None => Err(GpuError::NoAdapter("GPU PDE backend not registered (headless core)".into())),
    }
}

pub fn gpu_info() -> Option<GpuInfo> {
    status().ok()
}

pub fn available() -> bool {
    status().is_ok()
}

pub fn try_solve<T: Scalar>(
    a: &CsrMatrix<T>,
    b: &[T],
    x: &mut [T],
    alg: GpuKrylov,
    jacobi: bool,
    opts: &SolverOptions,
    device: Device,
) -> Option<SolveStats> {
    if TypeId::of::<T>() != TypeId::of::<f64>() {
        return None;
    }
    let backend = BACKEND.get()?;
    let a64 = (a as &dyn Any).downcast_ref::<CsrMatrix<f64>>()?;
    // SAFETY: TypeId check above proves T is f64.
    let b64 = unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f64, b.len()) };
    let x64 = unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut f64, x.len()) };
    (backend.try_solve_f64)(a64, b64, x64, alg, jacobi, opts, device)
}

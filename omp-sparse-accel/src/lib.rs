//! Shared native sparse-direct and dense BLAS/LAPACK acceleration crate for OpenMultiPhysics.
//!
//! Unifies Apple Accelerate (macOS AMX / SME sparse Cholesky, LDLᵀ, LU/QR, BLAS-3, LAPACK),
//! dynamic Intel oneMKL (`mkl_rt`, using thread-local `mkl_set_num_threads_local` to prevent
//! oversubscription inside Rayon pools), and a portable pure-Rust `faer` fallback with zero
//! Chrono dependency.
//!
//! * [`runtime`]: OpenMP `KMP_BLOCKTIME` setup, concurrent-solve thread-budget tracking, and OS
//!   physical memory footprint reporting.
//! * [`real`]: real `f64` sparse direct solvers (`NativeSparseFactor` with numeric refactorization)
//!   and dense BLAS-3/LAPACK dispatch used by `omp-core::pde::accel`.
//! * [`complex_sym`]: complex symmetric FE direct solver (`Backend`, `SolverCache`, `FactoredFe`)
//!   used by `wbm::sparse`.

pub mod complex_sym;
pub mod real;
pub mod runtime;

pub use runtime::{
    ParallelSolves, active_parallel_solves, init_runtime, parallel_solves, process_footprint_bytes,
};

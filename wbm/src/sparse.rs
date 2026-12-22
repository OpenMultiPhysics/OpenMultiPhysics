//! Sparse direct solution of the complex symmetric FE matrix of the hybrid FE–WB method
//! (Bergen 2010, eq. 7.19–7.22): A X = R for the n + 1 right-hand sides [C_FE-WB | f_FE].
//!
//! Thin compatibility wrapper delegating all native Apple Accelerate, dynamic Intel oneMKL
//! (`mkl_rt`), and portable `faer` implementations to [`omp_sparse_accel`].

pub use omp_sparse_accel::complex_sym::{
    Backend, FactoredFe, SolverCache, solve, solve_in_place_cancel,
};
pub use omp_sparse_accel::runtime::{
    ParallelSolves, active_parallel_solves, init_runtime, parallel_solves, process_footprint_bytes,
};

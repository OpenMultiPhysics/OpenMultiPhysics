//! Runtime OpenMP / MKL threading coordination and process memory footprint queries.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Number of frequencies / solves currently running concurrently across active sweeps in the process.
static PARALLEL_SOLVES: AtomicUsize = AtomicUsize::new(0);

/// Tells native multithreaded solvers (MKL Pardiso) that `n` solves run concurrently, so each
/// uses about `cores / n` threads instead of oversubscribing the machine via busy-waiting OpenMP
/// worker pools. Concurrent scopes add up; dropping the returned guard decrements `n`.
pub fn parallel_solves(n: usize) -> ParallelSolves {
    let n = n.max(1);
    PARALLEL_SOLVES.fetch_add(n, Ordering::Relaxed);
    ParallelSolves(n)
}

/// Guard returned by [`parallel_solves`].
pub struct ParallelSolves(usize);

impl Drop for ParallelSolves {
    fn drop(&mut self) {
        PARALLEL_SOLVES.fetch_sub(self.0, Ordering::Relaxed);
    }
}

/// Number of solves currently registered as running concurrently.
pub fn active_parallel_solves() -> usize {
    PARALLEL_SOLVES.load(Ordering::Relaxed)
}

/// One-time hook retained for callers that initialize sparse-solver runtime state.
///
/// Environment mutation (`std::env::set_var`) is intentionally avoided here because lazy solver
/// entrypoints may execute after Rayon/worker threads have already spawned.
pub fn init_runtime() {}

/// Current process physical memory footprint / resident set size in bytes, when available.
pub fn process_footprint_bytes() -> Option<u64> {
    #[cfg(omp_sparse_accelerate)]
    {
        unsafe extern "C" {
            fn omp_sa_process_footprint_bytes() -> std::os::raw::c_ulonglong;
        }
        // SAFETY: side-effect-free Mach `task_info` wrapper taking no pointers.
        let b = unsafe { omp_sa_process_footprint_bytes() as u64 };
        (b > 0).then_some(b)
    }
    #[cfg(all(not(omp_sparse_accelerate), target_os = "linux"))]
    {
        let text = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
                return Some(kb.saturating_mul(1024));
            }
        }
        None
    }
    #[cfg(all(not(omp_sparse_accelerate), not(target_os = "linux")))]
    {
        None
    }
}

/// Hints whether BLAS operations on the calling context should run single-threaded (useful inside
/// outer Rayon worker loops). On Intel oneMKL builds this uses `mkl_set_num_threads_local`.
pub fn set_blas_single_threaded(single: bool) {
    #[cfg(omp_sparse_accelerate)]
    {
        unsafe extern "C" {
            fn omp_sa_set_blas_single_threaded(single: std::os::raw::c_int);
        }
        // SAFETY: plain integer flag passed to Accelerate `BLASSetThreading`.
        unsafe { omp_sa_set_blas_single_threaded(i32::from(single)) };
    }
    #[cfg(all(not(omp_sparse_accelerate), omp_sparse_mkl))]
    {
        unsafe extern "C" {
            fn mkl_set_num_threads_local(nthreads: std::os::raw::c_int) -> std::os::raw::c_int;
        }
        // SAFETY: thread-local oneMKL thread cap; `0` restores default.
        unsafe { mkl_set_num_threads_local(if single { 1 } else { 0 }) };
    }
    #[cfg(all(not(omp_sparse_accelerate), not(omp_sparse_mkl)))]
    {
        let _ = single;
    }
}

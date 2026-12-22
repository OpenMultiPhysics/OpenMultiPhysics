//! Real `f64` sparse direct solvers (Cholesky, LDLᵀ, LU/QR with numeric refactorization) and
//! dense BLAS-3/LAPACK acceleration backed by Apple Accelerate, dynamic Intel oneMKL (`mkl_rt`),
//! or pure-Rust `faer`.

use std::ffi::c_void;
use std::os::raw::{c_double, c_int};

use faer::linalg::solvers::Solve;
use faer::{Accum, Mat, Par, Side};

/// Minimum matrix dimension `n` for automatic native sparse-direct dispatch (`OMP_PDE_BACKEND=auto`).
pub const SPARSE_AUTO_THRESHOLD: usize = 64;
/// Minimum `m * n * k` flop product for automatic native dense GEMM dispatch.
pub const DENSE_GEMM_AUTO_THRESHOLD: usize = 32_768;
/// Minimum matrix dimension `n` for automatic native dense linear solve dispatch.
pub const DENSE_SOLVE_AUTO_THRESHOLD: usize = 48;

/// Available CPU matrix-engine backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuMatrixBackend {
    /// Pure-Rust `faer` fallback.
    Faer,
    /// Apple Accelerate (AMX / M4+ SME sparse solvers, BLAS-3, LAPACK).
    Accelerate,
    /// Intel oneMKL (Pardiso sparse direct, BLAS-3, LAPACK via dynamic `mkl_rt`).
    Mkl,
}

impl CpuMatrixBackend {
    /// Short lowercase identifier for logs and solver diagnostics.
    pub fn as_str(self) -> &'static str {
        match self {
            CpuMatrixBackend::Faer => "faer",
            CpuMatrixBackend::Accelerate => "accelerate",
            CpuMatrixBackend::Mkl => "mkl",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EnvMode {
    Auto,
    Force(CpuMatrixBackend),
}

pub(crate) fn parse_env_mode_str(val: &str) -> EnvMode {
    match val.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => EnvMode::Auto,
        "faer" => EnvMode::Force(CpuMatrixBackend::Faer),
        "accelerate" | "amx" | "sme" => EnvMode::Force(CpuMatrixBackend::Accelerate),
        "mkl" | "pardiso" => EnvMode::Force(CpuMatrixBackend::Mkl),
        _ => EnvMode::Auto,
    }
}

fn env_mode() -> EnvMode {
    match std::env::var("OMP_PDE_BACKEND") {
        Ok(v) => parse_env_mode_str(&v),
        Err(_) => EnvMode::Auto,
    }
}

/// Returns the native matrix engine compiled into `omp-sparse-accel` (`Faer` if none).
pub fn compiled_backend() -> CpuMatrixBackend {
    #[cfg(omp_sparse_accelerate)]
    {
        CpuMatrixBackend::Accelerate
    }
    #[cfg(all(not(omp_sparse_accelerate), omp_sparse_mkl))]
    {
        CpuMatrixBackend::Mkl
    }
    #[cfg(all(not(omp_sparse_accelerate), not(omp_sparse_mkl)))]
    {
        CpuMatrixBackend::Faer
    }
}

/// Returns the active CPU matrix backend after applying `OMP_PDE_BACKEND`.
pub fn active_backend() -> CpuMatrixBackend {
    let compiled = compiled_backend();
    match env_mode() {
        EnvMode::Auto => compiled,
        EnvMode::Force(CpuMatrixBackend::Faer) => CpuMatrixBackend::Faer,
        EnvMode::Force(req) => {
            if req == compiled {
                req
            } else {
                CpuMatrixBackend::Faer
            }
        }
    }
}

/// Returns the short lowercase name of [`active_backend`].
pub fn backend_name() -> &'static str {
    active_backend().as_str()
}

/// Returns `true` when a sparse direct solve of size `n` should dispatch to the native backend.
pub fn should_use_native_sparse(n: usize) -> bool {
    if n == 0 || n > i32::MAX as usize {
        return false;
    }
    let compiled = compiled_backend();
    if compiled == CpuMatrixBackend::Faer {
        return false;
    }
    match env_mode() {
        EnvMode::Auto => n >= SPARSE_AUTO_THRESHOLD,
        EnvMode::Force(CpuMatrixBackend::Faer) => false,
        EnvMode::Force(req) => req == compiled,
    }
}

/// Returns `true` when a sparse direct solve of size `n` with an optional per-call backend
/// override should dispatch to the native backend.
pub fn should_use_native_sparse_for(n: usize, requested: Option<CpuMatrixBackend>) -> bool {
    if n == 0 || n > i32::MAX as usize {
        return false;
    }
    match requested {
        None => should_use_native_sparse(n),
        Some(CpuMatrixBackend::Faer) => false,
        Some(req) => req == compiled_backend(),
    }
}

fn should_use_native_dense_gemm(m: usize, n: usize, k: usize, requested: Option<CpuMatrixBackend>) -> bool {
    if m == 0 || n == 0 || k == 0 || m > i32::MAX as usize || n > i32::MAX as usize || k > i32::MAX as usize {
        return false;
    }
    let compiled = compiled_backend();
    if compiled == CpuMatrixBackend::Faer {
        return false;
    }
    match requested {
        Some(CpuMatrixBackend::Faer) => false,
        Some(req) => req == compiled,
        None => match env_mode() {
            EnvMode::Auto => m.saturating_mul(n).saturating_mul(k) >= DENSE_GEMM_AUTO_THRESHOLD,
            EnvMode::Force(CpuMatrixBackend::Faer) => false,
            EnvMode::Force(req) => req == compiled,
        },
    }
}

fn should_use_native_dense_solve(n: usize, nrhs: usize, requested: Option<CpuMatrixBackend>) -> bool {
    if n == 0 || nrhs == 0 || n > i32::MAX as usize || nrhs > i32::MAX as usize {
        return false;
    }
    let compiled = compiled_backend();
    if compiled == CpuMatrixBackend::Faer {
        return false;
    }
    match requested {
        Some(CpuMatrixBackend::Faer) => false,
        Some(req) => req == compiled,
        None => match env_mode() {
            EnvMode::Auto => n >= DENSE_SOLVE_AUTO_THRESHOLD,
            EnvMode::Force(CpuMatrixBackend::Faer) => false,
            EnvMode::Force(req) => req == compiled,
        },
    }
}

/// Requested sparse factorization type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum SparseKind {
    /// Symmetric positive definite Cholesky (L L^T); lower triangle only is passed to the engine.
    Cholesky = 0,
    /// Symmetric indefinite LDL^T with pivoting; lower triangle only is passed to the engine.
    Ldlt = 1,
    /// General unsymmetric LU (falls back to sparse QR on older macOS without LUTPP).
    Lu = 2,
}

/// Actual factorization algorithm used by the native sparse backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActualFactorKind {
    Cholesky,
    Ldlt,
    Lu,
    Qr,
}

#[cfg(omp_sparse_accelerate)]
mod backend {
    use super::*;

    // SAFETY: C symbols compiled from `native/accel.c` into `omp_sparse_accel_native` on macOS.
    unsafe extern "C" {
        fn omp_sa_sparse_factor(
            n: i32,
            col_ptr: *const i64,
            row_idx: *const i32,
            vals: *const c_double,
            kind: i32,
            out_actual_kind: *mut i32,
        ) -> *mut c_void;
        fn omp_sa_sparse_refactor(handle: *mut c_void, vals: *const c_double, nnz: c_int) -> c_int;
        fn omp_sa_sparse_solve(
            handle: *mut c_void,
            n: i32,
            nrhs: i32,
            rhs_col_major: *const c_double,
            sol_col_major: *mut c_double,
        ) -> i32;
        fn omp_sa_sparse_free(handle: *mut c_void);
        fn omp_sa_dense_dgemm(
            m: i32,
            n: i32,
            k: i32,
            alpha: c_double,
            a_col: *const c_double,
            lda: i32,
            b_col: *const c_double,
            ldb: i32,
            beta: c_double,
            c_col: *mut c_double,
            ldc: i32,
        ) -> i32;
        fn omp_sa_dense_solve(
            n: i32,
            nrhs: i32,
            a_col_inout: *mut c_double,
            b_col_inout: *mut c_double,
            spd: i32,
        ) -> i32;
    }

    pub fn sparse_factor(
        n: i32,
        col_ptr: &[i64],
        row_idx: &[i32],
        vals: &[f64],
        kind: i32,
        out_actual_kind: &mut i32,
    ) -> *mut c_void {
        // SAFETY: caller validated CSC arrays have matching lengths and strictly sorted rows.
        unsafe {
            omp_sa_sparse_factor(n, col_ptr.as_ptr(), row_idx.as_ptr(), vals.as_ptr(), kind, out_actual_kind)
        }
    }

    pub fn sparse_refactor(handle: *mut c_void, vals: &[f64]) -> i32 {
        // SAFETY: `handle` is live and `vals.len()` equals the factorized `nnz`.
        unsafe { omp_sa_sparse_refactor(handle, vals.as_ptr(), vals.len() as c_int) }
    }

    pub fn sparse_solve(handle: *mut c_void, n: i32, nrhs: i32, rhs: &[f64], sol: &mut [f64]) -> i32 {
        // SAFETY: `handle` is live and `rhs`/`sol` hold `n * nrhs` contiguous column-major doubles.
        unsafe { omp_sa_sparse_solve(handle, n, nrhs, rhs.as_ptr(), sol.as_mut_ptr()) }
    }

    pub fn sparse_free(handle: *mut c_void) {
        // SAFETY: `handle` was returned by `sparse_factor` and is freed at most once.
        unsafe { omp_sa_sparse_free(handle) };
    }

    pub fn dense_dgemm(m: i32, n: i32, k: i32, a_col: &[f64], b_col: &[f64], c_col: &mut [f64]) -> i32 {
        // SAFETY: column-major buffers have exact dimensions `m*k`, `k*n`, `m*n`.
        unsafe {
            omp_sa_dense_dgemm(m, n, k, 1.0, a_col.as_ptr(), m, b_col.as_ptr(), k, 0.0, c_col.as_mut_ptr(), m)
        }
    }

    pub fn dense_solve(n: i32, nrhs: i32, a_col: &mut [f64], b_col: &mut [f64], spd: i32) -> i32 {
        // SAFETY: column-major buffers have exact dimensions `n*n` and `n*nrhs`.
        unsafe { omp_sa_dense_solve(n, nrhs, a_col.as_mut_ptr(), b_col.as_mut_ptr(), spd) }
    }
}

#[cfg(all(not(omp_sparse_accelerate), omp_sparse_mkl))]
mod backend {
    use super::*;
    use std::sync::Mutex;

    // SAFETY: Intel oneMKL single dynamic library `mkl_rt` C ABI (LP64 / 32-bit MKL_INT).
    unsafe extern "C" {
        fn pardiso(
            pt: *mut *mut c_void,
            maxfct: *const c_int,
            mnum: *const c_int,
            mtype: *const c_int,
            phase: *const c_int,
            n: *const c_int,
            a: *const c_void,
            ia: *const c_int,
            ja: *const c_int,
            perm: *mut c_int,
            nrhs: *const c_int,
            iparm: *mut c_int,
            msglvl: *const c_int,
            b: *mut c_void,
            x: *mut c_void,
            error: *mut c_int,
        );
        fn mkl_get_max_threads() -> c_int;
        fn mkl_set_num_threads_local(nthreads: c_int) -> c_int;
        fn cblas_dgemm(
            layout: c_int,
            transa: c_int,
            transb: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: c_double,
            a: *const c_double,
            lda: c_int,
            b: *const c_double,
            ldb: c_int,
            beta: c_double,
            c: *mut c_double,
            ldc: c_int,
        );
        #[cfg_attr(not(target_os = "windows"), link_name = "dposv_")]
        fn dposv(
            uplo: *const u8,
            n: *const c_int,
            nrhs: *const c_int,
            a: *mut c_double,
            lda: *const c_int,
            b: *mut c_double,
            ldb: *const c_int,
            info: *mut c_int,
        );
        #[cfg_attr(not(target_os = "windows"), link_name = "dgesv_")]
        fn dgesv(
            n: *const c_int,
            nrhs: *const c_int,
            a: *mut c_double,
            lda: *const c_int,
            ipiv: *mut c_int,
            b: *mut c_double,
            ldb: *const c_int,
            info: *mut c_int,
        );
    }

    const CBLAS_COL_MAJOR: c_int = 102;
    const CBLAS_NO_TRANS: c_int = 111;

    struct LocalThreadsGuard;
    impl Drop for LocalThreadsGuard {
        fn drop(&mut self) {
            // SAFETY: restores calling thread's MKL thread count to default.
            unsafe { mkl_set_num_threads_local(0) };
        }
    }

    fn scoped_mkl_threads(n: usize) -> LocalThreadsGuard {
        let concurrent = crate::runtime::active_parallel_solves().max(1);
        // SAFETY: side-effect-free query of MKL's max thread count.
        let max_t = unsafe { mkl_get_max_threads() }.max(1) as usize;
        let threads = (max_t / concurrent).min((n / 2500).max(1)).max(1) as c_int;
        // SAFETY: thread-local oneMKL thread cap avoiding Rayon x OpenMP oversubscription.
        unsafe { mkl_set_num_threads_local(threads) };
        LocalThreadsGuard
    }

    struct MklRealState {
        pt: [*mut c_void; 64],
        iparm: [c_int; 64],
        a: Vec<f64>,
        perm: Vec<c_int>,
        initialized: bool,
    }

    struct MklRealHandle {
        n: c_int,
        mtype: c_int,
        orig_nnz: usize,
        ia: Vec<c_int>,
        ja: Vec<c_int>,
        csc_to_csr: Vec<usize>,
        state: Mutex<MklRealState>,
    }

    impl Drop for MklRealHandle {
        fn drop(&mut self) {
            let st = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
            if st.initialized || st.pt.iter().any(|p| !p.is_null()) {
                let (maxfct, mnum, phase, nrhs, msglvl) = (1, 1, -1, 0, 0);
                let mut err: c_int = 0;
                // SAFETY: releases Pardiso internal allocations associated with `st.pt`.
                unsafe {
                    pardiso(
                        st.pt.as_mut_ptr(),
                        &maxfct,
                        &mnum,
                        &self.mtype,
                        &phase,
                        &self.n,
                        std::ptr::null(),
                        self.ia.as_ptr(),
                        self.ja.as_ptr(),
                        st.perm.as_mut_ptr(),
                        &nrhs,
                        st.iparm.as_mut_ptr(),
                        &msglvl,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        &mut err,
                    );
                }
                st.initialized = false;
            }
        }
    }

    pub fn sparse_factor(
        n: i32,
        col_ptr: &[i64],
        row_idx: &[i32],
        vals: &[f64],
        kind: i32,
        out_actual_kind: &mut i32,
    ) -> *mut c_void {
        crate::runtime::init_runtime();
        let (mtype, sym, actual) = match kind {
            0 => (2, true, 0),
            1 => (-2, true, 1),
            2 => (11, false, 2),
            _ => return std::ptr::null_mut(),
        };
        let nu = n as usize;
        let nnz = vals.len();
        if nnz > c_int::MAX as usize {
            return std::ptr::null_mut();
        }
        let mut ia: Vec<c_int>;
        let mut ja: Vec<c_int>;
        let mut a: Vec<f64>;
        let mut csc_to_csr = vec![0usize; nnz];

        if sym {
            // Lower-triangle CSC equals upper-triangle CSR. Pardiso requires explicit diagonal entries.
            let mut extra = 0usize;
            for j in 0..nu {
                let s = col_ptr[j] as usize;
                let e = col_ptr[j + 1] as usize;
                if s == e || row_idx[s] > j as i32 {
                    extra += 1;
                }
            }
            if nnz + extra > c_int::MAX as usize {
                return std::ptr::null_mut();
            }
            ia = Vec::with_capacity(nu + 1);
            ja = Vec::with_capacity(nnz + extra);
            a = Vec::with_capacity(nnz + extra);
            ia.push(0);
            for j in 0..nu {
                let s = col_ptr[j] as usize;
                let e = col_ptr[j + 1] as usize;
                if s == e || row_idx[s] > j as i32 {
                    ja.push(j as c_int);
                    a.push(0.0);
                }
                for k in s..e {
                    csc_to_csr[k] = a.len();
                    ja.push(row_idx[k] as c_int);
                    a.push(vals[k]);
                }
                ia.push(ja.len() as c_int);
            }
        } else {
            ia = vec![0; nu + 1];
            for &r in row_idx {
                ia[r as usize + 1] += 1;
            }
            for i in 0..nu {
                ia[i + 1] += ia[i];
            }
            let mut next = ia.clone();
            ja = vec![0; nnz];
            a = vec![0.0; nnz];
            for j in 0..nu {
                for k in (col_ptr[j] as usize)..(col_ptr[j + 1] as usize) {
                    let dst = next[row_idx[k] as usize] as usize;
                    ja[dst] = j as c_int;
                    a[dst] = vals[k];
                    csc_to_csr[k] = dst;
                    next[row_idx[k] as usize] += 1;
                }
            }
        }

        let _threads = scoped_mkl_threads(nu);
        let mut iparm = [0 as c_int; 64];
        iparm[0] = 1;
        iparm[1] = 2; // METIS ordering
        iparm[9] = if sym { 8 } else { 13 };
        iparm[10] = 1;
        iparm[12] = if mtype == 2 { 0 } else { 1 };
        iparm[34] = 1; // 0-based CSR indexing

        let h = Box::new(MklRealHandle {
            n: n as c_int,
            mtype,
            orig_nnz: nnz,
            ia,
            ja,
            csc_to_csr,
            state: Mutex::new(MklRealState {
                pt: [std::ptr::null_mut(); 64],
                iparm,
                a,
                perm: vec![0; nu],
                initialized: false,
            }),
        });
        let (maxfct, mnum, phase, nrhs, msglvl) = (1, 1, 12, 0, 0);
        let mut err: c_int = 0;
        {
            let mut st = h.state.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: CSR arrays (`ia`, `ja`, `a`) are valid 0-based arrays with explicit diagonal for symmetric modes.
            unsafe {
                pardiso(
                    st.pt.as_mut_ptr(),
                    &maxfct,
                    &mnum,
                    &h.mtype,
                    &phase,
                    &h.n,
                    st.a.as_ptr() as *const c_void,
                    h.ia.as_ptr(),
                    h.ja.as_ptr(),
                    st.perm.as_mut_ptr(),
                    &nrhs,
                    st.iparm.as_mut_ptr(),
                    &msglvl,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut err,
                );
            }
            if err != 0 {
                drop(st);
                // Dropping `h` runs phase -1 cleanup if Pardiso partially populated `pt`.
                return std::ptr::null_mut();
            }
            st.initialized = true;
        }
        *out_actual_kind = actual;
        Box::into_raw(h) as *mut c_void
    }

    pub fn sparse_refactor(handle: *mut c_void, vals: &[f64]) -> i32 {
        if handle.is_null() {
            return -1;
        }
        // SAFETY: `handle` is a live `MklRealHandle` allocated by `sparse_factor`; shared ref only, mutable state guarded by `state` mutex.
        let h = unsafe { &*(handle as *const MklRealHandle) };
        if vals.len() != h.orig_nnz {
            return -1;
        }
        let mut st = h.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.initialized {
            return -1;
        }
        let _threads = scoped_mkl_threads(h.n as usize);
        for (k, &v) in vals.iter().enumerate() {
            st.a[h.csc_to_csr[k]] = v;
        }
        let (maxfct, mnum, phase, nrhs, msglvl) = (1, 1, 22, 0, 0);
        let mut err: c_int = 0;
        // SAFETY: numeric-only Pardiso phase 22 reusing symbolic factorization in `st.pt`.
        unsafe {
            pardiso(
                st.pt.as_mut_ptr(),
                &maxfct,
                &mnum,
                &h.mtype,
                &phase,
                &h.n,
                st.a.as_ptr() as *const c_void,
                h.ia.as_ptr(),
                h.ja.as_ptr(),
                st.perm.as_mut_ptr(),
                &nrhs,
                st.iparm.as_mut_ptr(),
                &msglvl,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut err,
            );
        }
        if err != 0 { -2 } else { 0 }
    }

    pub fn sparse_solve(handle: *mut c_void, n: i32, nrhs: i32, rhs: &[f64], sol: &mut [f64]) -> i32 {
        if handle.is_null() || n <= 0 || nrhs <= 0 {
            return -1;
        }
        // SAFETY: `handle` is a live `MklRealHandle`; shared ref only, mutex serializes Pardiso back-solve calls without aliasing `&mut`.
        let h = unsafe { &*(handle as *const MklRealHandle) };
        if n != h.n {
            return -2;
        }
        let mut st = h.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.initialized {
            return -2;
        }
        let _threads = scoped_mkl_threads(n as usize);
        let mut b_copy = rhs.to_vec();
        let (maxfct, mnum, phase, msglvl) = (1, 1, 33, 0);
        let mut err: c_int = 0;
        // SAFETY: `b_copy` and `sol` each contain `n * nrhs` doubles.
        unsafe {
            pardiso(
                st.pt.as_mut_ptr(),
                &maxfct,
                &mnum,
                &h.mtype,
                &phase,
                &h.n,
                st.a.as_ptr() as *const c_void,
                h.ia.as_ptr(),
                h.ja.as_ptr(),
                st.perm.as_mut_ptr(),
                &nrhs,
                st.iparm.as_mut_ptr(),
                &msglvl,
                b_copy.as_mut_ptr() as *mut c_void,
                sol.as_mut_ptr() as *mut c_void,
                &mut err,
            );
        }
        if err != 0 { -2 } else { 0 }
    }

    pub fn sparse_free(handle: *mut c_void) {
        if !handle.is_null() {
            // SAFETY: reclaims the Box created in `sparse_factor` exactly once.
            unsafe { drop(Box::from_raw(handle as *mut MklRealHandle)) };
        }
    }

    pub fn dense_dgemm(m: i32, n: i32, k: i32, a_col: &[f64], b_col: &[f64], c_col: &mut [f64]) -> i32 {
        crate::runtime::init_runtime();
        let _threads = scoped_mkl_threads((m.max(n).max(k)) as usize);
        // SAFETY: column-major slices match exact `(m, k)`, `(k, n)`, `(m, n)` dimensions.
        unsafe {
            cblas_dgemm(
                CBLAS_COL_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                m,
                n,
                k,
                1.0,
                a_col.as_ptr(),
                m,
                b_col.as_ptr(),
                k,
                0.0,
                c_col.as_mut_ptr(),
                m,
            );
        }
        0
    }

    pub fn dense_solve(n: i32, nrhs: i32, a_col: &mut [f64], b_col: &mut [f64], spd: i32) -> i32 {
        crate::runtime::init_runtime();
        let _threads = scoped_mkl_threads(n as usize);
        let mut info: c_int = 0;
        if spd != 0 {
            let a_backup = a_col.to_vec();
            let uplo: u8 = b'L';
            // SAFETY: `a_col` has `n*n` doubles and `b_col` has `n*nrhs` doubles.
            unsafe { dposv(&uplo, &n, &nrhs, a_col.as_mut_ptr(), &n, b_col.as_mut_ptr(), &n, &mut info) };
            if info == 0 {
                return 0;
            }
            a_col.copy_from_slice(&a_backup);
        }
        let mut ipiv = vec![0 as c_int; n as usize];
        info = 0;
        // SAFETY: `a_col` has `n*n` doubles, `ipiv` has `n` ints, `b_col` has `n*nrhs` doubles.
        unsafe { dgesv(&n, &nrhs, a_col.as_mut_ptr(), &n, ipiv.as_mut_ptr(), b_col.as_mut_ptr(), &n, &mut info) };
        info
    }
}

#[cfg(all(not(omp_sparse_accelerate), not(omp_sparse_mkl)))]
mod backend {
    use super::*;

    pub fn sparse_factor(
        _n: i32,
        _col_ptr: &[i64],
        _row_idx: &[i32],
        _vals: &[f64],
        _kind: i32,
        _out_actual_kind: &mut i32,
    ) -> *mut c_void {
        std::ptr::null_mut()
    }
    pub fn sparse_refactor(_handle: *mut c_void, _vals: &[f64]) -> i32 {
        -1
    }
    pub fn sparse_solve(_handle: *mut c_void, _n: i32, _nrhs: i32, _rhs: &[f64], _sol: &mut [f64]) -> i32 {
        -1
    }
    pub fn sparse_free(_handle: *mut c_void) {}
    pub fn dense_dgemm(_m: i32, _n: i32, _k: i32, _a_col: &[f64], _b_col: &[f64], _c_col: &mut [f64]) -> i32 {
        -1
    }
    pub fn dense_solve(_n: i32, _nrhs: i32, _a_col: &mut [f64], _b_col: &mut [f64], _spd: i32) -> i32 {
        -1
    }
}

/// Owned, thread-safe real sparse direct factorization backed by Apple Accelerate or Intel oneMKL.
pub struct NativeSparseFactor {
    handle: *mut c_void,
    n: usize,
    nnz: usize,
    kind: SparseKind,
    backend_kind: CpuMatrixBackend,
    actual_kind: ActualFactorKind,
}

// SAFETY: Accelerate `SparseOpaqueFactorization_Double` allows concurrent `SparseSolve` calls with
// caller-local RHS buffers; MKL Pardiso guards `pardiso` calls with a per-handle `Mutex`.
unsafe impl Send for NativeSparseFactor {}
// SAFETY: same concurrency contract as `Send` above; drop requires exclusive `&mut self`.
unsafe impl Sync for NativeSparseFactor {}

impl Drop for NativeSparseFactor {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            backend::sparse_free(self.handle);
            self.handle = std::ptr::null_mut();
        }
    }
}

impl NativeSparseFactor {
    pub fn n(&self) -> usize {
        self.n
    }

    pub fn nnz(&self) -> usize {
        self.nnz
    }

    pub fn requested_kind(&self) -> SparseKind {
        self.kind
    }

    pub fn backend(&self) -> CpuMatrixBackend {
        self.backend_kind
    }

    pub fn actual_kind(&self) -> ActualFactorKind {
        self.actual_kind
    }

    pub fn is_cholesky(&self) -> bool {
        self.actual_kind == ActualFactorKind::Cholesky
    }

    pub fn label(&self) -> &'static str {
        match (self.backend_kind, self.actual_kind) {
            (CpuMatrixBackend::Accelerate, ActualFactorKind::Cholesky) => "accelerate cholesky",
            (CpuMatrixBackend::Accelerate, ActualFactorKind::Ldlt) => "accelerate ldlt",
            (CpuMatrixBackend::Accelerate, ActualFactorKind::Lu) => "accelerate lu",
            (CpuMatrixBackend::Accelerate, ActualFactorKind::Qr) => "accelerate qr",
            (CpuMatrixBackend::Mkl, ActualFactorKind::Cholesky) => "mkl cholesky",
            (CpuMatrixBackend::Mkl, ActualFactorKind::Ldlt) => "mkl ldlt",
            (CpuMatrixBackend::Mkl, ActualFactorKind::Lu) => "mkl lu",
            (CpuMatrixBackend::Mkl, ActualFactorKind::Qr) => "mkl qr",
            (CpuMatrixBackend::Faer, _) => "faer",
        }
    }

    /// Factorizes an `n x n` 0-based CSC matrix, performing full structural validation.
    pub fn factor_from_csc(
        n: usize,
        col_ptr: &[i64],
        row_idx: &[i32],
        vals: &[f64],
        kind: SparseKind,
    ) -> Result<Self, String> {
        if n == 0 || n > i32::MAX as usize {
            return Err(format!("native sparse factor: invalid dimension {n}"));
        }
        if col_ptr.len() != n + 1 || col_ptr[0] != 0 {
            return Err("native sparse factor: invalid CSC col_ptr".into());
        }
        let nnz = col_ptr[n];
        if nnz <= 0 || nnz as usize != row_idx.len() || row_idx.len() != vals.len() {
            return Err("native sparse factor: invalid CSC nnz / array lengths".into());
        }
        let lower_only = matches!(kind, SparseKind::Cholesky | SparseKind::Ldlt);
        let n_i32 = n as i32;
        for j in 0..n {
            let start = col_ptr[j];
            let end = col_ptr[j + 1];
            if end < start || end > nnz {
                return Err(format!("native sparse factor: non-monotonic CSC col_ptr at column {j}"));
            }
            let mut prev_row: i32 = -1;
            for k in (start as usize)..(end as usize) {
                let r = row_idx[k];
                if r < 0 || r >= n_i32 {
                    return Err(format!("native sparse factor: row index {r} out of range 0..{n}"));
                }
                if r <= prev_row {
                    return Err(format!("native sparse factor: row indices not strictly increasing in column {j}"));
                }
                if lower_only && r < j as i32 {
                    return Err(format!(
                        "native sparse factor: upper-triangle entry ({r}, {j}) in symmetric {kind:?} input"
                    ));
                }
                prev_row = r;
            }
        }
        Self::factor_from_csc_validated(n, col_ptr, row_idx, vals, kind)
    }

    /// Factorizes an already-validated 0-based CSC matrix without repeating O(nnz) structural checks.
    pub fn factor_from_csc_validated(
        n: usize,
        col_ptr: &[i64],
        row_idx: &[i32],
        vals: &[f64],
        kind: SparseKind,
    ) -> Result<Self, String> {
        debug_assert!(n > 0 && n <= i32::MAX as usize);
        debug_assert_eq!(col_ptr.len(), n + 1);
        debug_assert_eq!(col_ptr[0], 0);
        debug_assert_eq!(col_ptr[n] as usize, row_idx.len());
        debug_assert_eq!(row_idx.len(), vals.len());
        let backend_kind = compiled_backend();
        if backend_kind == CpuMatrixBackend::Faer {
            return Err("no native sparse matrix backend compiled in".into());
        }
        let mut actual_raw: i32 = -1;
        let handle = backend::sparse_factor(n as i32, col_ptr, row_idx, vals, kind as i32, &mut actual_raw);
        if handle.is_null() {
            return Err(format!("native {} sparse {:?} factorization failed", backend_kind.as_str(), kind));
        }
        let actual_kind = match actual_raw {
            0 => ActualFactorKind::Cholesky,
            1 => ActualFactorKind::Ldlt,
            2 => ActualFactorKind::Lu,
            3 => ActualFactorKind::Qr,
            _ => ActualFactorKind::Lu,
        };
        Ok(Self { handle, n, nnz: vals.len(), kind, backend_kind, actual_kind })
    }

    /// Updates numeric CSC values in place and refactorizes, reusing the cached symbolic factor.
    pub fn refactor(&mut self, vals: &[f64]) -> Result<(), String> {
        if vals.len() != self.nnz {
            return Err(format!("native sparse refactor: vals length {} != expected nnz {}", vals.len(), self.nnz));
        }
        if vals.len() > c_int::MAX as usize {
            return Err(format!("native sparse refactor: nnz {} exceeds c_int::MAX", vals.len()));
        }
        let rc = backend::sparse_refactor(self.handle, vals);
        if rc != 0 {
            return Err(format!(
                "native {} sparse {:?} refactorization failed (code {rc})",
                self.backend_kind.as_str(),
                self.actual_kind
            ));
        }
        Ok(())
    }

    /// Factorizes an `n x n` matrix from `(row, col, val)` triplets.
    pub fn factor_from_triplets(n: usize, triplets: &[(u32, u32, f64)], kind: SparseKind) -> Result<Self, String> {
        let lower_only = matches!(kind, SparseKind::Cholesky | SparseKind::Ldlt);
        let (col_ptr, row_idx, vals) = triplets_to_csc(n, triplets, lower_only)?;
        Self::factor_from_csc_validated(n, &col_ptr, &row_idx, &vals, kind)
    }

    /// Solves `A x = b` writing the solution into `x`.
    pub fn solve_into(&self, b: &[f64], x: &mut [f64]) -> Result<(), String> {
        if b.len() != self.n || x.len() != self.n {
            return Err(format!(
                "native sparse solve: dimension mismatch (n = {}, b = {}, x = {})",
                self.n,
                b.len(),
                x.len()
            ));
        }
        let rc = backend::sparse_solve(self.handle, self.n as i32, 1, b, x);
        if rc != 0 {
            return Err(format!("native {} sparse solve failed (code {rc})", self.backend_kind.as_str()));
        }
        Ok(())
    }

    /// Solves `A x = b` for a single right-hand side.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>, String> {
        let mut x = vec![0.0f64; self.n];
        self.solve_into(b, &mut x)?;
        Ok(x)
    }

    /// Solves `A X = B` for multiple right-hand sides simultaneously.
    pub fn solve_mat(&self, b: &Mat<f64>) -> Result<Mat<f64>, String> {
        if b.nrows() != self.n {
            return Err(format!("native sparse solve_mat: row count {} != matrix size {}", b.nrows(), self.n));
        }
        let nrhs = b.ncols();
        if nrhs == 0 {
            return Ok(Mat::<f64>::zeros(self.n, 0));
        }
        if nrhs > i32::MAX as usize {
            return Err(format!("native sparse solve_mat: nrhs {nrhs} exceeds i32::MAX"));
        }
        let n = self.n;
        let mut rhs_col = vec![0.0f64; n * nrhs];
        for j in 0..nrhs {
            let col = &mut rhs_col[j * n..(j + 1) * n];
            for i in 0..n {
                col[i] = b[(i, j)];
            }
        }
        let mut sol_col = vec![0.0f64; n * nrhs];
        let rc = backend::sparse_solve(self.handle, n as i32, nrhs as i32, &rhs_col, &mut sol_col);
        if rc != 0 {
            return Err(format!("native {} sparse multi-RHS solve failed (code {rc})", self.backend_kind.as_str()));
        }
        Ok(Mat::<f64>::from_fn(n, nrhs, |i, j| sol_col[j * n + i]))
    }
}

/// Converts `(row, col, val)` triplets into a validated 0-based CSC matrix (duplicates summed,
/// rows strictly increasing per column; lower triangle filtered when `lower_only` is `true`).
pub fn triplets_to_csc(
    n: usize,
    triplets: &[(u32, u32, f64)],
    lower_only: bool,
) -> Result<(Vec<i64>, Vec<i32>, Vec<f64>), String> {
    if n == 0 || n > i32::MAX as usize {
        return Err(format!("native sparse factor: invalid dimension {n}"));
    }
    let mut col_counts = vec![0usize; n + 1];
    for &(i, j, _) in triplets {
        let (iu, ju) = (i as usize, j as usize);
        if iu >= n || ju >= n {
            return Err(format!("triplet ({iu}, {ju}) out of range for {n}x{n} matrix"));
        }
        if lower_only && iu < ju {
            continue;
        }
        col_counts[ju + 1] += 1;
    }
    for j in 0..n {
        col_counts[j + 1] += col_counts[j];
    }
    let total = col_counts[n];
    if total == 0 {
        return Err("native sparse factor: matrix has no stored entries".into());
    }
    let mut next = col_counts.clone();
    let mut raw_rows = vec![0i32; total];
    let mut raw_vals = vec![0.0f64; total];
    for &(i, j, v) in triplets {
        let (iu, ju) = (i as usize, j as usize);
        if lower_only && iu < ju {
            continue;
        }
        let p = next[ju];
        raw_rows[p] = iu as i32;
        raw_vals[p] = v;
        next[ju] += 1;
    }

    let mut col_ptr = Vec::with_capacity(n + 1);
    col_ptr.push(0i64);
    let mut row_idx = Vec::with_capacity(total);
    let mut vals = Vec::with_capacity(total);
    let mut col_buf: Vec<(i32, f64)> = Vec::new();
    for j in 0..n {
        col_buf.clear();
        col_buf.extend((col_counts[j]..col_counts[j + 1]).map(|p| (raw_rows[p], raw_vals[p])));
        col_buf.sort_unstable_by_key(|e| e.0);
        let mut k = 0;
        while k < col_buf.len() {
            let r = col_buf[k].0;
            let mut sum = col_buf[k].1;
            k += 1;
            while k < col_buf.len() && col_buf[k].0 == r {
                sum += col_buf[k].1;
                k += 1;
            }
            row_idx.push(r);
            vals.push(sum);
        }
        col_ptr.push(row_idx.len() as i64);
    }
    Ok((col_ptr, row_idx, vals))
}

/// Dense matrix product `C = A * B`, dispatched to Apple Accelerate or Intel oneMKL above
/// `DENSE_GEMM_AUTO_THRESHOLD`, falling back to `faer` with caller-supplied `par`.
pub fn dense_matmul_with_backend(
    a: &Mat<f64>,
    b: &Mat<f64>,
    requested: Option<CpuMatrixBackend>,
    par: Par,
) -> Mat<f64> {
    assert_eq!(a.ncols(), b.nrows(), "dense_matmul: inner dimensions differ");
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();
    if m == 0 || n == 0 || k == 0 {
        return Mat::<f64>::zeros(m, n);
    }
    if should_use_native_dense_gemm(m, n, k, requested) {
        let mut a_col = vec![0.0f64; m * k];
        for j in 0..k {
            let dst = &mut a_col[j * m..(j + 1) * m];
            for i in 0..m {
                dst[i] = a[(i, j)];
            }
        }
        let mut b_col = vec![0.0f64; k * n];
        for j in 0..n {
            let dst = &mut b_col[j * k..(j + 1) * k];
            for i in 0..k {
                dst[i] = b[(i, j)];
            }
        }
        let mut c_col = vec![0.0f64; m * n];
        if backend::dense_dgemm(m as i32, n as i32, k as i32, &a_col, &b_col, &mut c_col) == 0 {
            return Mat::<f64>::from_fn(m, n, |i, j| c_col[j * m + i]);
        }
    }
    let mut c = Mat::<f64>::zeros(m, n);
    faer::linalg::matmul::matmul(c.as_mut(), Accum::Replace, a.as_ref(), b.as_ref(), 1.0, par);
    c
}

/// Dense matrix product `C = A * B` with default `faer::Par::Seq` fallback.
pub fn dense_matmul(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    dense_matmul_with_backend(a, b, None, Par::Seq)
}

/// Solves dense linear system `A X = B`, dispatched to Apple Accelerate or Intel oneMKL LAPACK
/// (`dposv` with fallback to `dgesv` when `spd`) above `DENSE_SOLVE_AUTO_THRESHOLD`, else `faer`.
pub fn dense_solve_with_backend(
    a: &Mat<f64>,
    b: &Mat<f64>,
    spd: bool,
    requested: Option<CpuMatrixBackend>,
) -> Result<Mat<f64>, String> {
    if a.nrows() != a.ncols() {
        return Err(format!("dense_solve: A must be square ({}x{})", a.nrows(), a.ncols()));
    }
    let n = a.nrows();
    if b.nrows() != n {
        return Err(format!("dense_solve: B row count {} != n {n}", b.nrows()));
    }
    let nrhs = b.ncols();
    if n == 0 || nrhs == 0 {
        return Ok(Mat::<f64>::zeros(n, nrhs));
    }
    if should_use_native_dense_solve(n, nrhs, requested) {
        let mut a_col = vec![0.0f64; n * n];
        for j in 0..n {
            let dst = &mut a_col[j * n..(j + 1) * n];
            for i in 0..n {
                dst[i] = a[(i, j)];
            }
        }
        let mut b_col = vec![0.0f64; n * nrhs];
        for j in 0..nrhs {
            let dst = &mut b_col[j * n..(j + 1) * n];
            for i in 0..n {
                dst[i] = b[(i, j)];
            }
        }
        let rc = backend::dense_solve(n as i32, nrhs as i32, &mut a_col, &mut b_col, i32::from(spd));
        if rc == 0 {
            if b_col.iter().any(|v| !v.is_finite()) {
                return Err("dense_solve: non-finite solution (singular matrix)".into());
            }
            return Ok(Mat::<f64>::from_fn(n, nrhs, |i, j| b_col[j * n + i]));
        }
        if rc > 0 {
            return Err(format!("dense_solve: matrix is singular (LAPACK info = {rc})"));
        }
    }

    let x = if spd {
        if let Ok(llt) = a.llt(Side::Lower) {
            Solve::solve(&llt, b)
        } else {
            let lu = a.partial_piv_lu();
            Solve::solve(&lu, b)
        }
    } else {
        let lu = a.partial_piv_lu();
        Solve::solve(&lu, b)
    };
    for j in 0..nrhs {
        for i in 0..n {
            if !x[(i, j)].is_finite() {
                return Err("dense_solve: non-finite solution (singular matrix)".into());
            }
        }
    }
    Ok(x)
}

/// Solves dense linear system `A X = B` with default backend selection.
pub fn dense_solve(a: &Mat<f64>, b: &Mat<f64>, spd: bool) -> Result<Mat<f64>, String> {
    dense_solve_with_backend(a, b, spd, None)
}

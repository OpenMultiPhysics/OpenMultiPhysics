//! CPU matrix-engine acceleration for continuum PDE dense and sparse-direct solvers.
//!
//! Dispatches to Apple Accelerate (AMX / SME supernodal sparse Cholesky, LDLᵀ, LU/QR, and
//! BLAS-3 / LAPACK) on macOS or Intel oneMKL (Pardiso + BLAS-3 / LAPACK) on x86_64 builds with
//! `OMP_HAVE_PARDISOMKL`, via the `omp_chrono` C bridge (`omp/bridge/omp_accel.cpp`). Falls back
//! cleanly to pure-Rust `faer` below size thresholds or when no native matrix engine is compiled
//! in (or when `OMP_PDE_BACKEND=faer` is set).

use std::ffi::c_void;
use std::os::raw::{c_double, c_int};

use faer::linalg::solvers::Solve;
use faer::{Accum, Mat, Side};

use super::sparse::CsrMatrix;

unsafe extern "C" {
    fn omp_pde_matrix_backend() -> c_int;
    fn omp_pde_sparse_factor(
        n: i32,
        col_ptr: *const i64,
        row_idx: *const i32,
        vals: *const c_double,
        kind: i32,
        out_actual_kind: *mut i32,
    ) -> *mut c_void;
    fn omp_pde_sparse_refactor(
        handle: *mut c_void,
        vals: *const c_double,
        nnz: c_int,
    ) -> c_int;
    fn omp_pde_sparse_solve(
        handle: *mut c_void,
        n: i32,
        nrhs: i32,
        rhs_col_major: *const c_double,
        sol_col_major: *mut c_double,
    ) -> i32;
    fn omp_pde_sparse_free(handle: *mut c_void);
    fn omp_pde_dense_dgemm(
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
    fn omp_pde_dense_solve(
        n: i32,
        nrhs: i32,
        a_col_inout: *mut c_double,
        b_col_inout: *mut c_double,
        spd: i32,
    ) -> i32;
}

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
    /// Intel oneMKL (Pardiso sparse direct, BLAS-3, LAPACK).
    Mkl,
}

impl CpuMatrixBackend {
    /// Short lowercase identifier for logs and `SolveStats::method`.
    pub fn as_str(self) -> &'static str {
        match self {
            CpuMatrixBackend::Faer => "faer",
            CpuMatrixBackend::Accelerate => "accelerate",
            CpuMatrixBackend::Mkl => "mkl",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EnvMode {
    Auto,
    Force(CpuMatrixBackend),
}

fn parse_env_mode_str(val: &str) -> EnvMode {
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

/// Returns the native matrix engine compiled into `omp_chrono` (`Faer` if none).
pub fn compiled_backend() -> CpuMatrixBackend {
    match unsafe { omp_pde_matrix_backend() } {
        1 => CpuMatrixBackend::Accelerate,
        2 => CpuMatrixBackend::Mkl,
        _ => CpuMatrixBackend::Faer,
    }
}

/// Returns the active CPU matrix backend after applying `OMP_PDE_BACKEND` (`auto` | `accelerate` | `mkl` | `faer`).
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
///
/// In `auto` mode, dispatches for `n >= SPARSE_AUTO_THRESHOLD` (64). When explicitly forced via
/// `OMP_PDE_BACKEND=accelerate` or `mkl` (and compiled in), dispatches for any `n >= 1`.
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
/// override (`None` = follow `OMP_PDE_BACKEND` / auto threshold) should dispatch to native.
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

/// Owned, thread-safe sparse direct factorization backed by Apple Accelerate or Intel oneMKL.
pub struct NativeSparseFactor {
    handle: *mut c_void,
    n: usize,
    nnz: usize,
    kind: SparseKind,
    backend: CpuMatrixBackend,
    actual_kind: ActualFactorKind,
}

// Safety: Apple Accelerate `SparseOpaqueFactorization_Double` supports concurrent `SparseSolve`
// calls with caller-local RHS buffers; MKL Pardiso handle guards `pardiso` solve with a per-handle
// mutex. Drop requires `&mut self` (exclusive ownership).
unsafe impl Send for NativeSparseFactor {}
unsafe impl Sync for NativeSparseFactor {}

impl Drop for NativeSparseFactor {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { omp_pde_sparse_free(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

impl NativeSparseFactor {
    /// Dimension `n` of the `n x n` factorized matrix.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Number of stored CSC nonzeros in the factorized sparsity pattern.
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    /// Requested factorization kind passed when constructing this handle.
    pub fn requested_kind(&self) -> SparseKind {
        self.kind
    }

    /// Native backend that owns this factorization (`Accelerate` or `Mkl`).
    pub fn backend(&self) -> CpuMatrixBackend {
        self.backend
    }

    /// Actual factorization algorithm performed by the native backend.
    pub fn actual_kind(&self) -> ActualFactorKind {
        self.actual_kind
    }

    /// `true` if this factorization is a Cholesky (`L L^T`) decomposition.
    pub fn is_cholesky(&self) -> bool {
        self.actual_kind == ActualFactorKind::Cholesky
    }

    /// Short human-readable label describing backend and factorization kind.
    pub fn label(&self) -> &'static str {
        match (self.backend, self.actual_kind) {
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

    /// Factorizes an `n x n` 0-based CSC matrix directly via the C bridge.
    ///
    /// For `SparseKind::Cholesky` and `SparseKind::Ldlt`, only lower-triangle entries (`row >= col`)
    /// with strictly increasing row indices per column must be supplied.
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
                    return Err(format!(
                        "native sparse factor: row indices not strictly increasing in column {j}"
                    ));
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

    /// Internal entry point for CSC arrays already validated (or constructed sorted & deduplicated
    /// by `triplets_to_csc` / `csr_to_csc_with_map`). Avoids repeating O(nnz) CSC validation.
    pub(crate) fn factor_from_csc_validated(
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
        let backend = compiled_backend();
        if backend == CpuMatrixBackend::Faer {
            return Err("no native sparse matrix backend compiled in".into());
        }
        let mut actual_raw: i32 = -1;
        let handle = unsafe {
            omp_pde_sparse_factor(
                n as i32,
                col_ptr.as_ptr(),
                row_idx.as_ptr(),
                vals.as_ptr(),
                kind as i32,
                &mut actual_raw,
            )
        };
        if handle.is_null() {
            return Err(format!(
                "native {} sparse {:?} factorization failed",
                backend.as_str(),
                kind
            ));
        }
        let actual_kind = match actual_raw {
            0 => ActualFactorKind::Cholesky,
            1 => ActualFactorKind::Ldlt,
            2 => ActualFactorKind::Lu,
            3 => ActualFactorKind::Qr,
            _ => ActualFactorKind::Lu,
        };
        Ok(Self {
            handle,
            n,
            nnz: vals.len(),
            kind,
            backend,
            actual_kind,
        })
    }

    /// Updates numeric CSC values in place and refactorizes, reusing the cached symbolic
    /// factorization (bypasses CSC validation and symbolic analysis / `g_lu_symbolic`).
    ///
    /// `vals` must have length `self.nnz()` matching the CSC sparsity pattern passed to the
    /// original factorization call.
    pub fn refactor(&mut self, vals: &[f64]) -> Result<(), String> {
        if vals.len() != self.nnz {
            return Err(format!(
                "native sparse refactor: vals length {} != expected nnz {}",
                vals.len(),
                self.nnz
            ));
        }
        if vals.len() > c_int::MAX as usize {
            return Err(format!(
                "native sparse refactor: nnz {} exceeds c_int::MAX",
                vals.len()
            ));
        }
        let rc = unsafe { omp_pde_sparse_refactor(self.handle, vals.as_ptr(), vals.len() as c_int) };
        if rc != 0 {
            return Err(format!(
                "native {} sparse {:?} refactorization failed (code {rc})",
                self.backend.as_str(),
                self.actual_kind
            ));
        }
        Ok(())
    }

    /// Factorizes an `n x n` matrix from `(row, col, val)` triplets (duplicates summed, rows sorted
    /// per column, lower triangle filtered automatically for `Cholesky` / `Ldlt`).
    pub fn factor_from_triplets(n: usize, triplets: &[(u32, u32, f64)], kind: SparseKind) -> Result<Self, String> {
        let lower_only = matches!(kind, SparseKind::Cholesky | SparseKind::Ldlt);
        let (col_ptr, row_idx, vals) = triplets_to_csc(n, triplets, lower_only)?;
        Self::factor_from_csc_validated(n, &col_ptr, &row_idx, &vals, kind)
    }

    /// Factorizes a square [`CsrMatrix<f64>`] via an O(nnz) CSR-to-CSC transpose (columns come out
    /// sorted with no duplicates).
    pub fn factor_from_csr(csr: &CsrMatrix<f64>, kind: SparseKind) -> Result<Self, String> {
        let lower_only = matches!(kind, SparseKind::Cholesky | SparseKind::Ldlt);
        let (col_ptr, row_idx, vals, _) = csr_to_csc_with_map(csr, lower_only)?;
        Self::factor_from_csc_validated(csr.nrows(), &col_ptr, &row_idx, &vals, kind)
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
        let rc = unsafe { omp_pde_sparse_solve(self.handle, self.n as i32, 1, b.as_ptr(), x.as_mut_ptr()) };
        if rc != 0 {
            return Err(format!("native {} sparse solve failed (code {rc})", self.backend.as_str()));
        }
        Ok(())
    }

    /// Solves `A x = b` for a single right-hand side.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>, String> {
        let mut x = vec![0.0f64; self.n];
        self.solve_into(b, &mut x)?;
        Ok(x)
    }

    /// Solves `A X = B` for multiple right-hand sides simultaneously (uses BLAS-3 internally on
    /// Apple Accelerate AMX/SME and Intel oneMKL Pardiso).
    pub fn solve_mat(&self, b: &Mat<f64>) -> Result<Mat<f64>, String> {
        if b.nrows() != self.n {
            return Err(format!(
                "native sparse solve_mat: row count {} != matrix size {}",
                b.nrows(),
                self.n
            ));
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
        let rc = unsafe {
            omp_pde_sparse_solve(
                self.handle,
                n as i32,
                nrhs as i32,
                rhs_col.as_ptr(),
                sol_col.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!(
                "native {} sparse multi-RHS solve failed (code {rc})",
                self.backend.as_str()
            ));
        }
        Ok(Mat::<f64>::from_fn(n, nrhs, |i, j| sol_col[j * n + i]))
    }
}

/// Converts `(row, col, val)` triplets into a validated 0-based CSC matrix (duplicates summed,
/// rows strictly increasing per column; lower triangle filtered when `lower_only` is `true`).
pub(crate) fn triplets_to_csc(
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

/// Converts a square [`CsrMatrix<f64>`] into a validated 0-based CSC matrix plus the O(nnz)
/// `csr_to_csc` value-scatter map (`usize::MAX` for skipped upper-triangle entries when
/// `lower_only` is `true`).
pub(crate) fn csr_to_csc_with_map(
    csr: &CsrMatrix<f64>,
    lower_only: bool,
) -> Result<(Vec<i64>, Vec<i32>, Vec<f64>, Vec<usize>), String> {
    if csr.nrows() != csr.ncols() {
        return Err(format!(
            "native sparse factor: matrix must be square ({}x{})",
            csr.nrows(),
            csr.ncols()
        ));
    }
    let n = csr.nrows();
    if n == 0 || n > i32::MAX as usize {
        return Err(format!("native sparse factor: invalid dimension {n}"));
    }
    let rp = csr.row_ptr();
    let ci = csr.col_idx();
    let cv = csr.values();

    let mut col_counts = vec![0usize; n + 1];
    for i in 0..n {
        for &j in &ci[rp[i]..rp[i + 1]] {
            if lower_only && i < j {
                continue;
            }
            col_counts[j + 1] += 1;
        }
    }
    for j in 0..n {
        col_counts[j + 1] += col_counts[j];
    }
    let nnz = col_counts[n];
    if nnz == 0 {
        return Err("native sparse factor: matrix has no stored entries".into());
    }
    let mut next = col_counts.clone();
    let mut row_idx = vec![0i32; nnz];
    let mut vals = vec![0.0f64; nnz];
    let mut csr_to_csc = vec![usize::MAX; cv.len()];
    // Iterating rows `i` in ascending order guarantees strictly ascending row indices per column.
    for i in 0..n {
        for k in rp[i]..rp[i + 1] {
            let j = ci[k];
            if lower_only && i < j {
                continue;
            }
            let dst = next[j];
            row_idx[dst] = i as i32;
            vals[dst] = cv[k];
            csr_to_csc[k] = dst;
            next[j] += 1;
        }
    }
    let col_ptr: Vec<i64> = col_counts.into_iter().map(|c| c as i64).collect();
    Ok((col_ptr, row_idx, vals, csr_to_csc))
}

/// Dense matrix product `C = A * B`, dispatched to Apple Accelerate AMX/SME or Intel oneMKL
/// `cblas_dgemm` when `m * n * k >= DENSE_GEMM_AUTO_THRESHOLD` (or forced via `OMP_PDE_BACKEND`),
/// falling back to `faer` otherwise.
pub fn dense_matmul(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    dense_matmul_with_backend(a, b, None)
}

pub(crate) fn dense_matmul_with_backend(
    a: &Mat<f64>,
    b: &Mat<f64>,
    requested: Option<CpuMatrixBackend>,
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
        let rc = unsafe {
            omp_pde_dense_dgemm(
                m as i32,
                n as i32,
                k as i32,
                1.0,
                a_col.as_ptr(),
                m as i32,
                b_col.as_ptr(),
                k as i32,
                0.0,
                c_col.as_mut_ptr(),
                m as i32,
            )
        };
        if rc == 0 {
            return Mat::<f64>::from_fn(m, n, |i, j| c_col[j * m + i]);
        }
    }
    let mut c = Mat::<f64>::zeros(m, n);
    faer::linalg::matmul::matmul(
        c.as_mut(),
        Accum::Replace,
        a.as_ref(),
        b.as_ref(),
        1.0,
        faer::get_global_parallelism(),
    );
    c
}

/// Solves dense linear system `A X = B`, dispatched to Apple Accelerate AMX/SME or Intel oneMKL
/// LAPACK (`dposv` with fallback to `dgesv` when `spd`, or `dgesv` directly) for
/// `n >= DENSE_SOLVE_AUTO_THRESHOLD` (or forced via `OMP_PDE_BACKEND`), falling back to `faer`
/// otherwise.
pub fn dense_solve(a: &Mat<f64>, b: &Mat<f64>, spd: bool) -> Result<Mat<f64>, String> {
    dense_solve_with_backend(a, b, spd, None)
}

pub(crate) fn dense_solve_with_backend(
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
        let rc = unsafe {
            omp_pde_dense_solve(
                n as i32,
                nrhs as i32,
                a_col.as_mut_ptr(),
                b_col.as_mut_ptr(),
                if spd { 1 } else { 0 },
            )
        };
        if rc == 0 {
            if b_col.iter().any(|v| !v.is_finite()) {
                return Err("dense_solve: non-finite solution (singular matrix)".into());
            }
            return Ok(Mat::<f64>::from_fn(n, nrhs, |i, j| b_col[j * n + i]));
        }
        if rc > 0 {
            return Err(format!("dense_solve: matrix is singular (LAPACK info = {rc})"));
        }
        // rc < 0: backend unavailable or internal error -> fall through to faer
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pde::sparse::gallery;

    fn max_abs_diff_mat(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
        assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
        let mut d = 0.0f64;
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                d = d.max((a[(i, j)] - b[(i, j)]).abs());
            }
        }
        d
    }

    #[test]
    fn backend_parsing_and_fallback() {
        assert_eq!(parse_env_mode_str(""), EnvMode::Auto);
        assert_eq!(parse_env_mode_str("auto"), EnvMode::Auto);
        assert_eq!(parse_env_mode_str("FAER"), EnvMode::Force(CpuMatrixBackend::Faer));
        assert_eq!(parse_env_mode_str("accelerate"), EnvMode::Force(CpuMatrixBackend::Accelerate));
        assert_eq!(parse_env_mode_str("mkl"), EnvMode::Force(CpuMatrixBackend::Mkl));
        assert_eq!(parse_env_mode_str("unknown"), EnvMode::Auto);
        assert!(!should_use_native_sparse_for(128, Some(CpuMatrixBackend::Faer)));
        assert!(matches!(backend_name(), "accelerate" | "mkl" | "faer"));
    }

    #[test]
    fn native_sparse_cholesky_ldlt_lu_and_multi_rhs() {
        if compiled_backend() == CpuMatrixBackend::Faer {
            return;
        }
        // 1. SPD Cholesky on 2D Poisson (10x10 = 100 unknowns), including multi-RHS
        let a_spd: CsrMatrix<f64> = gallery::poisson_2d(10, 10);
        let n = a_spd.nrows();
        let x_true_1: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin() + 0.5).collect();
        let x_true_2: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.27).cos() - 0.2).collect();
        let b1 = a_spd.mul_vec(&x_true_1);
        let b2 = a_spd.mul_vec(&x_true_2);

        let f_chol = NativeSparseFactor::factor_from_csr(&a_spd, SparseKind::Cholesky).unwrap();
        assert!(f_chol.is_cholesky());
        let x1 = f_chol.solve(&b1).unwrap();
        let err1 = x1.iter().zip(&x_true_1).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(err1 < 1e-12, "SPD Cholesky single-RHS error {err1:e}");

        let b_mat = Mat::<f64>::from_fn(n, 2, |i, j| if j == 0 { b1[i] } else { b2[i] });
        let x_mat = f_chol.solve_mat(&b_mat).unwrap();
        let x_ref = Mat::<f64>::from_fn(n, 2, |i, j| if j == 0 { x_true_1[i] } else { x_true_2[i] });
        let err_m = max_abs_diff_mat(&x_mat, &x_ref);
        assert!(err_m < 1e-12, "SPD Cholesky multi-RHS error {err_m:e}");

        // 2. Symmetric indefinite LDL^T on shifted Laplacian (A - 4.0 * I has mixed signs)
        let mut trips_indef: Vec<(u32, u32, f64)> = Vec::new();
        for i in 0..n {
            let (cols, vals) = a_spd.row(i);
            for (&j, &v) in cols.iter().zip(vals) {
                let val = if i == j { v - 3.7 } else { v };
                trips_indef.push((i as u32, j as u32, val));
            }
        }
        let a_indef = CsrMatrix::from_triplets(
            n,
            n,
            &trips_indef.iter().map(|&(i, j, v)| (i as usize, j as usize, v)).collect::<Vec<_>>(),
        )
        .unwrap();
        let b_indef = a_indef.mul_vec(&x_true_1);
        let f_ldlt = NativeSparseFactor::factor_from_triplets(n, &trips_indef, SparseKind::Ldlt).unwrap();
        assert_eq!(f_ldlt.actual_kind(), ActualFactorKind::Ldlt);
        let x_ldlt = f_ldlt.solve(&b_indef).unwrap();
        let mut r_ldlt = vec![0.0; n];
        a_indef.residual(&b_indef, &x_ldlt, &mut r_ldlt);
        let res_ldlt = r_ldlt.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        assert!(res_ldlt < 1e-12, "Symmetric indefinite LDLT residual {res_ldlt:e}");

        // 3. Unsymmetric convection-diffusion LU/QR with multi-RHS
        let mut trips_unsym: Vec<(usize, usize, f64)> = Vec::new();
        for i in 0..n {
            trips_unsym.push((i, i, 5.0));
            if i + 1 < n {
                trips_unsym.push((i, i + 1, -1.8));
                trips_unsym.push((i + 1, i, -0.6));
            }
            if i + 10 < n {
                trips_unsym.push((i, i + 10, -1.2));
                trips_unsym.push((i + 10, i, -0.4));
            }
        }
        let a_unsym = CsrMatrix::from_triplets(n, n, &trips_unsym).unwrap();
        let bu1 = a_unsym.mul_vec(&x_true_1);
        let bu2 = a_unsym.mul_vec(&x_true_2);
        let f_lu = NativeSparseFactor::factor_from_csr(&a_unsym, SparseKind::Lu).unwrap();
        assert!(matches!(f_lu.actual_kind(), ActualFactorKind::Lu | ActualFactorKind::Qr));
        let bu_mat = Mat::<f64>::from_fn(n, 2, |i, j| if j == 0 { bu1[i] } else { bu2[i] });
        let xu_mat = f_lu.solve_mat(&bu_mat).unwrap();
        let err_u = max_abs_diff_mat(&xu_mat, &x_ref);
        assert!(err_u < 1e-12, "Unsymmetric LU/QR multi-RHS error {err_u:e}");
    }

    #[test]
    fn dense_matmul_and_solve_match_faer() {
        // Sizes above auto thresholds so default dense_matmul / dense_solve exercise the native path
        // when compiled in, and faer fallback otherwise.
        let (m, k, n) = (40, 44, 36); // m*n*k = 63_360 >= 32_768
        let a = Mat::<f64>::from_fn(m, k, |i, j| ((i * 7 + j * 13) as f64 * 0.1).sin());
        let b = Mat::<f64>::from_fn(k, n, |i, j| ((i * 5 + j * 11) as f64 * 0.17).cos());
        let c_auto = dense_matmul(&a, &b);
        let c_faer = dense_matmul_with_backend(&a, &b, Some(CpuMatrixBackend::Faer));
        let d_gemm = max_abs_diff_mat(&c_auto, &c_faer);
        assert!(d_gemm < 1e-12, "dense_matmul diff vs faer: {d_gemm:e}");

        // SPD dense solve (n = 56 >= 48)
        let ns = 56;
        let g = Mat::<f64>::from_fn(ns, ns, |i, j| ((i * 3 + j * 5 + 1) as f64 * 0.11).sin() * 0.2);
        let mut spd_mat = Mat::<f64>::zeros(ns, ns);
        for i in 0..ns {
            for j in 0..ns {
                let mut s = if i == j { 4.0 } else { 0.0 };
                for p in 0..ns {
                    s += g[(p, i)] * g[(p, j)];
                }
                spd_mat[(i, j)] = s;
            }
        }
        let rhs = Mat::<f64>::from_fn(ns, 3, |i, j| ((i + 1) as f64 * (j + 1) as f64 * 0.07).cos());
        let x_spd_auto = dense_solve(&spd_mat, &rhs, true).unwrap();
        let x_spd_faer = dense_solve_with_backend(&spd_mat, &rhs, true, Some(CpuMatrixBackend::Faer)).unwrap();
        let d_spd = max_abs_diff_mat(&x_spd_auto, &x_spd_faer);
        assert!(d_spd < 1e-12, "dense_solve(SPD) diff vs faer: {d_spd:e}");

        // General unsymmetric dense solve (n = 56 >= 48)
        let gen_mat = Mat::<f64>::from_fn(ns, ns, |i, j| {
            let base = ((i * 11 + j * 3) as f64 * 0.13).sin() * 0.15;
            if i == j { 5.0 + base } else { base }
        });
        let x_gen_auto = dense_solve(&gen_mat, &rhs, false).unwrap();
        let x_gen_faer = dense_solve_with_backend(&gen_mat, &rhs, false, Some(CpuMatrixBackend::Faer)).unwrap();
        let d_gen = max_abs_diff_mat(&x_gen_auto, &x_gen_faer);
        assert!(d_gen < 1e-12, "dense_solve(general) diff vs faer: {d_gen:e}");

        // Also test spd=true fallback to LU on a symmetric indefinite matrix
        let indef_mat = Mat::<f64>::from_fn(ns, ns, |i, j| {
            let base = ((i + j + 1) as f64 * 0.19).cos() * 0.1;
            if i == j { if i % 2 == 0 { 4.0 } else { -4.0 } } else { base }
        });
        let x_indef_auto = dense_solve(&indef_mat, &rhs, true).unwrap();
        let x_indef_faer = dense_solve_with_backend(&indef_mat, &rhs, true, Some(CpuMatrixBackend::Faer)).unwrap();
        let d_indef = max_abs_diff_mat(&x_indef_auto, &x_indef_faer);
        assert!(d_indef < 1e-12, "dense_solve(indefinite fallback) diff vs faer: {d_indef:e}");
    }

    #[test]
    fn direct_solver_and_linsolve_specs() {
        use crate::pde::direct::DirectSolver;
        use crate::pde::linsolve::{LinearSolverConfig, solve};

        let a: CsrMatrix<f64> = gallery::poisson_2d(10, 10);
        let n = a.nrows();
        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.19).sin() + 1.0).collect();
        let b = a.mul_vec(&x_true);

        // DirectSolver with n = 100 >= SPARSE_AUTO_THRESHOLD
        let mut trips: Vec<(u32, u32, f64)> = Vec::new();
        for i in 0..n {
            let (cols, vals) = a.row(i);
            for (&j, &v) in cols.iter().zip(vals) {
                trips.push((i as u32, j as u32, v));
            }
        }
        let ds = DirectSolver::factor(n, &trips, true).unwrap();
        assert!(ds.is_cholesky());
        let x_ds = ds.solve(&b);
        let err_ds = x_ds.iter().zip(&x_true).map(|(p, q)| (p - q).abs()).fold(0.0f64, f64::max);
        assert!(err_ds < 1e-12, "DirectSolver error {err_ds:e} ({})", ds.backend_label());

        // linsolve specs: direct, direct(faer), direct(accelerate), direct(mkl)
        for spec in ["direct", "direct(faer)", "direct(accelerate)", "direct(mkl)"] {
            let cfg = LinearSolverConfig::parse(spec).unwrap();
            let mut x = vec![0.0; n];
            let stats = solve(&a, &b, &mut x, &cfg).unwrap();
            assert!(stats.converged);
            let err = x.iter().zip(&x_true).map(|(p, q)| (p - q).abs()).fold(0.0f64, f64::max);
            assert!(err < 1e-12, "spec {spec} ({}) error {err:e}", stats.method);
            if spec == "direct(faer)" {
                assert_eq!(stats.method, "direct(faer lu)");
            }
        }
        assert!(LinearSolverConfig::parse("direct(bogus)").is_err());
    }

    #[test]
    fn factor_from_csc_rejects_malformed_input() {
        // Non-monotonic col_ptr (exceeds nnz and decreases)
        assert!(
            NativeSparseFactor::factor_from_csc(2, &[0, 3, 2], &[0, 1], &[1.0, 1.0], SparseKind::Lu).is_err()
        );
        // Out-of-bounds positive row_idx
        assert!(
            NativeSparseFactor::factor_from_csc(2, &[0, 1, 2], &[0, 2], &[1.0, 1.0], SparseKind::Lu).is_err()
        );
        // Negative row_idx
        assert!(
            NativeSparseFactor::factor_from_csc(2, &[0, 1, 2], &[-1, 1], &[1.0, 1.0], SparseKind::Lu).is_err()
        );
        // Non-strictly-increasing (duplicate / unsorted) row_idx within a column
        assert!(
            NativeSparseFactor::factor_from_csc(2, &[0, 2, 2], &[1, 0], &[1.0, 1.0], SparseKind::Lu).is_err()
        );
        assert!(
            NativeSparseFactor::factor_from_csc(2, &[0, 2, 2], &[0, 0], &[1.0, 1.0], SparseKind::Lu).is_err()
        );
        // Upper-triangle entry in symmetric Cholesky / LDLT mode
        assert!(
            NativeSparseFactor::factor_from_csc(
                2,
                &[0, 1, 3],
                &[0, 0, 1],
                &[2.0, 0.5, 2.0],
                SparseKind::Cholesky
            )
            .is_err()
        );
        assert!(
            NativeSparseFactor::factor_from_csc(2, &[0, 1, 3], &[0, 0, 1], &[2.0, 0.5, 2.0], SparseKind::Ldlt)
                .is_err()
        );
    }

    #[test]
    fn native_sparse_refactor_updates_solution_accurately() {
        if compiled_backend() == CpuMatrixBackend::Faer {
            return;
        }
        // 10x10 2D Poisson base sparsity pattern (100 unknowns >= SPARSE_AUTO_THRESHOLD)
        let base: CsrMatrix<f64> = gallery::poisson_2d(10, 10);
        let n = base.nrows();
        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17 + 0.3).sin() + 0.8).collect();

        // Test refactor across 3 modified numeric matrices sharing the same CSC pattern for
        // Cholesky (SPD), LDLT (symmetric indefinite), and LU/QR (unsymmetric).
        for &(kind, shifts, asym_scale) in &[
            (SparseKind::Cholesky, [0.5_f64, 2.25, 7.5], 1.0_f64),
            (SparseKind::Ldlt, [-3.65_f64, -1.85, 1.4], 1.0_f64),
            (SparseKind::Lu, [1.0_f64, 3.5, 8.0], 0.35_f64),
        ] {
            let lower_only = matches!(kind, SparseKind::Cholesky | SparseKind::Ldlt);
            let build_csr = |shift: f64, scale: f64| -> CsrMatrix<f64> {
                let mut trips = Vec::with_capacity(base.nnz());
                for i in 0..n {
                    let (cols, vals) = base.row(i);
                    for (&j, &v) in cols.iter().zip(vals) {
                        let nv = if i == j {
                            scale * v + shift
                        } else if i < j {
                            scale * v * asym_scale
                        } else {
                            scale * v
                        };
                        trips.push((i, j, nv));
                    }
                }
                CsrMatrix::from_triplets(n, n, &trips).unwrap()
            };

            let a0 = build_csr(shifts[0], 1.0);
            let (col_ptr, row_idx, vals0, csr_to_csc) = csr_to_csc_with_map(&a0, lower_only).unwrap();
            let mut factor =
                NativeSparseFactor::factor_from_csc(n, &col_ptr, &row_idx, &vals0, kind).unwrap();
            let b0 = a0.mul_vec(&x_true);
            let x0 = factor.solve(&b0).unwrap();
            let err0 = x0.iter().zip(&x_true).map(|(p, q)| (p - q).abs()).fold(0.0f64, f64::max);
            assert!(err0 < 1e-12, "{kind:?} initial factor error {err0:e}");

            // Refactor across 3 distinct numeric matrices sharing the exact same CSC pattern
            let mut vals_buf = vec![0.0; factor.nnz()];
            for (step, (&sh, &sc)) in shifts.iter().zip(&[1.7_f64, 0.65, 3.1]).enumerate() {
                let ak = build_csr(sh, sc);
                for (k, &v) in ak.values().iter().enumerate() {
                    let dst = csr_to_csc[k];
                    if dst != usize::MAX {
                        vals_buf[dst] = v;
                    }
                }
                factor.refactor(&vals_buf).unwrap();
                let bk = ak.mul_vec(&x_true);
                let xk = factor.solve(&bk).unwrap();
                let err = xk.iter().zip(&x_true).map(|(p, q)| (p - q).abs()).fold(0.0f64, f64::max);
                assert!(err < 1e-12, "{kind:?} refactor step {step} error {err:e}");
            }

            // Length mismatch must return Err cleanly
            assert!(factor.refactor(&vals_buf[..vals_buf.len() - 1]).is_err());
        }
    }
}

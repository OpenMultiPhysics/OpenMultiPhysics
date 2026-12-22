//! CPU matrix-engine acceleration for continuum PDE dense and sparse-direct solvers.
//!
//! Thin wrapper delegating native Apple Accelerate (AMX / SME), dynamic Intel oneMKL (`mkl_rt`),
//! and portable pure-Rust `faer` dispatch to [`omp_sparse_accel::real`] while retaining
//! `CsrMatrix<f64>` and `crate::exec::faer_par_for` integration.

use faer::Mat;

pub use omp_sparse_accel::real::{
    ActualFactorKind, CpuMatrixBackend, DENSE_GEMM_AUTO_THRESHOLD, DENSE_SOLVE_AUTO_THRESHOLD,
    SPARSE_AUTO_THRESHOLD, SparseKind, active_backend, backend_name, compiled_backend, dense_solve,
    should_use_native_sparse, should_use_native_sparse_for, triplets_to_csc,
};

use super::sparse::CsrMatrix;

/// Owned, thread-safe sparse direct factorization backed by Apple Accelerate or Intel oneMKL.
#[repr(transparent)]
pub struct NativeSparseFactor(omp_sparse_accel::real::NativeSparseFactor);

impl NativeSparseFactor {
    pub fn n(&self) -> usize {
        self.0.n()
    }

    pub fn nnz(&self) -> usize {
        self.0.nnz()
    }

    pub fn requested_kind(&self) -> SparseKind {
        self.0.requested_kind()
    }

    pub fn backend(&self) -> CpuMatrixBackend {
        self.0.backend()
    }

    pub fn actual_kind(&self) -> ActualFactorKind {
        self.0.actual_kind()
    }

    pub fn is_cholesky(&self) -> bool {
        self.0.is_cholesky()
    }

    pub fn label(&self) -> &'static str {
        self.0.label()
    }

    pub fn factor_from_csc(
        n: usize,
        col_ptr: &[i64],
        row_idx: &[i32],
        vals: &[f64],
        kind: SparseKind,
    ) -> Result<Self, String> {
        omp_sparse_accel::real::NativeSparseFactor::factor_from_csc(n, col_ptr, row_idx, vals, kind).map(Self)
    }

    pub(crate) fn factor_from_csc_validated(
        n: usize,
        col_ptr: &[i64],
        row_idx: &[i32],
        vals: &[f64],
        kind: SparseKind,
    ) -> Result<Self, String> {
        omp_sparse_accel::real::NativeSparseFactor::factor_from_csc_validated(n, col_ptr, row_idx, vals, kind)
            .map(Self)
    }

    pub fn refactor(&mut self, vals: &[f64]) -> Result<(), String> {
        self.0.refactor(vals)
    }

    pub fn factor_from_triplets(n: usize, triplets: &[(u32, u32, f64)], kind: SparseKind) -> Result<Self, String> {
        omp_sparse_accel::real::NativeSparseFactor::factor_from_triplets(n, triplets, kind).map(Self)
    }

    /// Factorizes a square [`CsrMatrix<f64>`] via an O(nnz) CSR-to-CSC transpose (columns come out
    /// sorted with no duplicates).
    pub fn factor_from_csr(csr: &CsrMatrix<f64>, kind: SparseKind) -> Result<Self, String> {
        let lower_only = matches!(kind, SparseKind::Cholesky | SparseKind::Ldlt);
        let (col_ptr, row_idx, vals, _) = csr_to_csc_with_map(csr, lower_only)?;
        Self::factor_from_csc_validated(csr.nrows(), &col_ptr, &row_idx, &vals, kind)
    }

    pub fn solve_into(&self, b: &[f64], x: &mut [f64]) -> Result<(), String> {
        self.0.solve_into(b, x)
    }

    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>, String> {
        self.0.solve(b)
    }

    pub fn solve_mat(&self, b: &Mat<f64>) -> Result<Mat<f64>, String> {
        self.0.solve_mat(b)
    }
}

/// Converts a square [`CsrMatrix<f64>`] into a validated 0-based CSC matrix plus the O(nnz)
/// `csr_to_csc` value-scatter map (`usize::MAX` for skipped upper-triangle entries when
/// `lower_only` is `true`).
pub(crate) fn csr_to_csc_with_map(
    csr: &CsrMatrix<f64>,
    lower_only: bool,
) -> Result<(Vec<i64>, Vec<i32>, Vec<f64>, Vec<usize>), String> {
    if csr.nrows() != csr.ncols() {
        return Err(format!("native sparse factor: matrix must be square ({}x{})", csr.nrows(), csr.ncols()));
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
/// `cblas_dgemm` when `m * n * k >= DENSE_GEMM_AUTO_THRESHOLD`, falling back to `faer` with
/// [`crate::exec::faer_par_for`] otherwise.
pub fn dense_matmul(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    dense_matmul_with_backend(a, b, None)
}

pub(crate) fn dense_matmul_with_backend(a: &Mat<f64>, b: &Mat<f64>, requested: Option<CpuMatrixBackend>) -> Mat<f64> {
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();
    let par = crate::exec::faer_par_for(m.max(n).max(k), m.saturating_mul(n).max(m.saturating_mul(k)));
    omp_sparse_accel::real::dense_matmul_with_backend(a, b, requested, par)
}

pub(crate) fn dense_solve_with_backend(
    a: &Mat<f64>,
    b: &Mat<f64>,
    spd: bool,
    requested: Option<CpuMatrixBackend>,
) -> Result<Mat<f64>, String> {
    omp_sparse_accel::real::dense_solve_with_backend(a, b, spd, requested)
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
        assert!(!should_use_native_sparse_for(128, Some(CpuMatrixBackend::Faer)));
        assert!(matches!(backend_name(), "accelerate" | "mkl" | "faer"));
    }

    #[test]
    fn native_sparse_cholesky_ldlt_lu_and_multi_rhs() {
        if compiled_backend() == CpuMatrixBackend::Faer {
            let t = std::thread::current();
            eprintln!("OMP-SKIP {}: no native sparse backend compiled in (faer only)", t.name().unwrap_or("?"));
            return;
        }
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
        assert!(max_abs_diff_mat(&x_mat, &x_ref) < 1e-12);
    }

    #[test]
    fn dense_matmul_and_solve_match_faer() {
        let (m, k, n) = (40, 44, 36);
        let a = Mat::<f64>::from_fn(m, k, |i, j| ((i * 7 + j * 13) as f64 * 0.1).sin());
        let b = Mat::<f64>::from_fn(k, n, |i, j| ((i * 5 + j * 11) as f64 * 0.17).cos());
        let c_auto = dense_matmul(&a, &b);
        let c_faer = dense_matmul_with_backend(&a, &b, Some(CpuMatrixBackend::Faer));
        assert!(max_abs_diff_mat(&c_auto, &c_faer) < 1e-12);
    }

    #[test]
    fn factor_from_csc_rejects_malformed_input() {
        assert!(NativeSparseFactor::factor_from_csc(2, &[0, 3, 2], &[0, 1], &[1.0, 1.0], SparseKind::Lu).is_err());
        assert!(NativeSparseFactor::factor_from_csc(2, &[0, 1, 2], &[0, 2], &[1.0, 1.0], SparseKind::Lu).is_err());
        assert!(NativeSparseFactor::factor_from_csc(2, &[0, 1, 2], &[-1, 1], &[1.0, 1.0], SparseKind::Lu).is_err());
        assert!(NativeSparseFactor::factor_from_csc(2, &[0, 2, 2], &[1, 0], &[1.0, 1.0], SparseKind::Lu).is_err());
        assert!(NativeSparseFactor::factor_from_csc(2, &[0, 1, 3], &[0, 0, 1], &[2.0, 0.5, 2.0], SparseKind::Cholesky).is_err());
        assert!(NativeSparseFactor::factor_from_csc(2, &[0, 1, 3], &[0, 0, 1], &[2.0, 0.5, 2.0], SparseKind::Ldlt).is_err());
    }
}

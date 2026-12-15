//! Compressed sparse row (CSR) matrices, scalar abstraction (real `f64` / complex [`C64`]), parallel vector kernels,
//! conversions to and from `faer` 0.24 sparse matrices and a `faer` sparse LU direct solve.
//!
//! The matrix stores, for every row `i`, the column indices `col_idx[row_ptr[i]..row_ptr[i + 1]]` sorted ascending and
//! without duplicates, and the matching values. All constructors establish this invariant, which the ILU and AMG
//! setups rely on.
//!
//! Parallel kernels (rayon) split work into fixed-size chunks and reduce partial sums in chunk order, so results are
//! bit-for-bit independent of the number of threads.

use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use faer::MatMut;
use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
use faer::sparse::{SparseColMat, Triplet};
use rayon::prelude::*;

use super::accel::{self, CpuMatrixBackend, NativeSparseFactor, SparseKind, csr_to_csc_with_map};

/// Real sparse direct factorization backing [`CsrMatrix<f64>::direct_solve`] and AMG coarsest levels:
/// native CPU matrix-engine (Apple Accelerate AMX/SME or Intel oneMKL Pardiso) or pure-Rust `faer`.
///
/// Retains the CSR-to-CSC value scatter map and symbolic factorization so [`Self::refactor_values`]
/// can update numeric values in place without redoing symbolic ordering.
pub enum RealDirectLu {
    Faer {
        factor: Lu<usize, f64>,
        sym: SymbolicLu<usize>,
        csc: SparseColMat<usize, f64>,
        row_ptr: Vec<usize>,
        col_idx: Vec<usize>,
        csr_to_csc: Vec<usize>,
    },
    Native {
        factor: NativeSparseFactor,
        row_ptr: Vec<usize>,
        col_idx: Vec<usize>,
        csr_to_csc: Vec<usize>,
        csc_vals: Vec<f64>,
    },
}

impl RealDirectLu {
    /// Updates numeric values from a square [`CsrMatrix<f64>`] and refactorizes in place, reusing
    /// the cached symbolic factorization (`omp_pde_sparse_refactor` on native Accelerate/MKL or
    /// `Lu::try_new_with_symbolic` on `faer`). Falls back to a full factorization if the sparsity
    /// pattern changed or numeric refactorization fails.
    pub fn refactor_values(&mut self, a: &CsrMatrix<f64>) -> Result<(), String> {
        let same_pattern = match self {
            RealDirectLu::Faer { row_ptr, col_idx, .. } => {
                a.nrows() == a.ncols()
                    && a.row_ptr() == row_ptr.as_slice()
                    && a.col_idx() == col_idx.as_slice()
            }
            RealDirectLu::Native { row_ptr, col_idx, .. } => {
                a.nrows() == a.ncols()
                    && a.row_ptr() == row_ptr.as_slice()
                    && a.col_idx() == col_idx.as_slice()
            }
        };
        if same_pattern {
            match self {
                RealDirectLu::Native { factor, csr_to_csc, csc_vals, .. } => {
                    for (k, &v) in a.values().iter().enumerate() {
                        csc_vals[csr_to_csc[k]] = v;
                    }
                    if factor.refactor(csc_vals).is_ok() {
                        return Ok(());
                    }
                }
                RealDirectLu::Faer { factor, sym, csc, csr_to_csc, .. } => {
                    let dst = csc.val_mut();
                    for (k, &v) in a.values().iter().enumerate() {
                        dst[csr_to_csc[k]] = v;
                    }
                    if let Ok(new_fac) = Lu::try_new_with_symbolic(sym.clone(), csc.as_ref()) {
                        *factor = new_fac;
                        return Ok(());
                    }
                }
            }
        }
        *self = f64::direct_lu(a)?;
        Ok(())
    }
}

/// Builds a `faer` CSC matrix from a valid sorted [`CsrMatrix<f64>`] together with the CSR->CSC
/// value scatter index map (so subsequent numeric updates run in O(nnz) with zero allocations).
fn csr_to_faer_with_map(a: &CsrMatrix<f64>) -> (SparseColMat<usize, f64>, Vec<usize>) {
    let csc = a.to_faer();
    let symbolic = csc.symbolic();
    let rp = a.row_ptr();
    let ci = a.col_idx();
    let mut csr_to_csc = vec![0usize; ci.len()];
    for i in 0..a.nrows() {
        for k in rp[i]..rp[i + 1] {
            let j = ci[k];
            let range = symbolic.col_range(j);
            let rows = &symbolic.row_idx()[range.clone()];
            let pos = rows
                .binary_search(&i)
                .expect("CSR entry present in faer CSC conversion");
            csr_to_csc[k] = range.start + pos;
        }
    }
    (csc, csr_to_csc)
}

/// Complex double precision scalar, identical to `faer::c64` (`num_complex::Complex<f64>`).
pub type C64 = num_complex::Complex64;

/// Rows per parallel task in matrix kernels.
pub(crate) const ROW_CHUNK: usize = 2048;
/// Elements per parallel task in vector kernels (and the length below which they run serially).
pub(crate) const VEC_CHUNK: usize = 16384;

/// Field scalar of the solvers: `f64` or [`C64`].
///
/// Inner products follow the Hermitian convention `<x, y> = sum conj(x_i) y_i` (see [`dot`]).
pub trait Scalar:
    Copy
    + Send
    + Sync
    + fmt::Debug
    + PartialEq
    + Default
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
{
    /// `true` for complex scalars.
    const IS_COMPLEX: bool;
    /// Sparse LU factorization object of the `faer` direct solver for this scalar.
    type DirectLu: Send + Sync;

    fn zero() -> Self;
    fn one() -> Self;
    /// Real number embedded in the field.
    fn from_f64(x: f64) -> Self;
    /// Complex conjugate (identity for reals).
    fn conj(self) -> Self;
    /// Real part.
    fn re(self) -> f64;
    /// Imaginary part (0 for reals).
    fn im(self) -> f64;
    /// Modulus.
    fn abs(self) -> f64;
    /// Squared modulus.
    fn abs2(self) -> f64;
    /// Multiplication by a real number.
    fn scale(self, s: f64) -> Self;
    /// All parts finite.
    fn is_finite(self) -> bool;
    /// Sparse LU factorization of a square matrix (`faer`, or native Accelerate / MKL for `f64`).
    fn direct_lu(a: &CsrMatrix<Self>) -> Result<Self::DirectLu, String>;
    /// Sparse LU factorization with an optional backend override (`None` = auto threshold / `OMP_PDE_BACKEND`).
    fn direct_lu_with_backend(
        a: &CsrMatrix<Self>,
        _backend: Option<CpuMatrixBackend>,
    ) -> Result<Self::DirectLu, String> {
        Self::direct_lu(a)
    }
    /// Short method label for [`super::krylov::SolveStats::method`].
    fn direct_lu_label(_lu: &Self::DirectLu) -> &'static str {
        "direct(faer lu)"
    }
    /// Solves `A x = b` in place with a factorization from [`Scalar::direct_lu`].
    fn direct_lu_solve(lu: &Self::DirectLu, b: &mut [Self]);
}

impl Scalar for f64 {
    const IS_COMPLEX: bool = false;
    type DirectLu = RealDirectLu;

    #[inline]
    fn zero() -> Self {
        0.0
    }
    #[inline]
    fn one() -> Self {
        1.0
    }
    #[inline]
    fn from_f64(x: f64) -> Self {
        x
    }
    #[inline]
    fn conj(self) -> Self {
        self
    }
    #[inline]
    fn re(self) -> f64 {
        self
    }
    #[inline]
    fn im(self) -> f64 {
        0.0
    }
    #[inline]
    fn abs(self) -> f64 {
        f64::abs(self)
    }
    #[inline]
    fn abs2(self) -> f64 {
        self * self
    }
    #[inline]
    fn scale(self, s: f64) -> Self {
        self * s
    }
    #[inline]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    fn direct_lu(a: &CsrMatrix<f64>) -> Result<Self::DirectLu, String> {
        Self::direct_lu_with_backend(a, None)
    }
    fn direct_lu_with_backend(
        a: &CsrMatrix<f64>,
        backend: Option<CpuMatrixBackend>,
    ) -> Result<Self::DirectLu, String> {
        if accel::should_use_native_sparse_for(a.nrows(), backend)
            && let Ok((col_ptr, row_idx, csc_vals, csr_to_csc)) = csr_to_csc_with_map(a, false)
            && let Ok(factor) = NativeSparseFactor::factor_from_csc_validated(
                a.nrows(),
                &col_ptr,
                &row_idx,
                &csc_vals,
                SparseKind::Lu,
            )
        {
            return Ok(RealDirectLu::Native {
                factor,
                row_ptr: a.row_ptr().to_vec(),
                col_idx: a.col_idx().to_vec(),
                csr_to_csc,
                csc_vals,
            });
        }
        let (csc, csr_to_csc) = csr_to_faer_with_map(a);
        let sym = SymbolicLu::try_new(csc.symbolic()).map_err(|e| format!("symbolic sparse LU failed: {e:?}"))?;
        let factor = Lu::try_new_with_symbolic(sym.clone(), csc.as_ref())
            .map_err(|e| format!("numeric sparse LU failed: {e:?}"))?;
        Ok(RealDirectLu::Faer {
            factor,
            sym,
            csc,
            row_ptr: a.row_ptr().to_vec(),
            col_idx: a.col_idx().to_vec(),
            csr_to_csc,
        })
    }
    fn direct_lu_label(lu: &Self::DirectLu) -> &'static str {
        match lu {
            RealDirectLu::Faer { .. } => "direct(faer lu)",
            RealDirectLu::Native { factor, .. } => match factor.backend() {
                CpuMatrixBackend::Accelerate => "direct(accelerate)",
                CpuMatrixBackend::Mkl => "direct(mkl)",
                CpuMatrixBackend::Faer => "direct(faer lu)",
            },
        }
    }
    fn direct_lu_solve(lu: &Self::DirectLu, b: &mut [f64]) {
        let n = b.len();
        if n == 0 {
            return;
        }
        match lu {
            RealDirectLu::Faer { factor, .. } => {
                factor.solve_in_place(MatMut::from_column_major_slice_mut(b, n, 1));
            }
            RealDirectLu::Native { factor, .. } => {
                let rhs = b.to_vec();
                if factor.solve_into(&rhs, b).is_err() {
                    b.fill(f64::NAN);
                }
            }
        }
    }
}

impl Scalar for C64 {
    const IS_COMPLEX: bool = true;
    type DirectLu = Lu<usize, C64>;

    #[inline]
    fn zero() -> Self {
        C64::new(0.0, 0.0)
    }
    #[inline]
    fn one() -> Self {
        C64::new(1.0, 0.0)
    }
    #[inline]
    fn from_f64(x: f64) -> Self {
        C64::new(x, 0.0)
    }
    #[inline]
    fn conj(self) -> Self {
        C64::new(self.re, -self.im)
    }
    #[inline]
    fn re(self) -> f64 {
        self.re
    }
    #[inline]
    fn im(self) -> f64 {
        self.im
    }
    #[inline]
    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    #[inline]
    fn abs2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    #[inline]
    fn scale(self, s: f64) -> Self {
        C64::new(self.re * s, self.im * s)
    }
    #[inline]
    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    fn direct_lu(a: &CsrMatrix<C64>) -> Result<Self::DirectLu, String> {
        let m = a.to_faer();
        let sym = SymbolicLu::try_new(m.symbolic()).map_err(|e| format!("symbolic sparse LU failed: {e:?}"))?;
        Lu::try_new_with_symbolic(sym, m.as_ref()).map_err(|e| format!("numeric sparse LU failed: {e:?}"))
    }
    fn direct_lu_solve(lu: &Self::DirectLu, b: &mut [C64]) {
        let n = b.len();
        if n == 0 {
            return;
        }
        lu.solve_in_place(MatMut::from_column_major_slice_mut(b, n, 1));
    }
}

// =====================================================================================================================
// Vector kernels
// =====================================================================================================================

/// Hermitian inner product `<x, y> = sum conj(x_i) y_i` (deterministic chunked parallel reduction).
pub fn dot<T: Scalar>(x: &[T], y: &[T]) -> T {
    debug_assert_eq!(x.len(), y.len());
    let serial = |xs: &[T], ys: &[T]| -> T {
        let mut s = T::zero();
        for (a, b) in xs.iter().zip(ys) {
            s += a.conj() * *b;
        }
        s
    };
    if x.len() < 2 * VEC_CHUNK {
        return serial(x, y);
    }
    let parts: Vec<T> = x.par_chunks(VEC_CHUNK).zip(y.par_chunks(VEC_CHUNK)).map(|(a, b)| serial(a, b)).collect();
    parts.into_iter().fold(T::zero(), |s, v| s + v)
}

/// Bilinear (unconjugated) product `x^T y = sum x_i y_i`, used by COCG for complex symmetric systems.
pub fn dotu<T: Scalar>(x: &[T], y: &[T]) -> T {
    debug_assert_eq!(x.len(), y.len());
    let serial = |xs: &[T], ys: &[T]| -> T {
        let mut s = T::zero();
        for (a, b) in xs.iter().zip(ys) {
            s += *a * *b;
        }
        s
    };
    if x.len() < 2 * VEC_CHUNK {
        return serial(x, y);
    }
    let parts: Vec<T> = x.par_chunks(VEC_CHUNK).zip(y.par_chunks(VEC_CHUNK)).map(|(a, b)| serial(a, b)).collect();
    parts.into_iter().fold(T::zero(), |s, v| s + v)
}

/// Euclidean norm `||x||_2`.
pub fn norm2<T: Scalar>(x: &[T]) -> f64 {
    let serial = |xs: &[T]| -> f64 { xs.iter().map(|a| a.abs2()).sum::<f64>() };
    let s = if x.len() < 2 * VEC_CHUNK {
        serial(x)
    } else {
        let parts: Vec<f64> = x.par_chunks(VEC_CHUNK).map(serial).collect();
        parts.into_iter().sum::<f64>()
    };
    s.sqrt()
}

/// `y += a x`.
pub fn axpy<T: Scalar>(a: T, x: &[T], y: &mut [T]) {
    debug_assert_eq!(x.len(), y.len());
    if y.len() < 2 * VEC_CHUNK {
        for (yi, xi) in y.iter_mut().zip(x) {
            *yi += a * *xi;
        }
    } else {
        y.par_chunks_mut(VEC_CHUNK).zip(x.par_chunks(VEC_CHUNK)).for_each(|(yc, xc)| {
            for (yi, xi) in yc.iter_mut().zip(xc) {
                *yi += a * *xi;
            }
        });
    }
}

/// `y = x + b y`.
pub fn xpby<T: Scalar>(x: &[T], b: T, y: &mut [T]) {
    debug_assert_eq!(x.len(), y.len());
    if y.len() < 2 * VEC_CHUNK {
        for (yi, xi) in y.iter_mut().zip(x) {
            *yi = *xi + b * *yi;
        }
    } else {
        y.par_chunks_mut(VEC_CHUNK).zip(x.par_chunks(VEC_CHUNK)).for_each(|(yc, xc)| {
            for (yi, xi) in yc.iter_mut().zip(xc) {
                *yi = *xi + b * *yi;
            }
        });
    }
}

/// `x *= a`.
pub fn scal<T: Scalar>(a: T, x: &mut [T]) {
    if x.len() < 2 * VEC_CHUNK {
        x.iter_mut().for_each(|v| *v *= a);
    } else {
        x.par_chunks_mut(VEC_CHUNK).for_each(|c| c.iter_mut().for_each(|v| *v *= a));
    }
}

// =====================================================================================================================
// CSR matrix
// =====================================================================================================================

/// Sparse matrix in compressed sparse row format with sorted, unique column indices per row.
#[derive(Clone, Debug, PartialEq)]
pub struct CsrMatrix<T> {
    nrows: usize,
    ncols: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    vals: Vec<T>,
}

impl<T: Scalar> CsrMatrix<T> {
    /// Builds a matrix from raw CSR arrays. Rows are sorted by column and duplicate entries summed, so the input
    /// only needs a valid `row_ptr` (length `nrows + 1`, non-decreasing, ending at `col_idx.len()`) and in-range
    /// column indices.
    pub fn new(nrows: usize, ncols: usize, row_ptr: Vec<usize>, col_idx: Vec<usize>, vals: Vec<T>) -> Result<Self, String> {
        if row_ptr.len() != nrows + 1 {
            return Err(format!("CSR: row_ptr has length {}, expected {}", row_ptr.len(), nrows + 1));
        }
        if col_idx.len() != vals.len() {
            return Err(format!("CSR: {} column indices but {} values", col_idx.len(), vals.len()));
        }
        if row_ptr[0] != 0 || row_ptr[nrows] != col_idx.len() || row_ptr.windows(2).any(|w| w[0] > w[1]) {
            return Err("CSR: row_ptr must start at 0, be non-decreasing and end at nnz".into());
        }
        if let Some(&c) = col_idx.iter().find(|&&c| c >= ncols) {
            return Err(format!("CSR: column index {c} out of range (ncols = {ncols})"));
        }
        let sorted = (0..nrows).all(|i| col_idx[row_ptr[i]..row_ptr[i + 1]].windows(2).all(|w| w[0] < w[1]));
        if sorted {
            return Ok(Self { nrows, ncols, row_ptr, col_idx, vals });
        }
        let mut trips = Vec::with_capacity(vals.len());
        for i in 0..nrows {
            for k in row_ptr[i]..row_ptr[i + 1] {
                trips.push((i, col_idx[k], vals[k]));
            }
        }
        Self::from_triplets(nrows, ncols, &trips)
    }

    /// Builds a matrix from `(row, col, value)` triplets; duplicates are summed (finite-element assembly).
    pub fn from_triplets(nrows: usize, ncols: usize, trips: &[(usize, usize, T)]) -> Result<Self, String> {
        let mut count = vec![0usize; nrows + 1];
        for &(i, j, _) in trips {
            if i >= nrows || j >= ncols {
                return Err(format!("triplet ({i}, {j}) out of range for a {nrows} x {ncols} matrix"));
            }
            count[i + 1] += 1;
        }
        for i in 0..nrows {
            count[i + 1] += count[i];
        }
        let mut next = count.clone();
        let mut cols = vec![0usize; trips.len()];
        let mut vals = vec![T::zero(); trips.len()];
        for &(i, j, v) in trips {
            let p = next[i];
            cols[p] = j;
            vals[p] = v;
            next[i] += 1;
        }
        // sort and merge each row
        let mut row_ptr = Vec::with_capacity(nrows + 1);
        row_ptr.push(0usize);
        let mut out_c = Vec::with_capacity(trips.len());
        let mut out_v = Vec::with_capacity(trips.len());
        let mut perm: Vec<usize> = Vec::new();
        for i in 0..nrows {
            let (s, e) = (count[i], count[i + 1]);
            perm.clear();
            perm.extend(s..e);
            perm.sort_unstable_by_key(|&p| cols[p]);
            let mut last = usize::MAX;
            for &p in &perm {
                if cols[p] == last {
                    let l = out_v.len() - 1;
                    out_v[l] += vals[p];
                } else {
                    out_c.push(cols[p]);
                    out_v.push(vals[p]);
                    last = cols[p];
                }
            }
            row_ptr.push(out_c.len());
        }
        Ok(Self { nrows, ncols, row_ptr, col_idx: out_c, vals: out_v })
    }

    /// `n x n` identity.
    pub fn identity(n: usize) -> Self {
        Self::from_diagonal(&vec![T::one(); n])
    }

    /// Diagonal matrix.
    pub fn from_diagonal(d: &[T]) -> Self {
        let n = d.len();
        Self { nrows: n, ncols: n, row_ptr: (0..=n).collect(), col_idx: (0..n).collect(), vals: d.to_vec() }
    }

    pub fn nrows(&self) -> usize {
        self.nrows
    }
    pub fn ncols(&self) -> usize {
        self.ncols
    }
    /// Number of stored entries.
    pub fn nnz(&self) -> usize {
        self.vals.len()
    }
    pub fn row_ptr(&self) -> &[usize] {
        &self.row_ptr
    }
    pub fn col_idx(&self) -> &[usize] {
        &self.col_idx
    }
    pub fn values(&self) -> &[T] {
        &self.vals
    }
    /// Mutable values (the sparsity pattern stays fixed), e.g. for re-assembly on a cached pattern.
    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.vals
    }
    /// Column indices and values of row `i`.
    #[inline]
    pub fn row(&self, i: usize) -> (&[usize], &[T]) {
        let r = self.row_ptr[i]..self.row_ptr[i + 1];
        (&self.col_idx[r.clone()], &self.vals[r])
    }
    /// Raw parts `(nrows, ncols, row_ptr, col_idx, values)`.
    pub fn into_parts(self) -> (usize, usize, Vec<usize>, Vec<usize>, Vec<T>) {
        (self.nrows, self.ncols, self.row_ptr, self.col_idx, self.vals)
    }

    /// Entry `(i, j)` (zero when not stored).
    pub fn get(&self, i: usize, j: usize) -> T {
        let (c, v) = self.row(i);
        match c.binary_search(&j) {
            Ok(p) => v[p],
            Err(_) => T::zero(),
        }
    }

    /// Diagonal entries (zero where not stored).
    pub fn diagonal(&self) -> Vec<T> {
        (0..self.nrows.min(self.ncols)).map(|i| self.get(i, i)).collect()
    }

    /// Applies `f` to every stored value, keeping the pattern.
    pub fn map<U: Scalar>(&self, f: impl Fn(T) -> U) -> CsrMatrix<U> {
        CsrMatrix {
            nrows: self.nrows,
            ncols: self.ncols,
            row_ptr: self.row_ptr.clone(),
            col_idx: self.col_idx.clone(),
            vals: self.vals.iter().map(|&v| f(v)).collect(),
        }
    }

    /// `y = A x` (rayon over row chunks for large matrices).
    pub fn spmv(&self, x: &[T], y: &mut [T]) {
        assert_eq!(x.len(), self.ncols, "spmv: x has wrong length");
        assert_eq!(y.len(), self.nrows, "spmv: y has wrong length");
        let row = |i: usize| -> T {
            let mut s = T::zero();
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                s += self.vals[k] * x[self.col_idx[k]];
            }
            s
        };
        if self.nrows < 2 * ROW_CHUNK {
            for (i, yi) in y.iter_mut().enumerate() {
                *yi = row(i);
            }
        } else {
            y.par_chunks_mut(ROW_CHUNK).enumerate().for_each(|(c, yc)| {
                let base = c * ROW_CHUNK;
                for (o, yi) in yc.iter_mut().enumerate() {
                    *yi = row(base + o);
                }
            });
        }
    }

    /// Returns `A x`.
    pub fn mul_vec(&self, x: &[T]) -> Vec<T> {
        let mut y = vec![T::zero(); self.nrows];
        self.spmv(x, &mut y);
        y
    }

    /// `r = b - A x`.
    pub fn residual(&self, b: &[T], x: &[T], r: &mut [T]) {
        assert_eq!(b.len(), self.nrows, "residual: b has wrong length");
        assert_eq!(x.len(), self.ncols, "residual: x has wrong length");
        assert_eq!(r.len(), self.nrows, "residual: r has wrong length");
        let row = |i: usize| -> T {
            let mut s = b[i];
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                s -= self.vals[k] * x[self.col_idx[k]];
            }
            s
        };
        if self.nrows < 2 * ROW_CHUNK {
            for (i, ri) in r.iter_mut().enumerate() {
                *ri = row(i);
            }
        } else {
            r.par_chunks_mut(ROW_CHUNK).enumerate().for_each(|(c, rc)| {
                let base = c * ROW_CHUNK;
                for (o, ri) in rc.iter_mut().enumerate() {
                    *ri = row(base + o);
                }
            });
        }
    }

    /// Transpose (`conjugate = true`: conjugate transpose `A^H`).
    pub fn transpose_with(&self, conjugate: bool) -> Self {
        let mut count = vec![0usize; self.ncols + 1];
        for &c in &self.col_idx {
            count[c + 1] += 1;
        }
        for j in 0..self.ncols {
            count[j + 1] += count[j];
        }
        let mut next = count.clone();
        let mut cols = vec![0usize; self.nnz()];
        let mut vals = vec![T::zero(); self.nnz()];
        for i in 0..self.nrows {
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                let j = self.col_idx[k];
                let p = next[j];
                cols[p] = i;
                vals[p] = if conjugate { self.vals[k].conj() } else { self.vals[k] };
                next[j] += 1;
            }
        }
        // rows of the transpose are filled in increasing original-row order, so they are sorted already
        Self { nrows: self.ncols, ncols: self.nrows, row_ptr: count, col_idx: cols, vals }
    }

    /// Transpose `A^T`.
    pub fn transpose(&self) -> Self {
        self.transpose_with(false)
    }

    /// Conjugate transpose `A^H`.
    pub fn conj_transpose(&self) -> Self {
        self.transpose_with(true)
    }

    /// Sparse product `A B` (Gustavson's row-wise algorithm, rayon over row chunks).
    pub fn matmul(&self, b: &CsrMatrix<T>) -> CsrMatrix<T> {
        assert_eq!(self.ncols, b.nrows, "matmul: inner dimensions differ");
        let n = self.nrows;
        let nc = b.ncols;
        let nchunks = n.div_ceil(ROW_CHUNK).max(1);
        let chunks: Vec<(Vec<usize>, Vec<usize>, Vec<T>)> = (0..nchunks)
            .into_par_iter()
            .map_init(
                || (vec![usize::MAX; nc], vec![T::zero(); nc]),
                |(marker, acc), c| {
                    let r0 = c * ROW_CHUNK;
                    let r1 = ((c + 1) * ROW_CHUNK).min(n);
                    let mut lens = Vec::with_capacity(r1.saturating_sub(r0));
                    let mut cols: Vec<usize> = Vec::new();
                    let mut vals: Vec<T> = Vec::new();
                    for i in r0..r1 {
                        let start = cols.len();
                        for ka in self.row_ptr[i]..self.row_ptr[i + 1] {
                            let k = self.col_idx[ka];
                            let a = self.vals[ka];
                            for kb in b.row_ptr[k]..b.row_ptr[k + 1] {
                                let j = b.col_idx[kb];
                                if marker[j] != i {
                                    marker[j] = i;
                                    acc[j] = a * b.vals[kb];
                                    cols.push(j);
                                } else {
                                    acc[j] += a * b.vals[kb];
                                }
                            }
                        }
                        cols[start..].sort_unstable();
                        for &j in &cols[start..] {
                            vals.push(acc[j]);
                        }
                        lens.push(cols.len() - start);
                    }
                    (lens, cols, vals)
                },
            )
            .collect();
        let total: usize = chunks.iter().map(|c| c.1.len()).sum();
        let mut row_ptr = Vec::with_capacity(n + 1);
        row_ptr.push(0usize);
        let mut col_idx = Vec::with_capacity(total);
        let mut vals = Vec::with_capacity(total);
        for (lens, cols, v) in chunks {
            for l in lens {
                let last = *row_ptr.last().unwrap_or(&0);
                row_ptr.push(last + l);
            }
            col_idx.extend(cols);
            vals.extend(v);
        }
        CsrMatrix { nrows: n, ncols: nc, row_ptr, col_idx, vals }
    }

    /// `alpha A + beta B` (union of the patterns).
    pub fn add_scaled(&self, alpha: T, other: &CsrMatrix<T>, beta: T) -> Result<CsrMatrix<T>, String> {
        if self.nrows != other.nrows || self.ncols != other.ncols {
            return Err(format!(
                "add_scaled: shapes {}x{} and {}x{} differ",
                self.nrows, self.ncols, other.nrows, other.ncols
            ));
        }
        let mut row_ptr = Vec::with_capacity(self.nrows + 1);
        row_ptr.push(0usize);
        let mut col_idx = Vec::with_capacity(self.nnz() + other.nnz());
        let mut vals = Vec::with_capacity(self.nnz() + other.nnz());
        for i in 0..self.nrows {
            let (ca, va) = self.row(i);
            let (cb, vb) = other.row(i);
            let (mut p, mut q) = (0usize, 0usize);
            while p < ca.len() || q < cb.len() {
                if q >= cb.len() || (p < ca.len() && ca[p] < cb[q]) {
                    col_idx.push(ca[p]);
                    vals.push(alpha * va[p]);
                    p += 1;
                } else if p >= ca.len() || cb[q] < ca[p] {
                    col_idx.push(cb[q]);
                    vals.push(beta * vb[q]);
                    q += 1;
                } else {
                    col_idx.push(ca[p]);
                    vals.push(alpha * va[p] + beta * vb[q]);
                    p += 1;
                    q += 1;
                }
            }
            row_ptr.push(col_idx.len());
        }
        Ok(CsrMatrix { nrows: self.nrows, ncols: self.ncols, row_ptr, col_idx, vals })
    }

    /// Removes stored entries with `|a_ij| <= tol` (diagonal entries are kept).
    pub fn drop_small(&self, tol: f64) -> CsrMatrix<T> {
        let mut row_ptr = Vec::with_capacity(self.nrows + 1);
        row_ptr.push(0usize);
        let mut col_idx = Vec::with_capacity(self.nnz());
        let mut vals = Vec::with_capacity(self.nnz());
        for i in 0..self.nrows {
            let (c, v) = self.row(i);
            for (&j, &a) in c.iter().zip(v) {
                if j == i || a.abs() > tol {
                    col_idx.push(j);
                    vals.push(a);
                }
            }
            row_ptr.push(col_idx.len());
        }
        CsrMatrix { nrows: self.nrows, ncols: self.ncols, row_ptr, col_idx, vals }
    }

    /// Imposes Dirichlet values on the listed rows by symmetric elimination: the rows and columns become those of
    /// the identity, `b` gets `b_i = g_i` there and `b_k -= a_ki g_i` elsewhere. Keeps symmetry (CG / AMG stay
    /// applicable). `fixed` holds `(dof, value)`.
    pub fn apply_dirichlet(&mut self, b: &mut [T], fixed: &[(usize, T)]) {
        assert_eq!(self.nrows, self.ncols, "apply_dirichlet: matrix must be square");
        let mut is_fixed = vec![false; self.nrows];
        let mut g = vec![T::zero(); self.nrows];
        for &(i, v) in fixed {
            is_fixed[i] = true;
            g[i] = v;
        }
        for i in 0..self.nrows {
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                let j = self.col_idx[k];
                if is_fixed[i] {
                    self.vals[k] = if i == j { T::one() } else { T::zero() };
                } else if is_fixed[j] {
                    b[i] -= self.vals[k] * g[j];
                    self.vals[k] = T::zero();
                }
            }
        }
        for i in 0..self.nrows {
            if is_fixed[i] {
                b[i] = g[i];
                if self.get(i, i) == T::zero() {
                    // row i had no stored diagonal: rebuild with one
                    let mut trips = Vec::with_capacity(self.nnz() + 1);
                    for r in 0..self.nrows {
                        let (c, v) = self.row(r);
                        for (&j, &a) in c.iter().zip(v) {
                            trips.push((r, j, a));
                        }
                    }
                    trips.push((i, i, T::one()));
                    if let Ok(m) = Self::from_triplets(self.nrows, self.ncols, &trips) {
                        *self = m;
                    }
                }
            }
        }
    }

    /// Converts to a `faer` compressed sparse column matrix (via triplets).
    pub fn to_faer_triplets(&self) -> Vec<Triplet<usize, usize, T>> {
        let mut t = Vec::with_capacity(self.nnz());
        for i in 0..self.nrows {
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                t.push(Triplet::new(i, self.col_idx[k], self.vals[k]));
            }
        }
        t
    }

    /// Solves `A x = b` with the `faer` sparse LU (reference / small systems / AMG coarsest level).
    pub fn direct_solve(&self, b: &[T]) -> Result<Vec<T>, String> {
        if self.nrows != self.ncols {
            return Err("direct_solve: matrix must be square".into());
        }
        if b.len() != self.nrows {
            return Err(format!("direct_solve: rhs length {} != n {}", b.len(), self.nrows));
        }
        if self.nrows == 0 {
            return Ok(Vec::new());
        }
        let lu = T::direct_lu(self)?;
        let mut x = b.to_vec();
        T::direct_lu_solve(&lu, &mut x);
        if x.iter().any(|v| !v.is_finite()) {
            return Err("direct_solve: the matrix is singular (non-finite solution)".into());
        }
        Ok(x)
    }
}

macro_rules! faer_conversions {
    ($t:ty) => {
        impl CsrMatrix<$t> {
            /// Converts to a `faer` `SparseColMat` (duplicates cannot occur, the pattern is copied).
            pub fn to_faer(&self) -> SparseColMat<usize, $t> {
                let t = self.to_faer_triplets();
                SparseColMat::<usize, $t>::try_new_from_triplets(self.nrows, self.ncols, &t)
                    .expect("CSR -> faer conversion of a valid matrix")
            }

            /// Converts from a `faer` `SparseColMat` (any column ordering, duplicates summed).
            pub fn from_faer(m: &SparseColMat<usize, $t>) -> Self {
                let (symbolic, vals) = m.parts();
                let nrows = symbolic.nrows();
                let ncols = symbolic.ncols();
                let mut trips = Vec::with_capacity(vals.len());
                for col in 0..ncols {
                    let range = symbolic.col_range(col);
                    let rows = &symbolic.row_idx()[range.clone()];
                    for (k, &row) in rows.iter().enumerate() {
                        trips.push((row, col, vals[range.start + k]));
                    }
                }
                Self::from_triplets(nrows, ncols, &trips).expect("faer -> CSR conversion of a valid matrix")
            }
        }
    };
}
faer_conversions!(f64);
faer_conversions!(C64);

// =====================================================================================================================
// Model problems (tests, benchmarks, examples)
// =====================================================================================================================

/// Standard model matrices on uniform grids with homogeneous Dirichlet boundaries eliminated (interior unknowns only,
/// lexicographic numbering `i + nx (j + ny k)`). Stencils are not scaled by `1/h^2`.
pub mod gallery {
    use super::{CsrMatrix, Scalar};

    /// 5-point Laplacian `-Δ` on an `nx x ny` interior grid: diagonal 4, neighbours −1 (SPD, M-matrix).
    pub fn poisson_2d<T: Scalar>(nx: usize, ny: usize) -> CsrMatrix<T> {
        let n = nx * ny;
        let mut t = Vec::with_capacity(5 * n);
        for j in 0..ny {
            for i in 0..nx {
                let p = i + nx * j;
                t.push((p, p, T::from_f64(4.0)));
                if i > 0 {
                    t.push((p, p - 1, T::from_f64(-1.0)));
                }
                if i + 1 < nx {
                    t.push((p, p + 1, T::from_f64(-1.0)));
                }
                if j > 0 {
                    t.push((p, p - nx, T::from_f64(-1.0)));
                }
                if j + 1 < ny {
                    t.push((p, p + nx, T::from_f64(-1.0)));
                }
            }
        }
        CsrMatrix::from_triplets(n, n, &t).expect("poisson_2d")
    }

    /// 7-point Laplacian `-Δ` on an `nx x ny x nz` interior grid: diagonal 6, neighbours −1.
    pub fn poisson_3d<T: Scalar>(nx: usize, ny: usize, nz: usize) -> CsrMatrix<T> {
        let n = nx * ny * nz;
        let mut row_ptr = Vec::with_capacity(n + 1);
        row_ptr.push(0usize);
        let mut col = Vec::with_capacity(7 * n);
        let mut val = Vec::with_capacity(7 * n);
        let m1 = T::from_f64(-1.0);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let p = i + nx * (j + ny * k);
                    // ascending column order
                    if k > 0 {
                        col.push(p - nx * ny);
                        val.push(m1);
                    }
                    if j > 0 {
                        col.push(p - nx);
                        val.push(m1);
                    }
                    if i > 0 {
                        col.push(p - 1);
                        val.push(m1);
                    }
                    col.push(p);
                    val.push(T::from_f64(6.0));
                    if i + 1 < nx {
                        col.push(p + 1);
                        val.push(m1);
                    }
                    if j + 1 < ny {
                        col.push(p + nx);
                        val.push(m1);
                    }
                    if k + 1 < nz {
                        col.push(p + nx * ny);
                        val.push(m1);
                    }
                    row_ptr.push(col.len());
                }
            }
        }
        CsrMatrix::new(n, n, row_ptr, col, val).expect("poisson_3d")
    }

    /// Steady convection–diffusion `-ε Δu + b·∇u` on the unit square with `n x n` interior nodes, `h = 1/(n+1)`,
    /// first-order upwind convection, scaled by `h^2` (diagonal `4ε + h(|b_x| + |b_y|)`). Nonsymmetric M-matrix for
    /// any cell Péclet number `|b| h / ε`.
    pub fn convection_diffusion_2d(n: usize, eps: f64, bx: f64, by: f64) -> CsrMatrix<f64> {
        let h = 1.0 / (n as f64 + 1.0);
        let nn = n * n;
        let mut t = Vec::with_capacity(5 * nn);
        // upwind: b_x > 0 couples to the west neighbour with -b_x h, etc.
        let (w, e) = (-eps - h * bx.max(0.0), -eps + h * bx.min(0.0));
        let (s, nb) = (-eps - h * by.max(0.0), -eps + h * by.min(0.0));
        let d = 4.0 * eps + h * (bx.abs() + by.abs());
        for j in 0..n {
            for i in 0..n {
                let p = i + n * j;
                t.push((p, p, d));
                if i > 0 {
                    t.push((p, p - 1, w));
                }
                if i + 1 < n {
                    t.push((p, p + 1, e));
                }
                if j > 0 {
                    t.push((p, p - n, s));
                }
                if j + 1 < n {
                    t.push((p, p + n, nb));
                }
            }
        }
        CsrMatrix::from_triplets(nn, nn, &t).expect("convection_diffusion_2d")
    }
}

//! Linear algebra for the circuit engine: small dense LU factorization with partial pivoting
//! (real and complex), adaptive dense/sparse [`CircuitMatrix`] and [`ComplexCircuitMatrix`] using
//! `faer` CSC sparse LU above a configurable dimension threshold, and helpers for the 2×2 / 4×4
//! machine models.

use faer::MatMut;
use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Lu as FaerSparseLu, SymbolicLu};
use faer::sparse::{SparseColMat, Triplet};
use num_complex::Complex64;

/// Default unknown-count threshold at or above which `CircuitMatrix` / `ComplexCircuitMatrix`
/// switch from dense LU to `faer` CSC sparse LU.
pub const DEFAULT_SPARSE_THRESHOLD: usize = 40;

/// Row-major dense square matrix.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Mat {
    pub n: usize,
    pub a: Vec<f64>,
}

impl Mat {
    pub fn zeros(n: usize) -> Mat {
        Mat { n, a: vec![0.0; n * n] }
    }
    pub fn identity(n: usize) -> Mat {
        let mut m = Mat::zeros(n);
        for i in 0..n {
            m.a[i * n + i] = 1.0;
        }
        m
    }
    #[inline]
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.a[i * self.n + j]
    }
    #[inline]
    pub fn add(&mut self, i: usize, j: usize, v: f64) {
        self.a[i * self.n + j] += v;
    }
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.a[i * self.n + j] = v;
    }
    pub fn clear(&mut self) {
        self.a.iter_mut().for_each(|v| *v = 0.0);
    }
    /// y = A x
    pub fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        (0..self.n).map(|i| (0..self.n).map(|j| self.at(i, j) * x[j]).sum()).collect()
    }
    /// C = A B
    pub fn mul(&self, b: &Mat) -> Mat {
        let n = self.n;
        let mut c = Mat::zeros(n);
        for i in 0..n {
            for k in 0..n {
                let v = self.at(i, k);
                if v != 0.0 {
                    for j in 0..n {
                        c.a[i * n + j] += v * b.at(k, j);
                    }
                }
            }
        }
        c
    }
    pub fn scaled(&self, s: f64) -> Mat {
        Mat { n: self.n, a: self.a.iter().map(|v| v * s).collect() }
    }
    pub fn plus(&self, o: &Mat) -> Mat {
        Mat { n: self.n, a: self.a.iter().zip(&o.a).map(|(a, b)| a + b).collect() }
    }
    pub fn minus(&self, o: &Mat) -> Mat {
        Mat { n: self.n, a: self.a.iter().zip(&o.a).map(|(a, b)| a - b).collect() }
    }
    /// Inverse (small matrices); None if singular.
    pub fn inverse(&self) -> Option<Mat> {
        let n = self.n;
        let lu = Lu::factor(self)?;
        let mut inv = Mat::zeros(n);
        for j in 0..n {
            let mut e = vec![0.0; n];
            e[j] = 1.0;
            lu.solve_in_place(&mut e);
            for i in 0..n {
                inv.a[i * n + j] = e[i];
            }
        }
        Some(inv)
    }
}

/// LU factors (partial pivoting).
#[derive(Clone, Debug)]
pub struct Lu {
    n: usize,
    lu: Vec<f64>,
    piv: Vec<usize>,
}

impl Lu {
    /// Creates an empty `Lu` factor buffer pre-sized for an `n × n` matrix.
    pub fn empty(n: usize) -> Lu {
        Lu { n, lu: Vec::with_capacity(n * n), piv: Vec::with_capacity(n) }
    }

    pub fn factor(m: &Mat) -> Option<Lu> {
        Self::factor_tol(m, 1e-18)
    }

    /// Zero-allocation in-place LU factorization with partial pivoting into `self`, reusing
    /// `self.lu`, `self.piv`, and `scale_scratch`. Returns `false` if the matrix is singular
    /// relative to `tol` (per-column max-norm pivot check).
    pub fn factor_into(&mut self, m: &Mat, tol: f64, scale_scratch: &mut Vec<f64>) -> bool {
        let n = m.n;
        self.n = n;
        if n == 0 {
            self.lu.clear();
            self.piv.clear();
            return true;
        }
        self.lu.clear();
        self.lu.extend_from_slice(&m.a);
        self.piv.clear();
        self.piv.extend(0..n);
        // scales for the singularity test, one per column: a pivot is compared with the size of its own unknown's
        // coefficients, not with the largest entry of the whole matrix (unknowns of very different magnitude, e.g. a
        // thermal mass of 1e9 J/K next to a node without heat capacity, are not a singular system)
        scale_scratch.clear();
        scale_scratch.resize(n, 0.0);
        for i in 0..n {
            let row = &self.lu[i * n..(i + 1) * n];
            for j in 0..n {
                let v = row[j].abs();
                if v > scale_scratch[j] {
                    scale_scratch[j] = v;
                }
            }
        }
        for k in 0..n {
            let mut p = k;
            let mut best = self.lu[k * n + k].abs();
            for i in k + 1..n {
                let v = self.lu[i * n + k].abs();
                if v > best {
                    best = v;
                    p = i;
                }
            }
            if !(best > tol * scale_scratch[k]) || !best.is_finite() {
                return false;
            }
            if p != k {
                let (lo, hi) = self.lu.split_at_mut(p * n);
                lo[k * n..(k + 1) * n].swap_with_slice(&mut hi[..n]);
                self.piv.swap(k, p);
            }
            if k + 1 < n {
                let d = self.lu[k * n + k];
                let (top, bot) = self.lu.split_at_mut((k + 1) * n);
                let piv_row = &top[k * n + k + 1..(k + 1) * n];
                for i in 0..(n - k - 1) {
                    let row = &mut bot[i * n..(i + 1) * n];
                    let f = row[k] / d;
                    row[k] = f;
                    if f != 0.0 {
                        let dst = &mut row[k + 1..n];
                        for (a, &b) in dst.iter_mut().zip(piv_row.iter()) {
                            *a -= f * b;
                        }
                    }
                }
            }
        }
        true
    }

    /// LU factorization with partial pivoting; `tol`: size of the smallest accepted pivot relative to the largest
    /// entry of its column in the original matrix.
    pub fn factor_tol(m: &Mat, tol: f64) -> Option<Lu> {
        let mut lu = Lu::empty(m.n);
        let mut scale = Vec::with_capacity(m.n);
        lu.factor_into(m, tol, &mut scale).then_some(lu)
    }

    /// Solves `A x = b` writing the solution into `out` without allocating.
    pub fn solve_into(&self, b: &[f64], out: &mut [f64]) {
        let n = self.n;
        debug_assert_eq!(b.len(), n);
        debug_assert_eq!(out.len(), n);
        for i in 0..n {
            out[i] = b[self.piv[i]];
        }
        for i in 0..n {
            let mut s = out[i];
            let row = i * n;
            for j in 0..i {
                s -= self.lu[row + j] * out[j];
            }
            out[i] = s;
        }
        for i in (0..n).rev() {
            let mut s = out[i];
            let row = i * n;
            for j in i + 1..n {
                s -= self.lu[row + j] * out[j];
            }
            out[i] = s / self.lu[row + i];
        }
    }

    pub fn solve_in_place(&self, b: &mut Vec<f64>) {
        let mut x = vec![0.0; self.n];
        self.solve_into(b, &mut x);
        *b = x;
    }

    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let mut x = vec![0.0; self.n];
        self.solve_into(b, &mut x);
        x
    }

    /// Solves `A^T x = b` in place using the stored LU factors (`P A = L U`, so `A^T = U^T L^T P`).
    pub fn solve_transpose_in_place(&self, b: &mut Vec<f64>) {
        let n = self.n;
        let mut y = b.clone();
        // Forward substitution for U^T y = b
        for i in 0..n {
            let mut s = y[i];
            for j in 0..i {
                s -= self.lu[j * n + i] * y[j];
            }
            y[i] = s / self.lu[i * n + i];
        }
        // Backward substitution for L^T z = y (unit diagonal on L)
        for i in (0..n).rev() {
            let mut s = y[i];
            for j in i + 1..n {
                s -= self.lu[j * n + i] * y[j];
            }
            y[i] = s;
        }
        // Undo row permutation: x = P^T z (where (P x)[i] = x[piv[i]])
        let mut x = vec![0.0; n];
        for i in 0..n {
            x[self.piv[i]] = y[i];
        }
        *b = x;
    }

    /// Solves `A^T x = b` using the stored LU factors.
    pub fn solve_transpose(&self, b: &[f64]) -> Vec<f64> {
        let mut x = b.to_vec();
        self.solve_transpose_in_place(&mut x);
        x
    }
}

/// Complex LU factors (partial pivoting): `P A = L U` where `(P v)[i] = v[piv[i]]`.
#[derive(Clone, Debug)]
pub struct ComplexLu {
    n: usize,
    lu: Vec<Complex64>,
    piv: Vec<usize>,
}

impl ComplexLu {
    pub fn factor(n: usize, a_flat: &[Complex64]) -> Result<ComplexLu, String> {
        Self::factor_tol(n, a_flat, 1e-18)
    }

    /// Complex LU factorization with partial pivoting and column-wise relative pivot tolerance.
    pub fn factor_tol(n: usize, a_flat: &[Complex64], tol: f64) -> Result<ComplexLu, String> {
        if a_flat.len() != n * n {
            return Err(format!("ComplexLu::factor: matrix slice length {} != {n}*{n}", a_flat.len()));
        }
        let mut lu = a_flat.to_vec();
        let mut piv: Vec<usize> = (0..n).collect();
        let scale: Vec<f64> = (0..n).map(|j| (0..n).fold(0.0f64, |a, i| a.max(lu[i * n + j].norm()))).collect();
        let zero = Complex64::new(0.0, 0.0);
        for k in 0..n {
            let mut p = k;
            let mut best = lu[k * n + k].norm();
            for i in k + 1..n {
                let v = lu[i * n + k].norm();
                if v > best {
                    best = v;
                    p = i;
                }
            }
            if best <= tol * scale[k] || !best.is_finite() {
                return Err(format!("singular complex linear system at pivot {k}"));
            }
            if p != k {
                for j in 0..n {
                    lu.swap(k * n + j, p * n + j);
                }
                piv.swap(k, p);
            }
            let d = lu[k * n + k];
            for i in k + 1..n {
                let f = lu[i * n + k] / d;
                lu[i * n + k] = f;
                if f != zero {
                    for j in k + 1..n {
                        let ukj = lu[k * n + j];
                        lu[i * n + j] -= f * ukj;
                    }
                }
            }
        }
        Ok(ComplexLu { n, lu, piv })
    }

    /// Solves `A x = b` using the stored complex LU factors.
    pub fn solve(&self, b: &[Complex64]) -> Vec<Complex64> {
        let n = self.n;
        let mut x: Vec<Complex64> = (0..n).map(|i| b[self.piv[i]]).collect();
        for i in 0..n {
            let mut s = x[i];
            for j in 0..i {
                s -= self.lu[i * n + j] * x[j];
            }
            x[i] = s;
        }
        for i in (0..n).rev() {
            let mut s = x[i];
            for j in i + 1..n {
                s -= self.lu[i * n + j] * x[j];
            }
            x[i] = s / self.lu[i * n + i];
        }
        x
    }

    /// Solves the unconjugated transpose system `A^T x = b` (for complex-linear discrete adjoints).
    pub fn solve_transpose(&self, b: &[Complex64]) -> Vec<Complex64> {
        let n = self.n;
        let mut y = b.to_vec();
        for i in 0..n {
            let mut s = y[i];
            for j in 0..i {
                s -= self.lu[j * n + i] * y[j];
            }
            y[i] = s / self.lu[i * n + i];
        }
        for i in (0..n).rev() {
            let mut s = y[i];
            for j in i + 1..n {
                s -= self.lu[j * n + i] * y[j];
            }
            y[i] = s;
        }
        let mut x = vec![Complex64::new(0.0, 0.0); n];
        for i in 0..n {
            x[self.piv[i]] = y[i];
        }
        x
    }
}

/// Complex dense matrix solve A x = b (Gaussian elimination with partial pivoting). Like `Lu::factor_tol`, a pivot is
/// compared with the largest entry of its own column of the original matrix, so unknowns of very different magnitude
/// (a 1e9 S short next to a 1e-12 S leakage conductance) are not mistaken for a singular system.
pub fn solve_complex(n: usize, a: &mut [Complex64], b: &mut [Complex64]) -> Option<Vec<Complex64>> {
    let scale: Vec<f64> = (0..n).map(|j| (0..n).fold(0.0f64, |m, i| m.max(a[i * n + j].norm()))).collect();
    for k in 0..n {
        let mut p = k;
        let mut best = a[k * n + k].norm();
        for i in k + 1..n {
            let v = a[i * n + k].norm();
            if v > best {
                best = v;
                p = i;
            }
        }
        if best <= 1e-18 * scale[k] {
            return None;
        }
        if p != k {
            for j in 0..n {
                a.swap(k * n + j, p * n + j);
            }
            b.swap(k, p);
        }
        let d = a[k * n + k];
        for i in k + 1..n {
            let f = a[i * n + k] / d;
            if f.norm() != 0.0 {
                for j in k..n {
                    let t = a[k * n + j];
                    a[i * n + j] -= f * t;
                }
                let t = b[k];
                b[i] -= f * t;
            }
        }
    }
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in i + 1..n {
            s -= a[i * n + j] * x[j];
        }
        x[i] = s / a[i * n + i];
    }
    Some(x)
}

// =========================================================================
// Adaptive dense / faer CSC sparse matrix solvers
// =========================================================================

#[inline]
fn find_row_pos(rows: &[usize], i: usize) -> Option<usize> {
    if rows.len() <= 16 {
        for (pos, &r) in rows.iter().enumerate() {
            if r == i {
                return Some(pos);
            }
            if r > i {
                return None;
            }
        }
        None
    } else {
        rows.binary_search(&i).ok()
    }
}

fn build_diag_slots<T>(csc: &SparseColMat<usize, T>) -> Vec<usize> {
    let symbolic = csc.symbolic();
    let n = symbolic.ncols();
    let mut diag = vec![usize::MAX; n];
    for j in 0..n {
        let range = symbolic.col_range(j);
        let rows = &symbolic.row_idx()[range.clone()];
        if let Some(pos) = find_row_pos(rows, j) {
            diag[j] = range.start + pos;
        }
    }
    diag
}

fn extract_triplets<T: Clone>(csc: &SparseColMat<usize, T>) -> Vec<Triplet<usize, usize, T>> {
    let (symbolic, vals) = csc.parts();
    let n = symbolic.ncols();
    let mut out = Vec::with_capacity(vals.len());
    for col in 0..n {
        let range = symbolic.col_range(col);
        let rows = &symbolic.row_idx()[range.clone()];
        for (k, &row) in rows.iter().enumerate() {
            out.push(Triplet::new(row, col, vals[range.start + k].clone()));
        }
    }
    out
}

/// Real square linear system `A x = b` (and `A^T x = b`) that automatically selects dense [`Mat`] /
/// [`Lu`] when `n < sparse_threshold` (default [`DEFAULT_SPARSE_THRESHOLD`] = 40) and `faer` CSC
/// sparse [`SymbolicLu`] + `Lu` when `n >= sparse_threshold`.
///
/// In sparse mode, the sparsity pattern (`SymbolicLu`) is built once from the stamped coordinates
/// and reused across Newton iterations and time steps whenever the topology does not introduce new
/// `(row, col)` fill locations. [`Self::clear`] zeros CSC entries in-place without freeing the
/// symbolic structure.
#[derive(Clone)]
pub struct CircuitMatrix {
    n: usize,
    sparse_threshold: usize,
    symbolic_builds: usize,
    backend: RealBackend,
}

#[inline]
fn hash_f64_slice(vals: &[f64]) -> u64 {
    // FNV-1a 64-bit hash over canonicalized IEEE-754 bits (`v + 0.0` maps -0.0 to +0.0 so a == b => hash(a) == hash(b)).
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in vals {
        let bits = (v + 0.0).to_bits();
        h = (h ^ bits).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Dimension-aware LRU numeric LU cache capacity: switching converters and small/medium circuits
/// retain all recurring (switch-state, a0, eps-init) factorizations while large sparse matrices
/// bound peak memory.
#[inline]
fn lu_cache_cap(n: usize) -> usize {
    if n < 120 {
        48
    } else if n < 400 {
        24
    } else if n < 1200 {
        8
    } else {
        4
    }
}

#[derive(Clone)]
struct DenseLuEntry {
    hash: u64,
    tol: f64,
    vals: Vec<f64>,
    lu: Lu,
    last_used: u64,
}

#[derive(Clone)]
struct SparseLuEntry {
    hash: u64,
    tol: f64,
    vals: Vec<f64>,
    lu: FaerSparseLu<usize, f64>,
    last_used: u64,
}

#[derive(Clone)]
enum RealBackend {
    Dense {
        mat: Mat,
        cache: Vec<DenseLuEntry>,
        active: Option<usize>,
        clock: u64,
        scale_scratch: Vec<f64>,
    },
    Sparse {
        triplets: Vec<Triplet<usize, usize, f64>>,
        csc: Option<SparseColMat<usize, f64>>,
        /// Pre-resolved CSC value-slot index for diagonal `(i, i)` (`usize::MAX` if absent).
        diag_slots: Vec<usize>,
        sym: Option<SymbolicLu<usize>>,
        cache: Vec<SparseLuEntry>,
        active: Option<usize>,
        clock: u64,
    },
}

impl std::fmt::Debug for CircuitMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CircuitMatrix")
            .field("n", &self.n)
            .field("sparse", &self.is_sparse())
            .field("nnz", &self.nnz())
            .field("symbolic_builds", &self.symbolic_builds)
            .finish()
    }
}

impl CircuitMatrix {
    /// Creates an `n × n` matrix using [`DEFAULT_SPARSE_THRESHOLD`].
    pub fn new(n: usize) -> Self {
        Self::with_threshold(n, DEFAULT_SPARSE_THRESHOLD)
    }

    /// Creates an `n × n` matrix switching to `faer` sparse LU when `n >= sparse_threshold`.
    pub fn with_threshold(n: usize, sparse_threshold: usize) -> Self {
        let backend = if n < sparse_threshold {
            RealBackend::Dense {
                mat: Mat::zeros(n),
                cache: Vec::new(),
                active: None,
                clock: 0,
                scale_scratch: Vec::with_capacity(n),
            }
        } else {
            RealBackend::Sparse {
                triplets: Vec::new(),
                csc: None,
                diag_slots: Vec::new(),
                sym: None,
                cache: Vec::new(),
                active: None,
                clock: 0,
            }
        };
        Self { n, sparse_threshold, symbolic_builds: 0, backend }
    }

    /// Creates an `n × n` matrix and pre-builds the CSC sparsity pattern and [`SymbolicLu`] from
    /// `(row, col)` structural coordinates when `n >= sparse_threshold`.
    pub fn from_pattern(n: usize, sparse_threshold: usize, entries: &[(usize, usize)]) -> Result<Self, String> {
        let mut m = Self::with_threshold(n, sparse_threshold);
        if let RealBackend::Sparse { csc, diag_slots, sym, .. } = &mut m.backend {
            let trips: Vec<Triplet<usize, usize, f64>> = entries
                .iter()
                .map(|&(r, c)| {
                    assert!(r < n && c < n, "CircuitMatrix::from_pattern index ({r}, {c}) out of bounds for n={n}");
                    Triplet::new(r, c, 0.0)
                })
                .collect();
            let mat = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &trips)
                .map_err(|e| format!("sparse circuit pattern: {e:?}"))?;
            let s = SymbolicLu::try_new(mat.symbolic()).map_err(|e| format!("sparse symbolic LU failed: {e:?}"))?;
            *diag_slots = build_diag_slots(&mat);
            *csc = Some(mat);
            *sym = Some(s);
            m.symbolic_builds = 1;
        }
        Ok(m)
    }

    /// Copies the cached sparse CSC sparsity pattern and `Arc`-backed [`SymbolicLu`] from `other`
    /// with zeroed numeric values (no-op in dense mode or if `other` has no CSC pattern yet).
    pub fn copy_pattern_from(&mut self, other: &CircuitMatrix) {
        if self.n != other.n {
            return;
        }
        if let (
            RealBackend::Sparse { triplets, csc, diag_slots, sym, cache, active, .. },
            RealBackend::Sparse { csc: Some(src_csc), diag_slots: src_diag, sym: src_sym, .. },
        ) = (&mut self.backend, &other.backend)
        {
            let mut cloned = src_csc.clone();
            cloned.val_mut().fill(0.0);
            triplets.clear();
            *csc = Some(cloned);
            diag_slots.clone_from(src_diag);
            *sym = src_sym.clone();
            cache.clear();
            *active = None;
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn sparse_threshold(&self) -> usize {
        self.sparse_threshold
    }

    #[inline]
    pub fn is_sparse(&self) -> bool {
        matches!(self.backend, RealBackend::Sparse { .. })
    }

    /// Number of stored structural entries (or `n * n` in dense mode).
    pub fn nnz(&self) -> usize {
        match &self.backend {
            RealBackend::Dense { mat, .. } => mat.n * mat.n,
            RealBackend::Sparse { csc: Some(mat), .. } => mat.compute_nnz(),
            RealBackend::Sparse { triplets, .. } => triplets.len(),
        }
    }

    /// Number of times `SymbolicLu` has been constructed (always 0 in dense mode).
    #[inline]
    pub fn symbolic_builds(&self) -> usize {
        self.symbolic_builds
    }

    /// Whether a sparse CSC sparsity pattern has been built and cached.
    #[inline]
    pub fn has_pattern(&self) -> bool {
        matches!(self.backend, RealBackend::Sparse { csc: Some(_), .. })
    }

    /// Drops the cached CSC sparsity pattern and `SymbolicLu` so the next [`Self::factor`] rebuilds
    /// them from subsequent stamps.
    pub fn invalidate_pattern(&mut self) {
        match &mut self.backend {
            RealBackend::Dense { cache, active, .. } => {
                cache.clear();
                *active = None;
            }
            RealBackend::Sparse { triplets, csc, diag_slots, sym, cache, active, .. } => {
                triplets.clear();
                *csc = None;
                diag_slots.clear();
                *sym = None;
                cache.clear();
                *active = None;
            }
        }
    }

    /// Whether an active numeric LU factorization is currently available for [`Self::solve_into`].
    #[inline]
    pub fn has_factor(&self) -> bool {
        if self.n == 0 {
            return true;
        }
        match &self.backend {
            RealBackend::Dense { active, .. } | RealBackend::Sparse { active, .. } => active.is_some(),
        }
    }

    /// Length of the backing numeric value buffer (`n * n` in dense mode, CSC `nnz` in compressed
    /// sparse mode, or `0` before a sparse pattern is built).
    #[inline]
    pub fn val_len(&self) -> usize {
        match &self.backend {
            RealBackend::Dense { mat, .. } => mat.a.len(),
            RealBackend::Sparse { csc: Some(mat), .. } => mat.val().len(),
            RealBackend::Sparse { csc: None, .. } => 0,
        }
    }

    /// Copies the current numeric value buffer into `dst` (used to snapshot a static linear baseline).
    pub fn copy_vals_into(&self, dst: &mut Vec<f64>) {
        dst.clear();
        match &self.backend {
            RealBackend::Dense { mat, .. } => dst.extend_from_slice(&mat.a),
            RealBackend::Sparse { csc: Some(mat), .. } => dst.extend_from_slice(mat.val()),
            RealBackend::Sparse { csc: None, .. } => {}
        }
    }

    /// Overwrites the numeric value buffer from `src` in a single `memcpy` while preserving the
    /// cached CSC pattern, `SymbolicLu`, and LRU numeric LU cache.
    #[inline]
    pub fn load_vals_from(&mut self, src: &[f64]) {
        match &mut self.backend {
            RealBackend::Dense { mat, .. } => mat.a.copy_from_slice(src),
            RealBackend::Sparse { triplets, csc: Some(mat), .. } => {
                triplets.clear();
                mat.val_mut().copy_from_slice(src);
            }
            RealBackend::Sparse { csc: None, .. } => {
                panic!("CircuitMatrix::load_vals_from called before CSC pattern was built");
            }
        }
    }

    /// Mutable view of the raw backing value buffer for zero-overhead pre-resolved slot stamping
    /// (`None` in sparse mode before the CSC pattern has been built).
    #[inline]
    pub fn vals_mut(&mut self) -> Option<&mut [f64]> {
        match &mut self.backend {
            RealBackend::Dense { mat, .. } => Some(&mut mat.a),
            RealBackend::Sparse { csc: Some(mat), .. } => Some(mat.val_mut()),
            RealBackend::Sparse { csc: None, .. } => None,
        }
    }

    /// Zeros all matrix entries while preserving the sparse CSC structure and cached [`SymbolicLu`].
    pub fn clear(&mut self) {
        match &mut self.backend {
            RealBackend::Dense { mat, .. } => mat.clear(),
            RealBackend::Sparse { triplets, csc, .. } => {
                triplets.clear();
                if let Some(mat) = csc {
                    mat.val_mut().fill(0.0);
                }
            }
        }
    }

    /// Pre-resolves the value-slot index of `(i, j)` for O(1) stamping via [`Self::add_slot`] /
    /// [`Self::set_slot`]. Returns `None` if in sparse mode without a built CSC pattern or if
    /// `(i, j)` is not in the cached sparsity pattern.
    #[inline]
    pub fn find_slot(&self, i: usize, j: usize) -> Option<usize> {
        if i >= self.n || j >= self.n {
            return None;
        }
        match &self.backend {
            RealBackend::Dense { .. } => Some(i * self.n + j),
            RealBackend::Sparse { csc: Some(mat), diag_slots, .. } => {
                if i == j {
                    let s = diag_slots[i];
                    return (s != usize::MAX).then_some(s);
                }
                let symbolic = mat.symbolic();
                let range = symbolic.col_range(j);
                let rows = &symbolic.row_idx()[range.clone()];
                find_row_pos(rows, i).map(|pos| range.start + pos)
            }
            RealBackend::Sparse { csc: None, .. } => None,
        }
    }

    /// Adds `v` to the pre-resolved value slot returned by [`Self::find_slot`].
    #[inline]
    pub fn add_slot(&mut self, slot: usize, v: f64) {
        match &mut self.backend {
            RealBackend::Dense { mat, .. } => mat.a[slot] += v,
            RealBackend::Sparse { csc: Some(mat), .. } => mat.val_mut()[slot] += v,
            RealBackend::Sparse { csc: None, .. } => {
                panic!("CircuitMatrix::add_slot called before CSC pattern was built")
            }
        }
    }

    /// Sets the pre-resolved value slot returned by [`Self::find_slot`] to `v`.
    #[inline]
    pub fn set_slot(&mut self, slot: usize, v: f64) {
        match &mut self.backend {
            RealBackend::Dense { mat, .. } => mat.a[slot] = v,
            RealBackend::Sparse { csc: Some(mat), .. } => mat.val_mut()[slot] = v,
            RealBackend::Sparse { csc: None, .. } => {
                panic!("CircuitMatrix::set_slot called before CSC pattern was built")
            }
        }
    }

    /// Adds `v` to entry `(i, j)`.
    #[inline]
    pub fn add(&mut self, i: usize, j: usize, v: f64) {
        debug_assert!(i < self.n && j < self.n, "CircuitMatrix::add ({i}, {j}) out of bounds for n={}", self.n);
        match &mut self.backend {
            RealBackend::Dense { mat, .. } => mat.add(i, j, v),
            RealBackend::Sparse { triplets, csc, diag_slots, sym, cache, active, .. } => {
                if let Some(mat) = csc.as_mut() {
                    if i == j {
                        let s = diag_slots[i];
                        if s != usize::MAX {
                            mat.val_mut()[s] += v;
                            return;
                        }
                    } else {
                        let (symbolic, val) = mat.parts_mut();
                        let range = symbolic.col_range(j);
                        let rows = &symbolic.row_idx()[range.clone()];
                        if let Some(pos) = find_row_pos(rows, i) {
                            val[range.start + pos] += v;
                            return;
                        }
                    }
                    // Dynamic fill outside the cached sparsity pattern: fall back cleanly to triplets.
                    *triplets = extract_triplets(mat);
                    triplets.push(Triplet::new(i, j, v));
                    *csc = None;
                    diag_slots.clear();
                    *sym = None;
                    cache.clear();
                    *active = None;
                } else {
                    triplets.push(Triplet::new(i, j, v));
                }
            }
        }
    }

    /// Sets entry `(i, j)` to `v`.
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        debug_assert!(i < self.n && j < self.n, "CircuitMatrix::set ({i}, {j}) out of bounds for n={}", self.n);
        match &mut self.backend {
            RealBackend::Dense { mat, .. } => mat.set(i, j, v),
            RealBackend::Sparse { triplets, csc, diag_slots, sym, cache, active, .. } => {
                if let Some(mat) = csc.as_mut() {
                    if i == j {
                        let s = diag_slots[i];
                        if s != usize::MAX {
                            mat.val_mut()[s] = v;
                            return;
                        }
                    } else {
                        let (symbolic, val) = mat.parts_mut();
                        let range = symbolic.col_range(j);
                        let rows = &symbolic.row_idx()[range.clone()];
                        if let Some(pos) = find_row_pos(rows, i) {
                            val[range.start + pos] = v;
                            return;
                        }
                    }
                    *triplets = extract_triplets(mat);
                    triplets.push(Triplet::new(i, j, v));
                    *csc = None;
                    diag_slots.clear();
                    *sym = None;
                    cache.clear();
                    *active = None;
                } else {
                    for t in triplets.iter_mut() {
                        if t.row == i && t.col == j {
                            t.val = 0.0;
                        }
                    }
                    triplets.push(Triplet::new(i, j, v));
                }
            }
        }
    }

    /// Compresses any pending sparse triplets into CSC form without running numeric factorization.
    pub fn ensure_csc(&mut self) -> Result<(), String> {
        let n = self.n;
        if let RealBackend::Sparse { triplets, csc, diag_slots, sym, cache, active, .. } = &mut self.backend
            && csc.is_none()
            && n > 0
        {
            let mat = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, triplets)
                .map_err(|e| format!("sparse circuit matrix assembly failed: {e:?}"))?;
            triplets.clear();
            *diag_slots = build_diag_slots(&mat);
            if sym.is_none() {
                let s = SymbolicLu::try_new(mat.symbolic()).map_err(|e| format!("sparse symbolic LU failed: {e:?}"))?;
                *sym = Some(s);
                self.symbolic_builds += 1;
            }
            *csc = Some(mat);
            cache.clear();
            *active = None;
        }
        Ok(())
    }

    /// Returns diagonal entry `A_{ii}` (O(1) in both dense and compressed sparse modes).
    #[inline]
    pub fn diag(&self, i: usize) -> f64 {
        debug_assert!(i < self.n);
        match &self.backend {
            RealBackend::Dense { mat, .. } => mat.at(i, i),
            RealBackend::Sparse { csc: Some(mat), diag_slots, .. } => {
                let s = diag_slots[i];
                if s != usize::MAX { mat.val()[s] } else { 0.0 }
            }
            RealBackend::Sparse { triplets, .. } => {
                let mut sum = 0.0;
                for t in triplets {
                    if t.row == i && t.col == i {
                        sum += t.val;
                    }
                }
                sum
            }
        }
    }

    /// Saves all `n` diagonal entries into `out` (length `n`).
    pub fn save_diag(&self, out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.n);
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = self.diag(i);
        }
    }

    /// Restores all `n` diagonal entries from `diag` (length `n`).
    pub fn restore_diag(&mut self, diag: &[f64]) {
        debug_assert_eq!(diag.len(), self.n);
        for (i, &v) in diag.iter().enumerate() {
            self.set(i, i, v);
        }
    }

    /// Computes for each row `i` the sum of absolute off-diagonal entries `sum_{j != i} |A_{ij}|`
    /// into `out` (length `n`) in O(nnz) sparse / O(n²) dense time.
    pub fn row_off_diag_abs_sums(&self, out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.n);
        out.fill(0.0);
        match &self.backend {
            RealBackend::Dense { mat, .. } => {
                let n = self.n;
                for i in 0..n {
                    let row = i * n;
                    let mut s = 0.0;
                    for j in 0..n {
                        if j != i {
                            s += mat.a[row + j].abs();
                        }
                    }
                    out[i] = s;
                }
            }
            RealBackend::Sparse { csc: Some(mat), .. } => {
                let (symbolic, vals) = mat.parts();
                for col in 0..self.n {
                    let range = symbolic.col_range(col);
                    let rows = &symbolic.row_idx()[range.clone()];
                    for (k, &row) in rows.iter().enumerate() {
                        if row != col {
                            out[row] += vals[range.start + k].abs();
                        }
                    }
                }
            }
            RealBackend::Sparse { triplets, .. } => {
                // Note: callers should call ensure_csc() first if duplicate off-diagonal triplets exist.
                for t in triplets {
                    if t.row != t.col {
                        out[t.row] += t.val.abs();
                    }
                }
            }
        }
    }

    /// Computes `y = A x` into pre-allocated `y` without heap allocation.
    pub fn mul_vec_into(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.n, "CircuitMatrix::mul_vec_into x length mismatch");
        assert_eq!(y.len(), self.n, "CircuitMatrix::mul_vec_into y length mismatch");
        y.fill(0.0);
        match &self.backend {
            RealBackend::Dense { mat, .. } => {
                let n = self.n;
                for (i, yi) in y.iter_mut().enumerate() {
                    let row = i * n;
                    let mut s = 0.0;
                    for j in 0..n {
                        s += mat.a[row + j] * x[j];
                    }
                    *yi = s;
                }
            }
            RealBackend::Sparse { csc: Some(mat), .. } => {
                let (symbolic, vals) = mat.parts();
                for col in 0..self.n {
                    let xj = x[col];
                    let range = symbolic.col_range(col);
                    let rows = &symbolic.row_idx()[range.clone()];
                    for (k, &row) in rows.iter().enumerate() {
                        y[row] += vals[range.start + k] * xj;
                    }
                }
            }
            RealBackend::Sparse { triplets, .. } => {
                for t in triplets {
                    y[t.row] += t.val * x[t.col];
                }
            }
        }
    }

    /// Access to the underlying dense [`Mat`] when in dense mode (`None` when sparse).
    pub fn dense_mat(&self) -> Option<&Mat> {
        match &self.backend {
            RealBackend::Dense { mat, .. } => Some(mat),
            RealBackend::Sparse { .. } => None,
        }
    }

    /// Computes `y = A x`.
    pub fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.n];
        self.mul_vec_into(x, &mut y);
        y
    }

    /// Factorizes `A` with default pivot tolerance `1e-18`, reusing cached [`SymbolicLu`] and
    /// skipping numeric re-factorization if the entries match the previous factorization.
    pub fn factor(&mut self) -> Result<(), String> {
        self.factor_tol(1e-18)
    }

    /// Factorizes `A` with relative pivot tolerance `tol` (used in dense pivoting and for
    /// sparse column singularity screening), hitting a multi-entry LRU numeric LU cache whenever
    /// the matrix entries match a recently factored topology / step-size combination.
    pub fn factor_tol(&mut self, tol: f64) -> Result<(), String> {
        if self.n == 0 {
            return Ok(());
        }
        let n = self.n;
        let cap = lu_cache_cap(n);
        match &mut self.backend {
            RealBackend::Dense { mat, cache, active, clock, scale_scratch } => {
                let h = hash_f64_slice(&mat.a);
                // Fast path: check active slot first.
                if let Some(idx) = *active {
                    let e = &mut cache[idx];
                    if e.hash == h && e.tol >= tol && e.vals == mat.a {
                        *clock += 1;
                        e.last_used = *clock;
                        return Ok(());
                    }
                }
                // Search remaining LRU cache entries by 64-bit hash + exact value match.
                for (idx, e) in cache.iter_mut().enumerate() {
                    if e.hash == h && e.tol >= tol && e.vals == mat.a {
                        *clock += 1;
                        e.last_used = *clock;
                        *active = Some(idx);
                        return Ok(());
                    }
                }
                // Cache miss: factor into a new slot (until cap) or reuse the LRU slot in place (zero allocation).
                if cache.len() < cap {
                    let mut lu = Lu::empty(n);
                    if !lu.factor_into(mat, tol, scale_scratch) {
                        *active = None;
                        return Err(
                            "singular circuit matrix: check for a missing ground, floating nodes without a DC path, a loop of voltage sources / inductors, or a cut set of current sources".to_string()
                        );
                    }
                    *clock += 1;
                    cache.push(DenseLuEntry { hash: h, tol, vals: mat.a.clone(), lu, last_used: *clock });
                    *active = Some(cache.len() - 1);
                } else {
                    let mut victim = 0usize;
                    let mut best_tick = u64::MAX;
                    for (idx, e) in cache.iter().enumerate() {
                        if e.vals.is_empty() {
                            victim = idx;
                            break;
                        }
                        if e.last_used < best_tick {
                            best_tick = e.last_used;
                            victim = idx;
                        }
                    }
                    let e = &mut cache[victim];
                    if !e.lu.factor_into(mat, tol, scale_scratch) {
                        e.vals.clear();
                        e.hash = 0;
                        e.last_used = 0;
                        *active = None;
                        return Err(
                            "singular circuit matrix: check for a missing ground, floating nodes without a DC path, a loop of voltage sources / inductors, or a cut set of current sources".to_string()
                        );
                    }
                    e.vals.clear();
                    e.vals.extend_from_slice(&mat.a);
                    e.hash = h;
                    e.tol = tol;
                    *clock += 1;
                    e.last_used = *clock;
                    *active = Some(victim);
                }
                Ok(())
            }
            RealBackend::Sparse { triplets, csc, diag_slots, sym, cache, active, clock } => {
                if csc.is_none() {
                    let mat = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, triplets)
                        .map_err(|e| format!("sparse circuit matrix assembly failed: {e:?}"))?;
                    triplets.clear();
                    *diag_slots = build_diag_slots(&mat);
                    if sym.is_none() {
                        let s = SymbolicLu::try_new(mat.symbolic())
                            .map_err(|e| format!("sparse symbolic LU failed: {e:?}"))?;
                        *sym = Some(s);
                        self.symbolic_builds += 1;
                    }
                    *csc = Some(mat);
                    cache.clear();
                    *active = None;
                }
                let mat = csc.as_ref().unwrap();
                let vals = mat.val();
                let h = hash_f64_slice(vals);
                if let Some(idx) = *active {
                    let e = &mut cache[idx];
                    if e.hash == h && e.tol >= tol && e.vals.as_slice() == vals {
                        *clock += 1;
                        e.last_used = *clock;
                        return Ok(());
                    }
                }
                for (idx, e) in cache.iter_mut().enumerate() {
                    if e.hash == h && e.tol >= tol && e.vals.as_slice() == vals {
                        *clock += 1;
                        e.last_used = *clock;
                        *active = Some(idx);
                        return Ok(());
                    }
                }
                let symbolic = mat.symbolic();
                for j in 0..n {
                    let r = symbolic.col_range(j);
                    let mut col_max = 0.0f64;
                    for &v in &vals[r] {
                        if !v.is_finite() {
                            *active = None;
                            return Err(format!("singular sparse circuit matrix: non-finite entry in column {j}"));
                        }
                        col_max = col_max.max(v.abs());
                    }
                    if col_max == 0.0 {
                        *active = None;
                        return Err(format!("singular sparse circuit matrix: zero column {j}"));
                    }
                }
                // faer 0.24 `Lu::try_new_with_symbolic` takes `SymbolicLu` by value; `SymbolicLu`
                // wraps an `Arc` internally so `.clone()` is an O(1) refcount bump.
                let s = sym.as_ref().unwrap().clone();
                let f = FaerSparseLu::try_new_with_symbolic(s, mat.as_ref()).map_err(|e| {
                    *active = None;
                    format!("singular sparse circuit matrix: {e:?}")
                })?;
                *clock += 1;
                if cache.len() < cap {
                    cache.push(SparseLuEntry { hash: h, tol, vals: vals.to_vec(), lu: f, last_used: *clock });
                    *active = Some(cache.len() - 1);
                } else {
                    let mut victim = 0usize;
                    let mut best_tick = u64::MAX;
                    for (idx, e) in cache.iter().enumerate() {
                        if e.last_used < best_tick {
                            best_tick = e.last_used;
                            victim = idx;
                        }
                    }
                    let e = &mut cache[victim];
                    e.vals.clear();
                    e.vals.extend_from_slice(vals);
                    e.hash = h;
                    e.tol = tol;
                    e.lu = f;
                    e.last_used = *clock;
                    *active = Some(victim);
                }
                Ok(())
            }
        }
    }

    /// Solves `A x = b` writing the solution into `out` without allocating a `FaerMat` or output `Vec`.
    pub fn solve_into(&self, b: &[f64], out: &mut [f64]) -> Result<(), String> {
        if self.n == 0 {
            return Ok(());
        }
        if b.len() != self.n || out.len() != self.n {
            return Err(format!(
                "CircuitMatrix::solve_into: length mismatch (n={}, b={}, out={})",
                self.n,
                b.len(),
                out.len()
            ));
        }
        match &self.backend {
            RealBackend::Dense { cache, active, .. } => {
                let idx = active.ok_or_else(|| "circuit matrix has not been factored".to_string())?;
                cache[idx].lu.solve_into(b, out);
                Ok(())
            }
            RealBackend::Sparse { cache, active, .. } => {
                let idx = active.ok_or_else(|| "sparse circuit matrix has not been factored".to_string())?;
                out.copy_from_slice(b);
                cache[idx].lu.solve_in_place(MatMut::from_column_major_slice_mut(out, self.n, 1));
                if out.iter().any(|v| !v.is_finite()) {
                    return Err("singular sparse circuit matrix: non-finite solution".to_string());
                }
                Ok(())
            }
        }
    }

    /// Solves `A x = b` using the current factorization.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>, String> {
        if self.n == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0.0; self.n];
        self.solve_into(b, &mut out)?;
        Ok(out)
    }

    /// Solves `A x = b` in place (zero allocation in sparse mode).
    pub fn solve_in_place(&self, b: &mut Vec<f64>) -> Result<(), String> {
        if self.n == 0 {
            return Ok(());
        }
        if b.len() != self.n {
            return Err(format!("CircuitMatrix::solve_in_place: rhs length {} != n {}", b.len(), self.n));
        }
        match &self.backend {
            RealBackend::Dense { cache, active, .. } => {
                let idx = active.ok_or_else(|| "circuit matrix has not been factored".to_string())?;
                cache[idx].lu.solve_in_place(b);
                Ok(())
            }
            RealBackend::Sparse { cache, active, .. } => {
                let idx = active.ok_or_else(|| "sparse circuit matrix has not been factored".to_string())?;
                cache[idx].lu.solve_in_place(MatMut::from_column_major_slice_mut(b.as_mut_slice(), self.n, 1));
                if b.iter().any(|v| !v.is_finite()) {
                    return Err("singular sparse circuit matrix: non-finite solution".to_string());
                }
                Ok(())
            }
        }
    }

    /// Solves the transpose system `A^T x = b` using the current factorization.
    pub fn solve_transpose(&self, b: &[f64]) -> Result<Vec<f64>, String> {
        if self.n == 0 {
            return Ok(Vec::new());
        }
        if b.len() != self.n {
            return Err(format!("CircuitMatrix::solve_transpose: rhs length {} != n {}", b.len(), self.n));
        }
        match &self.backend {
            RealBackend::Dense { cache, active, .. } => {
                let idx = active.ok_or_else(|| "circuit matrix has not been factored".to_string())?;
                Ok(cache[idx].lu.solve_transpose(b))
            }
            RealBackend::Sparse { cache, active, .. } => {
                let idx = active.ok_or_else(|| "sparse circuit matrix has not been factored".to_string())?;
                let mut out = b.to_vec();
                cache[idx].lu.solve_transpose_in_place(MatMut::from_column_major_slice_mut(&mut out, self.n, 1));
                if out.iter().any(|v| !v.is_finite()) {
                    return Err("singular sparse circuit matrix: non-finite transpose solution".to_string());
                }
                Ok(out)
            }
        }
    }

    /// Solves the transpose system `A^T x = b` in place (zero allocation in sparse mode).
    pub fn solve_transpose_in_place(&self, b: &mut Vec<f64>) -> Result<(), String> {
        if self.n == 0 {
            return Ok(());
        }
        if b.len() != self.n {
            return Err(format!("CircuitMatrix::solve_transpose_in_place: rhs length {} != n {}", b.len(), self.n));
        }
        match &self.backend {
            RealBackend::Dense { cache, active, .. } => {
                let idx = active.ok_or_else(|| "circuit matrix has not been factored".to_string())?;
                cache[idx].lu.solve_transpose_in_place(b);
                Ok(())
            }
            RealBackend::Sparse { cache, active, .. } => {
                let idx = active.ok_or_else(|| "sparse circuit matrix has not been factored".to_string())?;
                cache[idx].lu.solve_transpose_in_place(MatMut::from_column_major_slice_mut(
                    b.as_mut_slice(),
                    self.n,
                    1,
                ));
                if b.iter().any(|v| !v.is_finite()) {
                    return Err("singular sparse circuit matrix: non-finite transpose solution".to_string());
                }
                Ok(())
            }
        }
    }

    /// Factorizes `A` (with tolerance `tol`) and solves `A x = b`.
    pub fn factor_and_solve(&mut self, tol: f64, b: &[f64]) -> Result<Vec<f64>, String> {
        self.factor_tol(tol)?;
        self.solve(b)
    }
}

/// Complex square linear system `A x = b` (and unconjugated transpose `A^T x = b`) for AC
/// small-signal sweeps and adjoints. Uses dense [`ComplexLu`] when `n < sparse_threshold` (default
/// [`DEFAULT_SPARSE_THRESHOLD`] = 40) and `faer` CSC sparse [`SymbolicLu`] + `Lu` when
/// `n >= sparse_threshold`, reusing `SymbolicLu` across frequency points.
#[derive(Clone)]
pub struct ComplexCircuitMatrix {
    n: usize,
    sparse_threshold: usize,
    symbolic_builds: usize,
    backend: ComplexBackend,
}

#[derive(Clone)]
enum ComplexBackend {
    Dense {
        a: Vec<Complex64>,
        lu: Option<ComplexLu>,
        a_fact: Vec<Complex64>,
    },
    Sparse {
        triplets: Vec<Triplet<usize, usize, Complex64>>,
        csc: Option<SparseColMat<usize, Complex64>>,
        /// Pre-resolved CSC value-slot index for diagonal `(i, i)` (`usize::MAX` if absent).
        diag_slots: Vec<usize>,
        sym: Option<SymbolicLu<usize>>,
        lu: Option<FaerSparseLu<usize, Complex64>>,
        a_fact: Vec<Complex64>,
    },
}

impl std::fmt::Debug for ComplexCircuitMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComplexCircuitMatrix")
            .field("n", &self.n)
            .field("sparse", &self.is_sparse())
            .field("nnz", &self.nnz())
            .field("symbolic_builds", &self.symbolic_builds)
            .finish()
    }
}

impl ComplexCircuitMatrix {
    /// Creates an `n × n` complex matrix using [`DEFAULT_SPARSE_THRESHOLD`].
    pub fn new(n: usize) -> Self {
        Self::with_threshold(n, DEFAULT_SPARSE_THRESHOLD)
    }

    /// Creates an `n × n` complex matrix switching to `faer` sparse LU when `n >= sparse_threshold`.
    pub fn with_threshold(n: usize, sparse_threshold: usize) -> Self {
        let zero = Complex64::new(0.0, 0.0);
        let backend = if n < sparse_threshold {
            ComplexBackend::Dense { a: vec![zero; n * n], lu: None, a_fact: Vec::new() }
        } else {
            ComplexBackend::Sparse {
                triplets: Vec::new(),
                csc: None,
                diag_slots: Vec::new(),
                sym: None,
                lu: None,
                a_fact: Vec::new(),
            }
        };
        Self { n, sparse_threshold, symbolic_builds: 0, backend }
    }

    /// Creates an `n × n` complex matrix and pre-builds the CSC pattern and [`SymbolicLu`] when
    /// `n >= sparse_threshold`.
    pub fn from_pattern(n: usize, sparse_threshold: usize, entries: &[(usize, usize)]) -> Result<Self, String> {
        let mut m = Self::with_threshold(n, sparse_threshold);
        let zero = Complex64::new(0.0, 0.0);
        if let ComplexBackend::Sparse { csc, diag_slots, sym, .. } = &mut m.backend {
            let trips: Vec<Triplet<usize, usize, Complex64>> = entries
                .iter()
                .map(|&(r, c)| {
                    assert!(
                        r < n && c < n,
                        "ComplexCircuitMatrix::from_pattern index ({r}, {c}) out of bounds for n={n}"
                    );
                    Triplet::new(r, c, zero)
                })
                .collect();
            let mat = SparseColMat::<usize, Complex64>::try_new_from_triplets(n, n, &trips)
                .map_err(|e| format!("sparse complex circuit pattern: {e:?}"))?;
            let s =
                SymbolicLu::try_new(mat.symbolic()).map_err(|e| format!("sparse complex symbolic LU failed: {e:?}"))?;
            *diag_slots = build_diag_slots(&mat);
            *csc = Some(mat);
            *sym = Some(s);
            m.symbolic_builds = 1;
        }
        Ok(m)
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn sparse_threshold(&self) -> usize {
        self.sparse_threshold
    }

    #[inline]
    pub fn is_sparse(&self) -> bool {
        matches!(self.backend, ComplexBackend::Sparse { .. })
    }

    pub fn nnz(&self) -> usize {
        match &self.backend {
            ComplexBackend::Dense { .. } => self.n * self.n,
            ComplexBackend::Sparse { csc: Some(mat), .. } => mat.compute_nnz(),
            ComplexBackend::Sparse { triplets, .. } => triplets.len(),
        }
    }

    #[inline]
    pub fn symbolic_builds(&self) -> usize {
        self.symbolic_builds
    }

    pub fn invalidate_pattern(&mut self) {
        match &mut self.backend {
            ComplexBackend::Dense { lu, a_fact, .. } => {
                *lu = None;
                a_fact.clear();
            }
            ComplexBackend::Sparse { triplets, csc, diag_slots, sym, lu, a_fact } => {
                triplets.clear();
                *csc = None;
                diag_slots.clear();
                *sym = None;
                *lu = None;
                a_fact.clear();
            }
        }
    }

    pub fn clear(&mut self) {
        let zero = Complex64::new(0.0, 0.0);
        match &mut self.backend {
            ComplexBackend::Dense { a, .. } => a.fill(zero),
            ComplexBackend::Sparse { triplets, csc, .. } => {
                triplets.clear();
                if let Some(mat) = csc {
                    mat.val_mut().fill(zero);
                }
            }
        }
    }

    /// Pre-resolves the value-slot index of `(i, j)` for O(1) stamping via [`Self::add_slot`] /
    /// [`Self::set_slot`].
    #[inline]
    pub fn find_slot(&self, i: usize, j: usize) -> Option<usize> {
        if i >= self.n || j >= self.n {
            return None;
        }
        match &self.backend {
            ComplexBackend::Dense { .. } => Some(i * self.n + j),
            ComplexBackend::Sparse { csc: Some(mat), diag_slots, .. } => {
                if i == j {
                    let s = diag_slots[i];
                    return (s != usize::MAX).then_some(s);
                }
                let symbolic = mat.symbolic();
                let range = symbolic.col_range(j);
                let rows = &symbolic.row_idx()[range.clone()];
                find_row_pos(rows, i).map(|pos| range.start + pos)
            }
            ComplexBackend::Sparse { csc: None, .. } => None,
        }
    }

    #[inline]
    pub fn add_slot(&mut self, slot: usize, v: Complex64) {
        match &mut self.backend {
            ComplexBackend::Dense { a, .. } => a[slot] += v,
            ComplexBackend::Sparse { csc: Some(mat), .. } => mat.val_mut()[slot] += v,
            ComplexBackend::Sparse { csc: None, .. } => {
                panic!("ComplexCircuitMatrix::add_slot called before CSC pattern was built")
            }
        }
    }

    #[inline]
    pub fn set_slot(&mut self, slot: usize, v: Complex64) {
        match &mut self.backend {
            ComplexBackend::Dense { a, .. } => a[slot] = v,
            ComplexBackend::Sparse { csc: Some(mat), .. } => mat.val_mut()[slot] = v,
            ComplexBackend::Sparse { csc: None, .. } => {
                panic!("ComplexCircuitMatrix::set_slot called before CSC pattern was built")
            }
        }
    }

    #[inline]
    pub fn add(&mut self, i: usize, j: usize, v: Complex64) {
        debug_assert!(i < self.n && j < self.n, "ComplexCircuitMatrix::add ({i}, {j}) out of bounds for n={}", self.n);
        let n = self.n;
        match &mut self.backend {
            ComplexBackend::Dense { a, .. } => a[i * n + j] += v,
            ComplexBackend::Sparse { triplets, csc, diag_slots, sym, lu, a_fact } => {
                if let Some(mat) = csc.as_mut() {
                    if i == j {
                        let s = diag_slots[i];
                        if s != usize::MAX {
                            mat.val_mut()[s] += v;
                            return;
                        }
                    } else {
                        let (symbolic, val) = mat.parts_mut();
                        let range = symbolic.col_range(j);
                        let rows = &symbolic.row_idx()[range.clone()];
                        if let Some(pos) = find_row_pos(rows, i) {
                            val[range.start + pos] += v;
                            return;
                        }
                    }
                    *triplets = extract_triplets(mat);
                    triplets.push(Triplet::new(i, j, v));
                    *csc = None;
                    diag_slots.clear();
                    *sym = None;
                    *lu = None;
                    a_fact.clear();
                } else {
                    triplets.push(Triplet::new(i, j, v));
                }
            }
        }
    }

    pub fn set(&mut self, i: usize, j: usize, v: Complex64) {
        debug_assert!(i < self.n && j < self.n, "ComplexCircuitMatrix::set ({i}, {j}) out of bounds for n={}", self.n);
        let n = self.n;
        let zero = Complex64::new(0.0, 0.0);
        match &mut self.backend {
            ComplexBackend::Dense { a, .. } => a[i * n + j] = v,
            ComplexBackend::Sparse { triplets, csc, diag_slots, sym, lu, a_fact } => {
                if let Some(mat) = csc.as_mut() {
                    if i == j {
                        let s = diag_slots[i];
                        if s != usize::MAX {
                            mat.val_mut()[s] = v;
                            return;
                        }
                    } else {
                        let (symbolic, val) = mat.parts_mut();
                        let range = symbolic.col_range(j);
                        let rows = &symbolic.row_idx()[range.clone()];
                        if let Some(pos) = find_row_pos(rows, i) {
                            val[range.start + pos] = v;
                            return;
                        }
                    }
                    *triplets = extract_triplets(mat);
                    triplets.push(Triplet::new(i, j, v));
                    *csc = None;
                    diag_slots.clear();
                    *sym = None;
                    *lu = None;
                    a_fact.clear();
                } else {
                    for t in triplets.iter_mut() {
                        if t.row == i && t.col == j {
                            t.val = zero;
                        }
                    }
                    triplets.push(Triplet::new(i, j, v));
                }
            }
        }
    }

    pub fn mul_vec(&self, x: &[Complex64]) -> Vec<Complex64> {
        assert_eq!(x.len(), self.n, "ComplexCircuitMatrix::mul_vec length mismatch");
        let zero = Complex64::new(0.0, 0.0);
        match &self.backend {
            ComplexBackend::Dense { a, .. } => {
                (0..self.n).map(|i| (0..self.n).fold(zero, |acc, j| acc + a[i * self.n + j] * x[j])).collect()
            }
            ComplexBackend::Sparse { csc: Some(mat), .. } => {
                let (symbolic, vals) = mat.parts();
                let mut y = vec![zero; self.n];
                for col in 0..self.n {
                    let xj = x[col];
                    let range = symbolic.col_range(col);
                    let rows = &symbolic.row_idx()[range.clone()];
                    for (k, &row) in rows.iter().enumerate() {
                        y[row] += vals[range.start + k] * xj;
                    }
                }
                y
            }
            ComplexBackend::Sparse { triplets, .. } => {
                let mut y = vec![zero; self.n];
                for t in triplets {
                    y[t.row] += t.val * x[t.col];
                }
                y
            }
        }
    }

    pub fn factor(&mut self) -> Result<(), String> {
        self.factor_tol(1e-18)
    }

    pub fn factor_tol(&mut self, tol: f64) -> Result<(), String> {
        if self.n == 0 {
            return Ok(());
        }
        let n = self.n;
        match &mut self.backend {
            ComplexBackend::Dense { a, lu, a_fact } => {
                if lu.is_none() || *a_fact != *a {
                    let f = ComplexLu::factor_tol(n, a, tol)?;
                    *lu = Some(f);
                    a_fact.clone_from(a);
                }
                Ok(())
            }
            ComplexBackend::Sparse { triplets, csc, diag_slots, sym, lu, a_fact } => {
                if csc.is_none() {
                    let mat = SparseColMat::<usize, Complex64>::try_new_from_triplets(n, n, triplets)
                        .map_err(|e| format!("sparse complex circuit matrix assembly failed: {e:?}"))?;
                    triplets.clear();
                    *diag_slots = build_diag_slots(&mat);
                    if sym.is_none() {
                        let s = SymbolicLu::try_new(mat.symbolic())
                            .map_err(|e| format!("sparse complex symbolic LU failed: {e:?}"))?;
                        *sym = Some(s);
                        self.symbolic_builds += 1;
                    }
                    *csc = Some(mat);
                    *lu = None;
                }
                let mat = csc.as_ref().unwrap();
                let vals = mat.val();
                if lu.is_none() || a_fact.as_slice() != vals {
                    let symbolic = mat.symbolic();
                    for j in 0..n {
                        let r = symbolic.col_range(j);
                        let mut col_max = 0.0f64;
                        for &v in &vals[r] {
                            if !v.re.is_finite() || !v.im.is_finite() {
                                *lu = None;
                                return Err(format!(
                                    "singular sparse complex circuit matrix: non-finite entry in column {j}"
                                ));
                            }
                            col_max = col_max.max(v.norm());
                        }
                        if col_max == 0.0 {
                            *lu = None;
                            return Err(format!("singular sparse complex circuit matrix: zero column {j}"));
                        }
                    }
                    // faer 0.24 `Lu::try_new_with_symbolic` takes `SymbolicLu` by value (`Arc` refcount bump).
                    let s = sym.as_ref().unwrap().clone();
                    let f = FaerSparseLu::try_new_with_symbolic(s, mat.as_ref()).map_err(|e| {
                        *lu = None;
                        format!("singular sparse complex circuit matrix: {e:?}")
                    })?;
                    *lu = Some(f);
                    a_fact.clear();
                    a_fact.extend_from_slice(vals);
                }
                Ok(())
            }
        }
    }

    pub fn solve(&self, b: &[Complex64]) -> Result<Vec<Complex64>, String> {
        if self.n == 0 {
            return Ok(Vec::new());
        }
        if b.len() != self.n {
            return Err(format!("ComplexCircuitMatrix::solve: rhs length {} != n {}", b.len(), self.n));
        }
        match &self.backend {
            ComplexBackend::Dense { lu, .. } => {
                let f = lu.as_ref().ok_or_else(|| "complex circuit matrix has not been factored".to_string())?;
                Ok(f.solve(b))
            }
            ComplexBackend::Sparse { lu, .. } => {
                let f = lu.as_ref().ok_or_else(|| "sparse complex circuit matrix has not been factored".to_string())?;
                let mut out = b.to_vec();
                f.solve_in_place(MatMut::from_column_major_slice_mut(&mut out, self.n, 1));
                if out.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
                    return Err("singular sparse complex circuit matrix: non-finite solution".to_string());
                }
                Ok(out)
            }
        }
    }

    /// Solves the unconjugated transpose system `A^T x = b`.
    pub fn solve_transpose(&self, b: &[Complex64]) -> Result<Vec<Complex64>, String> {
        if self.n == 0 {
            return Ok(Vec::new());
        }
        if b.len() != self.n {
            return Err(format!("ComplexCircuitMatrix::solve_transpose: rhs length {} != n {}", b.len(), self.n));
        }
        match &self.backend {
            ComplexBackend::Dense { lu, .. } => {
                let f = lu.as_ref().ok_or_else(|| "complex circuit matrix has not been factored".to_string())?;
                Ok(f.solve_transpose(b))
            }
            ComplexBackend::Sparse { lu, .. } => {
                let f = lu.as_ref().ok_or_else(|| "sparse complex circuit matrix has not been factored".to_string())?;
                let mut out = b.to_vec();
                f.solve_transpose_in_place(MatMut::from_column_major_slice_mut(&mut out, self.n, 1));
                if out.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
                    return Err("singular sparse complex circuit matrix: non-finite transpose solution".to_string());
                }
                Ok(out)
            }
        }
    }

    pub fn factor_and_solve(&mut self, tol: f64, b: &[Complex64]) -> Result<Vec<Complex64>, String> {
        self.factor_tol(tol)?;
        self.solve(b)
    }
}

/// One-shot sparse complex linear solve `A x = rhs` using `faer` CSC sparse LU (for AC frequency
/// sweeps). Returns a descriptive error string if `A` is singular or contains non-finite entries.
pub fn solve_complex_sparse(
    n: usize,
    triplets: &[(usize, usize, Complex64)],
    rhs: &[Complex64],
) -> Result<Vec<Complex64>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if rhs.len() != n {
        return Err(format!("solve_complex_sparse: rhs length {} != n {n}", rhs.len()));
    }
    let t: Vec<Triplet<usize, usize, Complex64>> = triplets.iter().map(|&(i, j, v)| Triplet::new(i, j, v)).collect();
    let a = SparseColMat::<usize, Complex64>::try_new_from_triplets(n, n, &t)
        .map_err(|e| format!("sparse complex AC matrix assembly failed: {e:?}"))?;
    let symbolic = a.symbolic();
    let vals = a.val();
    for j in 0..n {
        let r = symbolic.col_range(j);
        let mut col_max = 0.0f64;
        for &v in &vals[r] {
            if !v.re.is_finite() || !v.im.is_finite() {
                return Err(format!("singular AC circuit equations: non-finite entry in column {j}"));
            }
            col_max = col_max.max(v.norm());
        }
        if col_max == 0.0 {
            return Err(format!("singular AC circuit equations: zero column {j}"));
        }
    }
    let sym =
        SymbolicLu::try_new(symbolic).map_err(|e| format!("singular AC circuit equations (symbolic LU): {e:?}"))?;
    let lu = FaerSparseLu::try_new_with_symbolic(sym, a.as_ref())
        .map_err(|e| format!("singular AC circuit equations: {e:?}"))?;
    let mut out = rhs.to_vec();
    lu.solve_in_place(MatMut::from_column_major_slice_mut(&mut out, n, 1));
    if out.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
        return Err("singular AC circuit equations: non-finite solution".to_string());
    }
    Ok(out)
}

/// Complex linear solve dispatching to dense [`ComplexLu`] when `n < sparse_threshold` or
/// [`solve_complex_sparse`] when `n >= sparse_threshold`.
pub fn solve_complex_auto(
    n: usize,
    sparse_threshold: usize,
    triplets: &[(usize, usize, Complex64)],
    rhs: &[Complex64],
) -> Result<Vec<Complex64>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if rhs.len() != n {
        return Err(format!("solve_complex_auto: rhs length {} != n {n}", rhs.len()));
    }
    if n < sparse_threshold {
        let mut a = vec![Complex64::new(0.0, 0.0); n * n];
        for &(i, j, v) in triplets {
            if i >= n || j >= n {
                return Err(format!("solve_complex_auto: index ({i}, {j}) out of bounds for n={n}"));
            }
            a[i * n + j] += v;
        }
        let lu = ComplexLu::factor(n, &a)?;
        Ok(lu.solve(rhs))
    } else {
        solve_complex_sparse(n, triplets, rhs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unknowns of very different magnitude are not a singular system: the pivot test is relative to the
    /// column of the unknown (a thermal mass of 1e9 J/K next to a node with the minimum capacity 1e-9 J/K
    /// used to be rejected, the ratio being exactly the tolerance 1e-18).
    #[test]
    fn badly_scaled_regular_matrix_is_not_singular() {
        let mut m = Mat::zeros(3);
        m.set(0, 0, 1e9);
        m.set(1, 1, 1e-9);
        m.set(2, 2, 1.0);
        m.set(0, 2, 2.0);
        let lu = Lu::factor(&m).expect("regular matrix");
        let x = lu.solve(&[1e9 + 6.0, 5e-9, 3.0]);
        for (a, b) in x.iter().zip([1.0, 5.0, 3.0]) {
            assert!((a - b).abs() < 1e-12 * b, "{a} vs {b}");
        }
    }

    /// Complex solve: a 1e9 S conductance next to a 1e-12 S leakage conductance is a regular system (the pivot test is
    /// relative to the column of the unknown, like in the real factorization).
    #[test]
    fn complex_solve_badly_scaled_matrix() {
        let c = |re: f64, im: f64| Complex64::new(re, im);
        let mut a = vec![c(1e9, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(1e-12, 1e-13)];
        let mut b = vec![c(1e9, 0.0), c(1e-12, 1e-13)];
        let x = solve_complex(2, &mut a, &mut b).expect("regular matrix");
        assert!((x[0] - c(1.0, 0.0)).norm() < 1e-12 && (x[1] - c(1.0, 0.0)).norm() < 1e-12, "{x:?}");
        let mut a = vec![c(1.0, 0.0), c(0.0, 0.0), c(3.0, 0.0), c(0.0, 0.0)];
        let mut b = vec![c(1.0, 0.0), c(1.0, 0.0)];
        assert!(solve_complex(2, &mut a, &mut b).is_none(), "zero column");
    }

    /// A column of zeros (an unknown without any equation) and a dependent row are still detected.
    #[test]
    fn singular_matrices_are_rejected() {
        let mut m = Mat::zeros(2);
        m.set(0, 0, 1.0);
        m.set(1, 0, 3.0);
        assert!(Lu::factor(&m).is_none(), "zero column");
        let mut m = Mat::zeros(2);
        m.set(0, 0, 1.0);
        m.set(0, 1, 2.0);
        m.set(1, 0, 2.0);
        m.set(1, 1, 4.0);
        assert!(Lu::factor(&m).is_none(), "dependent rows");
    }

    #[test]
    fn circuit_matrix_dense_and_sparse_solve_and_reuse_symbolic() {
        let n = 48;
        let mut dense = CircuitMatrix::with_threshold(n, 100);
        let mut sparse = CircuitMatrix::with_threshold(n, 40);
        assert!(!dense.is_sparse());
        assert!(sparse.is_sparse());

        let stamp = |m: &mut CircuitMatrix, scale: f64| {
            m.clear();
            for i in 0..n {
                m.add(i, i, 4.0 * scale);
                if i + 1 < n {
                    m.add(i, i + 1, -0.5 * scale);
                    m.add(i + 1, i, -1.25 * scale);
                }
            }
        };

        stamp(&mut dense, 1.0);
        stamp(&mut sparse, 1.0);
        dense.factor().unwrap();
        sparse.factor().unwrap();
        assert_eq!(sparse.symbolic_builds(), 1);

        let b: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * 0.5).collect();
        let xd = dense.solve(&b).unwrap();
        let xs = sparse.solve(&b).unwrap();
        for (a, b) in xd.iter().zip(&xs) {
            assert!((a - b).abs() < 1e-12, "forward mismatch {a} vs {b}");
        }

        let td = dense.solve_transpose(&b).unwrap();
        let ts = sparse.solve_transpose(&b).unwrap();
        for (a, b) in td.iter().zip(&ts) {
            assert!((a - b).abs() < 1e-12, "transpose mismatch {a} vs {b}");
        }

        // Second Newton / time step with same pattern reuses SymbolicLu without rebuilding it.
        stamp(&mut dense, 2.5);
        stamp(&mut sparse, 2.5);
        dense.factor().unwrap();
        sparse.factor().unwrap();
        assert_eq!(sparse.symbolic_builds(), 1);
        let xs2 = sparse.solve(&b).unwrap();
        let xd2 = dense.solve(&b).unwrap();
        for (a, b) in xd2.iter().zip(&xs2) {
            assert!((a - b).abs() < 1e-12, "step 2 mismatch {a} vs {b}");
        }

        // New dynamic fill outside cached pattern triggers clean symbolic rebuild.
        sparse.add(0, n - 1, 0.1);
        sparse.factor().unwrap();
        assert_eq!(sparse.symbolic_builds(), 2);
    }

    #[test]
    fn sparse_complex_solve_and_transpose() {
        let n = 44;
        let c = |re: f64, im: f64| Complex64::new(re, im);
        let mut trips = Vec::new();
        for i in 0..n {
            trips.push((i, i, c(2.0 + 0.1 * i as f64, 1.0)));
            if i + 1 < n {
                trips.push((i, i + 1, c(-0.4, 0.2)));
                trips.push((i + 1, i, c(-0.9, -0.1)));
            }
        }
        let rhs: Vec<Complex64> = (0..n).map(|i| c(1.0, -0.25 * i as f64)).collect();
        let x = solve_complex_sparse(n, &trips, &rhs).unwrap();

        let mut cm = ComplexCircuitMatrix::with_threshold(n, 40);
        for &(i, j, v) in &trips {
            cm.add(i, j, v);
        }
        cm.factor().unwrap();
        let xc = cm.solve(&rhs).unwrap();
        for (a, b) in x.iter().zip(&xc) {
            assert!((a - b).norm() < 1e-12);
        }
        let ax = cm.mul_vec(&xc);
        for (a, b) in ax.iter().zip(&rhs) {
            assert!((a - b).norm() < 1e-11);
        }
        // Unconjugated transpose adjoint check: <lam, A z> == <A^T lam, z>
        let lam = cm.solve_transpose(&rhs).unwrap();
        let mut lhs = c(0.0, 0.0);
        let mut rhs_dot = c(0.0, 0.0);
        for i in 0..n {
            lhs += rhs[i] * xc[i];
            rhs_dot += lam[i] * rhs[i];
        }
        assert!((lhs - rhs_dot).norm() < 1e-10, "adjoint identity failed: {lhs} vs {rhs_dot}");
    }

    #[test]
    fn sparse_singular_matrices_return_error() {
        let mut m = CircuitMatrix::with_threshold(42, 40);
        for i in 0..41 {
            m.add(i, i, 1.0);
        }
        // Column 41 left empty -> singular
        assert!(m.factor().is_err());

        let trips = vec![(0, 0, Complex64::new(1.0, 0.0))];
        let rhs = vec![Complex64::new(1.0, 0.0); 40];
        assert!(solve_complex_sparse(40, &trips, &rhs).is_err());
    }
}

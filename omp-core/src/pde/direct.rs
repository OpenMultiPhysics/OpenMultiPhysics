//! Sparse direct solves (faer sparse Cholesky, LU fallback), a minimal CSR matrix for products, and
//! the elimination of fixed (Dirichlet) DOFs.
//!
//! The Krylov / AMG solvers of `pde::krylov` / `pde::amg` are the intended replacement for large 3D
//! systems (10⁵–10⁶ DOFs): [`DirectSolver`] is the single place to swap them in (factor → setup of the
//! preconditioner, `solve` → preconditioned CG for SPD systems, GMRES / BiCGStab otherwise).

use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Llt, Lu, SymbolicLlt, SymbolicLu};
use faer::sparse::{SparseColMat, Triplet};
use faer::{Mat, MatMut, Side};

use super::accel::{self, NativeSparseFactor, SparseKind, triplets_to_csc};

/// Sparse matrix in compressed rows with duplicates summed.
#[derive(Clone, Debug, Default)]
pub struct Csr {
    pub n: usize,
    pub row_ptr: Vec<usize>,
    pub col: Vec<u32>,
    pub val: Vec<f64>,
}

impl Csr {
    /// From (row, column, value) entries of an n × n matrix (duplicates are summed).
    pub fn from_triplets(n: usize, t: &[(u32, u32, f64)]) -> Csr {
        let mut count = vec![0usize; n + 1];
        for &(i, _, _) in t {
            count[i as usize + 1] += 1;
        }
        for i in 0..n {
            count[i + 1] += count[i];
        }
        let mut fill = count.clone();
        let mut col = vec![0u32; t.len()];
        let mut val = vec![0.0; t.len()];
        for &(i, j, v) in t {
            let p = fill[i as usize];
            col[p] = j;
            val[p] = v;
            fill[i as usize] += 1;
        }
        // sort each row by column and merge duplicates
        let mut row_ptr = vec![0usize; n + 1];
        let mut out_c = Vec::with_capacity(t.len());
        let mut out_v = Vec::with_capacity(t.len());
        let mut tmp: Vec<(u32, f64)> = Vec::new();
        for i in 0..n {
            tmp.clear();
            tmp.extend((count[i]..count[i + 1]).map(|p| (col[p], val[p])));
            tmp.sort_unstable_by_key(|e| e.0);
            let mut k = 0;
            while k < tmp.len() {
                let c = tmp[k].0;
                let mut s = 0.0;
                while k < tmp.len() && tmp[k].0 == c {
                    s += tmp[k].1;
                    k += 1;
                }
                out_c.push(c);
                out_v.push(s);
            }
            row_ptr[i + 1] = out_c.len();
        }
        Csr { n, row_ptr, col: out_c, val: out_v }
    }

    /// y = A x
    pub fn mul(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.n];
        for (i, yi) in y.iter_mut().enumerate() {
            let mut s = 0.0;
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                s += self.val[p] * x[self.col[p] as usize];
            }
            *yi = s;
        }
        y
    }

    /// Diagonal entries.
    pub fn diag(&self) -> Vec<f64> {
        (0..self.n)
            .map(|i| (self.row_ptr[i]..self.row_ptr[i + 1]).find(|&p| self.col[p] as usize == i).map(|p| self.val[p]).unwrap_or(0.0))
            .collect()
    }
}

/// Factorization of a sparse matrix: native CPU matrix-engine (Apple Accelerate AMX/SME or Intel
/// oneMKL Pardiso) above threshold, or pure-Rust `faer` Cholesky (LLᵀ) / LU with partial pivoting.
///
/// Retains the CSC sparsity pattern and symbolic factorization so [`Self::refactor_values`] and
/// [`Self::refactor_csc_values`] can update numeric values in place without repeating symbolic
/// ordering or CSC allocation.
pub struct DirectSolver {
    inner: DirectSolverInner,
}

enum DirectSolverInner {
    Empty,
    Llt {
        factor: Llt<usize, f64>,
        sym: SymbolicLlt<usize>,
        csc: SparseColMat<usize, f64>,
    },
    Lu {
        factor: Lu<usize, f64>,
        sym: SymbolicLu<usize>,
        csc: SparseColMat<usize, f64>,
    },
    Native {
        factor: NativeSparseFactor,
        col_ptr: Vec<i64>,
        row_idx: Vec<i32>,
        val_buf: Vec<f64>,
        lower_only: bool,
    },
}

#[inline]
fn find_row_in_sorted_i32(rows: &[i32], target: i32) -> Option<usize> {
    if rows.len() <= 16 {
        for (pos, &r) in rows.iter().enumerate() {
            if r == target {
                return Some(pos);
            }
            if r > target {
                return None;
            }
        }
        None
    } else {
        rows.binary_search(&target).ok()
    }
}

#[inline]
fn find_row_in_sorted_usize(rows: &[usize], target: usize) -> Option<usize> {
    if rows.len() <= 16 {
        for (pos, &r) in rows.iter().enumerate() {
            if r == target {
                return Some(pos);
            }
            if r > target {
                return None;
            }
        }
        None
    } else {
        rows.binary_search(&target).ok()
    }
}

/// Scatters `(row, col, val)` triplets into an existing `faer` CSC value buffer.
/// Returns `false` if any triplet lies outside the cached sparsity pattern.
fn scatter_triplets_into_faer(csc: &mut SparseColMat<usize, f64>, n: usize, t: &[(u32, u32, f64)]) -> bool {
    let (symbolic, vals) = csc.parts_mut();
    vals.fill(0.0);
    for &(i, j, v) in t {
        let (iu, ju) = (i as usize, j as usize);
        if iu >= n || ju >= n {
            return false;
        }
        let range = symbolic.col_range(ju);
        let rows = &symbolic.row_idx()[range.clone()];
        let Some(pos) = find_row_in_sorted_usize(rows, iu) else {
            return false;
        };
        vals[range.start + pos] += v;
    }
    true
}

impl DirectSolver {
    /// Factorizes the n × n matrix given by `t` (duplicates summed). `spd`: try Cholesky first.
    pub fn factor(n: usize, t: &[(u32, u32, f64)], spd: bool) -> Result<DirectSolver, String> {
        if n == 0 {
            return Ok(DirectSolver { inner: DirectSolverInner::Empty });
        }
        if accel::should_use_native_sparse(n) {
            if spd
                && let Ok((col_ptr, row_idx, val_buf)) = triplets_to_csc(n, t, true)
                && let Ok(factor) = NativeSparseFactor::factor_from_csc_validated(
                    n,
                    &col_ptr,
                    &row_idx,
                    &val_buf,
                    SparseKind::Cholesky,
                )
            {
                return Ok(DirectSolver {
                    inner: DirectSolverInner::Native { factor, col_ptr, row_idx, val_buf, lower_only: true },
                });
            }
            if let Ok((col_ptr, row_idx, val_buf)) = triplets_to_csc(n, t, false)
                && let Ok(factor) = NativeSparseFactor::factor_from_csc_validated(
                    n,
                    &col_ptr,
                    &row_idx,
                    &val_buf,
                    SparseKind::Lu,
                )
            {
                return Ok(DirectSolver {
                    inner: DirectSolverInner::Native { factor, col_ptr, row_idx, val_buf, lower_only: false },
                });
            }
        }
        let trips: Vec<Triplet<usize, usize, f64>> =
            t.iter().map(|&(i, j, v)| Triplet::new(i as usize, j as usize, v)).collect();
        let csc = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &trips)
            .map_err(|e| format!("sparse matrix assembly failed: {e:?}"))?;
        if spd
            && let Ok(sym) = SymbolicLlt::try_new(csc.symbolic(), Side::Lower)
            && let Ok(factor) = Llt::try_new_with_symbolic(sym.clone(), csc.as_ref(), Side::Lower)
        {
            return Ok(DirectSolver { inner: DirectSolverInner::Llt { factor, sym, csc } });
        }
        let sym = SymbolicLu::try_new(csc.symbolic()).map_err(|e| format!("symbolic LU failed: {e:?}"))?;
        let factor = Lu::try_new_with_symbolic(sym.clone(), csc.as_ref())
            .map_err(|e| format!("sparse LU failed (singular matrix?): {e:?}"))?;
        Ok(DirectSolver { inner: DirectSolverInner::Lu { factor, sym, csc } })
    }

    /// Updates numeric values from triplets `t` and refactorizes in place, reusing the cached
    /// CSC pattern and symbolic factorization (`omp_pde_sparse_refactor` on native Accelerate/MKL,
    /// or `Llt`/`Lu::try_new_with_symbolic` on `faer`). Falls back cleanly to a full [`Self::factor`]
    /// if the sparsity pattern changed or numeric refactorization fails.
    pub fn refactor_values(&mut self, n: usize, t: &[(u32, u32, f64)], spd: bool) -> Result<(), String> {
        if n == 0 {
            self.inner = DirectSolverInner::Empty;
            return Ok(());
        }
        let ok = match &mut self.inner {
            DirectSolverInner::Empty => false,
            DirectSolverInner::Native { factor, col_ptr, row_idx, val_buf, lower_only } => {
                if factor.n() == n && (!*lower_only || spd) {
                    val_buf.fill(0.0);
                    let mut all_hit = true;
                    for &(i, j, v) in t {
                        let (iu, ju) = (i as usize, j as usize);
                        if iu >= n || ju >= n {
                            all_hit = false;
                            break;
                        }
                        if *lower_only && iu < ju {
                            continue;
                        }
                        let start = col_ptr[ju] as usize;
                        let end = col_ptr[ju + 1] as usize;
                        if let Some(pos) = find_row_in_sorted_i32(&row_idx[start..end], iu as i32) {
                            val_buf[start + pos] += v;
                        } else {
                            all_hit = false;
                            break;
                        }
                    }
                    all_hit && factor.refactor(val_buf).is_ok()
                } else {
                    false
                }
            }
            DirectSolverInner::Llt { factor, sym, csc } => {
                if spd && csc.nrows() == n && scatter_triplets_into_faer(csc, n, t) {
                    if let Ok(new_fac) = Llt::try_new_with_symbolic(sym.clone(), csc.as_ref(), Side::Lower) {
                        *factor = new_fac;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            DirectSolverInner::Lu { factor, sym, csc } => {
                if csc.nrows() == n && scatter_triplets_into_faer(csc, n, t) {
                    if let Ok(new_fac) = Lu::try_new_with_symbolic(sym.clone(), csc.as_ref()) {
                        *factor = new_fac;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
        };
        if !ok {
            *self = Self::factor(n, t, spd)?;
        }
        Ok(())
    }

    /// Updates the stored CSC value array in place and refactorizes without changing the sparsity
    /// pattern. Returns `Err` if the solver is empty, `vals.len()` does not match the cached CSC
    /// nnz, or numeric refactorization fails.
    pub fn refactor_csc_values(&mut self, vals: &[f64]) -> Result<(), String> {
        match &mut self.inner {
            DirectSolverInner::Empty => Err("DirectSolver::refactor_csc_values: solver is empty".into()),
            DirectSolverInner::Native { factor, val_buf, .. } => {
                if vals.len() != val_buf.len() {
                    return Err(format!(
                        "DirectSolver::refactor_csc_values: vals length {} != nnz {}",
                        vals.len(),
                        val_buf.len()
                    ));
                }
                val_buf.copy_from_slice(vals);
                factor.refactor(val_buf)
            }
            DirectSolverInner::Llt { factor, sym, csc } => {
                if vals.len() != csc.val().len() {
                    return Err(format!(
                        "DirectSolver::refactor_csc_values: vals length {} != nnz {}",
                        vals.len(),
                        csc.val().len()
                    ));
                }
                csc.val_mut().copy_from_slice(vals);
                *factor = Llt::try_new_with_symbolic(sym.clone(), csc.as_ref(), Side::Lower)
                    .map_err(|e| format!("sparse LLT refactor failed: {e:?}"))?;
                Ok(())
            }
            DirectSolverInner::Lu { factor, sym, csc } => {
                if vals.len() != csc.val().len() {
                    return Err(format!(
                        "DirectSolver::refactor_csc_values: vals length {} != nnz {}",
                        vals.len(),
                        csc.val().len()
                    ));
                }
                csc.val_mut().copy_from_slice(vals);
                *factor = Lu::try_new_with_symbolic(sym.clone(), csc.as_ref())
                    .map_err(|e| format!("sparse LU refactor failed: {e:?}"))?;
                Ok(())
            }
        }
    }

    pub fn is_cholesky(&self) -> bool {
        match &self.inner {
            DirectSolverInner::Llt { .. } => true,
            DirectSolverInner::Native { factor, .. } => factor.is_cholesky(),
            _ => false,
        }
    }

    /// Short label identifying the active sparse direct backend and factorization kind.
    pub fn backend_label(&self) -> &'static str {
        match &self.inner {
            DirectSolverInner::Empty => "empty",
            DirectSolverInner::Llt { .. } => "faer llt",
            DirectSolverInner::Lu { .. } => "faer lu",
            DirectSolverInner::Native { factor, .. } => factor.label(),
        }
    }

    /// Solves for one right-hand side.
    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = b.len();
        if n == 0 {
            return vec![];
        }
        match &self.inner {
            DirectSolverInner::Empty => b.to_vec(),
            DirectSolverInner::Native { factor, .. } => factor.solve(b).unwrap_or_else(|_| vec![f64::NAN; n]),
            DirectSolverInner::Llt { factor, .. } => {
                let mut x = b.to_vec();
                factor.solve_in_place(MatMut::from_column_major_slice_mut(&mut x, n, 1));
                x
            }
            DirectSolverInner::Lu { factor, .. } => {
                let mut x = b.to_vec();
                factor.solve_in_place(MatMut::from_column_major_slice_mut(&mut x, n, 1));
                x
            }
        }
    }

    /// Solves for the columns of `b`.
    pub fn solve_mat(&self, b: &Mat<f64>) -> Mat<f64> {
        match &self.inner {
            DirectSolverInner::Empty => b.clone(),
            DirectSolverInner::Llt { factor, .. } => Solve::solve(factor, b),
            DirectSolverInner::Lu { factor, .. } => Solve::solve(factor, b),
            DirectSolverInner::Native { factor, .. } => factor
                .solve_mat(b)
                .unwrap_or_else(|_| Mat::<f64>::from_fn(b.nrows(), b.ncols(), |_, _| f64::NAN)),
        }
    }
}

/// Partition of the DOFs into free and fixed ones.
#[derive(Clone, Debug)]
pub struct Reduction {
    /// global index of every free DOF
    pub free: Vec<u32>,
    /// reduced index of every global DOF (`u32::MAX` for fixed DOFs)
    pub map: Vec<u32>,
}

impl Reduction {
    pub fn new(fixed: &[bool]) -> Reduction {
        let mut map = vec![u32::MAX; fixed.len()];
        let mut free = Vec::new();
        for (i, &f) in fixed.iter().enumerate() {
            if !f {
                map[i] = free.len() as u32;
                free.push(i as u32);
            }
        }
        Reduction { free, map }
    }
    pub fn n_free(&self) -> usize {
        self.free.len()
    }
    /// Free-free block of a global matrix.
    pub fn restrict(&self, t: &[(u32, u32, f64)]) -> Vec<(u32, u32, f64)> {
        t.iter()
            .filter_map(|&(i, j, v)| {
                let (a, b) = (self.map[i as usize], self.map[j as usize]);
                (a != u32::MAX && b != u32::MAX).then_some((a, b, v))
            })
            .collect()
    }
    /// rhs_free − A_fd·u_fixed for a global vector `u` holding the fixed values.
    pub fn lifted_rhs(&self, t: &[(u32, u32, f64)], rhs: &[f64], u: &[f64]) -> Vec<f64> {
        let mut r: Vec<f64> = self.free.iter().map(|&g| rhs[g as usize]).collect();
        for &(i, j, v) in t {
            let a = self.map[i as usize];
            if a != u32::MAX && self.map[j as usize] == u32::MAX {
                r[a as usize] -= v * u[j as usize];
            }
        }
        r
    }
    /// Writes reduced values into a global vector.
    pub fn scatter(&self, xr: &[f64], u: &mut [f64]) {
        for (k, &g) in self.free.iter().enumerate() {
            u[g as usize] = xr[k];
        }
    }
    pub fn gather(&self, u: &[f64]) -> Vec<f64> {
        self.free.iter().map(|&g| u[g as usize]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csr_sums_duplicates_and_multiplies() {
        let a = Csr::from_triplets(2, &[(0, 0, 1.0), (0, 1, 2.0), (0, 0, 1.0), (1, 1, 3.0)]);
        assert_eq!(a.mul(&[1.0, 1.0]), vec![4.0, 3.0]);
        assert_eq!(a.diag(), vec![2.0, 3.0]);
    }

    #[test]
    fn spd_and_indefinite_solves() {
        let t = [(0, 0, 4.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 3.0)];
        let s = DirectSolver::factor(2, &t, true).unwrap();
        assert!(s.is_cholesky());
        let x = s.solve(&[1.0, 2.0]);
        assert!((4.0 * x[0] + x[1] - 1.0).abs() < 1e-14 && (x[0] + 3.0 * x[1] - 2.0).abs() < 1e-14);
        let t = [(0, 0, 1.0), (0, 1, 2.0), (1, 0, 2.0), (1, 1, 1.0)];
        let s = DirectSolver::factor(2, &t, true).unwrap();
        assert!(!s.is_cholesky());
        let x = s.solve(&[3.0, 3.0]);
        assert!((x[0] - 1.0).abs() < 1e-14 && (x[1] - 1.0).abs() < 1e-14);
    }

    #[test]
    fn refactor_values_reuses_pattern_and_falls_back_on_fill() {
        let n = 64usize;
        let make_tridiag = |d: f64, off: f64| -> Vec<(u32, u32, f64)> {
            let mut t = Vec::with_capacity(3 * n);
            for i in 0..n {
                t.push((i as u32, i as u32, d));
                if i + 1 < n {
                    t.push((i as u32, (i + 1) as u32, off));
                    t.push(((i + 1) as u32, i as u32, off));
                }
            }
            t
        };
        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.21).cos() + 1.0).collect();
        let t0 = make_tridiag(4.0, -1.0);
        let mut solver = DirectSolver::factor(n, &t0, true).unwrap();
        for &(d, off) in &[(5.5, -1.2), (8.0, -0.75), (3.2, -0.4)] {
            let tk = make_tridiag(d, off);
            solver.refactor_values(n, &tk, true).unwrap();
            let b = Csr::from_triplets(n, &tk).mul(&x_true);
            let x = solver.solve(&b);
            let err = x.iter().zip(&x_true).map(|(p, q)| (p - q).abs()).fold(0.0f64, f64::max);
            assert!(err < 1e-12, "refactor_values error {err:e}");
        }
        // Adding a new off-pattern entry must cleanly fall back to full factor
        let mut t_fill = make_tridiag(4.5, -0.8);
        t_fill.push((0, (n - 1) as u32, -0.25));
        t_fill.push(((n - 1) as u32, 0, -0.25));
        solver.refactor_values(n, &t_fill, true).unwrap();
        let b_fill = Csr::from_triplets(n, &t_fill).mul(&x_true);
        let x_fill = solver.solve(&b_fill);
        let err_fill = x_fill.iter().zip(&x_true).map(|(p, q)| (p - q).abs()).fold(0.0f64, f64::max);
        assert!(err_fill < 1e-12, "pattern-change fallback error {err_fill:e}");
    }
}

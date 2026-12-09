//! Sparse direct solves (faer sparse Cholesky, LU fallback), a minimal CSR matrix for products, and
//! the elimination of fixed (Dirichlet) DOFs.
//!
//! The Krylov / AMG solvers of `pde::krylov` / `pde::amg` are the intended replacement for large 3D
//! systems (10⁵–10⁶ DOFs): [`DirectSolver`] is the single place to swap them in (factor → setup of the
//! preconditioner, `solve` → preconditioned CG for SPD systems, GMRES / BiCGStab otherwise).

use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Llt, Lu, SymbolicLlt, SymbolicLu};
use faer::sparse::{SparseColMat, Triplet};
use faer::{Mat, Side};

use super::accel::{self, NativeSparseFactor, SparseKind};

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
pub enum DirectSolver {
    Empty,
    Llt(Llt<usize, f64>),
    Lu(Lu<usize, f64>),
    Native(NativeSparseFactor),
}

impl DirectSolver {
    /// Factorizes the n × n matrix given by `t` (duplicates summed). `spd`: try Cholesky first.
    pub fn factor(n: usize, t: &[(u32, u32, f64)], spd: bool) -> Result<DirectSolver, String> {
        if n == 0 {
            return Ok(DirectSolver::Empty);
        }
        if accel::should_use_native_sparse(n) {
            if spd && let Ok(nf) = NativeSparseFactor::factor_from_triplets(n, t, SparseKind::Cholesky) {
                return Ok(DirectSolver::Native(nf));
            }
            if let Ok(nf) = NativeSparseFactor::factor_from_triplets(n, t, SparseKind::Lu) {
                return Ok(DirectSolver::Native(nf));
            }
        }
        let trips: Vec<Triplet<usize, usize, f64>> = t.iter().map(|&(i, j, v)| Triplet::new(i as usize, j as usize, v)).collect();
        let mat = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &trips).map_err(|e| format!("sparse matrix assembly failed: {e:?}"))?;
        if spd
            && let Ok(sym) = SymbolicLlt::try_new(mat.symbolic(), Side::Lower)
            && let Ok(llt) = Llt::try_new_with_symbolic(sym, mat.as_ref(), Side::Lower)
        {
            return Ok(DirectSolver::Llt(llt));
        }
        let sym = SymbolicLu::try_new(mat.symbolic()).map_err(|e| format!("symbolic LU failed: {e:?}"))?;
        let lu = Lu::try_new_with_symbolic(sym, mat.as_ref()).map_err(|e| format!("sparse LU failed (singular matrix?): {e:?}"))?;
        Ok(DirectSolver::Lu(lu))
    }

    pub fn is_cholesky(&self) -> bool {
        match self {
            DirectSolver::Llt(_) => true,
            DirectSolver::Native(nf) => nf.is_cholesky(),
            _ => false,
        }
    }

    /// Short label identifying the active sparse direct backend and factorization kind.
    pub fn backend_label(&self) -> &'static str {
        match self {
            DirectSolver::Empty => "empty",
            DirectSolver::Llt(_) => "faer llt",
            DirectSolver::Lu(_) => "faer lu",
            DirectSolver::Native(nf) => nf.label(),
        }
    }

    /// Solves for one right-hand side.
    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = b.len();
        if n == 0 {
            return vec![];
        }
        if let DirectSolver::Native(nf) = self {
            return nf.solve(b).unwrap_or_else(|_| vec![f64::NAN; n]);
        }
        let bm = Mat::<f64>::from_fn(n, 1, |i, _| b[i]);
        let x = self.solve_mat(&bm);
        (0..n).map(|i| x[(i, 0)]).collect()
    }

    /// Solves for the columns of `b`.
    pub fn solve_mat(&self, b: &Mat<f64>) -> Mat<f64> {
        match self {
            DirectSolver::Empty => b.clone(),
            DirectSolver::Llt(f) => Solve::solve(f, b),
            DirectSolver::Lu(f) => Solve::solve(f, b),
            DirectSolver::Native(nf) => nf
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
}

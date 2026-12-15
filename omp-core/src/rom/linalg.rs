//! Small dense linear algebra for reduced-order models and data assimilation.
//!
//! Reduced operators, ensemble-space matrices and filter covariances are small (tens to a few
//! hundred rows), so a row-major [`DMat`] with Cholesky / LU / Jacobi-free routines is enough
//! and keeps the inner loops allocation-light. The two decompositions that are hard to write
//! robustly (thin SVD of tall snapshot matrices, nonsymmetric eigenproblems for DMD) and the
//! symmetric eigenproblem go through `faer`.

use faer::{Mat, Side};
use num_complex::Complex;
use serde::{Deserialize, Serialize};

/// Complex double.
pub type C64 = Complex<f64>;

/// Dense row-major matrix of `f64`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DMat {
    pub rows: usize,
    pub cols: usize,
    /// row-major entries, `data[i * cols + j]`
    pub data: Vec<f64>,
}

impl DMat {
    pub fn zeros(rows: usize, cols: usize) -> DMat {
        DMat { rows, cols, data: vec![0.0; rows * cols] }
    }

    pub fn identity(n: usize) -> DMat {
        let mut m = DMat::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    /// From rows of equal length (an empty slice gives a 0 × 0 matrix).
    pub fn from_rows(rows: &[Vec<f64>]) -> Result<DMat, String> {
        let r = rows.len();
        let c = rows.first().map(|x| x.len()).unwrap_or(0);
        let mut data = Vec::with_capacity(r * c);
        for (i, row) in rows.iter().enumerate() {
            if row.len() != c {
                return Err(format!("row {i} has {} entries, expected {c}", row.len()));
            }
            data.extend_from_slice(row);
        }
        Ok(DMat { rows: r, cols: c, data })
    }

    /// From a function of (row, column).
    pub fn from_fn(rows: usize, cols: usize, f: impl Fn(usize, usize) -> f64) -> DMat {
        let mut data = Vec::with_capacity(rows * cols);
        for i in 0..rows {
            for j in 0..cols {
                data.push(f(i, j));
            }
        }
        DMat { rows, cols, data }
    }

    /// Diagonal matrix.
    pub fn diag(d: &[f64]) -> DMat {
        let n = d.len();
        let mut m = DMat::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = d[i];
        }
        m
    }

    #[inline]
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.cols + j]
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.data[i * self.cols + j] = v;
    }

    #[inline]
    pub fn add_at(&mut self, i: usize, j: usize, v: f64) {
        self.data[i * self.cols + j] += v;
    }

    pub fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    pub fn col(&self, j: usize) -> Vec<f64> {
        (0..self.rows).map(|i| self.at(i, j)).collect()
    }

    pub fn to_rows(&self) -> Vec<Vec<f64>> {
        (0..self.rows).map(|i| self.row(i).to_vec()).collect()
    }

    pub fn transpose(&self) -> DMat {
        let mut t = DMat::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                t.data[j * self.rows + i] = self.data[i * self.cols + j];
            }
        }
        t
    }

    /// `self · b`.
    pub fn matmul(&self, b: &DMat) -> DMat {
        assert_eq!(self.cols, b.rows, "matmul: inner dimensions differ");
        let mut c = DMat::zeros(self.rows, b.cols);
        for i in 0..self.rows {
            let ci = &mut c.data[i * b.cols..(i + 1) * b.cols];
            for k in 0..self.cols {
                let a = self.data[i * self.cols + k];
                if a == 0.0 {
                    continue;
                }
                let bk = &b.data[k * b.cols..(k + 1) * b.cols];
                for (cv, bv) in ci.iter_mut().zip(bk) {
                    *cv += a * bv;
                }
            }
        }
        c
    }

    /// `self · bᵀ`.
    pub fn matmul_t(&self, b: &DMat) -> DMat {
        assert_eq!(self.cols, b.cols, "matmul_t: inner dimensions differ");
        let mut c = DMat::zeros(self.rows, b.rows);
        for i in 0..self.rows {
            let ai = self.row(i);
            for j in 0..b.rows {
                c.data[i * b.rows + j] = dot(ai, b.row(j));
            }
        }
        c
    }

    /// `selfᵀ · b`.
    pub fn t_matmul(&self, b: &DMat) -> DMat {
        assert_eq!(self.rows, b.rows, "t_matmul: inner dimensions differ");
        let mut c = DMat::zeros(self.cols, b.cols);
        for k in 0..self.rows {
            let ak = self.row(k);
            let bk = b.row(k);
            for i in 0..self.cols {
                let a = ak[i];
                if a == 0.0 {
                    continue;
                }
                let ci = &mut c.data[i * b.cols..(i + 1) * b.cols];
                for (cv, bv) in ci.iter_mut().zip(bk) {
                    *cv += a * bv;
                }
            }
        }
        c
    }

    /// `y = self · x`.
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.rows];
        self.matvec_into(x, &mut y);
        y
    }

    /// `y = self · x` into a preallocated slice.
    pub fn matvec_into(&self, x: &[f64], y: &mut [f64]) {
        for (i, yi) in y.iter_mut().enumerate().take(self.rows) {
            *yi = dot(self.row(i), x);
        }
    }

    /// `y += self · x`.
    pub fn matvec_add(&self, x: &[f64], y: &mut [f64]) {
        for (i, yi) in y.iter_mut().enumerate().take(self.rows) {
            *yi += dot(self.row(i), x);
        }
    }

    /// `y = selfᵀ · x`.
    pub fn t_matvec(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.cols];
        for i in 0..self.rows {
            let xi = x[i];
            if xi == 0.0 {
                continue;
            }
            for (yj, a) in y.iter_mut().zip(self.row(i)) {
                *yj += a * xi;
            }
        }
        y
    }

    pub fn add(&self, b: &DMat) -> DMat {
        assert_eq!((self.rows, self.cols), (b.rows, b.cols));
        DMat { rows: self.rows, cols: self.cols, data: self.data.iter().zip(&b.data).map(|(x, y)| x + y).collect() }
    }

    pub fn sub(&self, b: &DMat) -> DMat {
        assert_eq!((self.rows, self.cols), (b.rows, b.cols));
        DMat { rows: self.rows, cols: self.cols, data: self.data.iter().zip(&b.data).map(|(x, y)| x - y).collect() }
    }

    pub fn scale(&self, s: f64) -> DMat {
        DMat { rows: self.rows, cols: self.cols, data: self.data.iter().map(|x| x * s).collect() }
    }

    /// `(self + selfᵀ) / 2` (square matrices).
    pub fn symmetrized(&self) -> DMat {
        let n = self.rows;
        DMat::from_fn(n, n, |i, j| 0.5 * (self.at(i, j) + self.at(j, i)))
    }

    /// Largest absolute entry.
    pub fn max_abs(&self) -> f64 {
        self.data.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    /// Frobenius norm.
    pub fn norm_fro(&self) -> f64 {
        self.data.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    pub fn to_faer(&self) -> Mat<f64> {
        Mat::<f64>::from_fn(self.rows, self.cols, |i, j| self.at(i, j))
    }
}

#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for (x, y) in a.iter().zip(b) {
        s += x * y;
    }
    s
}

/// Lower Cholesky factor `L` of a symmetric positive definite matrix (`A = L Lᵀ`).
/// A matrix that is only semidefinite gets a relative jitter of up to `1e-10 · max diag` before
/// the factorization is given up.
pub fn cholesky(a: &DMat) -> Result<DMat, String> {
    let n = a.rows;
    if a.cols != n {
        return Err(format!("cholesky: matrix is {}×{}, not square", a.rows, a.cols));
    }
    let dmax = (0..n).map(|i| a.at(i, i).abs()).fold(0.0_f64, f64::max).max(1e-300);
    for &jit in &[0.0, 1e-14, 1e-12, 1e-10] {
        if let Some(l) = cholesky_try(a, jit * dmax) {
            return Ok(l);
        }
    }
    Err("cholesky: matrix is not positive definite".into())
}

fn cholesky_try(a: &DMat, jitter: f64) -> Option<DMat> {
    let n = a.rows;
    let mut l = DMat::zeros(n, n);
    for j in 0..n {
        let mut d = a.at(j, j) + jitter;
        for k in 0..j {
            d -= l.at(j, k) * l.at(j, k);
        }
        if !(d > 0.0) || !d.is_finite() {
            return None;
        }
        let dj = d.sqrt();
        l.set(j, j, dj);
        for i in j + 1..n {
            let mut s = 0.5 * (a.at(i, j) + a.at(j, i));
            for k in 0..j {
                s -= l.at(i, k) * l.at(j, k);
            }
            l.set(i, j, s / dj);
        }
    }
    Some(l)
}

/// Solves `L Lᵀ x = b` in place given the Cholesky factor `L`.
pub fn chol_solve_in_place(l: &DMat, b: &mut [f64]) {
    let n = l.rows;
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l.at(i, k) * b[k];
        }
        b[i] = s / l.at(i, i);
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= l.at(k, i) * b[k];
        }
        b[i] = s / l.at(i, i);
    }
}

/// Solves `L Lᵀ X = B` for every column of `B`.
pub fn chol_solve_mat(l: &DMat, b: &DMat) -> DMat {
    let mut x = DMat::zeros(b.rows, b.cols);
    let mut col = vec![0.0; b.rows];
    for j in 0..b.cols {
        for i in 0..b.rows {
            col[i] = b.at(i, j);
        }
        chol_solve_in_place(l, &mut col);
        for i in 0..b.rows {
            x.set(i, j, col[i]);
        }
    }
    x
}

/// LU factorization with partial pivoting of a square matrix.
#[derive(Clone, Debug)]
pub struct Lu {
    lu: DMat,
    piv: Vec<usize>,
}

impl Lu {
    pub fn new(a: &DMat) -> Result<Lu, String> {
        let n = a.rows;
        if a.cols != n {
            return Err(format!("LU: matrix is {}×{}, not square", a.rows, a.cols));
        }
        let mut lu = a.clone();
        let mut piv: Vec<usize> = (0..n).collect();
        let scale = a.max_abs().max(1e-300);
        for k in 0..n {
            let mut p = k;
            let mut best = lu.at(k, k).abs();
            for i in k + 1..n {
                let v = lu.at(i, k).abs();
                if v > best {
                    best = v;
                    p = i;
                }
            }
            if best <= 1e-300 || best < 1e-15 * scale {
                return Err("LU: matrix is singular".into());
            }
            if p != k {
                for j in 0..n {
                    lu.data.swap(k * n + j, p * n + j);
                }
                piv.swap(k, p);
            }
            let d = lu.at(k, k);
            for i in k + 1..n {
                let f = lu.at(i, k) / d;
                lu.set(i, k, f);
                if f != 0.0 {
                    for j in k + 1..n {
                        let v = lu.at(k, j);
                        lu.add_at(i, j, -f * v);
                    }
                }
            }
        }
        Ok(Lu { lu, piv })
    }

    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.lu.rows;
        let mut x: Vec<f64> = (0..n).map(|i| b[self.piv[i]]).collect();
        for i in 0..n {
            let mut s = x[i];
            for k in 0..i {
                s -= self.lu.at(i, k) * x[k];
            }
            x[i] = s;
        }
        for i in (0..n).rev() {
            let mut s = x[i];
            for k in i + 1..n {
                s -= self.lu.at(i, k) * x[k];
            }
            x[i] = s / self.lu.at(i, i);
        }
        x
    }

    pub fn inverse(&self) -> DMat {
        let n = self.lu.rows;
        let mut inv = DMat::zeros(n, n);
        let mut e = vec![0.0; n];
        for j in 0..n {
            e.iter_mut().for_each(|v| *v = 0.0);
            e[j] = 1.0;
            let x = self.solve(&e);
            for i in 0..n {
                inv.set(i, j, x[i]);
            }
        }
        inv
    }
}

/// Inverse of a square matrix (LU with partial pivoting).
pub fn inverse(a: &DMat) -> Result<DMat, String> {
    Ok(Lu::new(a)?.inverse())
}

/// Symmetric eigendecomposition `A = V diag(λ) Vᵀ`, eigenvalues ascending, eigenvectors in the
/// columns of `V`.
pub fn sym_eig(a: &DMat) -> Result<(Vec<f64>, DMat), String> {
    let n = a.rows;
    if n == 0 {
        return Ok((vec![], DMat::zeros(0, 0)));
    }
    let m = Mat::<f64>::from_fn(n, n, |i, j| 0.5 * (a.at(i, j) + a.at(j, i)));
    let evd = m.self_adjoint_eigen(Side::Lower).map_err(|e| format!("symmetric eigensolver failed: {e:?}"))?;
    let s = evd.S().column_vector();
    let u = evd.U();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&i, &j| s[i].partial_cmp(&s[j]).unwrap_or(std::cmp::Ordering::Equal));
    let vals: Vec<f64> = idx.iter().map(|&i| s[i]).collect();
    let mut v = DMat::zeros(n, n);
    for (c, &i) in idx.iter().enumerate() {
        for r in 0..n {
            v.set(r, c, u[(r, i)]);
        }
    }
    Ok((vals, v))
}

/// Symmetric square root `A^{1/2} = V diag(√max(λ, 0)) Vᵀ` of a symmetric positive semidefinite matrix.
pub fn sym_sqrt(a: &DMat) -> Result<DMat, String> {
    let (lam, v) = sym_eig(a)?;
    let n = lam.len();
    let mut out = DMat::zeros(n, n);
    for k in 0..n {
        let s = lam[k].max(0.0).sqrt();
        if s == 0.0 {
            continue;
        }
        for i in 0..n {
            let vik = v.at(i, k) * s;
            for j in 0..n {
                out.add_at(i, j, vik * v.at(j, k));
            }
        }
    }
    Ok(out)
}

/// Thin SVD `X = U Σ Vᵀ` of an `n × m` matrix given column by column (`cols[j]` is column `j`, length
/// `n`). Returns `(U as n × k column list, σ (k, descending), V as m × k row-major)` with `k = min(n, m)`.
pub fn thin_svd_cols(cols: &[Vec<f64>]) -> Result<(Vec<Vec<f64>>, Vec<f64>, DMat), String> {
    let m = cols.len();
    if m == 0 {
        return Err("thin SVD of an empty snapshot set".into());
    }
    let n = cols[0].len();
    if cols.iter().any(|c| c.len() != n) {
        return Err("thin SVD: snapshots of different length".into());
    }
    let x = Mat::<f64>::from_fn(n, m, |i, j| cols[j][i]);
    let svd = x.thin_svd().map_err(|e| format!("thin SVD failed: {e:?}"))?;
    let k = n.min(m);
    let s = svd.S().column_vector();
    let u = svd.U();
    let v = svd.V();
    let sig: Vec<f64> = (0..k).map(|i| s[i]).collect();
    let ucols: Vec<Vec<f64>> = (0..k).map(|c| (0..n).map(|r| u[(r, c)]).collect()).collect();
    let vm = DMat::from_fn(m, k, |r, c| v[(r, c)]);
    Ok((ucols, sig, vm))
}

/// Eigenvalues and right eigenvectors (columns) of a real nonsymmetric square matrix.
pub fn eig_nonsym(a: &DMat) -> Result<(Vec<C64>, Vec<Vec<C64>>), String> {
    let n = a.rows;
    if n == 0 {
        return Ok((vec![], vec![]));
    }
    let m = a.to_faer();
    let evd = m.eigen().map_err(|e| format!("eigensolver failed: {e:?}"))?;
    let s = evd.S().column_vector();
    let u = evd.U();
    let vals: Vec<C64> = (0..n).map(|i| C64::new(s[i].re, s[i].im)).collect();
    let vecs: Vec<Vec<C64>> = (0..n).map(|c| (0..n).map(|r| C64::new(u[(r, c)].re, u[(r, c)].im)).collect()).collect();
    Ok((vals, vecs))
}

/// Solves the complex square system `A x = b` (Gaussian elimination, partial pivoting).
pub fn solve_complex(a: &[Vec<C64>], b: &[C64]) -> Result<Vec<C64>, String> {
    let n = b.len();
    let mut m: Vec<Vec<C64>> = a.to_vec();
    let mut x = b.to_vec();
    let scale = m.iter().flat_map(|r| r.iter()).fold(0.0_f64, |s, v| s.max(v.norm())).max(1e-300);
    for k in 0..n {
        let mut p = k;
        let mut best = m[k][k].norm();
        for (i, row) in m.iter().enumerate().skip(k + 1) {
            if row[k].norm() > best {
                best = row[k].norm();
                p = i;
            }
        }
        if best < 1e-15 * scale {
            return Err("complex system is singular".into());
        }
        m.swap(k, p);
        x.swap(k, p);
        let d = m[k][k];
        for i in k + 1..n {
            let f = m[i][k] / d;
            if f.norm() == 0.0 {
                continue;
            }
            for j in k..n {
                let v = m[k][j];
                m[i][j] -= f * v;
            }
            let xv = x[k];
            x[i] -= f * xv;
        }
    }
    for i in (0..n).rev() {
        let mut s = x[i];
        for j in i + 1..n {
            s -= m[i][j] * x[j];
        }
        x[i] = s / m[i][i];
    }
    Ok(x)
}

/// Regularized least squares `min ‖D O − R‖² + ‖Γ O‖²` with diagonal `Γ² = diag(reg)`, solved by
/// the normal equations `(Dᵀ D + diag(reg)) O = Dᵀ R`. `d` is `k × q`, `r` is `k × n`, returns `q × n`.
/// The data matrix columns are scaled to unit norm before the solve (and the regularization with
/// them), which keeps the normal equations well conditioned for mixed linear / quadratic terms.
pub fn tikhonov_lstsq(d: &DMat, r: &DMat, reg: &[f64]) -> Result<DMat, String> {
    let q = d.cols;
    if reg.len() != q {
        return Err(format!("regularization has {} entries, expected {q}", reg.len()));
    }
    if d.rows != r.rows {
        return Err(format!("data matrix has {} rows, right-hand side {}", d.rows, r.rows));
    }
    let mut norms = vec![0.0_f64; q];
    for i in 0..d.rows {
        for (j, nj) in norms.iter_mut().enumerate() {
            let v = d.at(i, j);
            *nj += v * v;
        }
    }
    let norms: Vec<f64> = norms.iter().map(|v| if *v > 0.0 { v.sqrt() } else { 1.0 }).collect();
    let ds = DMat::from_fn(d.rows, q, |i, j| d.at(i, j) / norms[j]);
    let mut g = ds.t_matmul(&ds);
    for j in 0..q {
        // reg_j acts on the unscaled operator entry o_j = o_j' / norm_j
        g.add_at(j, j, reg[j] / (norms[j] * norms[j]));
    }
    let rhs = ds.t_matmul(r);
    let l = cholesky(&g)?;
    let o_scaled = chol_solve_mat(&l, &rhs);
    Ok(DMat::from_fn(q, r.cols, |i, j| o_scaled.at(i, j) / norms[i]))
}

/// Round-off ridge for [`tikhonov_lstsq`] on data that may be exactly rank deficient: `1e-13 ‖d_j‖²` for column
/// `j`, which is the same relative weight `1e-13` for every column once the columns are scaled to unit norm. A
/// ridge relative to the mean column energy instead would weigh the small-norm columns (the weakly excited
/// states) by orders of magnitude more and bias exactly recoverable operators by up to 1e-7.
pub fn roundoff_ridge(d: &DMat) -> Vec<f64> {
    let mut e = vec![0.0_f64; d.cols];
    for i in 0..d.rows {
        for (j, ej) in e.iter_mut().enumerate() {
            let v = d.at(i, j);
            *ej += v * v;
        }
    }
    // a zero column is left unscaled by `tikhonov_lstsq`: a plain 1e-13 keeps its normal equations solvable
    e.iter().map(|v| 1e-13 * if *v > 0.0 { *v } else { 1.0 }).collect()
}

/// Matrix exponential (scaling and squaring with a degree-18 Taylor polynomial); accurate to round-off
/// for the moderately sized, moderately scaled matrices of reduced models.
pub fn expm(a: &DMat) -> DMat {
    let n = a.rows;
    let norm1 = (0..n).map(|j| (0..n).map(|i| a.at(i, j).abs()).sum::<f64>()).fold(0.0_f64, f64::max);
    let s = if norm1 > 0.5 { (norm1 / 0.5).log2().ceil() as i32 } else { 0 };
    let as_ = a.scale(0.5_f64.powi(s));
    let mut e = DMat::identity(n);
    let mut term = DMat::identity(n);
    for k in 1..=18 {
        term = term.matmul(&as_).scale(1.0 / k as f64);
        e = e.add(&term);
    }
    for _ in 0..s {
        e = e.matmul(&e);
    }
    e
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_and_lu_solve() {
        let a = DMat::from_rows(&[vec![4.0, 1.0, 0.5], vec![1.0, 3.0, 0.2], vec![0.5, 0.2, 2.0]]).unwrap();
        let b = vec![1.0, 2.0, 3.0];
        let l = cholesky(&a).unwrap();
        let mut x = b.clone();
        chol_solve_in_place(&l, &mut x);
        let r = a.matvec(&x);
        for i in 0..3 {
            assert!((r[i] - b[i]).abs() < 1e-12);
        }
        let x2 = Lu::new(&a).unwrap().solve(&b);
        for i in 0..3 {
            assert!((x2[i] - x[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn expm_of_rotation_generator() {
        let w = 2.0_f64;
        let a = DMat::from_rows(&[vec![0.0, -w], vec![w, 0.0]]).unwrap();
        let e = expm(&a);
        assert!((e.at(0, 0) - w.cos()).abs() < 1e-12);
        assert!((e.at(1, 0) - w.sin()).abs() < 1e-12);
    }
}

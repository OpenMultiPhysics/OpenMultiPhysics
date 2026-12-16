//! Algebraic preconditioners for the Krylov solvers in [`super::krylov`]:
//!
//! * [`Jacobi`]: `M = D` (parallel).
//! * [`Ssor`]: symmetric successive over-relaxation
//!   `M = ω/(2−ω) (D/ω + L) (D/ω)^{-1} (D/ω + U)` (Saad 2003, eq. 4.18 and §10.2); symmetric when `A` is, so usable
//!   with CG for `0 < ω < 2`. `ω = 1` is symmetric Gauss–Seidel.
//! * [`Ilu`]: incomplete LU with level-of-fill `k`, ILU(k) (Saad 2003, §10.3.3, Alg. 10.4 numeric IKJ factorization
//!   on the pattern from the level-of-fill rule `lev_ij = min(lev_ij, lev_ik + lev_kj + 1)`, entries with
//!   `lev_ij <= k` kept). `k = 0` is ILU(0) on the pattern of `A`.

use rayon::prelude::*;

use super::krylov::Preconditioner;
use super::sparse::{CsrMatrix, Scalar, VEC_CHUNK};

// =====================================================================================================================
// Jacobi
// =====================================================================================================================

/// Diagonal (Jacobi) preconditioner `z_i = r_i / a_ii`.
#[derive(Clone, Debug)]
pub struct Jacobi<T> {
    inv_diag: Vec<T>,
}

impl<T: Scalar> Jacobi<T> {
    /// Fails when a diagonal entry is zero or not finite.
    pub fn new(a: &CsrMatrix<T>) -> Result<Self, String> {
        let d = a.diagonal();
        let mut inv = Vec::with_capacity(d.len());
        for (i, v) in d.into_iter().enumerate() {
            if v.abs() == 0.0 || !v.is_finite() {
                return Err(format!("Jacobi: zero or non-finite diagonal entry in row {i}"));
            }
            inv.push(T::one() / v);
        }
        Ok(Self { inv_diag: inv })
    }
}

impl<T: Scalar> Preconditioner<T> for Jacobi<T> {
    fn apply(&self, r: &[T], z: &mut [T]) {
        if z.len() < 2 * VEC_CHUNK {
            for ((zi, ri), di) in z.iter_mut().zip(r).zip(&self.inv_diag) {
                *zi = *ri * *di;
            }
        } else {
            z.par_chunks_mut(VEC_CHUNK).zip(r.par_chunks(VEC_CHUNK)).zip(self.inv_diag.par_chunks(VEC_CHUNK)).for_each(
                |((zc, rc), dc)| {
                    for ((zi, ri), di) in zc.iter_mut().zip(rc).zip(dc) {
                        *zi = *ri * *di;
                    }
                },
            );
        }
    }
    fn name(&self) -> String {
        "jacobi".into()
    }
}

// =====================================================================================================================
// SSOR
// =====================================================================================================================

/// Symmetric SOR preconditioner (one forward and one backward sweep). Keeps a copy of `A`.
#[derive(Clone, Debug)]
pub struct Ssor<T> {
    a: CsrMatrix<T>,
    diag_pos: Vec<usize>,
    omega: f64,
}

impl<T: Scalar> Ssor<T> {
    /// `omega` in (0, 2); every row needs a non-zero stored diagonal.
    pub fn new(a: &CsrMatrix<T>, omega: f64) -> Result<Self, String> {
        if !(omega > 0.0 && omega < 2.0) {
            return Err(format!("SSOR: omega = {omega} outside (0, 2)"));
        }
        let diag_pos = diagonal_positions(a)?;
        Ok(Self { a: a.clone(), diag_pos, omega })
    }
}

/// Position of the diagonal entry of every row (error when missing or zero).
pub(crate) fn diagonal_positions<T: Scalar>(a: &CsrMatrix<T>) -> Result<Vec<usize>, String> {
    if a.nrows() != a.ncols() {
        return Err("matrix must be square".into());
    }
    let rp = a.row_ptr();
    let ci = a.col_idx();
    let v = a.values();
    (0..a.nrows())
        .map(|i| {
            let s = rp[i];
            match ci[s..rp[i + 1]].binary_search(&i) {
                Ok(p) if v[s + p].abs() > 0.0 && v[s + p].is_finite() => Ok(s + p),
                _ => Err(format!("zero or missing diagonal entry in row {i}")),
            }
        })
        .collect()
}

impl<T: Scalar> Preconditioner<T> for Ssor<T> {
    fn apply(&self, r: &[T], z: &mut [T]) {
        let n = r.len();
        let rp = self.a.row_ptr();
        let ci = self.a.col_idx();
        let v = self.a.values();
        let w = self.omega;
        // forward: (D/ω + L) u = r, stored in z
        for i in 0..n {
            let mut s = r[i];
            for k in rp[i]..self.diag_pos[i] {
                s -= v[k] * z[ci[k]];
            }
            z[i] = s.scale(w) / v[self.diag_pos[i]];
        }
        // (D/ω) u
        for i in 0..n {
            z[i] = (z[i] * v[self.diag_pos[i]]).scale(1.0 / w);
        }
        // backward: (D/ω + U) z = (D/ω) u, then scale by (2 − ω)/ω
        for i in (0..n).rev() {
            let mut s = z[i];
            for k in self.diag_pos[i] + 1..rp[i + 1] {
                s -= v[k] * z[ci[k]];
            }
            z[i] = s.scale(w) / v[self.diag_pos[i]];
        }
        let f = (2.0 - w) / w;
        for zi in z.iter_mut() {
            *zi = zi.scale(f);
        }
    }
    fn name(&self) -> String {
        format!("ssor({:.2})", self.omega)
    }
}

// =====================================================================================================================
// ILU(k)
// =====================================================================================================================

/// Incomplete LU factorization with level-of-fill `k`: `A ≈ L U`, `L` unit lower triangular, both stored in one CSR
/// pattern (strict lower part = `L`, diagonal and upper part = `U`).
#[derive(Clone, Debug)]
pub struct Ilu<T> {
    lu: CsrMatrix<T>,
    diag_pos: Vec<usize>,
    level: usize,
    /// Pivots that were zero / tiny and replaced (see [`Ilu::new`]).
    pub replaced_pivots: usize,
    nnz_a: usize,
}

impl<T: Scalar> Ilu<T> {
    /// Symbolic level-of-fill factorization followed by the numeric IKJ factorization. A pivot with
    /// `|u_ii| <= 1e-12 max_j |a_ij|` is replaced by that threshold (sign / phase kept, counted in
    /// `replaced_pivots`) so the preconditioner always exists; the solve then falls back on the Krylov method.
    pub fn new(a: &CsrMatrix<T>, level: usize) -> Result<Self, String> {
        let n = a.nrows();
        if a.ncols() != n {
            return Err("ILU: matrix must be square".into());
        }
        let (row_ptr, cols) = symbolic_iluk(a, level);
        let nnz = cols.len();
        let mut vals = vec![T::zero(); nnz];
        let mut diag_pos = vec![usize::MAX; n];
        for i in 0..n {
            for p in row_ptr[i]..row_ptr[i + 1] {
                if cols[p] == i {
                    diag_pos[i] = p;
                }
            }
        }
        // numeric IKJ
        let mut wpos = vec![usize::MAX; n];
        let mut replaced = 0usize;
        for i in 0..n {
            let (rs, re) = (row_ptr[i], row_ptr[i + 1]);
            for p in rs..re {
                wpos[cols[p]] = p;
            }
            let (ac, av) = a.row(i);
            let mut rowmax = 0.0f64;
            for (&j, &v) in ac.iter().zip(av) {
                vals[wpos[j]] = v;
                rowmax = rowmax.max(v.abs());
            }
            let dp = diag_pos[i];
            for p in rs..dp {
                let k = cols[p];
                let lik = vals[p] / vals[diag_pos[k]];
                vals[p] = lik;
                for q in diag_pos[k] + 1..row_ptr[k + 1] {
                    let wp = wpos[cols[q]];
                    if wp != usize::MAX {
                        let u = vals[q];
                        vals[wp] -= lik * u;
                    }
                }
            }
            let tol = 1e-12 * if rowmax > 0.0 { rowmax } else { 1.0 };
            let d = vals[dp];
            if !(d.abs() > tol) || !d.is_finite() {
                replaced += 1;
                vals[dp] = if d.abs() > 0.0 && d.is_finite() { d.scale(tol / d.abs()) } else { T::from_f64(tol) };
            }
            for p in rs..re {
                wpos[cols[p]] = usize::MAX;
            }
        }
        let lu = CsrMatrix::new(n, n, row_ptr, cols, vals)?;
        Ok(Self { lu, diag_pos, level, replaced_pivots: replaced, nnz_a: a.nnz() })
    }

    /// Level of fill `k`.
    pub fn level(&self) -> usize {
        self.level
    }
    /// Stored entries of `L + U`.
    pub fn nnz(&self) -> usize {
        self.lu.nnz()
    }
    /// Fill ratio `nnz(L + U) / nnz(A)`.
    pub fn fill_ratio(&self) -> f64 {
        self.lu.nnz() as f64 / self.nnz_a.max(1) as f64
    }
    /// Combined factor (strict lower = `L` without its unit diagonal, rest = `U`).
    pub fn factors(&self) -> &CsrMatrix<T> {
        &self.lu
    }
}

/// Level-of-fill symbolic factorization: returns the CSR pattern (sorted rows, diagonal always present).
fn symbolic_iluk<T: Scalar>(a: &CsrMatrix<T>, fill: usize) -> (Vec<usize>, Vec<usize>) {
    const END: usize = usize::MAX;
    let n = a.nrows();
    let mut row_ptr = Vec::with_capacity(n + 1);
    row_ptr.push(0usize);
    let mut cols: Vec<usize> = Vec::with_capacity(a.nnz() * (fill + 1));
    let mut levs: Vec<usize> = Vec::with_capacity(a.nnz() * (fill + 1));
    let mut diag_pos = vec![0usize; n];
    let mut lev_w = vec![END; n];
    let mut next = vec![END; n];
    for i in 0..n {
        // sorted linked list of the row pattern, starting with the pattern of A (plus the diagonal)
        let (ac, _) = a.row(i);
        let mut head = END;
        let mut tail = END;
        let push_back =
            |j: usize, lev_w: &mut Vec<usize>, next: &mut Vec<usize>, head: &mut usize, tail: &mut usize| {
                lev_w[j] = 0;
                next[j] = END;
                if *tail == END {
                    *head = j;
                } else {
                    next[*tail] = j;
                }
                *tail = j;
            };
        let mut diag_done = false;
        for &j in ac {
            if !diag_done && j > i {
                push_back(i, &mut lev_w, &mut next, &mut head, &mut tail);
                diag_done = true;
            }
            if j == i {
                diag_done = true;
            }
            push_back(j, &mut lev_w, &mut next, &mut head, &mut tail);
        }
        if !diag_done {
            push_back(i, &mut lev_w, &mut next, &mut head, &mut tail);
        }
        // eliminate with rows k < i in ascending order
        let mut k = head;
        while k != END && k < i {
            let lk = lev_w[k];
            for q in diag_pos[k] + 1..row_ptr[k + 1] {
                let j = cols[q];
                let nl = lk + levs[q] + 1;
                if nl > fill {
                    continue;
                }
                if lev_w[j] == END {
                    // insert j (> k) after k keeping the list sorted
                    let mut prev = k;
                    while next[prev] != END && next[prev] < j {
                        prev = next[prev];
                    }
                    next[j] = next[prev];
                    next[prev] = j;
                    lev_w[j] = nl;
                } else if nl < lev_w[j] {
                    lev_w[j] = nl;
                }
            }
            k = next[k];
        }
        let mut c = head;
        while c != END {
            if c == i {
                diag_pos[i] = cols.len();
            }
            cols.push(c);
            levs.push(lev_w[c]);
            lev_w[c] = END;
            let nx = next[c];
            next[c] = END;
            c = nx;
        }
        row_ptr.push(cols.len());
    }
    (row_ptr, cols)
}

impl<T: Scalar> Preconditioner<T> for Ilu<T> {
    fn apply(&self, r: &[T], z: &mut [T]) {
        let n = r.len();
        let rp = self.lu.row_ptr();
        let ci = self.lu.col_idx();
        let v = self.lu.values();
        // L y = r (unit diagonal)
        for i in 0..n {
            let mut s = r[i];
            for k in rp[i]..self.diag_pos[i] {
                s -= v[k] * z[ci[k]];
            }
            z[i] = s;
        }
        // U z = y
        for i in (0..n).rev() {
            let mut s = z[i];
            for k in self.diag_pos[i] + 1..rp[i + 1] {
                s -= v[k] * z[ci[k]];
            }
            z[i] = s / v[self.diag_pos[i]];
        }
    }
    fn name(&self) -> String {
        format!("ilu({})", self.level)
    }
}

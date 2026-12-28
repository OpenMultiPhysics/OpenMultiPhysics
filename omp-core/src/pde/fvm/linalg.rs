//! Face-addressed (LDU) sparse matrices of cell-centred finite-volume equations and their iterative
//! solvers: preconditioned conjugate gradients (symmetric, pressure) and BiCGStab (asymmetric,
//! transport), both with the diagonal-incomplete LU / Cholesky preconditioner (DILU / DIC).
//!
//! Row `P` of `A x = b` reads `diag[P] x_P + Σ_{f: owner=P} upper[f] x_N + Σ_{f: neighbour=P} lower[f] x_owner`.
//! The face order of the mesh (owner < neighbour, sorted by owner) makes the face loops of DILU a
//! valid forward / backward substitution (Meijerink & van der Vorst 1977).
//!
//! Residuals are normalised as in Jasak 1996 (PhD thesis, Imperial College): with x̄ the mean of x,
//! `|b − A x|₁ / (|A x − A x̄|₁ + |b − A x̄|₁)`, so a tolerance means the same on every mesh.
//!
//! References: Hestenes & Stiefel 1952 (CG); van der Vorst 1992, SIAM J. Sci. Stat. Comput. 13(2)
//! (BiCGStab); Meijerink & van der Vorst 1977 and Saad 2003 §10.3 (incomplete factorisations).
//!
//! The [`LinearSolver`] trait is the swap point for other solvers (direct `faer` LU in
//! `fvm::direct`, or the shared `pde::krylov` Krylov + AMG solvers).

use crate::math::dot_slices as dotp;
use std::cell::RefCell;

use rayon::prelude::*;

/// Minimum cell count for Rayon-parallel LDU SpMV gather and cell-face indexing.
const PAR_CELL_MIN: usize = 32768;

/// Fast O(1) topology identity key for face-addressing caches (`(n, l, u)`).
///
/// Stores `(n, l.len(), u.len(), l.as_ptr(), u.as_ptr())` together with an inline full copy
/// for small meshes (`len <= 16`) or 8 evenly-spaced sample entries for larger meshes, avoiding
/// O(n_faces) slice equality checks while remaining safe against freed-buffer address reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TopologyKey {
    n: usize,
    l_len: usize,
    u_len: usize,
    l_ptr: usize,
    u_ptr: usize,
    l_sig: [usize; 16],
    u_sig: [usize; 16],
}

impl TopologyKey {
    #[inline]
    fn sample(s: &[usize]) -> [usize; 16] {
        let mut out = [0usize; 16];
        let len = s.len();
        if len == 0 {
            return out;
        }
        if len <= 16 {
            out[..len].copy_from_slice(s);
        } else {
            let last = len - 1;
            for (k, slot) in out.iter_mut().enumerate() {
                *slot = s[(k * last) / 15];
            }
        }
        out
    }

    #[inline]
    pub(crate) fn new(n: usize, l: &[usize], u: &[usize]) -> Self {
        Self {
            n,
            l_len: l.len(),
            u_len: u.len(),
            l_ptr: l.as_ptr() as usize,
            u_ptr: u.as_ptr() as usize,
            l_sig: Self::sample(l),
            u_sig: Self::sample(u),
        }
    }

    #[inline]
    pub(crate) fn n(&self) -> usize {
        self.n
    }

    #[inline]
    pub(crate) fn matches(&self, n: usize, l: &[usize], u: &[usize]) -> bool {
        if self.n != n
            || self.l_len != l.len()
            || self.u_len != u.len()
            || self.l_ptr != l.as_ptr() as usize
            || self.u_ptr != u.as_ptr() as usize
        {
            return false;
        }
        self.l_sig == Self::sample(l) && self.u_sig == Self::sample(u)
    }
}

/// Pre-built cell-to-incident-face gather index for race-free, bit-for-bit exact parallel LDU SpMV.
///
/// For each cell `i`, entries in `ptr[i]..ptr[i + 1]` appear in strictly increasing face-index order,
/// matching the exact floating-point accumulation order of the serial face-scatter loop.
pub struct CellFaceIndex {
    key: TopologyKey,
    l: Vec<usize>,
    u: Vec<usize>,
    ptr: Vec<usize>,
    /// `(face_idx << 1) | is_lower` (`0` = owner / `upper[f]`, `1` = neighbour / `lower[f]`).
    face_enc: Vec<u32>,
    nbr: Vec<u32>,
}

impl CellFaceIndex {
    pub fn build(n: usize, l: &[usize], u: &[usize]) -> Option<Self> {
        let nf = l.len();
        if nf != u.len() || nf >= (1usize << 31) || n >= (u32::MAX as usize) {
            return None;
        }
        let mut deg = vec![0usize; n];
        for f in 0..nf {
            deg[l[f]] += 1;
            deg[u[f]] += 1;
        }
        let mut ptr = vec![0usize; n + 1];
        for i in 0..n {
            ptr[i + 1] = ptr[i] + deg[i];
        }
        let nnz = ptr[n];
        let mut face_enc = vec![0u32; nnz];
        let mut nbr = vec![0u32; nnz];
        let mut cur = ptr[..n].to_vec();
        for f in 0..nf {
            let p = l[f];
            let q = u[f];
            let pos_p = cur[p];
            cur[p] = pos_p + 1;
            face_enc[pos_p] = (f as u32) << 1;
            nbr[pos_p] = q as u32;

            let pos_q = cur[q];
            cur[q] = pos_q + 1;
            face_enc[pos_q] = ((f as u32) << 1) | 1;
            nbr[pos_q] = p as u32;
        }
        Some(Self { key: TopologyKey::new(n, l, u), l: l.to_vec(), u: u.to_vec(), ptr, face_enc, nbr })
    }

    #[inline]
    pub fn matches(&self, n: usize, l: &[usize], u: &[usize]) -> bool {
        if self.key.matches(n, l, u) {
            return true;
        }
        self.key.n() == n && self.l == l && self.u == u
    }
}

thread_local! {
    static CELL_FACE_CACHE: RefCell<Option<CellFaceIndex>> = const { RefCell::new(None) };
    static KRYLOV_SCRATCH: RefCell<KrylovScratch> = RefCell::new(KrylovScratch::default());
}

fn with_cell_face_index<R>(n: usize, l: &[usize], u: &[usize], f: impl FnOnce(Option<&CellFaceIndex>) -> R) -> R {
    if n < PAR_CELL_MIN || l.len() >= (1usize << 31) {
        return f(None);
    }
    CELL_FACE_CACHE.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let hit = guard.as_ref().is_some_and(|idx| idx.matches(n, l, u));
            if !hit {
                *guard = CellFaceIndex::build(n, l, u);
            }
            f(guard.as_ref())
        } else {
            f(None)
        }
    })
}

/// Square matrix on the face addressing of a mesh.
#[derive(Clone, Debug)]
pub struct LduMatrix {
    pub diag: Vec<f64>,
    pub upper: Vec<f64>,
    pub lower: Vec<f64>,
}

impl LduMatrix {
    pub fn zeros(n: usize, nf: usize) -> Self {
        LduMatrix { diag: vec![0.0; n], upper: vec![0.0; nf], lower: vec![0.0; nf] }
    }
    pub fn n(&self) -> usize {
        self.diag.len()
    }
    pub fn clear(&mut self) {
        self.diag.fill(0.0);
        self.upper.fill(0.0);
        self.lower.fill(0.0);
    }
    /// Serial `y = A x` (exact face-order scatter).
    #[inline]
    fn amul_serial(&self, l: &[usize], u: &[usize], x: &[f64], y: &mut [f64]) {
        for i in 0..self.diag.len() {
            y[i] = self.diag[i] * x[i];
        }
        for f in 0..self.upper.len() {
            y[l[f]] += self.upper[f] * x[u[f]];
            y[u[f]] += self.lower[f] * x[l[f]];
        }
    }
    /// Parallel gather `y = A x` using a pre-built [`CellFaceIndex`], bit-for-bit identical to [`Self::amul_serial`].
    pub fn amul_indexed(&self, idx: &CellFaceIndex, x: &[f64], y: &mut [f64]) {
        let n = self.diag.len();
        let diag = &self.diag;
        let upper = &self.upper;
        let lower = &self.lower;
        let ptr = &idx.ptr;
        let face_enc = &idx.face_enc;
        let nbr = &idx.nbr;
        let chunk = (n / (rayon::current_num_threads() * 4).max(1)).max(256);
        y[..n].par_chunks_mut(chunk).enumerate().for_each(|(ci, yc)| {
            let base = ci * chunk;
            for (k, yi) in yc.iter_mut().enumerate() {
                let i = base + k;
                let mut acc = diag[i] * x[i];
                for p in ptr[i]..ptr[i + 1] {
                    let enc = face_enc[p];
                    let f = (enc >> 1) as usize;
                    let nb = nbr[p] as usize;
                    let coeff = if (enc & 1) == 0 { upper[f] } else { lower[f] };
                    acc += coeff * x[nb];
                }
                *yi = acc;
            }
        });
    }
    /// y = A x
    pub fn amul(&self, l: &[usize], u: &[usize], x: &[f64], y: &mut [f64]) {
        let n = self.diag.len();
        if n < PAR_CELL_MIN {
            self.amul_serial(l, u, x, y);
            return;
        }
        with_cell_face_index(n, l, u, |idx| {
            if let Some(idx) = idx {
                self.amul_indexed(idx, x, y);
            } else {
                self.amul_serial(l, u, x, y);
            }
        });
    }
    /// Serial `Σ_N A_PN x_N` (off-diagonal product) per row.
    #[inline]
    fn offdiag_mul_serial(&self, l: &[usize], u: &[usize], x: &[f64], y: &mut [f64]) {
        y.fill(0.0);
        for f in 0..self.upper.len() {
            y[l[f]] += self.upper[f] * x[u[f]];
            y[u[f]] += self.lower[f] * x[l[f]];
        }
    }
    /// Parallel gather `Σ_N A_PN x_N` using a pre-built [`CellFaceIndex`].
    pub fn offdiag_mul_indexed(&self, idx: &CellFaceIndex, x: &[f64], y: &mut [f64]) {
        let n = self.diag.len();
        let upper = &self.upper;
        let lower = &self.lower;
        let ptr = &idx.ptr;
        let face_enc = &idx.face_enc;
        let nbr = &idx.nbr;
        let chunk = (n / (rayon::current_num_threads() * 4).max(1)).max(256);
        y[..n].par_chunks_mut(chunk).enumerate().for_each(|(ci, yc)| {
            let base = ci * chunk;
            for (k, yi) in yc.iter_mut().enumerate() {
                let i = base + k;
                let mut acc = 0.0;
                for p in ptr[i]..ptr[i + 1] {
                    let enc = face_enc[p];
                    let f = (enc >> 1) as usize;
                    let nb = nbr[p] as usize;
                    let coeff = if (enc & 1) == 0 { upper[f] } else { lower[f] };
                    acc += coeff * x[nb];
                }
                *yi = acc;
            }
        });
    }
    /// Σ_N A_PN x_N (off-diagonal product) per row
    pub fn offdiag_mul(&self, l: &[usize], u: &[usize], x: &[f64], y: &mut [f64]) {
        let n = self.diag.len();
        if n < PAR_CELL_MIN {
            self.offdiag_mul_serial(l, u, x, y);
            return;
        }
        with_cell_face_index(n, l, u, |idx| {
            if let Some(idx) = idx {
                self.offdiag_mul_indexed(idx, x, y);
            } else {
                self.offdiag_mul_serial(l, u, x, y);
            }
        });
    }
    /// `Σ_N A_PN` per row into a reusable buffer `s`.
    pub fn offdiag_sum_into(&self, l: &[usize], u: &[usize], s: &mut Vec<f64>, idx: Option<&CellFaceIndex>) {
        let n = self.diag.len();
        s.resize(n, 0.0);
        if let Some(idx) = idx {
            let upper = &self.upper;
            let lower = &self.lower;
            let ptr = &idx.ptr;
            let face_enc = &idx.face_enc;
            let chunk = (n / (rayon::current_num_threads() * 4).max(1)).max(256);
            s[..n].par_chunks_mut(chunk).enumerate().for_each(|(ci, sc)| {
                let base = ci * chunk;
                for (k, si) in sc.iter_mut().enumerate() {
                    let i = base + k;
                    let mut acc = 0.0;
                    for p in ptr[i]..ptr[i + 1] {
                        let enc = face_enc[p];
                        let f = (enc >> 1) as usize;
                        acc += if (enc & 1) == 0 { upper[f] } else { lower[f] };
                    }
                    *si = acc;
                }
            });
        } else {
            s.fill(0.0);
            for f in 0..self.upper.len() {
                s[l[f]] += self.upper[f];
                s[u[f]] += self.lower[f];
            }
        }
    }
    /// Σ_N A_PN per row
    pub fn offdiag_sum(&self, l: &[usize], u: &[usize]) -> Vec<f64> {
        let mut s = Vec::new();
        let n = self.diag.len();
        with_cell_face_index(n, l, u, |idx| {
            self.offdiag_sum_into(l, u, &mut s, idx);
        });
        s
    }
    pub fn is_symmetric(&self) -> bool {
        self.upper.iter().zip(&self.lower).all(|(a, b)| (a - b).abs() <= 1e-12 * (a.abs() + b.abs() + 1e-300))
    }
    /// (row, col, value) triplets, duplicates allowed (summed by the consumer)
    pub fn triplets(&self, l: &[usize], u: &[usize]) -> Vec<(usize, usize, f64)> {
        let mut t = Vec::with_capacity(self.diag.len() + 2 * self.upper.len());
        for (i, &d) in self.diag.iter().enumerate() {
            t.push((i, i, d));
        }
        for f in 0..self.upper.len() {
            t.push((l[f], u[f], self.upper[f]));
            t.push((u[f], l[f], self.lower[f]));
        }
        t
    }
}

/// Stopping criteria of one linear solve.
#[derive(Clone, Copy, Debug)]
pub struct SolverControl {
    /// absolute tolerance on the normalised residual
    pub tol: f64,
    /// tolerance relative to the initial normalised residual (0: off)
    pub rel_tol: f64,
    pub max_iter: usize,
}

impl Default for SolverControl {
    fn default() -> Self {
        SolverControl { tol: 1e-8, rel_tol: 0.0, max_iter: 1000 }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SolveStats {
    pub initial_residual: f64,
    pub final_residual: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// A linear solver for LDU systems (swap point: Krylov here, direct LU in `fvm::direct`, AMG later).
pub trait LinearSolver {
    fn solve(
        &mut self,
        a: &LduMatrix,
        l: &[usize],
        u: &[usize],
        b: &[f64],
        x: &mut [f64],
        ctrl: &SolverControl,
    ) -> SolveStats;
}

fn sum_abs(v: &[f64]) -> f64 {
    v.iter().map(|x| x.abs()).sum()
}

/// Normalisation factor of the residual (Jasak 1996) using a reusable `rowsum` buffer.
fn norm_factor_into(
    a: &LduMatrix,
    l: &[usize],
    u: &[usize],
    b: &[f64],
    x: &[f64],
    ax: &[f64],
    rowsum: &mut Vec<f64>,
    idx: Option<&CellFaceIndex>,
) -> f64 {
    let n = x.len().max(1);
    let xm = x.iter().sum::<f64>() / n as f64;
    a.offdiag_sum_into(l, u, rowsum, idx);
    for i in 0..rowsum.len() {
        rowsum[i] += a.diag[i];
    }
    let mut nf = 0.0;
    for i in 0..x.len() {
        let pa = rowsum[i] * xm;
        nf += (ax[i] - pa).abs() + (b[i] - pa).abs();
    }
    nf + 1e-20
}

/// Normalisation factor of the residual (Jasak 1996) for the current x: the sum of the L1 norms of A x − A x̄
/// and b − A x̄ with x̄ the mean of x.
pub fn norm_factor(a: &LduMatrix, l: &[usize], u: &[usize], b: &[f64], x: &[f64], ax: &[f64]) -> f64 {
    let mut rowsum = Vec::new();
    with_cell_face_index(a.diag.len(), l, u, |idx| norm_factor_into(a, l, u, b, x, ax, &mut rowsum, idx))
}

/// Normalised residual of A x = b.
pub fn residual(a: &LduMatrix, l: &[usize], u: &[usize], b: &[f64], x: &[f64]) -> f64 {
    let n = x.len();
    let compute = |sc: &mut KrylovScratch| {
        sc.ax.resize(n, 0.0);
        with_cell_face_index(a.diag.len(), l, u, |idx| {
            if let Some(idx) = idx {
                a.amul_indexed(idx, x, &mut sc.ax);
            } else {
                a.amul_serial(l, u, x, &mut sc.ax);
            }
            let nf = norm_factor_into(a, l, u, b, x, &sc.ax, &mut sc.rowsum, idx);
            let r: f64 = sc.ax.iter().zip(b).map(|(y, bb)| (bb - y).abs()).sum();
            r / nf
        })
    };
    KRYLOV_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            compute(&mut guard)
        } else {
            let mut local = KrylovScratch::default();
            compute(&mut local)
        }
    })
}

/// Parts (Σ|b − A x|, normalisation) of the normalised residual, with the normalisation floored
/// by 1e-12 Σ|a_PP x_P| so that an exactly uniform field does not divide round-off by zero.
/// Summing both parts over the components of a vector equation gives one residual for it.
pub fn residual_parts(a: &LduMatrix, l: &[usize], u: &[usize], b: &[f64], x: &[f64]) -> (f64, f64) {
    let n = x.len();
    let compute = |sc: &mut KrylovScratch| {
        sc.ax.resize(n, 0.0);
        with_cell_face_index(a.diag.len(), l, u, |idx| {
            if let Some(idx) = idx {
                a.amul_indexed(idx, x, &mut sc.ax);
            } else {
                a.amul_serial(l, u, x, &mut sc.ax);
            }
            let nf = norm_factor_into(a, l, u, b, x, &sc.ax, &mut sc.rowsum, idx);
            let floor: f64 = 1e-12 * a.diag.iter().zip(x).map(|(d, v)| (d * v).abs()).sum::<f64>();
            let r: f64 = sc.ax.iter().zip(b).map(|(y, bb)| (bb - y).abs()).sum();
            (r, nf.max(floor))
        })
    };
    KRYLOV_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            compute(&mut guard)
        } else {
            let mut local = KrylovScratch::default();
            compute(&mut local)
        }
    })
}

/// Reusable workspace vectors for [`Pcg`] and [`PBiCgStab`], eliminating per-solve heap allocations.
#[derive(Clone, Debug, Default)]
pub struct KrylovScratch {
    pub ax: Vec<f64>,
    pub rowsum: Vec<f64>,
    pub r: Vec<f64>,
    pub rd: Vec<f64>,
    pub z: Vec<f64>,
    pub p: Vec<f64>,
    pub q: Vec<f64>,
    pub r0: Vec<f64>,
    pub v: Vec<f64>,
    pub y: Vec<f64>,
    pub s: Vec<f64>,
    pub t: Vec<f64>,
}

/// Diagonal incomplete LU (DILU; equals DIC for symmetric matrices).
pub struct Dilu {
    rd: Vec<f64>,
}

impl Dilu {
    pub fn compute_into(rd: &mut Vec<f64>, a: &LduMatrix, l: &[usize], u: &[usize]) {
        rd.resize(a.diag.len(), 0.0);
        rd.copy_from_slice(&a.diag);
        for f in 0..a.upper.len() {
            let dl = rd[l[f]];
            if dl.abs() > 1e-300 {
                rd[u[f]] -= a.upper[f] * a.lower[f] / dl;
            }
        }
        for v in rd.iter_mut() {
            *v = if v.abs() > 1e-300 { 1.0 / *v } else { 0.0 };
        }
    }
    pub fn apply_rd(rd: &[f64], a: &LduMatrix, l: &[usize], u: &[usize], r: &[f64], w: &mut [f64]) {
        for i in 0..r.len() {
            w[i] = rd[i] * r[i];
        }
        let nf = a.upper.len();
        for f in 0..nf {
            w[u[f]] -= rd[u[f]] * a.lower[f] * w[l[f]];
        }
        for f in (0..nf).rev() {
            w[l[f]] -= rd[l[f]] * a.upper[f] * w[u[f]];
        }
    }
    pub fn new(a: &LduMatrix, l: &[usize], u: &[usize]) -> Self {
        let mut rd = Vec::new();
        Self::compute_into(&mut rd, a, l, u);
        Dilu { rd }
    }
    pub fn apply(&self, a: &LduMatrix, l: &[usize], u: &[usize], r: &[f64], w: &mut [f64]) {
        Self::apply_rd(&self.rd, a, l, u, r, w);
    }
}

/// Preconditioned conjugate gradients with DIC (symmetric positive (semi)definite systems).
#[derive(Default)]
pub struct Pcg;

impl Pcg {
    /// Solves `A x = b` reusing the workspace vectors in `sc`.
    pub fn solve_with_scratch(
        sc: &mut KrylovScratch,
        a: &LduMatrix,
        l: &[usize],
        u: &[usize],
        b: &[f64],
        x: &mut [f64],
        ctrl: &SolverControl,
    ) -> SolveStats {
        let n = x.len();
        sc.ax.resize(n, 0.0);
        sc.r.resize(n, 0.0);
        with_cell_face_index(a.diag.len(), l, u, |idx| {
            let amul = |vec_in: &[f64], vec_out: &mut [f64]| {
                if let Some(idx) = idx {
                    a.amul_indexed(idx, vec_in, vec_out);
                } else {
                    a.amul_serial(l, u, vec_in, vec_out);
                }
            };
            amul(x, &mut sc.ax);
            let nf = norm_factor_into(a, l, u, b, x, &sc.ax, &mut sc.rowsum, idx);
            for i in 0..n {
                sc.r[i] = b[i] - sc.ax[i];
            }
            let r0 = sum_abs(&sc.r) / nf;
            let mut st = SolveStats { initial_residual: r0, final_residual: r0, iterations: 0, converged: false };
            let target = ctrl.tol.max(ctrl.rel_tol * r0);
            if r0 <= ctrl.tol {
                st.converged = true;
                return st;
            }
            Dilu::compute_into(&mut sc.rd, a, l, u);
            sc.z.resize(n, 0.0);
            sc.p.resize(n, 0.0);
            sc.q.resize(n, 0.0);
            Dilu::apply_rd(&sc.rd, a, l, u, &sc.r, &mut sc.z);
            sc.p.copy_from_slice(&sc.z);
            let mut rz = dotp(&sc.r, &sc.z);
            for it in 1..=ctrl.max_iter {
                amul(&sc.p, &mut sc.q);
                let pq = dotp(&sc.p, &sc.q);
                if pq.abs() < 1e-300 {
                    break;
                }
                let alpha = rz / pq;
                for i in 0..n {
                    x[i] += alpha * sc.p[i];
                    sc.r[i] -= alpha * sc.q[i];
                }
                st.iterations = it;
                st.final_residual = sum_abs(&sc.r) / nf;
                if st.final_residual <= target {
                    st.converged = true;
                    break;
                }
                Dilu::apply_rd(&sc.rd, a, l, u, &sc.r, &mut sc.z);
                let rz_new = dotp(&sc.r, &sc.z);
                let beta = rz_new / rz;
                rz = rz_new;
                for i in 0..n {
                    sc.p[i] = sc.z[i] + beta * sc.p[i];
                }
            }
            st
        })
    }
}

impl LinearSolver for Pcg {
    fn solve(
        &mut self,
        a: &LduMatrix,
        l: &[usize],
        u: &[usize],
        b: &[f64],
        x: &mut [f64],
        ctrl: &SolverControl,
    ) -> SolveStats {
        KRYLOV_SCRATCH.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                Self::solve_with_scratch(&mut guard, a, l, u, b, x, ctrl)
            } else {
                let mut local = KrylovScratch::default();
                Self::solve_with_scratch(&mut local, a, l, u, b, x, ctrl)
            }
        })
    }
}

/// BiCGStab with DILU right preconditioning (asymmetric systems).
#[derive(Default)]
pub struct PBiCgStab;

impl PBiCgStab {
    /// Solves `A x = b` reusing the workspace vectors in `sc`.
    pub fn solve_with_scratch(
        sc: &mut KrylovScratch,
        a: &LduMatrix,
        l: &[usize],
        u: &[usize],
        b: &[f64],
        x: &mut [f64],
        ctrl: &SolverControl,
    ) -> SolveStats {
        let n = x.len();
        sc.ax.resize(n, 0.0);
        sc.r.resize(n, 0.0);
        with_cell_face_index(a.diag.len(), l, u, |idx| {
            let amul = |vec_in: &[f64], vec_out: &mut [f64]| {
                if let Some(idx) = idx {
                    a.amul_indexed(idx, vec_in, vec_out);
                } else {
                    a.amul_serial(l, u, vec_in, vec_out);
                }
            };
            amul(x, &mut sc.ax);
            let nf = norm_factor_into(a, l, u, b, x, &sc.ax, &mut sc.rowsum, idx);
            for i in 0..n {
                sc.r[i] = b[i] - sc.ax[i];
            }
            let r0n = sum_abs(&sc.r) / nf;
            let mut st = SolveStats { initial_residual: r0n, final_residual: r0n, iterations: 0, converged: false };
            if !nf.is_finite() || !r0n.is_finite() {
                return st;
            }
            let target = ctrl.tol.max(ctrl.rel_tol * r0n);
            if r0n <= ctrl.tol {
                st.converged = true;
                return st;
            }
            Dilu::compute_into(&mut sc.rd, a, l, u);
            if sc.rd.iter().any(|v| !v.is_finite()) {
                return st;
            }
            sc.r0.resize(n, 0.0);
            sc.r0.copy_from_slice(&sc.r);
            let (mut rho, mut alpha, mut omega) = (1.0f64, 1.0f64, 1.0f64);
            sc.v.resize(n, 0.0);
            sc.v.fill(0.0);
            sc.p.resize(n, 0.0);
            sc.p.fill(0.0);
            sc.y.resize(n, 0.0);
            sc.s.resize(n, 0.0);
            sc.z.resize(n, 0.0);
            sc.t.resize(n, 0.0);
            for it in 1..=ctrl.max_iter {
                let rho_new = dotp(&sc.r0, &sc.r);
                if !rho_new.is_finite() || rho_new.abs() < 1e-300 {
                    break;
                }
                let beta = (rho_new / rho) * (alpha / omega);
                if !beta.is_finite() {
                    break;
                }
                rho = rho_new;
                for i in 0..n {
                    sc.p[i] = sc.r[i] + beta * (sc.p[i] - omega * sc.v[i]);
                }
                Dilu::apply_rd(&sc.rd, a, l, u, &sc.p, &mut sc.y);
                amul(&sc.y, &mut sc.v);
                let r0v = dotp(&sc.r0, &sc.v);
                if !r0v.is_finite() || r0v.abs() < 1e-300 {
                    break;
                }
                alpha = rho / r0v;
                if !alpha.is_finite() {
                    break;
                }
                for i in 0..n {
                    sc.s[i] = sc.r[i] - alpha * sc.v[i];
                }
                let sres = sum_abs(&sc.s) / nf;
                if !sres.is_finite() {
                    break;
                }
                if sres <= target {
                    if x.iter().zip(&sc.y).any(|(&xi, &yi)| !(xi + alpha * yi).is_finite()) {
                        break;
                    }
                    for i in 0..n {
                        x[i] += alpha * sc.y[i];
                    }
                    st.iterations = it;
                    st.final_residual = sres;
                    st.converged = true;
                    break;
                }
                Dilu::apply_rd(&sc.rd, a, l, u, &sc.s, &mut sc.z);
                amul(&sc.z, &mut sc.t);
                let tt = dotp(&sc.t, &sc.t);
                if !tt.is_finite() {
                    break;
                }
                omega = if tt > 1e-300 { dotp(&sc.t, &sc.s) / tt } else { 0.0 };
                if !omega.is_finite() {
                    break;
                }
                for i in 0..n {
                    sc.r[i] = sc.s[i] - omega * sc.t[i];
                }
                let rres = sum_abs(&sc.r) / nf;
                if !rres.is_finite() {
                    break;
                }
                if x.iter().enumerate().any(|(i, &xi)| !(xi + (alpha * sc.y[i] + omega * sc.z[i])).is_finite()) {
                    break;
                }
                for i in 0..n {
                    x[i] += alpha * sc.y[i] + omega * sc.z[i];
                }
                st.iterations = it;
                st.final_residual = rres;
                if st.final_residual <= target {
                    st.converged = true;
                    break;
                }
                if omega.abs() < 1e-300 {
                    break;
                }
            }
            st
        })
    }
}

impl LinearSolver for PBiCgStab {
    fn solve(
        &mut self,
        a: &LduMatrix,
        l: &[usize],
        u: &[usize],
        b: &[f64],
        x: &mut [f64],
        ctrl: &SolverControl,
    ) -> SolveStats {
        KRYLOV_SCRATCH.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                Self::solve_with_scratch(&mut guard, a, l, u, b, x, ctrl)
            } else {
                let mut local = KrylovScratch::default();
                Self::solve_with_scratch(&mut local, a, l, u, b, x, ctrl)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pbicgstab_guards_nonfinite_rhs_and_overflow() {
        let l = [0usize, 1];
        let u = [1usize, 2];
        let ctrl = SolverControl { tol: 1e-12, rel_tol: 0.0, max_iter: 20 };

        // Normal asymmetric tridiagonal system still converges to tight tolerance.
        let a_ok = LduMatrix { diag: vec![4.0, 4.0, 4.0], upper: vec![-1.5, -1.5], lower: vec![-0.5, -0.5] };
        let b_ok = vec![2.5, 2.0, 3.5];
        let mut x_ok = vec![0.0; 3];
        let st_ok = PBiCgStab.solve(&a_ok, &l, &u, &b_ok, &mut x_ok, &ctrl);
        assert!(st_ok.converged && st_ok.final_residual <= 1e-12);
        assert!(x_ok.iter().all(|v| (v - 1.0).abs() < 1e-11));

        // Non-finite RHS must leave x untouched and report non-convergence.
        let mut x_nan = vec![1.0, 2.0, 3.0];
        let st_nan = PBiCgStab.solve(&a_ok, &l, &u, &[1.0, f64::NAN, 1.0], &mut x_nan, &ctrl);
        assert!(!st_nan.converged);
        assert_eq!(x_nan, vec![1.0, 2.0, 3.0]);

        // Huge entries that overflow Krylov inner products must stop before poisoning x.
        let a_huge = LduMatrix { diag: vec![1e200, 1e200, 1e200], upper: vec![-1e199, 1e199], lower: vec![1e199, -1e199] };
        let mut x_huge = vec![1e150, -1e150, 1e150];
        let st_huge = PBiCgStab.solve(&a_huge, &l, &u, &[1e250, -1e250, 1e250], &mut x_huge, &ctrl);
        assert!(!st_huge.converged);
        assert!(x_huge.iter().all(|v| v.is_finite()));
    }
}

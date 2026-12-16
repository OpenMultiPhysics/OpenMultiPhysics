//! Adapters from the face-addressed [`LduMatrix`] systems of the finite-volume solver to the shared
//! sparse solvers of `crate::pde`: a `faer` sparse Cholesky / LU direct solve
//! ([`DirectLu`]) and conjugate gradients (BiCGStab for asymmetric matrices) preconditioned with
//! smoothed-aggregation algebraic multigrid ([`AmgCg`]).
//!
//! Both implement [`LinearSolver`], the swap point of [`super::solver::FlowSolver::p_solver`] and
//! `a_solver`. The stopping criterion is translated from the normalised L1 residual
//! ([`super::linalg::norm_factor`]) of [`SolverControl`] to the 2-norm of the Krylov solvers by the
//! ratio of the two norms at the initial guess; the returned statistics are always the normalised
//! residuals of [`super::linalg::residual_parts`], so that all solvers report comparable numbers.
//!
//! Caching:
//! * Both [`DirectLu`] and [`AmgCg`] cache the `LduMatrix → sparse` sparsity pattern and
//!   value-scatter index maps across solves on the same mesh, avoiding repeated triplet assembly
//!   and sorting.
//! * [`DirectLu`] caches `faer`'s `SymbolicLlt` / `SymbolicLu` factorisation structure across
//!   SIMPLE / PISO iterations, performing only the numeric factorisation per solve.
//! * [`AmgCg`] reuses the smoothed-aggregation [`Amg`] hierarchy across up to `AMG_REUSE_INTERVAL`
//!   iterations on the same mesh, rebuilding automatically when topology, options, or symmetry
//!   change, every `K` solves, or immediately upon stagnation.

use std::cell::RefCell;

use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Llt, Lu, SymbolicLlt, SymbolicLu};
use faer::sparse::{SparseColMat, SparseColMatRef, SymbolicSparseColMat, SymbolicSparseColMatRef, Triplet};
use faer::{MatMut, Side};

use super::linalg::{LduMatrix, LinearSolver, SolveStats, SolverControl, TopologyKey, residual_parts};
use crate::pde::amg::{Amg, AmgOptions};
use crate::pde::krylov::{SolverOptions, bicgstab, cg};
use crate::pde::sparse::{CsrMatrix, norm2};

/// Maximum consecutive solves reusing an [`Amg`] prolongation hierarchy before refreshing it.
const AMG_REUSE_INTERVAL: usize = 8;

fn normalised(a: &LduMatrix, l: &[usize], u: &[usize], b: &[f64], x: &[f64]) -> (f64, f64) {
    let (r, nf) = residual_parts(a, l, u, b, x);
    (r / nf.max(1e-300), nf)
}

fn r2(a: &LduMatrix, l: &[usize], u: &[usize], b: &[f64], x: &[f64]) -> f64 {
    let mut ax = vec![0.0; x.len()];
    a.amul(l, u, x, &mut ax);
    let r: Vec<f64> = b.iter().zip(&ax).map(|(bb, y)| bb - y).collect();
    norm2(&r)
}

#[inline]
fn csr_slot(csr: &CsrMatrix<f64>, row: usize, col: usize) -> Option<usize> {
    let start = csr.row_ptr()[row];
    let end = csr.row_ptr()[row + 1];
    csr.col_idx()[start..end].binary_search(&col).ok().map(|p| start + p)
}

#[inline]
fn csc_slot(sym: SymbolicSparseColMatRef<'_, usize>, row: usize, col: usize) -> Option<usize> {
    let range = sym.col_range(col);
    let rows = &sym.row_idx()[range.clone()];
    rows.binary_search(&row).ok().map(|p| range.start + p)
}

/// Cached `LduMatrix → CsrMatrix` sparsity pattern and O(n + 2 nf) value-scatter map.
struct LduCsrMap {
    key: TopologyKey,
    l: Vec<usize>,
    u: Vec<usize>,
    diag_pos: Vec<usize>,
    upper_pos: Vec<usize>,
    lower_pos: Vec<usize>,
    csr: CsrMatrix<f64>,
}

impl LduCsrMap {
    fn new(a: &LduMatrix, l: &[usize], u: &[usize]) -> Result<Self, String> {
        let n = a.diag.len();
        let nf = a.upper.len();
        let csr = CsrMatrix::from_triplets(n, n, &a.triplets(l, u))?;
        let mut diag_pos = Vec::with_capacity(n);
        for i in 0..n {
            diag_pos.push(csr_slot(&csr, i, i).ok_or_else(|| format!("missing CSR diagonal slot ({i}, {i})"))?);
        }
        let mut upper_pos = Vec::with_capacity(nf);
        let mut lower_pos = Vec::with_capacity(nf);
        for f in 0..nf {
            upper_pos.push(
                csr_slot(&csr, l[f], u[f]).ok_or_else(|| format!("missing CSR upper slot ({}, {})", l[f], u[f]))?,
            );
            lower_pos.push(
                csr_slot(&csr, u[f], l[f]).ok_or_else(|| format!("missing CSR lower slot ({}, {})", u[f], l[f]))?,
            );
        }
        Ok(Self { key: TopologyKey::new(n, l, u), l: l.to_vec(), u: u.to_vec(), diag_pos, upper_pos, lower_pos, csr })
    }

    #[inline]
    fn matches(&mut self, n: usize, l: &[usize], u: &[usize]) -> bool {
        if self.key.matches(n, l, u) {
            return true;
        }
        if self.key.n() == n && self.l == l && self.u == u {
            self.key = TopologyKey::new(n, l, u);
            return true;
        }
        false
    }

    /// Scatters updated `LduMatrix` values into the cached CSR matrix (summing duplicate faces if any).
    fn update(&mut self, a: &LduMatrix) {
        let vals = self.csr.values_mut();
        vals.fill(0.0);
        for (i, &d) in a.diag.iter().enumerate() {
            vals[self.diag_pos[i]] += d;
        }
        for f in 0..a.upper.len() {
            vals[self.upper_pos[f]] += a.upper[f];
            vals[self.lower_pos[f]] += a.lower[f];
        }
    }
}

enum CachedNumeric {
    Llt(Llt<usize, f64>),
    Lu(Lu<usize, f64>),
}

/// Cached `LduMatrix → faer CSC` sparsity pattern, value-scatter map, symbolic Cholesky / LU
/// factors, and the most recent numeric factor for O(nnz(L)) reuse across PISO / non-orthogonal
/// solves that share an unchanged pressure matrix.
struct LduCscCache {
    n: usize,
    key: TopologyKey,
    l: Vec<usize>,
    u: Vec<usize>,
    sym_csc: SymbolicSparseColMat<usize>,
    diag_pos: Vec<usize>,
    upper_pos: Vec<usize>,
    lower_pos: Vec<usize>,
    vals: Vec<f64>,
    sym_llt: Option<SymbolicLlt<usize>>,
    sym_lu: Option<SymbolicLu<usize>>,
    last_diag: Vec<f64>,
    last_upper: Vec<f64>,
    last_lower: Vec<f64>,
    num_factor: Option<CachedNumeric>,
    sol_buf: Vec<f64>,
    #[allow(dead_code)]
    factorizations: usize,
}

impl LduCscCache {
    fn new(a: &LduMatrix, l: &[usize], u: &[usize]) -> Result<Self, String> {
        let n = a.diag.len();
        let nf = a.upper.len();
        let mut trips: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(n + 2 * nf);
        for (i, &d) in a.diag.iter().enumerate() {
            trips.push(Triplet::new(i, i, d));
        }
        for f in 0..nf {
            trips.push(Triplet::new(l[f], u[f], a.upper[f]));
            trips.push(Triplet::new(u[f], l[f], a.lower[f]));
        }
        let mat = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &trips)
            .map_err(|e| format!("sparse CSC pattern assembly failed: {e:?}"))?;
        let (sym_csc, _) = mat.into_parts();
        let nnz = sym_csc.row_idx().len();
        let mut diag_pos = Vec::with_capacity(n);
        for i in 0..n {
            diag_pos
                .push(csc_slot(sym_csc.as_ref(), i, i).ok_or_else(|| format!("missing CSC diagonal slot ({i}, {i})"))?);
        }
        let mut upper_pos = Vec::with_capacity(nf);
        let mut lower_pos = Vec::with_capacity(nf);
        for f in 0..nf {
            upper_pos.push(
                csc_slot(sym_csc.as_ref(), l[f], u[f])
                    .ok_or_else(|| format!("missing CSC upper slot ({}, {})", l[f], u[f]))?,
            );
            lower_pos.push(
                csc_slot(sym_csc.as_ref(), u[f], l[f])
                    .ok_or_else(|| format!("missing CSC lower slot ({}, {})", u[f], l[f]))?,
            );
        }
        Ok(Self {
            n,
            key: TopologyKey::new(n, l, u),
            l: l.to_vec(),
            u: u.to_vec(),
            sym_csc,
            diag_pos,
            upper_pos,
            lower_pos,
            vals: vec![0.0; nnz],
            sym_llt: None,
            sym_lu: None,
            last_diag: Vec::new(),
            last_upper: Vec::new(),
            last_lower: Vec::new(),
            num_factor: None,
            sol_buf: vec![0.0; n],
            factorizations: 0,
        })
    }

    #[inline]
    fn matches(&mut self, n: usize, l: &[usize], u: &[usize]) -> bool {
        if self.key.matches(n, l, u) {
            return true;
        }
        if self.n == n && self.l == l && self.u == u {
            self.key = TopologyKey::new(n, l, u);
            return true;
        }
        false
    }

    fn update_if_changed(&mut self, a: &LduMatrix) -> bool {
        if self.num_factor.is_some()
            && self.last_diag == a.diag
            && self.last_upper == a.upper
            && self.last_lower == a.lower
        {
            return false;
        }
        self.vals.fill(0.0);
        for (i, &d) in a.diag.iter().enumerate() {
            self.vals[self.diag_pos[i]] += d;
        }
        for f in 0..a.upper.len() {
            self.vals[self.upper_pos[f]] += a.upper[f];
            self.vals[self.lower_pos[f]] += a.lower[f];
        }
        self.last_diag.resize(a.diag.len(), 0.0);
        self.last_diag.copy_from_slice(&a.diag);
        self.last_upper.resize(a.upper.len(), 0.0);
        self.last_upper.copy_from_slice(&a.upper);
        self.last_lower.resize(a.lower.len(), 0.0);
        self.last_lower.copy_from_slice(&a.lower);
        self.num_factor = None;
        true
    }

    fn factor_and_solve(&mut self, a: &LduMatrix, b: &[f64]) -> Result<&[f64], String> {
        let n = self.n;
        if self.update_if_changed(a) || self.num_factor.is_none() {
            let spd = a.is_symmetric();
            let mat = SparseColMatRef::new(self.sym_csc.as_ref(), &self.vals);
            let mut factored = None;
            if spd {
                if self.sym_llt.is_none() {
                    self.sym_llt = SymbolicLlt::try_new(self.sym_csc.as_ref(), Side::Lower).ok();
                }
                if let Some(sym) = &self.sym_llt
                    && let Ok(llt) = Llt::try_new_with_symbolic(sym.clone(), mat, Side::Lower)
                {
                    factored = Some(CachedNumeric::Llt(llt));
                }
            }
            if factored.is_none() {
                if self.sym_lu.is_none() {
                    self.sym_lu = Some(
                        SymbolicLu::try_new(self.sym_csc.as_ref()).map_err(|e| format!("symbolic LU failed: {e:?}"))?,
                    );
                }
                let sym = self.sym_lu.as_ref().expect("symbolic LU").clone();
                let lu = match Lu::try_new_with_symbolic(sym, mat) {
                    Ok(lu) => lu,
                    Err(_) => {
                        // Retry once with fresh symbolic analysis in case numerical pivoting requires a refresh.
                        let sym2 = SymbolicLu::try_new(self.sym_csc.as_ref())
                            .map_err(|e| format!("symbolic LU retry failed: {e:?}"))?;
                        let lu2 = Lu::try_new_with_symbolic(sym2.clone(), mat)
                            .map_err(|e| format!("sparse LU failed (singular matrix?): {e:?}"))?;
                        self.sym_lu = Some(sym2);
                        lu2
                    }
                };
                factored = Some(CachedNumeric::Lu(lu));
            }
            self.num_factor = factored;
            self.factorizations += 1;
        }
        self.sol_buf.resize(n, 0.0);
        self.sol_buf.copy_from_slice(b);
        let view = MatMut::from_column_major_slice_mut(&mut self.sol_buf, n, 1);
        match self.num_factor.as_ref().expect("cached numeric factor") {
            CachedNumeric::Llt(llt) => llt.solve_in_place(view),
            CachedNumeric::Lu(lu) => lu.solve_in_place(view),
        }
        Ok(&self.sol_buf)
    }
}

thread_local! {
    static DIRECT_LU_CACHE: RefCell<Option<LduCscCache>> = const { RefCell::new(None) };
}

/// Sparse direct solve (`faer` Cholesky for symmetric matrices with an LU fallback), caching the
/// CSC sparsity pattern, scatter mapping and `SymbolicLlt` / `SymbolicLu` across solves of the same mesh.
#[derive(Default)]
pub struct DirectLu;

impl DirectLu {
    /// Clears the thread-local symbolic factorization cache.
    pub fn clear_cache() {
        DIRECT_LU_CACHE.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                *guard = None;
            }
        });
    }

    fn solve_with_cache(
        cache: &mut Option<LduCscCache>,
        a: &LduMatrix,
        l: &[usize],
        u: &[usize],
        b: &[f64],
        x: &mut [f64],
        ctrl: &SolverControl,
    ) -> SolveStats {
        let n = x.len();
        let (r0, _) = normalised(a, l, u, b, x);
        let mut st = SolveStats { initial_residual: r0, final_residual: r0, iterations: 0, converged: false };
        if r0 <= ctrl.tol || n == 0 {
            st.converged = true;
            return st;
        }
        let hit = cache.as_mut().is_some_and(|c| c.matches(n, l, u));
        if !hit {
            match LduCscCache::new(a, l, u) {
                Ok(c) => *cache = Some(c),
                Err(_) => return st,
            }
        }
        match cache.as_mut().expect("cached CSC").factor_and_solve(a, b) {
            Ok(sol) => {
                if sol.iter().all(|v| v.is_finite()) {
                    x.copy_from_slice(sol);
                }
                st.iterations = 1;
                st.final_residual = normalised(a, l, u, b, x).0;
                st.converged = st.final_residual <= ctrl.tol.max(ctrl.rel_tol * r0) || st.final_residual < 1e-10;
            }
            Err(_) => {
                // singular (e.g. a pure-Neumann pressure matrix without a reference): leave x unchanged
                st.converged = false;
            }
        }
        st
    }
}

impl LinearSolver for DirectLu {
    fn solve(
        &mut self,
        a: &LduMatrix,
        l: &[usize],
        u: &[usize],
        b: &[f64],
        x: &mut [f64],
        ctrl: &SolverControl,
    ) -> SolveStats {
        DIRECT_LU_CACHE.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                Self::solve_with_cache(&mut guard, a, l, u, b, x, ctrl)
            } else {
                let mut local = None;
                Self::solve_with_cache(&mut local, a, l, u, b, x, ctrl)
            }
        })
    }
}

struct AmgCache {
    map: LduCsrMap,
    pre: Amg<f64>,
    opts: AmgOptions,
    symmetric: bool,
    uses: usize,
    base_iters: usize,
    rebuilds: usize,
}

/// Conjugate gradients (BiCGStab for asymmetric matrices) with a smoothed-aggregation AMG
/// V-cycle as preconditioner. Caches both the `LduMatrix → CsrMatrix` scatter pattern and the AMG
/// hierarchy across outer SIMPLE/PISO iterations, rebuilding automatically when topology/options
/// change, every [`AMG_REUSE_INTERVAL`] iterations, or on stagnation.
#[derive(Default)]
pub struct AmgCg {
    pub opts: AmgOptions,
    cache: Option<AmgCache>,
}

impl AmgCg {
    pub fn with_options(opts: AmgOptions) -> Self {
        Self { opts, cache: None }
    }

    /// Clears the cached CSR pattern and AMG hierarchy.
    pub fn clear_cache(&mut self) {
        self.cache = None;
    }
}

impl LinearSolver for AmgCg {
    fn solve(
        &mut self,
        a: &LduMatrix,
        l: &[usize],
        u: &[usize],
        b: &[f64],
        x: &mut [f64],
        ctrl: &SolverControl,
    ) -> SolveStats {
        let n = x.len();
        let (r0, _) = normalised(a, l, u, b, x);
        let mut st = SolveStats { initial_residual: r0, final_residual: r0, iterations: 0, converged: false };
        if r0 <= ctrl.tol || n == 0 {
            st.converged = true;
            return st;
        }
        let target = ctrl.tol.max(ctrl.rel_tol * r0);
        // 2-norm target with the same reduction factor as the normalised L1 target
        let r2_0 = r2(a, l, u, b, x);
        let atol = r2_0 * (target / r0);
        let sym = a.is_symmetric();

        let topo_hit = self.cache.as_mut().is_some_and(|c| c.map.matches(n, l, u));
        let mut reused_amg = false;
        if topo_hit {
            let c = self.cache.as_mut().expect("cached AMG");
            c.map.update(a);
            let can_reuse = c.uses < AMG_REUSE_INTERVAL && c.symmetric == sym && c.opts == self.opts;
            if can_reuse {
                c.uses += 1;
                reused_amg = true;
            } else {
                match Amg::new(&c.map.csr, &self.opts) {
                    Ok(pre) => {
                        c.pre = pre;
                        c.opts = self.opts.clone();
                        c.symmetric = sym;
                        c.uses = 1;
                        c.rebuilds += 1;
                    }
                    Err(_) => return st,
                }
            }
        } else {
            let map = match LduCsrMap::new(a, l, u) {
                Ok(m) => m,
                Err(_) => return st,
            };
            let pre = match Amg::new(&map.csr, &self.opts) {
                Ok(p) => p,
                Err(_) => return st,
            };
            self.cache = Some(AmgCache {
                map,
                pre,
                opts: self.opts.clone(),
                symmetric: sym,
                uses: 1,
                base_iters: 0,
                rebuilds: 1,
            });
        }

        let x_backup = if reused_amg { Some(x.to_vec()) } else { None };
        let kopts = SolverOptions { rtol: 0.0, atol, max_iter: ctrl.max_iter.max(1), restart: 50, history: false };

        let c = self.cache.as_mut().expect("cached AMG");
        let mut ks =
            if sym { cg(&c.map.csr, b, x, &c.pre, &kopts) } else { bicgstab(&c.map.csr, b, x, &c.pre, &kopts) };
        let mut final_res = normalised(a, l, u, b, x).0;
        let mut converged = ks.converged || final_res <= target;

        if reused_amg {
            let bad_x = !x.iter().all(|v| v.is_finite());
            if !converged || bad_x {
                // Stale AMG hierarchy stagnated or diverged: rebuild immediately and re-solve.
                if let Some(x0) = x_backup
                    && (bad_x || final_res > r0)
                {
                    x.copy_from_slice(&x0);
                }
                if let Ok(pre) = Amg::new(&c.map.csr, &self.opts) {
                    c.pre = pre;
                    c.opts = self.opts.clone();
                    c.symmetric = sym;
                    c.uses = 1;
                    c.rebuilds += 1;
                    ks = if sym {
                        cg(&c.map.csr, b, x, &c.pre, &kopts)
                    } else {
                        bicgstab(&c.map.csr, b, x, &c.pre, &kopts)
                    };
                    c.base_iters = ks.iterations;
                    final_res = normalised(a, l, u, b, x).0;
                    converged = ks.converged || final_res <= target;
                }
            } else if c.base_iters > 0 && ks.iterations > (c.base_iters * 2).max(40) {
                // Trigger a proactive rebuild on the next outer iteration when iteration count degrades.
                c.uses = AMG_REUSE_INTERVAL;
            }
        } else {
            c.base_iters = ks.iterations;
        }

        st.iterations = ks.iterations;
        st.final_residual = final_res;
        st.converged = converged;
        st
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a 2D `nx x ny` cell-centred diffusion (symmetric) or convection-diffusion (asymmetric)
    /// LDU system with Dirichlet boundaries on all sides.
    fn make_2d_ldu(nx: usize, ny: usize, scale: f64, asym: f64) -> (LduMatrix, Vec<usize>, Vec<usize>, Vec<f64>) {
        let n = nx * ny;
        let mut l = Vec::new();
        let mut u = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                let p = j * nx + i;
                if i + 1 < nx {
                    l.push(p);
                    u.push(p + 1);
                }
                if j + 1 < ny {
                    l.push(p);
                    u.push(p + nx);
                }
            }
        }
        let nf = l.len();
        let mut a = LduMatrix::zeros(n, nf);
        for f in 0..nf {
            let p = l[f];
            let q = u[f];
            let g = scale * (1.0 + 0.1 * ((f % 7) as f64));
            let c_up = if q == p + 1 { asym } else { 0.0 };
            a.diag[p] += g + c_up;
            a.diag[q] += g;
            a.upper[f] = -g;
            a.lower[f] = -g - c_up;
        }
        let mut b = vec![0.0; n];
        for j in 0..ny {
            for i in 0..nx {
                let p = j * nx + i;
                // Add Dirichlet anchoring on boundary cells so the matrix is strictly nonsingular
                if i == 0 || i + 1 == nx || j == 0 || j + 1 == ny {
                    a.diag[p] += 2.0 * scale;
                }
                b[p] = ((i + 1) as f64 * 0.37).sin() + ((j + 1) as f64 * 0.23).cos();
            }
        }
        (a, l, u, b)
    }

    fn fresh_direct_solve(a: &LduMatrix, l: &[usize], u: &[usize], b: &[f64]) -> Vec<f64> {
        let n = b.len();
        let trips: Vec<(u32, u32, f64)> =
            a.triplets(l, u).into_iter().map(|(i, j, v)| (i as u32, j as u32, v)).collect();
        let f = crate::pde::direct::DirectSolver::factor(n, &trips, a.is_symmetric()).expect("fresh direct factor");
        f.solve(b)
    }

    #[test]
    fn cached_direct_lu_matches_fresh_reference() {
        DirectLu::clear_cache();
        let mut solver = DirectLu;
        let ctrl = SolverControl { tol: 1e-13, rel_tol: 0.0, max_iter: 100 };

        // Repeated symmetric (LLT) and asymmetric (LU) solves on the same mesh topology
        for (step, &(scale, asym)) in [(1.0, 0.0), (1.7, 0.0), (2.3, 0.0), (1.5, 0.8), (2.1, 1.4)].iter().enumerate() {
            let (a, l, u, b) = make_2d_ldu(16, 16, scale, asym);
            let x_ref = fresh_direct_solve(&a, &l, &u, &b);
            let mut x_cached = vec![0.0; b.len()];
            let st = solver.solve(&a, &l, &u, &b, &mut x_cached, &ctrl);
            assert!(st.converged, "DirectLu did not converge at step {step}: {st:?}");
            let max_err = x_cached.iter().zip(&x_ref).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            assert!(max_err < 1e-10, "DirectLu cached mismatch at step {step}: max_err={max_err:.3e}");
        }

        // Unchanged matrix across multiple RHS solves (e.g. PISO / non-orthogonal loops) reuses the numeric Llt factor.
        DirectLu::clear_cache();
        let (a, l, u, b0) = make_2d_ldu(16, 16, 1.3, 0.0);
        for k in 0..4 {
            let bk: Vec<f64> =
                b0.iter().enumerate().map(|(i, &v)| v + 0.25 * (k as f64) * ((i % 5) as f64 - 2.0)).collect();
            let x_ref = fresh_direct_solve(&a, &l, &u, &bk);
            let mut x_cached = vec![0.0; bk.len()];
            let st = solver.solve(&a, &l, &u, &bk, &mut x_cached, &ctrl);
            assert!(st.converged, "DirectLu numeric reuse failed at k={k}: {st:?}");
            let max_err = x_cached.iter().zip(&x_ref).map(|(p, q)| (p - q).abs()).fold(0.0f64, f64::max);
            assert!(max_err < 1e-12, "DirectLu numeric reuse mismatch at k={k}: max_err={max_err:.3e}");
        }
        let facs = DIRECT_LU_CACHE.with(|cell| cell.borrow().as_ref().map_or(0, |c| c.factorizations));
        assert_eq!(facs, 1, "expected 1 numeric factorization across 4 RHS solves, got {facs}");
    }

    #[test]
    fn cached_amg_cg_matches_fresh_reference() {
        let mut cached = AmgCg::default();
        let ctrl = SolverControl { tol: 1e-12, rel_tol: 0.0, max_iter: 500 };

        // 10 consecutive solves on the same mesh (spanning AMG reuse window + automatic rebuild)
        for step in 0..10 {
            let scale = 1.0 + 0.12 * (step as f64);
            let asym = if step >= 8 { 0.6 } else { 0.0 };
            let (a, l, u, b) = make_2d_ldu(20, 20, scale, asym);
            let x_ref = fresh_direct_solve(&a, &l, &u, &b);

            let mut x_cached = vec![0.0; b.len()];
            let st_cached = cached.solve(&a, &l, &u, &b, &mut x_cached, &ctrl);
            assert!(st_cached.converged, "cached AmgCg did not converge at step {step}: {st_cached:?}");

            let mut fresh = AmgCg::default();
            let mut x_fresh = vec![0.0; b.len()];
            let st_fresh = fresh.solve(&a, &l, &u, &b, &mut x_fresh, &ctrl);
            assert!(st_fresh.converged, "fresh AmgCg did not converge at step {step}: {st_fresh:?}");

            let err_ref = x_cached.iter().zip(&x_ref).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            let err_fresh = x_cached.iter().zip(&x_fresh).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            assert!(err_ref < 1e-10, "AmgCg vs direct mismatch at step {step}: {err_ref:.3e}");
            assert!(err_fresh < 1e-10, "AmgCg cached vs fresh mismatch at step {step}: {err_fresh:.3e}");
        }
        // Verify AMG hierarchy was actually reused (fewer rebuilds than total solves)
        let rebuilds = cached.cache.as_ref().map_or(0, |c| c.rebuilds);
        assert!(rebuilds >= 2 && rebuilds <= 4, "unexpected AMG rebuild count: {rebuilds}");
    }
}

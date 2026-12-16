//! Smoothed-aggregation algebraic multigrid (SA-AMG), usable as a stand-alone solver ([`Amg::solve`]) and as a
//! preconditioner for the Krylov methods (one cycle per application, [`Preconditioner`]).
//!
//! Setup per level `l` (Vaněk, Mandel & Brezina 1996, *Computing* 56:179–196; Stüben 2001, *J. Comput. Appl. Math.*
//! 128:281–309, §5):
//! 1. Strength of connection: `j ∈ N_i` when `|a_ij| >= θ_l sqrt(|a_ii a_jj|)`, `θ_l = θ 0.5^l` (Vaněk et al. eq. 3.4).
//! 2. Aggregation in three passes (Vaněk et al. §3): root aggregates `{i} ∪ N_i` of untouched neighbourhoods, then
//!    unassigned nodes join their most strongly connected aggregate, then leftovers form aggregates of their own.
//!    Nodes without strong neighbours (e.g. eliminated Dirichlet rows) are left out of the coarse space.
//! 3. Tentative prolongator `T` from the near-nullspace `B` (default: constants) by a QR factorization per aggregate,
//!    so `B = T B_c` exactly (Vaněk, Brezina & Mandel 2001, *Numer. Math.* 88:559–579, §3).
//! 4. Prolongator smoothing `P = (I − ω D^{-1} A) T`, `ω = 4 / (3 ρ(D^{-1} A))`, `ρ` estimated by power iteration.
//!    Skipped (plain aggregation) for strongly nonsymmetric matrices, see [`Prolongation::Auto`].
//! 5. Galerkin coarse operator `A_c = P^T A P`.
//!
//! The prolongators are real. For a complex matrix they are built from its real part, or from an auxiliary real
//! matrix ([`Amg::with_aux`], e.g. the Laplacian of a shifted Helmholtz operator), and the complex Galerkin product
//! `P^T A P` keeps complex symmetry. Smoothers: Gauss–Seidel (forward before, backward after the coarse correction,
//! so the V-cycle is symmetric and CG-compatible), damped Jacobi or Chebyshev on `D^{-1} A` (parallel). The coarsest
//! level is solved with the `faer` sparse LU.
//!
//! The same hierarchy also runs with classical Ruge–Stüben coarsening (C/F splitting with direct or standard
//! interpolation, [`super::rsamg`]) instead of aggregation: [`Coarsening::RugeStuben`], [`Amg::ruge_stuben`].

use std::time::Instant;

use rayon::prelude::*;

use super::krylov::{Preconditioner, SolveStats, SolverOptions, StopReason};
use super::precond::diagonal_positions;
use super::rsamg::{RsOptions, rs_prolongator};
use super::sparse::{CsrMatrix, ROW_CHUNK, Scalar, axpy, norm2};

/// Relaxation used on every level except the coarsest.
#[derive(Clone, Debug, PartialEq)]
pub enum Smoother {
    /// Gauss–Seidel: forward sweeps before and backward sweeps after the coarse-grid correction (serial).
    GaussSeidel,
    /// Damped Jacobi with `ω = 4 / (3 ρ(D^{-1}A))` (parallel).
    Jacobi,
    /// Chebyshev polynomial of the given degree in `D^{-1}A` on `[ρ/30, 1.1 ρ]` (parallel; Adams, Brezina, Hu &
    /// Tuminaro 2003, *J. Comput. Phys.* 188:593–610). Needs a real positive spectrum of `D^{-1}A`.
    Chebyshev { degree: usize },
}

/// Prolongator construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prolongation {
    /// Smoothed aggregation for (nearly) symmetric matrices; plain aggregation when the matrix is strongly
    /// nonsymmetric (row nonsymmetry `max_i Σ_j |a_ij − a_ji| / |a_ii| > 0.75`, i.e. convection-dominated upwind
    /// discretizations with a cell Péclet number above ~2), where Galerkin coarsening with smoothed prolongators and
    /// `R = P^T` is unstable (Sala & Tuminaro 2008, *SIAM J. Sci. Comput.* 31:143–166).
    Auto,
    /// Smoothed aggregation `P = (I − ω D^{-1} A) T`.
    Smoothed,
    /// Plain (unsmoothed) aggregation `P = T`: robust but with h-dependent convergence on diffusion problems.
    Unsmoothed,
}

/// Coarsening (prolongator construction) of every level.
#[derive(Clone, Debug, PartialEq, Default)]
pub enum Coarsening {
    /// Smoothed / plain aggregation (Vaněk, Mandel & Brezina 1996), see [`Prolongation`].
    #[default]
    Aggregation,
    /// Classical Ruge–Stüben C/F splitting with direct or standard interpolation ([`super::rsamg`]). The
    /// `theta`, `prolongation` and `near_nullspace` options of [`AmgOptions`] are not used.
    RugeStuben(RsOptions),
}

/// Multigrid cycle shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cycle {
    V,
    W,
}

/// Setup and cycle parameters of [`Amg`].
#[derive(Clone, Debug, PartialEq)]
pub struct AmgOptions {
    /// Strength threshold `θ` on the finest level (halved per level).
    pub theta: f64,
    /// Maximum number of levels including the coarsest.
    pub max_levels: usize,
    /// Stop coarsening at or below this many unknowns; the coarsest level is solved directly.
    pub coarse_size: usize,
    pub smoother: Smoother,
    pub pre_sweeps: usize,
    pub post_sweeps: usize,
    pub cycle: Cycle,
    /// Smoothed or plain aggregation.
    pub prolongation: Prolongation,
    /// Near-nullspace vectors of the operator (each of length `n`), e.g. rigid-body modes for elasticity. `None`:
    /// the constant vector (scalar diffusion-type problems).
    pub near_nullspace: Option<Vec<Vec<f64>>>,
    /// Aggregation (default) or classical Ruge–Stüben coarsening.
    pub coarsening: Coarsening,
}

impl Default for AmgOptions {
    fn default() -> Self {
        Self {
            theta: 0.08,
            max_levels: 25,
            coarse_size: 400,
            smoother: Smoother::GaussSeidel,
            pre_sweeps: 1,
            post_sweeps: 1,
            cycle: Cycle::V,
            prolongation: Prolongation::Auto,
            near_nullspace: None,
            coarsening: Coarsening::Aggregation,
        }
    }
}

impl AmgOptions {
    /// Classical Ruge–Stüben AMG with the given coarsening parameters (Gauss–Seidel, V-cycle).
    pub fn ruge_stuben(rs: RsOptions) -> Self {
        Self { coarsening: Coarsening::RugeStuben(rs), coarse_size: 200, ..Default::default() }
    }
}

/// Hierarchy statistics.
#[derive(Clone, Debug, Default)]
pub struct AmgInfo {
    /// `(rows, nonzeros)` per level, finest first, coarsest last.
    pub levels: Vec<(usize, usize)>,
    /// `Σ nnz(A_l) / nnz(A_0)`.
    pub operator_complexity: f64,
    /// `Σ n_l / n_0`.
    pub grid_complexity: f64,
    /// Setup wall time [s].
    pub setup_time: f64,
}

struct Level<T: Scalar> {
    a: CsrMatrix<T>,
    p: CsrMatrix<T>,
    r: CsrMatrix<T>,
    diag_pos: Vec<usize>,
    inv_diag: Vec<T>,
    /// Estimate of `ρ(D^{-1} A)` (real auxiliary operator).
    rho: f64,
}

/// Smoothed-aggregation AMG hierarchy.
pub struct Amg<T: Scalar> {
    levels: Vec<Level<T>>,
    coarse_a: CsrMatrix<T>,
    coarse_lu: T::DirectLu,
    opts: AmgOptions,
    info: AmgInfo,
}

impl<T: Scalar> Amg<T> {
    /// Classical Ruge–Stüben hierarchy for `a` (shorthand for [`AmgOptions::ruge_stuben`]).
    pub fn ruge_stuben(a: &CsrMatrix<T>, rs: &RsOptions) -> Result<Self, String> {
        Self::build(a, None, &AmgOptions::ruge_stuben(rs.clone()))
    }

    /// Builds the hierarchy for `a`, taking the prolongators from the real part of `a`.
    pub fn new(a: &CsrMatrix<T>, opts: &AmgOptions) -> Result<Self, String> {
        Self::build(a, None, opts)
    }

    /// Builds the hierarchy for `a` with prolongators from the real matrix `aux` (same size), e.g. the stiffness
    /// part of a complex shifted Helmholtz operator.
    pub fn with_aux(a: &CsrMatrix<T>, aux: &CsrMatrix<f64>, opts: &AmgOptions) -> Result<Self, String> {
        if aux.nrows() != a.nrows() || aux.ncols() != a.ncols() {
            return Err("AMG: auxiliary matrix size differs".into());
        }
        Self::build(a, Some(aux), opts)
    }

    fn build(a: &CsrMatrix<T>, aux_in: Option<&CsrMatrix<f64>>, opts: &AmgOptions) -> Result<Self, String> {
        let t0 = Instant::now();
        let n0 = a.nrows();
        if a.ncols() != n0 {
            return Err("AMG: matrix must be square".into());
        }
        if n0 == 0 {
            return Err("AMG: empty matrix".into());
        }
        let mut b: Vec<Vec<f64>> = match &opts.near_nullspace {
            Some(v) if !v.is_empty() => {
                if v.iter().any(|c| c.len() != n0) {
                    return Err("AMG: near-nullspace vectors must have the matrix size".into());
                }
                v.clone()
            }
            _ => vec![vec![1.0; n0]],
        };
        let smooth = match opts.prolongation {
            Prolongation::Smoothed => true,
            Prolongation::Unsmoothed => false,
            Prolongation::Auto => match aux_in {
                Some(m) => nonsymmetry(m) <= 0.75,
                None => nonsymmetry(&a.map(|v| v.re())) <= 0.75,
            },
        };
        let mut a_l = a.clone();
        let mut aux_l: Option<CsrMatrix<f64>> = aux_in.cloned();
        let mut levels: Vec<Level<T>> = Vec::new();
        let mut lvl = 0usize;
        while a_l.nrows() > opts.coarse_size.max(1) && levels.len() + 1 < opts.max_levels.max(1) {
            let aux_owned;
            let aux: &CsrMatrix<f64> = match &aux_l {
                Some(m) => m,
                None => {
                    aux_owned = a_l.map(|v| v.re());
                    &aux_owned
                }
            };
            let n = a_l.nrows();
            let diag_aux = aux.diagonal();
            if diag_aux.iter().any(|d| *d == 0.0 || !d.is_finite()) {
                return Err(format!("AMG: zero diagonal on level {lvl}"));
            }
            let rho = spectral_radius_dinv_a(aux, &diag_aux);
            let p_real = if let Coarsening::RugeStuben(rs) = &opts.coarsening {
                let (p, _) = rs_prolongator(aux, rs).map_err(|e| format!("AMG level {lvl}: {e}"))?;
                if p.ncols() == 0 || p.ncols() as f64 > 0.95 * n as f64 {
                    break; // coarsening stalled
                }
                p
            } else {
                let theta = opts.theta * 0.5f64.powi(lvl as i32);
                let (s_ptr, s_col, s_val) = strength(aux, &diag_aux, theta);
                let (agg, n_agg) = aggregate(n, &s_ptr, &s_col, &s_val);
                if n_agg == 0 || n_agg as f64 > 0.95 * n as f64 {
                    break; // coarsening stalled
                }
                let (t, b_c) = tentative(&agg, n_agg, &b)?;
                b = b_c;
                if smooth {
                    let omega = 4.0 / (3.0 * rho);
                    // P = T - ω D^{-1} A T
                    let dinv: Vec<f64> = diag_aux.iter().map(|d| -omega / d).collect();
                    let at = CsrMatrix::from_diagonal(&dinv).matmul(&aux.matmul(&t));
                    t.add_scaled(1.0, &at, 1.0)?
                } else {
                    t
                }
            };
            let p: CsrMatrix<T> = p_real.map(T::from_f64);
            let r: CsrMatrix<T> = p.transpose();
            let ap = a_l.matmul(&p);
            let a_c = r.matmul(&ap);
            let next_aux = aux_l.as_ref().map(|m| {
                let pt = p_real.transpose();
                pt.matmul(&m.matmul(&p_real))
            });
            let diag_pos = diagonal_positions(&a_l).map_err(|e| format!("AMG level {lvl}: {e}"))?;
            let inv_diag: Vec<T> = diag_pos.iter().map(|&p| T::one() / a_l.values()[p]).collect();
            let a_fine = std::mem::replace(&mut a_l, a_c);
            levels.push(Level { a: a_fine, p, r, diag_pos, inv_diag, rho });
            aux_l = next_aux;
            lvl += 1;
        }
        let coarse_lu = T::direct_lu(&a_l).map_err(|e| format!("AMG coarsest level ({} rows): {e}", a_l.nrows()))?;
        let mut info = AmgInfo::default();
        for l in &levels {
            info.levels.push((l.a.nrows(), l.a.nnz()));
        }
        info.levels.push((a_l.nrows(), a_l.nnz()));
        let nnz0 = info.levels[0].1.max(1) as f64;
        let n0f = info.levels[0].0.max(1) as f64;
        info.operator_complexity = info.levels.iter().map(|l| l.1 as f64).sum::<f64>() / nnz0;
        info.grid_complexity = info.levels.iter().map(|l| l.0 as f64).sum::<f64>() / n0f;
        info.setup_time = t0.elapsed().as_secs_f64();
        Ok(Self { levels, coarse_a: a_l, coarse_lu, opts: opts.clone(), info })
    }

    /// Hierarchy statistics.
    pub fn info(&self) -> &AmgInfo {
        &self.info
    }

    /// Number of levels including the coarsest.
    pub fn num_levels(&self) -> usize {
        self.levels.len() + 1
    }

    /// Size of the finest level.
    pub fn n(&self) -> usize {
        self.levels.first().map(|l| l.a.nrows()).unwrap_or(self.coarse_a.nrows())
    }

    /// One multigrid cycle for `A x = b` improving the guess in `x`.
    pub fn cycle(&self, b: &[T], x: &mut [T]) {
        self.cycle_level(0, b, x);
    }

    fn cycle_level(&self, l: usize, b: &[T], x: &mut [T]) {
        if l == self.levels.len() {
            x.copy_from_slice(b);
            T::direct_lu_solve(&self.coarse_lu, x);
            return;
        }
        let lev = &self.levels[l];
        self.smooth(lev, b, x, self.opts.pre_sweeps, true);
        let n = lev.a.nrows();
        let mut r = vec![T::zero(); n];
        lev.a.residual(b, x, &mut r);
        let nc = lev.r.nrows();
        let mut bc = vec![T::zero(); nc];
        lev.r.spmv(&r, &mut bc);
        let mut xc = vec![T::zero(); nc];
        self.cycle_level(l + 1, &bc, &mut xc);
        if self.opts.cycle == Cycle::W && l + 1 < self.levels.len() {
            self.cycle_level(l + 1, &bc, &mut xc);
        }
        lev.p.spmv(&xc, &mut r);
        axpy(T::one(), &r, x);
        self.smooth(lev, b, x, self.opts.post_sweeps, false);
    }

    fn smooth(&self, lev: &Level<T>, b: &[T], x: &mut [T], sweeps: usize, pre: bool) {
        if sweeps == 0 {
            return;
        }
        let a = &lev.a;
        let n = a.nrows();
        match &self.opts.smoother {
            Smoother::GaussSeidel => {
                let rp = a.row_ptr();
                let ci = a.col_idx();
                let v = a.values();
                for _ in 0..sweeps {
                    let mut sweep = |i: usize| {
                        let mut s = b[i];
                        for k in rp[i]..rp[i + 1] {
                            if k != lev.diag_pos[i] {
                                s -= v[k] * x[ci[k]];
                            }
                        }
                        x[i] = s * lev.inv_diag[i];
                    };
                    if pre {
                        (0..n).for_each(&mut sweep);
                    } else {
                        (0..n).rev().for_each(&mut sweep);
                    }
                }
            }
            Smoother::Jacobi => {
                let omega = 4.0 / (3.0 * lev.rho);
                let mut r = vec![T::zero(); n];
                for _ in 0..sweeps {
                    a.residual(b, x, &mut r);
                    scaled_update(x, &r, &lev.inv_diag, omega);
                }
            }
            Smoother::Chebyshev { degree } => {
                let deg = (*degree).max(1);
                let upper = 1.1 * lev.rho;
                let lower = upper / 30.0;
                let theta = 0.5 * (upper + lower);
                let delta = 0.5 * (upper - lower);
                let sigma = theta / delta;
                let mut r = vec![T::zero(); n];
                let mut d = vec![T::zero(); n];
                let mut ad = vec![T::zero(); n];
                for _ in 0..sweeps {
                    // r = D^{-1}(b - A x), d = r / θ
                    a.residual(b, x, &mut r);
                    precond_diag(&mut r, &lev.inv_diag);
                    for (di, ri) in d.iter_mut().zip(&r) {
                        *di = ri.scale(1.0 / theta);
                    }
                    let mut rho_k = 1.0 / sigma;
                    for _ in 1..deg {
                        axpy(T::one(), &d, x);
                        a.spmv(&d, &mut ad);
                        precond_diag(&mut ad, &lev.inv_diag);
                        axpy(-T::one(), &ad, &mut r);
                        let rho_new = 1.0 / (2.0 * sigma - rho_k);
                        let c1 = rho_new * rho_k;
                        let c2 = 2.0 * rho_new / delta;
                        for (di, ri) in d.iter_mut().zip(&r) {
                            *di = di.scale(c1) + ri.scale(c2);
                        }
                        rho_k = rho_new;
                    }
                    axpy(T::one(), &d, x);
                }
            }
        }
    }

    /// Stationary multigrid iteration `x ← x + C(b − A x)` until `||b − A x|| <= max(rtol ||b||, atol)`.
    pub fn solve(&self, b: &[T], x: &mut [T], opts: &SolverOptions) -> SolveStats {
        let t0 = Instant::now();
        let a = self.levels.first().map(|l| &l.a).unwrap_or(&self.coarse_a);
        let n = a.nrows();
        assert_eq!(b.len(), n, "AMG solve: rhs length");
        assert_eq!(x.len(), n, "AMG solve: x length");
        let bnorm = norm2(b);
        let scale = if bnorm > 0.0 { bnorm } else { 1.0 };
        let mut r = vec![T::zero(); n];
        let mut e = vec![T::zero(); n];
        a.residual(b, x, &mut r);
        let mut rn = norm2(&r);
        // with b = 0 the relative tolerance refers to the initial residual
        let target = (opts.rtol * if bnorm > 0.0 { bnorm } else { rn }).max(opts.atol);
        let mut hist = Vec::new();
        if opts.history {
            hist.push(rn / scale);
        }
        let mut it = 0usize;
        let mut breakdown = None;
        while rn > target && it < opts.max_iter {
            e.iter_mut().for_each(|v| *v = T::zero());
            self.cycle(&r, &mut e);
            axpy(T::one(), &e, x);
            a.residual(b, x, &mut r);
            rn = norm2(&r);
            it += 1;
            if opts.history {
                hist.push(rn / scale);
            }
            if !rn.is_finite() {
                breakdown = Some("non-finite residual (AMG cycle diverged)".to_string());
                break;
            }
        }
        let converged = rn <= target;
        let reason = match breakdown {
            Some(m) => StopReason::Breakdown(m),
            None if converged => StopReason::Converged,
            None => StopReason::MaxIterations,
        };
        SolveStats {
            method: format!(
                "{}({:?}-cycle, {} levels)",
                if matches!(self.opts.coarsening, Coarsening::RugeStuben(_)) { "rs-amg" } else { "amg" },
                self.opts.cycle,
                self.num_levels()
            ),
            converged,
            reason,
            iterations: it,
            residual_norm: rn,
            rhs_norm: bnorm,
            relative_residual: rn / scale,
            history: hist,
            solve_time: t0.elapsed().as_secs_f64(),
        }
    }
}

impl<T: Scalar> Preconditioner<T> for Amg<T> {
    fn apply(&self, r: &[T], z: &mut [T]) {
        z.iter_mut().for_each(|v| *v = T::zero());
        self.cycle(r, z);
    }
    fn name(&self) -> String {
        match self.opts.coarsening {
            Coarsening::Aggregation => format!("sa-amg({} levels)", self.num_levels()),
            Coarsening::RugeStuben(_) => format!("rs-amg({} levels)", self.num_levels()),
        }
    }
}

fn scaled_update<T: Scalar>(x: &mut [T], r: &[T], inv_diag: &[T], omega: f64) {
    x.par_chunks_mut(ROW_CHUNK).zip(r.par_chunks(ROW_CHUNK)).zip(inv_diag.par_chunks(ROW_CHUNK)).for_each(
        |((xc, rc), dc)| {
            for ((xi, ri), di) in xc.iter_mut().zip(rc).zip(dc) {
                *xi += (*ri * *di).scale(omega);
            }
        },
    );
}

fn precond_diag<T: Scalar>(r: &mut [T], inv_diag: &[T]) {
    r.par_chunks_mut(ROW_CHUNK).zip(inv_diag.par_chunks(ROW_CHUNK)).for_each(|(rc, dc)| {
        for (ri, di) in rc.iter_mut().zip(dc) {
            *ri *= *di;
        }
    });
}

/// Row nonsymmetry measure `max_i Σ_j |a_ij − a_ji| / |a_ii|` (0 for symmetric matrices).
pub fn nonsymmetry(a: &CsrMatrix<f64>) -> f64 {
    let at = a.transpose();
    let mut worst = 0.0f64;
    for i in 0..a.nrows() {
        let (ca, va) = a.row(i);
        let (cb, vb) = at.row(i);
        let (mut p, mut q) = (0usize, 0usize);
        let mut s = 0.0;
        let mut d = 0.0;
        while p < ca.len() || q < cb.len() {
            if q >= cb.len() || (p < ca.len() && ca[p] < cb[q]) {
                s += va[p].abs();
                if ca[p] == i {
                    d = va[p].abs();
                }
                p += 1;
            } else if p >= ca.len() || cb[q] < ca[p] {
                s += vb[q].abs();
                q += 1;
            } else {
                s += (va[p] - vb[q]).abs();
                if ca[p] == i {
                    d = va[p].abs();
                }
                p += 1;
                q += 1;
            }
        }
        if d > 0.0 {
            worst = worst.max(s / d);
        }
    }
    worst
}

/// Strong connections `|a_ij| >= θ sqrt(|a_ii a_jj|)`, `j ≠ i`: CSR pattern plus the strength `|a_ij| / sqrt(...)`.
fn strength(a: &CsrMatrix<f64>, diag: &[f64], theta: f64) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let n = a.nrows();
    let mut ptr = Vec::with_capacity(n + 1);
    ptr.push(0usize);
    let mut col = Vec::with_capacity(a.nnz());
    let mut val = Vec::with_capacity(a.nnz());
    for i in 0..n {
        let (c, v) = a.row(i);
        for (&j, &aij) in c.iter().zip(v) {
            if j == i || aij == 0.0 {
                continue;
            }
            let s = aij.abs() / (diag[i] * diag[j]).abs().sqrt();
            if s >= theta {
                col.push(j);
                val.push(s);
            }
        }
        ptr.push(col.len());
    }
    (ptr, col, val)
}

/// Three-pass aggregation. Returns the aggregate of every node (`usize::MAX`: not aggregated) and the count.
fn aggregate(n: usize, ptr: &[usize], col: &[usize], val: &[f64]) -> (Vec<usize>, usize) {
    const NONE: usize = usize::MAX;
    let mut agg = vec![NONE; n];
    let mut n_agg = 0usize;
    // pass 1: root aggregates of untouched neighbourhoods
    for i in 0..n {
        if agg[i] != NONE || ptr[i] == ptr[i + 1] {
            continue;
        }
        if col[ptr[i]..ptr[i + 1]].iter().all(|&j| agg[j] == NONE) {
            agg[i] = n_agg;
            for &j in &col[ptr[i]..ptr[i + 1]] {
                agg[j] = n_agg;
            }
            n_agg += 1;
        }
    }
    // pass 2: join the most strongly connected pass-1 aggregate
    let snapshot = agg.clone();
    for i in 0..n {
        if agg[i] != NONE {
            continue;
        }
        let mut best = NONE;
        let mut best_s = -1.0;
        for k in ptr[i]..ptr[i + 1] {
            let j = col[k];
            if snapshot[j] != NONE && val[k] > best_s {
                best_s = val[k];
                best = snapshot[j];
            }
        }
        if best != NONE {
            agg[i] = best;
        }
    }
    // pass 3: leftovers with strong neighbours form new aggregates
    for i in 0..n {
        if agg[i] != NONE || ptr[i] == ptr[i + 1] {
            continue;
        }
        agg[i] = n_agg;
        for &j in &col[ptr[i]..ptr[i + 1]] {
            if agg[j] == NONE {
                agg[j] = n_agg;
            }
        }
        n_agg += 1;
    }
    (agg, n_agg)
}

/// Tentative prolongator from the near-nullspace `b` (columns): per aggregate a thin QR of the rows of `b`
/// (modified Gram–Schmidt, rank-deficient columns dropped). Returns `T` and the coarse near-nullspace `B_c` with
/// `b = T B_c` on aggregated nodes.
fn tentative(agg: &[usize], n_agg: usize, b: &[Vec<f64>]) -> Result<(CsrMatrix<f64>, Vec<Vec<f64>>), String> {
    let n = agg.len();
    let k = b.len();
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n_agg];
    for (i, &a) in agg.iter().enumerate() {
        if a != usize::MAX {
            members[a].push(i);
        }
    }
    let mut trips: Vec<(usize, usize, f64)> = Vec::with_capacity(n * k);
    let mut bc_rows: Vec<Vec<f64>> = Vec::new(); // one row (length k) per coarse dof
    let mut nc = 0usize;
    for mem in &members {
        let m = mem.len();
        // q columns (length m) kept so far, with their coarse index
        let mut qs: Vec<Vec<f64>> = Vec::with_capacity(k);
        let mut rrows: Vec<Vec<f64>> = Vec::with_capacity(k);
        for c in 0..k {
            let mut v: Vec<f64> = mem.iter().map(|&i| b[c][i]).collect();
            let v0 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            let mut coeffs = vec![0.0; qs.len()];
            for (qi, q) in qs.iter().enumerate() {
                let d: f64 = q.iter().zip(&v).map(|(a, b)| a * b).sum();
                coeffs[qi] = d;
                for (vj, qj) in v.iter_mut().zip(q) {
                    *vj -= d * qj;
                }
            }
            for (qi, cf) in coeffs.iter().enumerate() {
                rrows[qi][c] = *cf;
            }
            let vn = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if vn > 1e-10 * v0.max(1e-300) && vn > 0.0 && qs.len() < m {
                v.iter_mut().for_each(|x| *x /= vn);
                qs.push(v);
                let mut row = vec![0.0; k];
                row[c] = vn;
                rrows.push(row);
            }
        }
        for (qi, q) in qs.iter().enumerate() {
            for (li, &i) in mem.iter().enumerate() {
                if q[li] != 0.0 {
                    trips.push((i, nc + qi, q[li]));
                }
            }
        }
        nc += qs.len();
        bc_rows.extend(rrows);
    }
    if nc == 0 {
        return Err("AMG: empty coarse space".into());
    }
    let t = CsrMatrix::from_triplets(n, nc, &trips)?;
    let bc: Vec<Vec<f64>> = (0..k).map(|c| bc_rows.iter().map(|row| row[c]).collect()).collect();
    Ok((t, bc))
}

/// Estimate of `ρ(D^{-1} A)` by 20 power iterations on `D^{-1} A` (deterministic start vector), with the
/// Gershgorin bound `max_i Σ_j |a_ij| / |a_ii|` as an upper cap.
fn spectral_radius_dinv_a(a: &CsrMatrix<f64>, diag: &[f64]) -> f64 {
    let n = a.nrows();
    let gersh = (0..n)
        .map(|i| {
            let (_, v) = a.row(i);
            v.iter().map(|x| x.abs()).sum::<f64>() / diag[i].abs()
        })
        .fold(0.0f64, f64::max);
    let mut x: Vec<f64> =
        (0..n).map(|i| 1.0 + 0.5 * (((i as u64).wrapping_mul(2654435761) % 1000) as f64 / 1000.0 - 0.5)).collect();
    let mut y = vec![0.0; n];
    let mut lam = 0.0;
    for _ in 0..20 {
        a.spmv(&x, &mut y);
        for (yi, di) in y.iter_mut().zip(diag) {
            *yi /= di;
        }
        let xn = norm2(&x);
        let yn = norm2(&y);
        if yn == 0.0 || xn == 0.0 {
            break;
        }
        lam = yn / xn;
        let s = 1.0 / yn;
        for (xi, yi) in x.iter_mut().zip(&y) {
            *xi = yi * s;
        }
    }
    if !(lam > 0.0) || !lam.is_finite() {
        lam = gersh;
    }
    lam.min(gersh).max(1e-300)
}

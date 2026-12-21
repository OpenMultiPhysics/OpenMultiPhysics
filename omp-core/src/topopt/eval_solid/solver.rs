//! Linear solver configuration, reusable factorizations, material interpolation, and cyclic symmetry.

use std::f64::consts::PI;
use std::fmt;

use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Llt, SymbolicLlt};
use faer::sparse::{SparseColMat, Triplet};
use faer::{Mat, Side};
use rayon::prelude::*;

use crate::pde::amg::{Amg, AmgOptions, Coarsening, Cycle, Prolongation, Smoother};
use crate::pde::krylov::{SolverOptions, cg};
use crate::pde::precond::Jacobi;
use crate::pde::rsamg::RsOptions;
use crate::pde::solid::cyclic::CyclicSymmetry;
use crate::pde::sparse::CsrMatrix;

use super::workspace::SolidFemWorkspace;

/// Default free-DOF cutoff above which [`SolidLinearSolver::Auto`] switches from sparse
/// Cholesky to AMG-preconditioned CG.
pub const DEFAULT_CHOLESKY_MAX_FREE_DOFS: usize = 50_000;

// =================================================================================================
// Solver Configuration & Reusable Factorizations
// =================================================================================================

/// Linear solver selection for symmetric positive definite structural and thermal systems.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SolidLinearSolver {
    /// Uses `faer` sparse Cholesky (`Llt` with cached `SymbolicLlt`) when `n_free <= threshold`,
    /// switching automatically to AMG-PCG (with Jacobi-PCG fallback) for larger problems.
    #[default]
    Auto,
    /// `faer` sparse Cholesky (`Llt` with cached `SymbolicLlt`).
    SparseCholesky,
    /// Algebraic multigrid preconditioned CG (`omp::pde::amg` / `rsamg` + `cg`), with
    /// automatic Jacobi-PCG fallback on setup or convergence failure.
    AmgCg,
    /// Jacobi-preconditioned Conjugate Gradient.
    JacobiCg,
}

/// Solver tolerances and dispatch threshold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolidSolverOptions {
    pub solver: SolidLinearSolver,
    pub cg_rtol: f64,
    pub cg_max_iter: usize,
    pub cholesky_threshold: usize,
}

impl Default for SolidSolverOptions {
    fn default() -> Self {
        Self {
            solver: SolidLinearSolver::Auto,
            cg_rtol: 1e-8,
            cg_max_iter: 20_000,
            cholesky_threshold: DEFAULT_CHOLESKY_MAX_FREE_DOFS,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MatrixKind {
    Stiffness,
    Thermal,
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct FixedCscPatternKey {
    pub(super) kind: MatrixKind,
    pub(super) n_nodes: usize,
    pub(super) n_elems: usize,
    pub(super) dpn: usize,
    pub(super) stride_1d: usize,
    pub(super) elems_hash: u64,
    pub(super) n_reduced: usize,
    pub(super) dof_to_red: Vec<usize>,
    pub(super) extra_trips: Vec<(u32, u32, u64)>,
}

pub(super) struct FixedCscPattern {
    pub(super) key: FixedCscPatternKey,
    pub(super) mat: SparseColMat<usize, f64>,
    pub(super) sym_llt: Option<SymbolicLlt<usize>>,
    pub(super) elem_slots: Vec<u32>,
    pub(super) extra_slots: Vec<(u32, f64)>,
}

impl FixedCscPattern {
    pub(super) fn build(
        key: FixedCscPatternKey,
        ws: &SolidFemWorkspace,
        red: &CyclicStaticReduction,
        extra_trips: &[(u32, u32, f64)],
    ) -> Result<Self, String> {
        let n_red = red.n_reduced;
        let stride_1d = key.stride_1d;
        if stride_1d > 30 {
            return Err(format!("FixedCscPattern supports stride_1d <= 30 (got {stride_1d})"));
        }
        let stride_2d = stride_1d * stride_1d;
        let mut col_rows: Vec<Vec<u32>> = vec![Vec::new(); n_red];

        let active_elems = &ws.active_elems;
        if key.kind == MatrixKind::Stiffness {
            let mut rd = vec![usize::MAX; stride_1d];
            for ei in 0..ws.n_elems {
                if !active_elems.as_ref().is_none_or(|m| m[ei]) {
                    continue;
                }
                let mut p = 0;
                for &nd in &ws.elems[ei] {
                    let base = nd as usize * ws.dpn;
                    for c in 0..ws.dpn {
                        rd[p] = red.dof_to_red[base + c];
                        p += 1;
                    }
                }
                for c in 0..stride_1d {
                    let col = rd[c];
                    if col == usize::MAX {
                        continue;
                    }
                    let col_vec = &mut col_rows[col];
                    for r in 0..stride_1d {
                        let row = rd[r];
                        if row != usize::MAX {
                            col_vec.push(row as u32);
                        }
                    }
                }
            }
        } else {
            let mut rd = vec![usize::MAX; stride_1d];
            for ei in 0..ws.n_elems {
                if !active_elems.as_ref().is_none_or(|m| m[ei]) {
                    continue;
                }
                for (a, &nd) in ws.elems[ei].iter().enumerate() {
                    rd[a] = red.dof_to_red[nd as usize];
                }
                for c in 0..stride_1d {
                    let col = rd[c];
                    if col == usize::MAX {
                        continue;
                    }
                    let col_vec = &mut col_rows[col];
                    for r in 0..stride_1d {
                        let row = rd[r];
                        if row != usize::MAX {
                            col_vec.push(row as u32);
                        }
                    }
                }
            }
        }

        for &(i, j, _) in extra_trips {
            let ri = red.dof_to_red[i as usize];
            let rj = red.dof_to_red[j as usize];
            if ri != usize::MAX && rj != usize::MAX {
                col_rows[rj].push(ri as u32);
            }
        }

        col_rows.par_iter_mut().for_each(|rows| {
            rows.sort_unstable();
            rows.dedup();
        });

        let nnz_sym: usize = col_rows.iter().map(|v| v.len()).sum();
        let mut dedup_trips = Vec::with_capacity(nnz_sym);
        for (col, rows) in col_rows.iter().enumerate() {
            for &row in rows {
                dedup_trips.push(Triplet::new(row as usize, col, 0.0));
            }
        }
        drop(col_rows);

        let mat = SparseColMat::<usize, f64>::try_new_from_triplets(n_red, n_red, &dedup_trips)
            .map_err(|e| format!("fixed pattern sparse assembly failed: {e:?}"))?;
        drop(dedup_trips);

        let elem_slots: Vec<u32> = {
            let symbolic = mat.symbolic();
            let raw_rows = symbolic.row_idx();
            let mut slots = vec![u32::MAX; ws.n_elems * stride_2d];
            slots.par_chunks_mut(stride_2d).enumerate().for_each(|(ei, e_slots)| {
                if !active_elems.as_ref().is_none_or(|m| m[ei]) {
                    return;
                }
                let mut rd = [usize::MAX; 30];
                if key.kind == MatrixKind::Stiffness {
                    let mut p = 0;
                    for &nd in &ws.elems[ei] {
                        let base = nd as usize * ws.dpn;
                        for c in 0..ws.dpn {
                            rd[p] = red.dof_to_red[base + c];
                            p += 1;
                        }
                    }
                } else {
                    for (a, &nd) in ws.elems[ei].iter().enumerate() {
                        rd[a] = red.dof_to_red[nd as usize];
                    }
                }
                for c in 0..stride_1d {
                    let col = rd[c];
                    if col == usize::MAX {
                        continue;
                    }
                    let range = symbolic.col_range(col);
                    let rows = &raw_rows[range.clone()];
                    for r in 0..stride_1d {
                        let row = rd[r];
                        if row != usize::MAX {
                            let pos = rows.binary_search(&row).expect("CSC pattern missing entry");
                            e_slots[r * stride_1d + c] = (range.start + pos) as u32;
                        }
                    }
                }
            });
            slots
        };

        let extra_slots: Vec<(u32, f64)> = {
            let symbolic = mat.symbolic();
            let raw_rows = symbolic.row_idx();
            let mut raw: Vec<(u32, f64)> = Vec::new();
            for &(i, j, v) in extra_trips {
                if v == 0.0 {
                    continue;
                }
                let ri = red.dof_to_red[i as usize];
                let rj = red.dof_to_red[j as usize];
                if ri != usize::MAX && rj != usize::MAX {
                    let range = symbolic.col_range(rj);
                    let rows = &raw_rows[range.clone()];
                    let pos = rows.binary_search(&ri).expect("CSC pattern missing extra entry");
                    raw.push(((range.start + pos) as u32, v));
                }
            }
            raw.sort_unstable_by_key(|&(slot, _)| slot);
            let mut merged: Vec<(u32, f64)> = Vec::with_capacity(raw.len());
            for (slot, val) in raw {
                if let Some(last) = merged.last_mut()
                    && last.0 == slot
                {
                    last.1 += val;
                } else {
                    merged.push((slot, val));
                }
            }
            merged
        };

        Ok(Self { key, mat, sym_llt: None, elem_slots, extra_slots })
    }

    pub(super) fn assemble_into(&mut self, unit_mats: &[Vec<f64>], elem_scales: &[f64]) {
        let stride_2d = self.key.stride_1d * self.key.stride_1d;
        let vals = self.mat.val_mut();
        vals.fill(0.0);
        for ei in 0..self.key.n_elems {
            let s_e = elem_scales[ei];
            let u_mat = &unit_mats[ei];
            if u_mat.is_empty() {
                continue;
            }
            let slots = &self.elem_slots[ei * stride_2d..(ei + 1) * stride_2d];
            for p in 0..stride_2d {
                let slot = slots[p];
                if slot != u32::MAX {
                    vals[slot as usize] += s_e * u_mat[p];
                }
            }
        }
        for &(slot, val) in &self.extra_slots {
            vals[slot as usize] += val;
        }
    }
}

/// Cached symbolic Cholesky and fixed-mesh CSC scatter patterns reused across topology
/// optimization iterations.
#[derive(Default)]
pub struct SolidSolverCache {
    pub(super) symbolic_llt: Option<(usize, usize, SymbolicLlt<usize>)>,
    pub(super) stiffness_pattern: Option<FixedCscPattern>,
    pub(super) thermal_pattern: Option<FixedCscPattern>,
}

impl fmt::Debug for SolidSolverCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cached = self.symbolic_llt.as_ref().map(|(n, nnz, _)| (*n, *nnz));
        let stiff = self.stiffness_pattern.as_ref().map(|p| (p.key.n_reduced, p.mat.compute_nnz()));
        let therm = self.thermal_pattern.as_ref().map(|p| (p.key.n_reduced, p.mat.compute_nnz()));
        f.debug_struct("SolidSolverCache")
            .field("symbolic_llt_dims", &cached)
            .field("stiffness_pattern_dims", &stiff)
            .field("thermal_pattern_dims", &therm)
            .finish()
    }
}

/// Summary of a linear solve (forward + adjoint share the same factorization/preconditioner).
#[derive(Clone, Debug, Default)]
pub struct LinearSolveSummary {
    pub backend: String,
    pub iterations: usize,
    pub relative_residual: f64,
}

pub(super) enum FactorizedSpd {
    Empty,
    Cholesky(Llt<usize, f64>, usize),
    AmgCg { csr: CsrMatrix<f64>, pre: Amg<f64>, opts: SolverOptions, info: LinearSolveSummary },
    JacobiCg { csr: CsrMatrix<f64>, pre: Jacobi<f64>, opts: SolverOptions, info: LinearSolveSummary },
}

impl FactorizedSpd {
    #[inline]
    pub(super) fn resolve_solver(n: usize, opts: &SolidSolverOptions) -> SolidLinearSolver {
        match opts.solver {
            SolidLinearSolver::Auto => {
                if n <= opts.cholesky_threshold {
                    SolidLinearSolver::SparseCholesky
                } else {
                    SolidLinearSolver::AmgCg
                }
            }
            s => s,
        }
    }

    pub(super) fn build_cg_from_csr(
        csr: CsrMatrix<f64>,
        dpn: usize,
        rbm_src: Option<(&CyclicStaticReduction, &[[f64; 3]])>,
        opts: &SolidSolverOptions,
        use_amg: bool,
    ) -> Result<Self, String> {
        let cg_opts = SolverOptions {
            rtol: opts.cg_rtol,
            atol: 0.0,
            max_iter: opts.cg_max_iter.max(100),
            restart: 50,
            history: false,
        };
        if !use_amg {
            let pre = Jacobi::new(&csr)?;
            return Ok(Self::JacobiCg {
                csr,
                pre,
                opts: cg_opts,
                info: LinearSolveSummary { backend: "jacobi+cg".into(), iterations: 0, relative_residual: 0.0 },
            });
        }
        let amg_res = if dpn == 1 {
            Amg::ruge_stuben(&csr, &RsOptions::default()).or_else(|_| {
                let amg_opts = AmgOptions::default();
                Amg::new(&csr, &amg_opts)
            })
        } else {
            let near_nullspace = rbm_src.map(|(red, nodes)| red.rigid_body_near_nullspace(nodes));
            let amg_opts = AmgOptions {
                theta: 0.08,
                max_levels: 25,
                coarse_size: 400,
                smoother: Smoother::GaussSeidel,
                pre_sweeps: 1,
                post_sweeps: 1,
                cycle: Cycle::V,
                prolongation: Prolongation::Auto,
                near_nullspace,
                coarsening: Coarsening::Aggregation,
            };
            Amg::new(&csr, &amg_opts)
        };
        match amg_res {
            Ok(pre) => Ok(Self::AmgCg {
                csr,
                pre,
                opts: cg_opts,
                info: LinearSolveSummary {
                    backend: if dpn == 1 { "rsamg+cg".into() } else { "sa-amg+cg".into() },
                    iterations: 0,
                    relative_residual: 0.0,
                },
            }),
            Err(_) => {
                let pre = Jacobi::new(&csr)?;
                Ok(Self::JacobiCg {
                    csr,
                    pre,
                    opts: cg_opts,
                    info: LinearSolveSummary {
                        backend: "jacobi+cg(fallback)".into(),
                        iterations: 0,
                        relative_residual: 0.0,
                    },
                })
            }
        }
    }

    pub(super) fn build(
        n: usize,
        trips: &[(usize, usize, f64)],
        dpn: usize,
        rbm_src: Option<(&CyclicStaticReduction, &[[f64; 3]])>,
        opts: &SolidSolverOptions,
        cache: &mut SolidSolverCache,
    ) -> Result<Self, String> {
        if n == 0 {
            return Ok(Self::Empty);
        }
        let effective = Self::resolve_solver(n, opts);

        match effective {
            SolidLinearSolver::SparseCholesky => {
                let f_trips: Vec<Triplet<usize, usize, f64>> =
                    trips.iter().map(|&(i, j, v)| Triplet::new(i, j, v)).collect();
                let mat = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &f_trips)
                    .map_err(|e| format!("sparse Cholesky assembly failed: {e:?}"))?;
                let nnz = mat.compute_nnz();
                let need_new = !matches!(
                    cache.symbolic_llt,
                    Some((gn, gnnz, _)) if gn == n && gnnz == nnz
                );
                if need_new {
                    let sym = SymbolicLlt::try_new(mat.symbolic(), Side::Lower)
                        .map_err(|e| format!("symbolic Cholesky failed: {e:?}"))?;
                    cache.symbolic_llt = Some((n, nnz, sym));
                }
                let sym = cache.symbolic_llt.as_ref().unwrap().2.clone();
                let llt = match Llt::try_new_with_symbolic(sym, mat.as_ref(), Side::Lower) {
                    Ok(f) => f,
                    Err(_) => {
                        let sym2 = SymbolicLlt::try_new(mat.symbolic(), Side::Lower)
                            .map_err(|e| format!("symbolic Cholesky retry failed: {e:?}"))?;
                        let f2 = Llt::try_new_with_symbolic(sym2.clone(), mat.as_ref(), Side::Lower)
                            .map_err(|e| format!("numeric Cholesky failed (indefinite or singular system?): {e:?}"))?;
                        cache.symbolic_llt = Some((n, nnz, sym2));
                        f2
                    }
                };
                Ok(Self::Cholesky(llt, n))
            }
            SolidLinearSolver::AmgCg => {
                let csr = CsrMatrix::<f64>::from_triplets(n, n, trips)?;
                Self::build_cg_from_csr(csr, dpn, rbm_src, opts, true)
            }
            SolidLinearSolver::JacobiCg => {
                let csr = CsrMatrix::<f64>::from_triplets(n, n, trips)?;
                Self::build_cg_from_csr(csr, dpn, rbm_src, opts, false)
            }
            SolidLinearSolver::Auto => unreachable!(),
        }
    }

    pub(super) fn build_from_pattern(
        pat: &mut FixedCscPattern,
        dpn: usize,
        rbm_src: Option<(&CyclicStaticReduction, &[[f64; 3]])>,
        opts: &SolidSolverOptions,
    ) -> Result<Self, String> {
        let n = pat.key.n_reduced;
        if n == 0 {
            return Ok(Self::Empty);
        }
        let effective = Self::resolve_solver(n, opts);
        match effective {
            SolidLinearSolver::SparseCholesky => {
                if pat.sym_llt.is_none() {
                    let sym = SymbolicLlt::try_new(pat.mat.symbolic(), Side::Lower)
                        .map_err(|e| format!("symbolic Cholesky failed: {e:?}"))?;
                    pat.sym_llt = Some(sym);
                }
                let sym = pat.sym_llt.as_ref().unwrap().clone();
                let llt = Llt::try_new_with_symbolic(sym, pat.mat.as_ref(), Side::Lower)
                    .map_err(|e| format!("numeric Cholesky failed (indefinite or singular system?): {e:?}"))?;
                Ok(Self::Cholesky(llt, n))
            }
            SolidLinearSolver::AmgCg | SolidLinearSolver::JacobiCg => {
                // Symmetric matrix: CSC columns match CSR rows directly.
                let symbolic = pat.mat.symbolic();
                let nnz = pat.mat.compute_nnz();
                let mut row_ptr = Vec::with_capacity(n + 1);
                row_ptr.push(0usize);
                let mut col_idx = Vec::with_capacity(nnz);
                let mut vals = Vec::with_capacity(nnz);
                let raw_rows = symbolic.row_idx();
                let raw_vals = pat.mat.val();
                for col in 0..n {
                    let r = symbolic.col_range(col);
                    col_idx.extend_from_slice(&raw_rows[r.clone()]);
                    vals.extend_from_slice(&raw_vals[r]);
                    row_ptr.push(col_idx.len());
                }
                let csr = CsrMatrix::<f64>::new(n, n, row_ptr, col_idx, vals)?;
                Self::build_cg_from_csr(csr, dpn, rbm_src, opts, effective == SolidLinearSolver::AmgCg)
            }
            SolidLinearSolver::Auto => unreachable!(),
        }
    }

    pub(super) fn solve(&self, rhs: &[f64]) -> Result<(Vec<f64>, LinearSolveSummary), String> {
        match self {
            Self::Empty => {
                Ok((vec![], LinearSolveSummary { backend: "empty".into(), iterations: 0, relative_residual: 0.0 }))
            }
            Self::Cholesky(llt, n) => {
                if rhs.len() != *n {
                    return Err(format!("Cholesky RHS length {} != {}", rhs.len(), n));
                }
                let bm = Mat::<f64>::from_fn(*n, 1, |i, _| rhs[i]);
                let xm = llt.solve(&bm);
                let sol: Vec<f64> = (0..*n).map(|i| xm[(i, 0)]).collect();
                if sol.iter().any(|v| !v.is_finite()) {
                    return Err("sparse Cholesky returned non-finite displacements".into());
                }
                Ok((sol, LinearSolveSummary { backend: "faer_llt".into(), iterations: 1, relative_residual: 0.0 }))
            }
            Self::AmgCg { csr, pre, opts, info } => {
                let n = rhs.len();
                let mut x = vec![0.0; n];
                let stats = cg(csr, rhs, &mut x, pre, opts);
                if (stats.converged || stats.relative_residual <= 1e-4) && x.iter().all(|v| v.is_finite()) {
                    return Ok((
                        x,
                        LinearSolveSummary {
                            backend: info.backend.clone(),
                            iterations: stats.iterations,
                            relative_residual: stats.relative_residual,
                        },
                    ));
                }
                let jac = Jacobi::new(csr)?;
                let mut x_jac = vec![0.0; n];
                let st2 = cg(csr, rhs, &mut x_jac, &jac, opts);
                if (!st2.converged && st2.relative_residual > 1e-4) || x_jac.iter().any(|v| !v.is_finite()) {
                    return Err(format!(
                        "AMG-PCG and Jacobi-PCG failed to converge (rel_res={:.3e})",
                        st2.relative_residual
                    ));
                }
                Ok((
                    x_jac,
                    LinearSolveSummary {
                        backend: "jacobi+cg(fallback)".into(),
                        iterations: st2.iterations,
                        relative_residual: st2.relative_residual,
                    },
                ))
            }
            Self::JacobiCg { csr, pre, opts, info } => {
                let n = rhs.len();
                let mut x = vec![0.0; n];
                let stats = cg(csr, rhs, &mut x, pre, opts);
                if (!stats.converged && stats.relative_residual > 1e-4) || x.iter().any(|v| !v.is_finite()) {
                    return Err(format!("Jacobi-PCG did not converge (rel_res={:.3e})", stats.relative_residual));
                }
                Ok((
                    x,
                    LinearSolveSummary {
                        backend: info.backend.clone(),
                        iterations: stats.iterations,
                        relative_residual: stats.relative_residual,
                    },
                ))
            }
        }
    }

    pub(super) fn solve_multi(&self, rhs_list: &[Vec<f64>]) -> Result<(Vec<Vec<f64>>, LinearSolveSummary), String> {
        if rhs_list.is_empty() {
            return Ok((vec![], LinearSolveSummary::default()));
        }
        if let Self::Cholesky(llt, n) = self {
            let nrhs = rhs_list.len();
            for r in rhs_list {
                if r.len() != *n {
                    return Err(format!("Cholesky RHS length {} != {}", r.len(), n));
                }
            }
            let bm = Mat::<f64>::from_fn(*n, nrhs, |i, j| rhs_list[j][i]);
            let xm = llt.solve(&bm);
            let mut sols = Vec::with_capacity(nrhs);
            for j in 0..nrhs {
                let col: Vec<f64> = (0..*n).map(|i| xm[(i, j)]).collect();
                if col.iter().any(|v| !v.is_finite()) {
                    return Err("sparse Cholesky returned non-finite solution".into());
                }
                sols.push(col);
            }
            return Ok((
                sols,
                LinearSolveSummary { backend: "faer_llt".into(), iterations: 1, relative_residual: 0.0 },
            ));
        }
        let mut sols = Vec::with_capacity(rhs_list.len());
        let mut worst_info = LinearSolveSummary::default();
        for r in rhs_list {
            let (x, info) = self.solve(r)?;
            worst_info.backend = info.backend;
            worst_info.iterations += info.iterations;
            worst_info.relative_residual = worst_info.relative_residual.max(info.relative_residual);
            sols.push(x);
        }
        Ok((sols, worst_info))
    }
}

// =================================================================================================
// Material Interpolation & Aggregation Rules
// =================================================================================================

/// Elastic modulus interpolation law $E_e(\bar{\rho}_e)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StiffnessInterpolation {
    /// Modified SIMP: $E_e = E_{\min} + \bar{\rho}_e^p (E_0 - E_{\min})$.
    Simp { p: f64, e0: f64, e_min: f64 },
    /// Rational Approximation of Material Properties (Stolpe & Svanberg 2001):
    /// $E_e = E_{\min} + \frac{\bar{\rho}_e}{1 + q(1 - \bar{\rho}_e)}(E_0 - E_{\min})$.
    Ramp { q: f64, e0: f64, e_min: f64 },
}

impl StiffnessInterpolation {
    /// Evaluates `(E_e, dE_e/drho_e)` at physical density `rho` clamped to `[0, 1]`.
    #[inline]
    pub fn eval(self, rho: f64) -> (f64, f64) {
        let r = rho.clamp(0.0, 1.0);
        match self {
            Self::Simp { p, e0, e_min } => {
                let de = e0 - e_min;
                if p == 1.0 {
                    (e_min + r * de, de)
                } else if r <= 0.0 && p > 1.0 {
                    (e_min, 0.0)
                } else {
                    (e_min + r.powf(p) * de, p * r.powf(p - 1.0) * de)
                }
            }
            Self::Ramp { q, e0, e_min } => {
                let de = e0 - e_min;
                let denom = 1.0 + q * (1.0 - r);
                let val = e_min + (r / denom) * de;
                let deriv = ((1.0 + q) / (denom * denom)) * de;
                (val, deriv)
            }
        }
    }
}

/// Mass density interpolation law $\rho_e(\bar{\rho}_e)$ for modal optimization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MassInterpolation {
    /// Linear interpolation $\rho_e = \rho_{\min} + \bar{\rho}_e(\rho_0 - \rho_{\min})$.
    Linear { rho0: f64, rho_min: f64 },
    /// Power-law SIMP mass $\rho_e = \rho_{\min} + \bar{\rho}_e^p(\rho_0 - \rho_{\min})$.
    Simp { p: f64, rho0: f64, rho_min: f64 },
    /// Pedersen (2000) piecewise interpolation suppressing localized void vibration modes:
    /// linear for $\bar{\rho} \ge \text{threshold}$, power-law $\bar{\rho}^{p_{\text{low}}}$ below.
    Pedersen { p_low: f64, threshold: f64, rho0: f64, rho_min: f64 },
}

impl MassInterpolation {
    /// Evaluates `(rho_e, drho_e/d_bar_rho)` at `rho` clamped to `[0, 1]`.
    #[inline]
    pub fn eval(self, rho: f64) -> (f64, f64) {
        let r = rho.clamp(0.0, 1.0);
        match self {
            Self::Linear { rho0, rho_min } => {
                let dr = rho0 - rho_min;
                (rho_min + r * dr, dr)
            }
            Self::Simp { p, rho0, rho_min } => {
                let dr = rho0 - rho_min;
                if p == 1.0 {
                    (rho_min + r * dr, dr)
                } else if r <= 0.0 && p > 1.0 {
                    (rho_min, 0.0)
                } else {
                    (rho_min + r.powf(p) * dr, p * r.powf(p - 1.0) * dr)
                }
            }
            Self::Pedersen { p_low, threshold, rho0, rho_min } => {
                let dr = rho0 - rho_min;
                let thr = threshold.clamp(1e-4, 0.5);
                if r >= thr {
                    (rho_min + r * dr, dr)
                } else if r <= 0.0 && p_low > 1.0 {
                    (rho_min, 0.0)
                } else {
                    let scale = thr.powf(1.0 - p_low);
                    (rho_min + scale * r.powf(p_low) * dr, scale * p_low * r.powf(p_low - 1.0) * dr)
                }
            }
        }
    }
}

/// Thermal conductivity interpolation law $k_e(\bar{\rho}_e)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConductivityInterpolation {
    Simp { p: f64, k0: f64, k_min: f64 },
    Ramp { q: f64, k0: f64, k_min: f64 },
}

impl ConductivityInterpolation {
    /// Evaluates `(k_e, dk_e/drho_e)` at `rho` clamped to `[0, 1]`.
    #[inline]
    pub fn eval(self, rho: f64) -> (f64, f64) {
        let s = match self {
            Self::Simp { p, k0, k_min } => StiffnessInterpolation::Simp { p, e0: k0, e_min: k_min },
            Self::Ramp { q, k0, k_min } => StiffnessInterpolation::Ramp { q, e0: k0, e_min: k_min },
        };
        s.eval(rho)
    }
}

/// Smooth global stress aggregation metric for `qp`-relaxed stress evaluation and adjoints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StressAggregation {
    /// Overflow-safe Kreisselmeier–Steinhauser upper bound:
    /// $\sigma_{\text{KS}} = \sigma_{\text{ref}}\left(m + \frac{1}{\rho_{\text{KS}}}\ln\sum_i \exp(\rho_{\text{KS}}(\hat{s}_i - m))\right)$.
    Ks { rho_ks: f64, sigma_ref: f64 },
    /// Overflow-safe $P$-norm $\sigma_P = \left(\sum_i w_i \tilde{\sigma}_i^P\right)^{1/P}$.
    PNorm { p_norm: f64, volume_weighted: bool },
}

impl Default for StressAggregation {
    fn default() -> Self {
        Self::Ks { rho_ks: 12.0, sigma_ref: 100.0e6 }
    }
}

// =================================================================================================
// Static k=0 Cyclic Symmetry & Dirichlet DOF Reduction
// =================================================================================================

/// Static $k=0$ cyclic symmetry and Dirichlet reduction operator.
///
/// Maps reduced independent unknowns $\mathbf{q} \in \mathbb{R}^{n_{\text{red}}}$ to full mesh
/// DOFs $\mathbf{u} \in \mathbb{R}^{n_{\text{dof}}}$ via $\mathbf{u} = \mathbf{u}_0 + \mathbf{T}\mathbf{q}$
/// where high-angle sector boundary DOFs satisfy $\mathbf{u}_{\text{hi}} = \mathbf{R}(\alpha)\mathbf{u}_{\text{lo}}$
/// ($\alpha = 2\pi / N_{\text{sectors}}$ about the $z$-axis), matching [`CyclicSymmetry`].
#[derive(Clone, Debug)]
pub struct CyclicStaticReduction {
    pub ndof: usize,
    pub n_reduced: usize,
    pub dpn: usize,
    pub alpha_rad: f64,
    pub is_fixed: Vec<bool>,
    pub u_fixed: Vec<f64>,
    pub(super) t_rows: Vec<Vec<(usize, f64)>>,
    pub(super) dof_to_red: Vec<usize>,
    pub(super) pure_dirichlet: bool,
    pub(super) zero_u_fixed: bool,
}

impl CyclicStaticReduction {
    /// Builds the combined Dirichlet + $k=0$ cyclic reduction operator.
    ///
    /// When `cyclic` is `None`, reduces strictly by eliminating `fixed_dofs`.
    /// Scalar fields (`dpn == 1`) pair high/low sector nodes with unit weight (`T_hi = T_lo`),
    /// while vector fields (`dpn == 2` or `3`) apply the $z$-axis sector rotation $\mathbf{R}(\alpha)$.
    pub fn new(
        n_nodes: usize,
        dpn: usize,
        fixed_dofs: &[(usize, f64)],
        cyclic: Option<&CyclicSymmetry>,
    ) -> Result<Self, String> {
        if dpn == 0 || dpn > 3 {
            return Err(format!("dofs_per_node must be 1, 2, or 3 (got {dpn})"));
        }
        let ndof = n_nodes * dpn;
        let mut is_fixed = vec![false; ndof];
        let mut u_fixed = vec![0.0; ndof];
        for &(d, val) in fixed_dofs {
            if d >= ndof {
                return Err(format!("fixed DOF {d} out of range (ndof = {ndof})"));
            }
            is_fixed[d] = true;
            u_fixed[d] = val;
        }

        let mut high_of = vec![usize::MAX; n_nodes];
        let mut alpha_rad = 0.0;
        let mut ca = 1.0;
        let mut sa = 0.0;
        let link_entry = |a: usize, b: usize, ca: f64, sa: f64| -> f64 {
            if dpn == 1 { if a == 0 && b == 0 { 1.0 } else { 0.0 } } else { rot_entry(a, b, ca, sa) }
        };

        if let Some(cyc) = cyclic {
            if cyc.n_sectors < 2 {
                return Err(format!("cyclic symmetry requires n_sectors >= 2 (got {})", cyc.n_sectors));
            }
            if cyc.dofs_per_node != dpn {
                return Err(format!(
                    "CyclicSymmetry dofs_per_node ({}) differs from analysis dofs_per_node ({dpn})",
                    cyc.dofs_per_node
                ));
            }
            alpha_rad = 2.0 * PI / cyc.n_sectors as f64;
            (ca, sa) = (alpha_rad.cos(), alpha_rad.sin());
            for &(lo, hi) in &cyc.pairs {
                if lo >= n_nodes || hi >= n_nodes {
                    return Err(format!("cyclic pair ({lo}, {hi}) out of node range ({n_nodes})"));
                }
                if lo == hi {
                    // A self-paired node on the spin axis (r = 0) satisfies u_hi = R(alpha) u_lo = u_lo.
                    // For any non-trivial sector angle alpha (cos(alpha) != 1), (I - R_2x2(alpha)) is
                    // invertible, enforcing u_x = u_y = 0 while leaving axial u_z unconstrained.
                    if dpn >= 2 && (alpha_rad.sin().abs() > 1e-9 || (1.0 - ca).abs() > 1e-9) {
                        if !is_fixed[lo * dpn] {
                            is_fixed[lo * dpn] = true;
                            u_fixed[lo * dpn] = 0.0;
                        }
                        if !is_fixed[lo * dpn + 1] {
                            is_fixed[lo * dpn + 1] = true;
                            u_fixed[lo * dpn + 1] = 0.0;
                        }
                    }
                    continue;
                }
                if high_of[hi] != usize::MAX && high_of[hi] != lo {
                    return Err(format!("cyclic high node {hi} mapped twice"));
                }
                high_of[hi] = lo;
                let lo_all = (0..dpn).all(|a| is_fixed[lo * dpn + a]);
                let hi_all = (0..dpn).all(|a| is_fixed[hi * dpn + a]);
                if lo_all && !hi_all {
                    for a in 0..dpn {
                        is_fixed[hi * dpn + a] = true;
                        let mut v = 0.0;
                        for b in 0..dpn {
                            v += link_entry(a, b, ca, sa) * u_fixed[lo * dpn + b];
                        }
                        u_fixed[hi * dpn + a] = v;
                    }
                } else if hi_all && !lo_all {
                    for a in 0..dpn {
                        is_fixed[lo * dpn + a] = true;
                        let mut v = 0.0;
                        for b in 0..dpn {
                            v += link_entry(b, a, ca, sa) * u_fixed[hi * dpn + b];
                        }
                        u_fixed[lo * dpn + a] = v;
                    }
                }
            }
        }

        let mut red = vec![usize::MAX; ndof];
        let mut nr = 0usize;
        for d in 0..ndof {
            if !is_fixed[d] && high_of[d / dpn] == usize::MAX {
                red[d] = nr;
                nr += 1;
            }
        }

        let mut t_rows = vec![Vec::new(); ndof];
        for d in 0..ndof {
            if red[d] != usize::MAX {
                t_rows[d].push((red[d], 1.0));
                continue;
            }
            let node = d / dpn;
            let lo = high_of[node];
            if lo == usize::MAX || is_fixed[d] {
                continue;
            }
            let a = d % dpn;
            for b in 0..dpn {
                let r = link_entry(a, b, ca, sa);
                let ld = lo * dpn + b;
                if r != 0.0 && red[ld] != usize::MAX {
                    t_rows[d].push((red[ld], r));
                }
            }
        }

        let pure_dirichlet = t_rows.iter().all(|row| row.is_empty() || (row.len() == 1 && row[0].1 == 1.0));
        let dof_to_red = if pure_dirichlet {
            t_rows.iter().map(|row| if row.is_empty() { usize::MAX } else { row[0].0 }).collect()
        } else {
            Vec::new()
        };
        let zero_u_fixed = u_fixed.iter().all(|&v| v == 0.0);

        Ok(Self {
            ndof,
            n_reduced: nr,
            dpn,
            alpha_rad,
            is_fixed,
            u_fixed,
            t_rows,
            dof_to_red,
            pure_dirichlet,
            zero_u_fixed,
        })
    }

    /// Projects symmetric global element triplets into the reduced matrix $\mathbf{T}^T \mathbf{A} \mathbf{T}$.
    pub fn restrict_triplets(&self, trips: &[(u32, u32, f64)]) -> Vec<(usize, usize, f64)> {
        let mut out = Vec::with_capacity(trips.len());
        for &(i, j, v) in trips {
            let ri_list = &self.t_rows[i as usize];
            let rj_list = &self.t_rows[j as usize];
            if ri_list.is_empty() || rj_list.is_empty() {
                continue;
            }
            for &(ri, wi) in ri_list {
                for &(rj, wj) in rj_list {
                    out.push((ri, rj, wi * v * wj));
                }
            }
        }
        out
    }

    /// Projects and lifts a global RHS vector: $\mathbf{T}^T (\mathbf{f} - \mathbf{A} \mathbf{u}_0)$.
    pub fn lifted_rhs(&self, trips: &[(u32, u32, f64)], f: &[f64]) -> Vec<f64> {
        let mut f_eff = f.to_vec();
        for &(i, j, v) in trips {
            let iu = i as usize;
            let ju = j as usize;
            if self.is_fixed[ju] && self.u_fixed[ju] != 0.0 {
                f_eff[iu] -= v * self.u_fixed[ju];
            }
        }
        self.project_vector(&f_eff)
    }

    /// Computes $\mathbf{T}^T \mathbf{v}$ for any global vector $\mathbf{v} \in \mathbb{R}^{n_{\text{dof}}}$.
    pub fn project_vector(&self, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n_reduced];
        for (d, row) in self.t_rows.iter().enumerate() {
            let vd = v[d];
            if vd == 0.0 {
                continue;
            }
            for &(r, w) in row {
                out[r] += w * vd;
            }
        }
        out
    }

    /// Scatters reduced unknowns back to global DOFs: $\mathbf{u} = \mathbf{u}_0 + \mathbf{T}\mathbf{q}$.
    pub fn scatter(&self, q: &[f64]) -> Vec<f64> {
        let mut u = self.u_fixed.clone();
        for (d, row) in self.t_rows.iter().enumerate() {
            if self.is_fixed[d] {
                continue;
            }
            let mut sum = 0.0;
            for &(r, w) in row {
                sum += w * q[r];
            }
            u[d] = sum;
        }
        u
    }

    /// Scatters adjoint unknowns (homogeneous Dirichlet entries zeroed): $\boldsymbol{\lambda} = \mathbf{T}\boldsymbol{\lambda}_q$.
    pub fn scatter_adjoint(&self, q_adj: &[f64]) -> Vec<f64> {
        let mut lam = vec![0.0; self.ndof];
        for (d, row) in self.t_rows.iter().enumerate() {
            if self.is_fixed[d] {
                continue;
            }
            let mut sum = 0.0;
            for &(r, w) in row {
                sum += w * q_adj[r];
            }
            lam[d] = sum;
        }
        lam
    }

    /// Builds translational and rotational rigid-body near-nullspace vectors on reduced DOFs
    /// for smoothed-aggregation AMG preconditioning.
    pub fn rigid_body_near_nullspace(&self, nodes: &[[f64; 3]]) -> Vec<Vec<f64>> {
        if self.n_reduced == 0 || self.dpn == 1 {
            return vec![vec![1.0; self.n_reduced]];
        }
        let mut cen = [0.0; 3];
        if !nodes.is_empty() {
            for p in nodes {
                cen[0] += p[0];
                cen[1] += p[1];
                cen[2] += p[2];
            }
            let inv = 1.0 / nodes.len() as f64;
            cen[0] *= inv;
            cen[1] *= inv;
            cen[2] *= inv;
        }
        let n_modes = if self.dpn == 2 { 3 } else { 6 };
        let mut full_modes = vec![vec![0.0; self.ndof]; n_modes];
        for (ni, p) in nodes.iter().enumerate() {
            let rx = p[0] - cen[0];
            let ry = p[1] - cen[1];
            let rz = p[2] - cen[2];
            if self.dpn == 2 {
                full_modes[0][2 * ni] = 1.0;
                full_modes[1][2 * ni + 1] = 1.0;
                full_modes[2][2 * ni] = -ry;
                full_modes[2][2 * ni + 1] = rx;
            } else {
                full_modes[0][3 * ni] = 1.0;
                full_modes[1][3 * ni + 1] = 1.0;
                full_modes[2][3 * ni + 2] = 1.0;
                full_modes[3][3 * ni + 1] = -rz;
                full_modes[3][3 * ni + 2] = ry;
                full_modes[4][3 * ni] = rz;
                full_modes[4][3 * ni + 2] = -rx;
                full_modes[5][3 * ni] = -ry;
                full_modes[5][3 * ni + 1] = rx;
            }
        }
        let mut red_modes = vec![vec![0.0; self.n_reduced]; n_modes];
        for (d, row) in self.t_rows.iter().enumerate() {
            if row.len() == 1 && (row[0].1 - 1.0).abs() < 1e-14 {
                let r = row[0].0;
                for m in 0..n_modes {
                    red_modes[m][r] = full_modes[m][d];
                }
            }
        }
        red_modes
    }
}

#[inline]
fn rot_entry(a: usize, b: usize, ca: f64, sa: f64) -> f64 {
    match (a, b) {
        (0, 0) | (1, 1) => ca,
        (0, 1) => -sa,
        (1, 0) => sa,
        (2, 2) => 1.0,
        _ => 0.0,
    }
}

/// Pairs nodes on the low cyclic boundary ($\theta = 0$, $x > \text{tol}$) with matching nodes on
/// the high cyclic boundary ($\theta = 2\pi / N_{\text{sectors}}$) within tolerance `tol` in $O(N \log N)$.
pub fn pair_sector_nodes(nodes: &[[f64; 3]], n_sectors: usize, tol: f64) -> Vec<(usize, usize)> {
    pair_sector_nodes_at_angle(nodes, 0.0, n_sectors, tol)
}

/// Pairs nodes on a cyclic sector boundary starting at azimuth `theta_low_rad` with those rotated
/// by $\alpha = 2\pi / N_{\text{sectors}}$ about the $z$-axis (supporting both 2D and 3D meshes).
pub fn pair_sector_nodes_at_angle(
    nodes: &[[f64; 3]],
    theta_low_rad: f64,
    n_sectors: usize,
    tol: f64,
) -> Vec<(usize, usize)> {
    if n_sectors < 2 || nodes.is_empty() {
        return vec![];
    }
    let alpha = 2.0 * PI / n_sectors as f64;
    let (ca, sa) = (alpha.cos(), alpha.sin());
    let (cl, sl) = (theta_low_rad.cos(), theta_low_rad.sin());
    let low: Vec<usize> = (0..nodes.len())
        .filter(|&i| {
            let p = nodes[i];
            let s_par = cl * p[0] + sl * p[1];
            let s_perp = -sl * p[0] + cl * p[1];
            s_par > tol && s_perp.abs() <= tol
        })
        .collect();

    let mut by_r: Vec<(f64, usize)> = nodes.iter().enumerate().map(|(i, p)| (p[0].hypot(p[1]), i)).collect();
    by_r.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut out = Vec::with_capacity(low.len());
    for l in low {
        let p = nodes[l];
        let r = p[0].hypot(p[1]);
        let tgt = [ca * p[0] - sa * p[1], sa * p[0] + ca * p[1], p[2]];
        let lo_idx = by_r.partition_point(|&(rv, _)| rv < r - tol);
        let mut best: Option<(f64, usize)> = None;
        for &(rv, hi) in &by_r[lo_idx..] {
            if rv > r + tol {
                break;
            }
            if hi == l {
                continue;
            }
            let q = nodes[hi];
            let d = ((q[0] - tgt[0]).powi(2) + (q[1] - tgt[1]).powi(2) + (q[2] - tgt[2]).powi(2)).sqrt();
            if d <= tol && best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, hi));
            }
        }
        if let Some((_, hi)) = best {
            out.push((l, hi));
        }
    }
    out
}

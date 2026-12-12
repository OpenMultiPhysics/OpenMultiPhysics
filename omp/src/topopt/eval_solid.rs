//! Unstructured 2D (`Tri3` / `Tri6`, plane stress & plane strain) and 3D (`Tet4` / `Tet10`)
//! structural and thermal finite-element evaluators with exact discrete adjoints directly on
//! [`crate::fe::Mesh`] (with multi-region `elem_region` support).
//!
//! # Capabilities
//!
//! * **Element Kinematics ([`SolidFemWorkspace`]):** Isoparametric `Tri3`, `Tri6`, `Tet4`, and
//!   `Tet10` shape functions matching the project's Chrono/OMP mid-edge node conventions
//!   (`Tri6`: `01, 12, 20`; `Tet10`: `01, 12, 20, 03, 13, 23`), strain-displacement matrices
//!   $\mathbf{B}_e$, unit-modulus stiffness $\hat{\mathbf{K}}_e$, SPD consistent and HRZ-lumped
//!   mass $\hat{\mathbf{M}}_e$, thermal conductivity $\hat{\mathbf{K}}_{T,e}$, and thermo-elastic
//!   coupling $\hat{\mathbf{C}}_{\text{th},e}$.
//! * **Linear Solver Dispatch ([`SolidLinearSolver`]):** `Auto` selects `faer` sparse Cholesky
//!   (`Llt` with cached `SymbolicLlt`) for `n_free <= 50_000` and AMG-PCG (`omp::pde::amg` /
//!   `rsamg` + `omp::pde::krylov::cg`, falling back to `Jacobi`-PCG) for larger 3D problems.
//! * **Static $k=0$ Cyclic Symmetry ([`CyclicStaticReduction`]):** Reuses the rotation
//!   convention of [`crate::pde::solid::cyclic`] to form SPD reduced systems
//!   $\mathbf{T}^T\mathbf{K}\mathbf{T}\mathbf{q} = \mathbf{T}^T(\mathbf{f} - \mathbf{K}\mathbf{u}_0)$.
//! * **Centrifugal Rotor Overspeed Stress ([`solve_rotor_centrifugal_stress`]):** Multi-region
//!   2D sector stress with `Bonded`, `NoTensionRadialTransfer` (zero inward tension, exact
//!   magnet centrifugal force balance on outer pocket walls), and `ActiveSetGapContact` models.
//! * **General TopOpt Adjoint Evaluators:** Multi-load compliance, $qp$-relaxed KS/$P$-norm
//!   von Mises stress, compliant mechanisms, modal eigenfrequency maximization (RAMP + soft-min
//!   KS via [`sym_eigs`]), steady thermal conduction (compliance & KS $T_{\max}$
//!   with Robin convection and nonzero Dirichlet temperatures), and coupled thermo-elasticity.
//!
//! # References
//!
//! * O. C. Zienkiewicz, R. L. Taylor, *The Finite Element Method*, Vol. 1, 5th ed., 2000.
//! * S. P. Timoshenko, J. N. Goodier, *Theory of Elasticity*, 3rd ed., McGraw-Hill, 1970 (§15, §32).
//! * D. L. Thomas, "Dynamics of rotationally periodic structures", *IJNME* 14:81–102, 1979.
//! * M. Bruggi, "On an alternative approach to stress constraints relaxation in topology
//!   optimization", *Comput. Struct.* 86:1819–1829, 2008.
//! * C. Le, J. Norato, T. Bruns, C. Ha, D. Tortorelli, "Stress-based topology optimization for
//!   continua", *Struct. Multidisc. Optim.* 41:605–628, 2010.
//! * O. Sigmund, "On the design of compliant mechanisms using topology optimization", *Mech.
//!   Struct. Mach.* 25:493–524, 1997.
//! * N. L. Pedersen, "Maximization of eigenvalues using topology optimization", *Struct.
//!   Multidisc. Optim.* 20:2–11, 2000; M. Stolpe, K. Svanberg, *SMO* 22:116–124, 2001.

use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::PI;
use std::fmt;

use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Llt, SymbolicLlt};
use faer::sparse::{SparseColMat, Triplet};
use faer::{Mat, Side};
use rayon::prelude::*;

use crate::fe::{BFace, ElemShape, Mesh};
use crate::pde::amg::{Amg, AmgOptions, Coarsening, Cycle, Prolongation, Smoother};
use crate::pde::eigen::sym_eigs;
use crate::pde::krylov::{SolverOptions, cg};
use crate::pde::precond::Jacobi;
use crate::pde::quad;
use crate::pde::rsamg::RsOptions;
use crate::pde::solid::cyclic::CyclicSymmetry;
use crate::pde::solid::mat::PlaneKind;
use crate::pde::sparse::CsrMatrix;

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
enum MatrixKind {
    Stiffness,
    Thermal,
}

#[derive(Clone, PartialEq, Eq)]
struct FixedCscPatternKey {
    kind: MatrixKind,
    n_nodes: usize,
    n_elems: usize,
    dpn: usize,
    stride_1d: usize,
    elems_hash: u64,
    n_reduced: usize,
    dof_to_red: Vec<usize>,
    extra_trips: Vec<(u32, u32, u64)>,
}

struct FixedCscPattern {
    key: FixedCscPatternKey,
    mat: SparseColMat<usize, f64>,
    sym_llt: Option<SymbolicLlt<usize>>,
    elem_slots: Vec<u32>,
    extra_slots: Vec<(u32, f64)>,
}

impl FixedCscPattern {
    fn build(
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
            slots
                .par_chunks_mut(stride_2d)
                .enumerate()
                .for_each(|(ei, e_slots)| {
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

        Ok(Self {
            key,
            mat,
            sym_llt: None,
            elem_slots,
            extra_slots,
        })
    }

    fn assemble_into(&mut self, unit_mats: &[Vec<f64>], elem_scales: &[f64]) {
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
    symbolic_llt: Option<(usize, usize, SymbolicLlt<usize>)>,
    stiffness_pattern: Option<FixedCscPattern>,
    thermal_pattern: Option<FixedCscPattern>,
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

enum FactorizedSpd {
    Empty,
    Cholesky(Llt<usize, f64>, usize),
    AmgCg {
        csr: CsrMatrix<f64>,
        pre: Amg<f64>,
        opts: SolverOptions,
        info: LinearSolveSummary,
    },
    JacobiCg {
        csr: CsrMatrix<f64>,
        pre: Jacobi<f64>,
        opts: SolverOptions,
        info: LinearSolveSummary,
    },
}

impl FactorizedSpd {
    #[inline]
    fn resolve_solver(n: usize, opts: &SolidSolverOptions) -> SolidLinearSolver {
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

    fn build_cg_from_csr(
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
                info: LinearSolveSummary {
                    backend: "jacobi+cg".into(),
                    iterations: 0,
                    relative_residual: 0.0,
                },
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

    fn build(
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
                            .map_err(|e| {
                                format!(
                                    "numeric Cholesky failed (indefinite or singular system?): {e:?}"
                                )
                            })?;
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

    fn build_from_pattern(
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
                let llt = Llt::try_new_with_symbolic(sym, pat.mat.as_ref(), Side::Lower).map_err(
                    |e| format!("numeric Cholesky failed (indefinite or singular system?): {e:?}"),
                )?;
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
                Self::build_cg_from_csr(
                    csr,
                    dpn,
                    rbm_src,
                    opts,
                    effective == SolidLinearSolver::AmgCg,
                )
            }
            SolidLinearSolver::Auto => unreachable!(),
        }
    }

    fn solve(&self, rhs: &[f64]) -> Result<(Vec<f64>, LinearSolveSummary), String> {
        match self {
            Self::Empty => Ok((
                vec![],
                LinearSolveSummary { backend: "empty".into(), iterations: 0, relative_residual: 0.0 },
            )),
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
                Ok((
                    sol,
                    LinearSolveSummary {
                        backend: "faer_llt".into(),
                        iterations: 1,
                        relative_residual: 0.0,
                    },
                ))
            }
            Self::AmgCg { csr, pre, opts, info } => {
                let n = rhs.len();
                let mut x = vec![0.0; n];
                let stats = cg(csr, rhs, &mut x, pre, opts);
                if (stats.converged || stats.relative_residual <= 1e-4)
                    && x.iter().all(|v| v.is_finite())
                {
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
                if (!st2.converged && st2.relative_residual > 1e-4)
                    || x_jac.iter().any(|v| !v.is_finite())
                {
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
                if (!stats.converged && stats.relative_residual > 1e-4)
                    || x.iter().any(|v| !v.is_finite())
                {
                    return Err(format!(
                        "Jacobi-PCG did not converge (rel_res={:.3e})",
                        stats.relative_residual
                    ));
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

    fn solve_multi(&self, rhs_list: &[Vec<f64>]) -> Result<(Vec<Vec<f64>>, LinearSolveSummary), String> {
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
                    (
                        rho_min + scale * r.powf(p_low) * dr,
                        scale * p_low * r.powf(p_low - 1.0) * dr,
                    )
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
    t_rows: Vec<Vec<(usize, f64)>>,
    dof_to_red: Vec<usize>,
    pure_dirichlet: bool,
    zero_u_fixed: bool,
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
            if dpn == 1 {
                if a == 0 && b == 0 { 1.0 } else { 0.0 }
            } else {
                rot_entry(a, b, ca, sa)
            }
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

        let pure_dirichlet = t_rows
            .iter()
            .all(|row| row.is_empty() || (row.len() == 1 && row[0].1 == 1.0));
        let dof_to_red = if pure_dirichlet {
            t_rows
                .iter()
                .map(|row| if row.is_empty() { usize::MAX } else { row[0].0 })
                .collect()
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

    let mut by_r: Vec<(f64, usize)> = nodes
        .iter()
        .enumerate()
        .map(|(i, p)| (p[0].hypot(p[1]), i))
        .collect();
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

// =================================================================================================
// Element Shape Functions, Quadrature, Constitutive Matrices & Workspace
// =================================================================================================

/// Unit-modulus 2D isotropic constitutive matrix $\hat{\mathbf{D}}_2$ (`E = 1`, Voigt `[xx, yy, xy]`).
#[inline]
pub fn unit_constitutive_2d(nu: f64, plane: PlaneKind) -> [[f64; 3]; 3] {
    match plane {
        PlaneKind::Stress => {
            let c = 1.0 / (1.0 - nu * nu);
            [[c, c * nu, 0.0], [c * nu, c, 0.0], [0.0, 0.0, c * 0.5 * (1.0 - nu)]]
        }
        PlaneKind::Strain => {
            let c = 1.0 / ((1.0 + nu) * (1.0 - 2.0 * nu));
            [
                [c * (1.0 - nu), c * nu, 0.0],
                [c * nu, c * (1.0 - nu), 0.0],
                [0.0, 0.0, c * 0.5 * (1.0 - 2.0 * nu)],
            ]
        }
    }
}

/// Unit-modulus 3D isotropic constitutive matrix $\hat{\mathbf{D}}_3$ (`E = 1`, Voigt `[xx, yy, zz, yz, xz, xy]`).
#[inline]
pub fn unit_constitutive_3d(nu: f64) -> [[f64; 6]; 6] {
    let lam = nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = 0.5 / (1.0 + nu);
    let mut c = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = lam;
        }
        c[i][i] = lam + 2.0 * mu;
        c[i + 3][i + 3] = mu;
    }
    c
}

/// Von Mises squared $\sigma_{\text{vM}}^2$ and gradient $\frac{1}{2}\nabla_{\boldsymbol{\sigma}}(\sigma_{\text{vM}}^2) = \mathbf{V}\boldsymbol{\sigma}$
/// for 2D Voigt stress (`Some(PlaneKind)`) or 3D Voigt stress (`None`).
#[inline]
pub fn von_mises_sq_and_grad(sig: &[f64], nu: f64, plane: Option<PlaneKind>) -> (f64, [f64; 6]) {
    match plane {
        Some(PlaneKind::Stress) => {
            let (sx, sy, txy) = (sig[0], sig[1], sig[2]);
            let s2 = (sx * sx - sx * sy + sy * sy + 3.0 * txy * txy).max(0.0);
            let vs = [sx - 0.5 * sy, sy - 0.5 * sx, 3.0 * txy, 0.0, 0.0, 0.0];
            (s2, vs)
        }
        Some(PlaneKind::Strain) => {
            let (sx, sy, txy) = (sig[0], sig[1], sig[2]);
            let a = nu * nu - nu + 1.0;
            let b = nu * nu - nu - 0.5;
            let s2 = (a * (sx * sx + sy * sy) + 2.0 * b * sx * sy + 3.0 * txy * txy).max(0.0);
            let vs = [a * sx + b * sy, b * sx + a * sy, 3.0 * txy, 0.0, 0.0, 0.0];
            (s2, vs)
        }
        None => {
            let (sx, sy, sz) = (sig[0], sig[1], sig[2]);
            let (tyz, txz, txy) = (sig[3], sig[4], sig[5]);
            let s2 = (sx * sx + sy * sy + sz * sz - sx * sy - sy * sz - sz * sx
                + 3.0 * (tyz * tyz + txz * txz + txy * txy))
                .max(0.0);
            let vs = [
                sx - 0.5 * (sy + sz),
                sy - 0.5 * (sx + sz),
                sz - 0.5 * (sx + sy),
                3.0 * tyz,
                3.0 * txz,
                3.0 * txy,
            ];
            (s2, vs)
        }
    }
}

/// Evaluates scalar Lagrange shape functions and reference gradients at `xi = [xi, eta, zeta]`
/// in Chrono/OMP node ordering (`Tri6` mid-edges `01,12,20`; `Tet10` mid-edges `01,12,20,03,13,23`).
pub fn shape_eval(shape: ElemShape, xi: [f64; 3], n_out: &mut [f64; 10], dn_out: &mut [[f64; 3]; 10]) {
    *n_out = [0.0; 10];
    *dn_out = [[0.0; 3]; 10];
    match shape {
        ElemShape::Tri3 => {
            n_out[0] = 1.0 - xi[0] - xi[1];
            n_out[1] = xi[0];
            n_out[2] = xi[1];
            dn_out[0] = [-1.0, -1.0, 0.0];
            dn_out[1] = [1.0, 0.0, 0.0];
            dn_out[2] = [0.0, 1.0, 0.0];
        }
        ElemShape::Tri6 => {
            let l = [1.0 - xi[0] - xi[1], xi[0], xi[1]];
            let dl = [[-1.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
            for i in 0..3 {
                n_out[i] = l[i] * (2.0 * l[i] - 1.0);
                let f = 4.0 * l[i] - 1.0;
                dn_out[i] = [f * dl[i][0], f * dl[i][1], 0.0];
            }
            let edges = [[0usize, 1], [1, 2], [2, 0]];
            for (k, [a, b]) in edges.into_iter().enumerate() {
                n_out[3 + k] = 4.0 * l[a] * l[b];
                dn_out[3 + k] = [
                    4.0 * (l[a] * dl[b][0] + l[b] * dl[a][0]),
                    4.0 * (l[a] * dl[b][1] + l[b] * dl[a][1]),
                    0.0,
                ];
            }
        }
        ElemShape::Tet4 => {
            n_out[0] = 1.0 - xi[0] - xi[1] - xi[2];
            n_out[1] = xi[0];
            n_out[2] = xi[1];
            n_out[3] = xi[2];
            dn_out[0] = [-1.0, -1.0, -1.0];
            dn_out[1] = [1.0, 0.0, 0.0];
            dn_out[2] = [0.0, 1.0, 0.0];
            dn_out[3] = [0.0, 0.0, 1.0];
        }
        ElemShape::Tet10 => {
            let l = [1.0 - xi[0] - xi[1] - xi[2], xi[0], xi[1], xi[2]];
            let dl = [
                [-1.0, -1.0, -1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ];
            for i in 0..4 {
                n_out[i] = l[i] * (2.0 * l[i] - 1.0);
                let f = 4.0 * l[i] - 1.0;
                dn_out[i] = [f * dl[i][0], f * dl[i][1], f * dl[i][2]];
            }
            let edges = [[0usize, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]];
            for (k, [a, b]) in edges.into_iter().enumerate() {
                n_out[4 + k] = 4.0 * l[a] * l[b];
                for j in 0..3 {
                    dn_out[4 + k][j] = 4.0 * (l[a] * dl[b][j] + l[b] * dl[a][j]);
                }
            }
        }
        other => unreachable!("unsupported simplex shape {other:?}"),
    }
}

/// 15-point degree-5 positive-weight symmetric quadrature on the reference tetrahedron
/// (Keast 1986, CMAME 55; Stroud 1971 T3:5-1), exact through degree 5 with all weights > 0.
fn tet_quad_deg5() -> ([[f64; 3]; 15], [f64; 15]) {
    let s15 = 15.0_f64.sqrt();
    let w0 = 16.0 / 135.0;
    let r1 = (7.0 + s15) / 34.0;
    let s1 = (13.0 - 3.0 * s15) / 34.0;
    let w1 = (2665.0 - 14.0 * s15) / 37800.0;
    let r2 = (7.0 - s15) / 34.0;
    let s2 = (13.0 + 3.0 * s15) / 34.0;
    let w2 = (2665.0 + 14.0 * s15) / 37800.0;
    let u = (5.0 - s15) / 20.0;
    let v = (5.0 + s15) / 20.0;
    let w3 = 10.0 / 189.0;

    let pts = [
        [0.25, 0.25, 0.25],
        [r1, r1, r1],
        [s1, r1, r1],
        [r1, s1, r1],
        [r1, r1, s1],
        [r2, r2, r2],
        [s2, r2, r2],
        [r2, s2, r2],
        [r2, r2, s2],
        [u, u, v],
        [u, v, u],
        [v, u, u],
        [v, v, u],
        [v, u, v],
        [u, v, v],
    ];
    let ws = [
        w0 / 6.0,
        w1 / 6.0,
        w1 / 6.0,
        w1 / 6.0,
        w1 / 6.0,
        w2 / 6.0,
        w2 / 6.0,
        w2 / 6.0,
        w2 / 6.0,
        w3 / 6.0,
        w3 / 6.0,
        w3 / 6.0,
        w3 / 6.0,
        w3 / 6.0,
        w3 / 6.0,
    ];
    (pts, ws)
}

#[inline]
fn eval_jacobian_2d(
    shape: ElemShape,
    coords: &[[f64; 3]],
    xi: [f64; 3],
) -> Result<([f64; 10], [[f64; 2]; 10], [f64; 3], f64), String> {
    let nn = shape.n_nodes();
    let mut n = [0.0; 10];
    let mut dn_ref = [[0.0; 3]; 10];
    shape_eval(shape, xi, &mut n, &mut dn_ref);
    let mut j = [[0.0; 2]; 2];
    let mut x = [0.0; 3];
    for a in 0..nn {
        let p = coords[a];
        x[0] += n[a] * p[0];
        x[1] += n[a] * p[1];
        x[2] += n[a] * p[2];
        j[0][0] += p[0] * dn_ref[a][0];
        j[0][1] += p[0] * dn_ref[a][1];
        j[1][0] += p[1] * dn_ref[a][0];
        j[1][1] += p[1] * dn_ref[a][1];
    }
    let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
    if det.abs() <= 1e-24 || !det.is_finite() {
        return Err(format!("degenerate or collapsed 2D element (det J = {det:e})"));
    }
    let inv = [
        [j[1][1] / det, -j[0][1] / det],
        [-j[1][0] / det, j[0][0] / det],
    ];
    let mut dn_phys = [[0.0; 2]; 10];
    for a in 0..nn {
        dn_phys[a][0] = dn_ref[a][0] * inv[0][0] + dn_ref[a][1] * inv[1][0];
        dn_phys[a][1] = dn_ref[a][0] * inv[0][1] + dn_ref[a][1] * inv[1][1];
    }
    Ok((n, dn_phys, x, det.abs()))
}

#[inline]
fn eval_jacobian_3d(
    shape: ElemShape,
    coords: &[[f64; 3]],
    xi: [f64; 3],
) -> Result<([f64; 10], [[f64; 3]; 10], [f64; 3], f64), String> {
    let nn = shape.n_nodes();
    let mut n = [0.0; 10];
    let mut dn_ref = [[0.0; 3]; 10];
    shape_eval(shape, xi, &mut n, &mut dn_ref);
    let mut j = [[0.0; 3]; 3];
    let mut x = [0.0; 3];
    for a in 0..nn {
        let p = coords[a];
        x[0] += n[a] * p[0];
        x[1] += n[a] * p[1];
        x[2] += n[a] * p[2];
        for r in 0..3 {
            for c in 0..3 {
                j[r][c] += p[r] * dn_ref[a][c];
            }
        }
    }
    let c0 = [
        j[1][1] * j[2][2] - j[1][2] * j[2][1],
        j[2][1] * j[0][2] - j[2][2] * j[0][1],
        j[0][1] * j[1][2] - j[0][2] * j[1][1],
    ];
    let det = j[0][0] * c0[0] + j[1][0] * c0[1] + j[2][0] * c0[2];
    if det.abs() <= 1e-28 || !det.is_finite() {
        return Err(format!("degenerate or collapsed 3D element (det J = {det:e})"));
    }
    let id = 1.0 / det;
    let inv = [
        [c0[0] * id, c0[1] * id, c0[2] * id],
        [
            (j[1][2] * j[2][0] - j[1][0] * j[2][2]) * id,
            (j[0][0] * j[2][2] - j[0][2] * j[2][0]) * id,
            (j[0][2] * j[1][0] - j[0][0] * j[1][2]) * id,
        ],
        [
            (j[1][0] * j[2][1] - j[1][1] * j[2][0]) * id,
            (j[0][1] * j[2][0] - j[0][0] * j[2][1]) * id,
            (j[0][0] * j[1][1] - j[0][1] * j[1][0]) * id,
        ],
    ];
    let mut dn_phys = [[0.0; 3]; 10];
    for a in 0..nn {
        for r in 0..3 {
            dn_phys[a][r] =
                dn_ref[a][0] * inv[0][r] + dn_ref[a][1] * inv[1][r] + dn_ref[a][2] * inv[2][r];
        }
    }
    Ok((n, dn_phys, x, det.abs()))
}

struct PrecomputedElem {
    volume: f64,
    centroid: [f64; 3],
    ke_unit: Vec<f64>,
    me_unit: Vec<f64>,
    me_lumped_diag: Vec<f64>,
    kt_unit: Vec<f64>,
    cth_unit: Vec<f64>,
    m_scalar_load: Vec<f64>,
    gp_b: Vec<Vec<f64>>,
    gp_n: Vec<Vec<f64>>,
    gp_weights: Vec<f64>,
    b_centroid: Vec<f64>,
}

/// Controls which element operator matrices [`SolidFemWorkspace`] precomputes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspaceNeeds {
    pub mass: bool,
    pub thermal: bool,
    pub thermo_elastic: bool,
}

impl WorkspaceNeeds {
    /// Precomputes stiffness, consistent/lumped mass, thermal conductivity, scalar load, and thermo-elastic coupling.
    pub const ALL: Self = Self {
        mass: true,
        thermal: true,
        thermo_elastic: true,
    };
    /// Precomputes elastic stiffness and strain-displacement kinematics only (skips mass, thermal, and thermo-elastic matrices).
    pub const ELASTIC_ONLY: Self = Self {
        mass: false,
        thermal: false,
        thermo_elastic: false,
    };
}

/// Precomputed unit-property finite element workspace for unstructured `Tri3`, `Tri6`, `Tet4`, or
/// `Tet10` meshes ([`Mesh`]), reused across topology optimization iterations.
#[derive(Clone, Debug)]
pub struct SolidFemWorkspace {
    pub shape: ElemShape,
    pub dim: usize,
    pub dpn: usize,
    pub n_nodes: usize,
    pub n_elems: usize,
    pub n_elem_nodes: usize,
    pub n_edof: usize,
    pub n_voigt: usize,
    pub thickness: f64,
    pub plane: PlaneKind,
    pub nu: f64,
    pub alpha_th: f64,
    pub nodes: Vec<[f64; 3]>,
    pub elems: Vec<Vec<u32>>,
    pub elem_region: Vec<u32>,
    pub elem_volumes: Vec<f64>,
    pub elem_centroids: Vec<[f64; 3]>,
    pub ke_unit: Vec<Vec<f64>>,
    pub me_unit: Vec<Vec<f64>>,
    pub me_lumped_diag: Vec<Vec<f64>>,
    pub kt_unit: Vec<Vec<f64>>,
    pub cth_unit: Vec<Vec<f64>>,
    pub m_scalar_load: Vec<Vec<f64>>,
    pub gp_b: Vec<Vec<Vec<f64>>>,
    pub gp_n: Vec<Vec<Vec<f64>>>,
    pub gp_weights: Vec<Vec<f64>>,
    pub b_centroid: Vec<Vec<f64>>,
    elems_hash: u64,
    active_elems: Option<Vec<bool>>,
}

impl SolidFemWorkspace {
    /// Precomputes all element kinematics, unit stiffness/mass/conductivity/thermo-elastic
    /// matrices, and Gauss-point $\mathbf{B}$ matrices in parallel on `mesh`.
    pub fn new(
        mesh: &Mesh,
        nu: f64,
        plane: PlaneKind,
        thickness: f64,
        alpha_th: f64,
    ) -> Result<Self, String> {
        Self::new_with_needs(mesh, nu, plane, thickness, alpha_th, WorkspaceNeeds::ALL, None)
    }

    /// Precomputes elastic stiffness and Gauss-point $\mathbf{B}$ matrices only, skipping mass,
    /// thermal conductivity, scalar heat load, and thermo-elastic coupling precomputation.
    pub fn new_elastic_only(
        mesh: &Mesh,
        nu: f64,
        plane: PlaneKind,
        thickness: f64,
    ) -> Result<Self, String> {
        Self::new_with_needs(
            mesh,
            nu,
            plane,
            thickness,
            0.0,
            WorkspaceNeeds::ELASTIC_ONLY,
            None,
        )
    }

    /// Precomputes requested element operators in parallel on `mesh`, optionally skipping
    /// elements where `active_elems[ei] == false`.
    pub fn new_with_needs(
        mesh: &Mesh,
        nu: f64,
        plane: PlaneKind,
        thickness: f64,
        alpha_th: f64,
        needs: WorkspaceNeeds,
        active_elems: Option<&[bool]>,
    ) -> Result<Self, String> {
        let dim = match mesh.shape {
            ElemShape::Tri3 | ElemShape::Tri6 => 2,
            ElemShape::Tet4 | ElemShape::Tet10 => 3,
            other => {
                return Err(format!(
                    "SolidFemWorkspace supports Tri3, Tri6, Tet4, Tet10 (got {other:?})"
                ));
            }
        };
        if mesh.elems.is_empty() {
            return Err("SolidFemWorkspace: mesh has no elements".into());
        }
        if let Some(mask) = active_elems
            && mask.len() != mesh.elems.len()
        {
            return Err(format!(
                "SolidFemWorkspace active_elems length {} != n_elems {}",
                mask.len(),
                mesh.elems.len()
            ));
        }
        if !(thickness > 0.0) || !thickness.is_finite() {
            return Err(format!("thickness must be positive (got {thickness})"));
        }
        if dim == 2 && plane == PlaneKind::Stress {
            if !(nu > -1.0 && nu < 1.0) {
                return Err(format!("Poisson ratio {nu} invalid for plane stress"));
            }
        } else if !(nu > -1.0 && nu < 0.5) {
            return Err(format!("Poisson ratio {nu} must lie in (-1, 0.5) for plane strain / 3D"));
        }

        let nn = mesh.shape.n_nodes();
        let n_nodes = mesh.nodes.len();
        for (ei, el) in mesh.elems.iter().enumerate() {
            if el.len() != nn {
                return Err(format!("element {ei} has {} nodes (expected {nn})", el.len()));
            }
            if let Some(&bad) = el.iter().find(|&&nd| nd as usize >= n_nodes) {
                return Err(format!("element {ei} references out-of-range node {bad}"));
            }
        }

        let dpn = dim;
        let n_edof = nn * dpn;
        let n_voigt = if dim == 2 { 3 } else { 6 };
        let eff_thick = if dim == 2 { thickness } else { 1.0 };

        let mut elems_hash: u64 = 0xcbf29ce484222325;
        for &val in &[n_nodes as u64, mesh.elems.len() as u64, nn as u64, dpn as u64] {
            elems_hash ^= val;
            elems_hash = elems_hash.wrapping_mul(0x100000001b3);
        }
        for (ei, el) in mesh.elems.iter().enumerate() {
            let act = active_elems.is_none_or(|m| m[ei]);
            elems_hash ^= act as u64;
            elems_hash = elems_hash.wrapping_mul(0x100000001b3);
            for &nd in el {
                elems_hash ^= nd as u64;
                elems_hash = elems_hash.wrapping_mul(0x100000001b3);
            }
        }

        let d2 = unit_constitutive_2d(nu, plane);
        let d3 = unit_constitutive_3d(nu);
        let alpha_fac = if dim == 2 && plane == PlaneKind::Strain { 1.0 + nu } else { 1.0 };
        let d_alpha_2 = [
            (d2[0][0] + d2[0][1]) * alpha_fac,
            (d2[1][0] + d2[1][1]) * alpha_fac,
            (d2[2][0] + d2[2][1]) * alpha_fac,
        ];
        let d_alpha_3 = [
            d3[0][0] + d3[0][1] + d3[0][2],
            d3[1][0] + d3[1][1] + d3[1][2],
            d3[2][0] + d3[2][1] + d3[2][2],
            0.0,
            0.0,
            0.0,
        ];

        let q_k_tri = match mesh.shape {
            ElemShape::Tri3 => quad::triangle(1),
            ElemShape::Tri6 => quad::triangle(2),
            _ => quad::triangle(1),
        };
        let q_m_tri = match mesh.shape {
            ElemShape::Tri3 => quad::triangle(2),
            ElemShape::Tri6 => quad::triangle(4),
            _ => quad::triangle(2),
        };
        let q_k_tet = match mesh.shape {
            ElemShape::Tet4 => quad::tetrahedron(1),
            ElemShape::Tet10 => quad::tetrahedron(2),
            _ => quad::tetrahedron(1),
        };
        let q_m_tet4 = quad::tetrahedron(2);
        let (q_m_tet10_pts, q_m_tet10_w) = tet_quad_deg5();
        let need_scalar_load = needs.thermal || needs.thermo_elastic;
        let need_high_quad_2d = needs.mass || need_scalar_load;
        let need_high_quad_3d =
            needs.mass || need_scalar_load || mesh.shape == ElemShape::Tet10;

        let pre_elems: Vec<PrecomputedElem> = (0..mesh.elems.len())
            .into_par_iter()
            .map(|ei| {
                let el = &mesh.elems[ei];
                let mut coords = [[0.0; 3]; 10];
                let mut cen = [0.0; 3];
                for (a, &nd) in el.iter().enumerate() {
                    let p = mesh.nodes[nd as usize];
                    coords[a] = p;
                    cen[0] += p[0];
                    cen[1] += p[1];
                    cen[2] += p[2];
                }
                let inv_nn = 1.0 / nn as f64;
                cen[0] *= inv_nn;
                cen[1] *= inv_nn;
                cen[2] *= inv_nn;

                if let Some(mask) = active_elems
                    && !mask[ei]
                {
                    return Ok(PrecomputedElem {
                        volume: 0.0,
                        centroid: cen,
                        ke_unit: Vec::new(),
                        me_unit: Vec::new(),
                        me_lumped_diag: Vec::new(),
                        kt_unit: Vec::new(),
                        cth_unit: Vec::new(),
                        m_scalar_load: Vec::new(),
                        gp_b: Vec::new(),
                        gp_n: Vec::new(),
                        gp_weights: Vec::new(),
                        b_centroid: Vec::new(),
                    });
                }

                let mut ke = vec![0.0; n_edof * n_edof];
                let mut me = if needs.mass { vec![0.0; n_edof * n_edof] } else { Vec::new() };
                let mut kt = if needs.thermal { vec![0.0; nn * nn] } else { Vec::new() };
                let mut cth = if needs.thermo_elastic {
                    vec![0.0; n_edof * nn]
                } else {
                    Vec::new()
                };
                let mut m_sc = if need_scalar_load { vec![0.0; nn] } else { Vec::new() };
                let mut volume = 0.0;

                if dim == 2 {
                    let n_gp = q_k_tri.pts.len();
                    let mut gp_b = Vec::with_capacity(n_gp);
                    let mut gp_n = if needs.thermo_elastic {
                        Vec::with_capacity(n_gp)
                    } else {
                        Vec::new()
                    };
                    let mut gp_weights = Vec::with_capacity(n_gp);

                    for (xi, &w) in q_k_tri.pts.iter().zip(&q_k_tri.w) {
                        let (n, dn, _, det) = eval_jacobian_2d(mesh.shape, &coords[..nn], *xi)?;
                        let wt = w * det * eff_thick;
                        if !need_high_quad_2d {
                            volume += wt;
                        }
                        let mut bmat = vec![0.0; 3 * n_edof];
                        for a in 0..nn {
                            bmat[2 * a] = dn[a][0];
                            bmat[n_edof + 2 * a + 1] = dn[a][1];
                            bmat[2 * n_edof + 2 * a] = dn[a][1];
                            bmat[2 * n_edof + 2 * a + 1] = dn[a][0];
                        }
                        for i in 0..n_edof {
                            let b0i = bmat[i];
                            let b1i = bmat[n_edof + i];
                            let b2i = bmat[2 * n_edof + i];
                            let db0 = d2[0][0] * b0i + d2[0][1] * b1i + d2[0][2] * b2i;
                            let db1 = d2[1][0] * b0i + d2[1][1] * b1i + d2[1][2] * b2i;
                            let db2 = d2[2][0] * b0i + d2[2][1] * b1i + d2[2][2] * b2i;
                            for j in 0..n_edof {
                                ke[i * n_edof + j] += wt
                                    * (db0 * bmat[j] + db1 * bmat[n_edof + j] + db2 * bmat[2 * n_edof + j]);
                            }
                        }
                        if needs.thermal {
                            for a in 0..nn {
                                for b in 0..nn {
                                    kt[a * nn + b] += wt * (dn[a][0] * dn[b][0] + dn[a][1] * dn[b][1]);
                                }
                            }
                        }
                        gp_b.push(bmat);
                        if needs.thermo_elastic {
                            gp_n.push(n[..nn].to_vec());
                        }
                        gp_weights.push(wt);
                    }

                    if need_high_quad_2d {
                        for (xi, &w) in q_m_tri.pts.iter().zip(&q_m_tri.w) {
                            let (n, dn, _, det) = eval_jacobian_2d(mesh.shape, &coords[..nn], *xi)?;
                            let wt = w * det * eff_thick;
                            volume += wt;
                            if needs.mass || need_scalar_load {
                                for a in 0..nn {
                                    if need_scalar_load {
                                        m_sc[a] += wt * n[a];
                                    }
                                    if needs.mass {
                                        for b in 0..nn {
                                            let v = wt * n[a] * n[b];
                                            me[(2 * a) * n_edof + 2 * b] += v;
                                            me[(2 * a + 1) * n_edof + 2 * b + 1] += v;
                                        }
                                    }
                                }
                            }
                            if needs.thermo_elastic {
                                // Integrate B^T D_hat 1 N on degree-4 (Tri6) / degree-2 (Tri3) rule
                                // so cubic thermo-elastic coupling is exact.
                                for c in 0..nn {
                                    let (dx, dy) = (dn[c][0], dn[c][1]);
                                    let bt_da_x = dx * d_alpha_2[0] + dy * d_alpha_2[2];
                                    let bt_da_y = dy * d_alpha_2[1] + dx * d_alpha_2[2];
                                    let row_x = (2 * c) * nn;
                                    let row_y = (2 * c + 1) * nn;
                                    for a in 0..nn {
                                        let wna = wt * n[a];
                                        cth[row_x + a] += wna * bt_da_x;
                                        cth[row_y + a] += wna * bt_da_y;
                                    }
                                }
                            }
                        }
                    }

                    let (_, dn_c, _, _) =
                        eval_jacobian_2d(mesh.shape, &coords[..nn], [1.0 / 3.0, 1.0 / 3.0, 0.0])?;
                    let mut b_cen = vec![0.0; 3 * n_edof];
                    for a in 0..nn {
                        b_cen[2 * a] = dn_c[a][0];
                        b_cen[n_edof + 2 * a + 1] = dn_c[a][1];
                        b_cen[2 * n_edof + 2 * a] = dn_c[a][1];
                        b_cen[2 * n_edof + 2 * a + 1] = dn_c[a][0];
                    }

                    let me_lumped_diag = if needs.mass {
                        hrz_lump(&me, n_edof, dpn, volume)
                    } else {
                        Vec::new()
                    };
                    Ok(PrecomputedElem {
                        volume,
                        centroid: cen,
                        ke_unit: ke,
                        me_unit: me,
                        me_lumped_diag,
                        kt_unit: kt,
                        cth_unit: cth,
                        m_scalar_load: m_sc,
                        gp_b,
                        gp_n,
                        gp_weights,
                        b_centroid: b_cen,
                    })
                } else {
                    let n_gp = q_k_tet.pts.len();
                    let mut gp_b = Vec::with_capacity(n_gp);
                    let mut gp_n = if needs.thermo_elastic {
                        Vec::with_capacity(n_gp)
                    } else {
                        Vec::new()
                    };
                    let mut gp_weights = Vec::with_capacity(n_gp);

                    for (xi, &w) in q_k_tet.pts.iter().zip(&q_k_tet.w) {
                        let (n, dn, _, det) = eval_jacobian_3d(mesh.shape, &coords[..nn], *xi)?;
                        let wt = w * det;
                        if !need_high_quad_3d {
                            volume += wt;
                        }
                        let mut bmat = vec![0.0; 6 * n_edof];
                        for a in 0..nn {
                            let (dx, dy, dz) = (dn[a][0], dn[a][1], dn[a][2]);
                            let col = 3 * a;
                            bmat[col] = dx;
                            bmat[n_edof + col + 1] = dy;
                            bmat[2 * n_edof + col + 2] = dz;
                            bmat[3 * n_edof + col + 1] = dz;
                            bmat[3 * n_edof + col + 2] = dy;
                            bmat[4 * n_edof + col] = dz;
                            bmat[4 * n_edof + col + 2] = dx;
                            bmat[5 * n_edof + col] = dy;
                            bmat[5 * n_edof + col + 1] = dx;
                        }
                        for i in 0..n_edof {
                            let mut db = [0.0; 6];
                            for r in 0..6 {
                                let mut s = 0.0;
                                for c in 0..6 {
                                    s += d3[r][c] * bmat[c * n_edof + i];
                                }
                                db[r] = s;
                            }
                            for j in 0..n_edof {
                                let mut sum = 0.0;
                                for r in 0..6 {
                                    sum += db[r] * bmat[r * n_edof + j];
                                }
                                ke[i * n_edof + j] += wt * sum;
                            }
                        }
                        if needs.thermal {
                            for a in 0..nn {
                                for b in 0..nn {
                                    kt[a * nn + b] += wt
                                        * (dn[a][0] * dn[b][0]
                                            + dn[a][1] * dn[b][1]
                                            + dn[a][2] * dn[b][2]);
                                }
                            }
                        }
                        gp_b.push(bmat);
                        if needs.thermo_elastic {
                            gp_n.push(n[..nn].to_vec());
                        }
                        gp_weights.push(wt);
                    }

                    if need_high_quad_3d {
                        let (m_pts, m_ws): (&[[f64; 3]], &[f64]) = if mesh.shape == ElemShape::Tet4 {
                            (&q_m_tet4.pts, &q_m_tet4.w)
                        } else {
                            (&q_m_tet10_pts, &q_m_tet10_w)
                        };
                        for (xi, &w) in m_pts.iter().zip(m_ws) {
                            let (n, dn, _, det) = eval_jacobian_3d(mesh.shape, &coords[..nn], *xi)?;
                            let wt = w * det;
                            volume += wt;
                            if needs.mass || need_scalar_load {
                                for a in 0..nn {
                                    if need_scalar_load {
                                        m_sc[a] += wt * n[a];
                                    }
                                    if needs.mass {
                                        for b in 0..nn {
                                            let v = wt * n[a] * n[b];
                                            for r in 0..3 {
                                                me[(3 * a + r) * n_edof + 3 * b + r] += v;
                                            }
                                        }
                                    }
                                }
                            }
                            if needs.thermo_elastic {
                                // Integrate B^T D_hat 1 N on degree-5 15-pt (Tet10) / degree-2 (Tet4)
                                // rule so cubic thermo-elastic coupling is exact.
                                for c in 0..nn {
                                    let (dx, dy, dz) = (dn[c][0], dn[c][1], dn[c][2]);
                                    let bt_da_x = dx * d_alpha_3[0] + dz * d_alpha_3[4] + dy * d_alpha_3[5];
                                    let bt_da_y = dy * d_alpha_3[1] + dz * d_alpha_3[3] + dx * d_alpha_3[5];
                                    let bt_da_z = dz * d_alpha_3[2] + dy * d_alpha_3[3] + dx * d_alpha_3[4];
                                    let row_x = (3 * c) * nn;
                                    let row_y = (3 * c + 1) * nn;
                                    let row_z = (3 * c + 2) * nn;
                                    for a in 0..nn {
                                        let wna = wt * n[a];
                                        cth[row_x + a] += wna * bt_da_x;
                                        cth[row_y + a] += wna * bt_da_y;
                                        cth[row_z + a] += wna * bt_da_z;
                                    }
                                }
                            }
                        }
                    }

                    let (_, dn_c, _, _) =
                        eval_jacobian_3d(mesh.shape, &coords[..nn], [0.25, 0.25, 0.25])?;
                    let mut b_cen = vec![0.0; 6 * n_edof];
                    for a in 0..nn {
                        let (dx, dy, dz) = (dn_c[a][0], dn_c[a][1], dn_c[a][2]);
                        let col = 3 * a;
                        b_cen[col] = dx;
                        b_cen[n_edof + col + 1] = dy;
                        b_cen[2 * n_edof + col + 2] = dz;
                        b_cen[3 * n_edof + col + 1] = dz;
                        b_cen[3 * n_edof + col + 2] = dy;
                        b_cen[4 * n_edof + col] = dz;
                        b_cen[4 * n_edof + col + 2] = dx;
                        b_cen[5 * n_edof + col] = dy;
                        b_cen[5 * n_edof + col + 1] = dx;
                    }

                    let me_lumped_diag = if needs.mass {
                        hrz_lump(&me, n_edof, dpn, volume)
                    } else {
                        Vec::new()
                    };
                    Ok(PrecomputedElem {
                        volume,
                        centroid: cen,
                        ke_unit: ke,
                        me_unit: me,
                        me_lumped_diag,
                        kt_unit: kt,
                        cth_unit: cth,
                        m_scalar_load: m_sc,
                        gp_b,
                        gp_n,
                        gp_weights,
                        b_centroid: b_cen,
                    })
                }
            })
            .collect::<Result<Vec<_>, String>>()?;

        let elem_region: Vec<u32> = (0..mesh.elems.len()).map(|ei| mesh.elem_region_of(ei)).collect();
        let n_elems = pre_elems.len();
        let mut elem_volumes = Vec::with_capacity(n_elems);
        let mut elem_centroids = Vec::with_capacity(n_elems);
        let mut ke_unit = Vec::with_capacity(n_elems);
        let mut me_unit = Vec::with_capacity(n_elems);
        let mut me_lumped_diag = Vec::with_capacity(n_elems);
        let mut kt_unit = Vec::with_capacity(n_elems);
        let mut cth_unit = Vec::with_capacity(n_elems);
        let mut m_scalar_load = Vec::with_capacity(n_elems);
        let mut gp_b = Vec::with_capacity(n_elems);
        let mut gp_n = Vec::with_capacity(n_elems);
        let mut gp_weights = Vec::with_capacity(n_elems);
        let mut b_centroid = Vec::with_capacity(n_elems);

        for pe in pre_elems {
            elem_volumes.push(pe.volume);
            elem_centroids.push(pe.centroid);
            ke_unit.push(pe.ke_unit);
            me_unit.push(pe.me_unit);
            me_lumped_diag.push(pe.me_lumped_diag);
            kt_unit.push(pe.kt_unit);
            cth_unit.push(pe.cth_unit);
            m_scalar_load.push(pe.m_scalar_load);
            gp_b.push(pe.gp_b);
            gp_n.push(pe.gp_n);
            gp_weights.push(pe.gp_weights);
            b_centroid.push(pe.b_centroid);
        }

        Ok(Self {
            shape: mesh.shape,
            dim,
            dpn,
            n_nodes,
            n_elems,
            n_elem_nodes: nn,
            n_edof,
            n_voigt,
            thickness: eff_thick,
            plane,
            nu,
            alpha_th,
            nodes: mesh.nodes.clone(),
            elems: mesh.elems.clone(),
            elem_region,
            elem_volumes,
            elem_centroids,
            ke_unit,
            me_unit,
            me_lumped_diag,
            kt_unit,
            cth_unit,
            m_scalar_load,
            gp_b,
            gp_n,
            gp_weights,
            b_centroid,
            elems_hash,
            active_elems: active_elems.map(|m| m.to_vec()),
        })
    }

    #[inline]
    pub fn ndof(&self) -> usize {
        self.n_nodes * self.dpn
    }

    #[inline]
    fn elem_dofs(&self, ei: usize) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.n_edof);
        for &nd in &self.elems[ei] {
            let base = nd as usize * self.dpn;
            for c in 0..self.dpn {
                out.push(base + c);
            }
        }
        out
    }

    #[inline]
    fn gather_elem_u(&self, ei: usize, u: &[f64], ue: &mut [f64]) {
        let mut p = 0;
        for &nd in &self.elems[ei] {
            let base = nd as usize * self.dpn;
            for c in 0..self.dpn {
                ue[p] = u[base + c];
                p += 1;
            }
        }
    }

    #[inline]
    fn scatter_add_elem_u(&self, ei: usize, fe: &[f64], f: &mut [f64]) {
        let mut p = 0;
        for &nd in &self.elems[ei] {
            let base = nd as usize * self.dpn;
            for c in 0..self.dpn {
                f[base + c] += fe[p];
                p += 1;
            }
        }
    }

    #[inline]
    fn gather_elem_scalar(&self, ei: usize, s: &[f64], se: &mut [f64]) {
        for (a, &nd) in self.elems[ei].iter().enumerate() {
            se[a] = s[nd as usize];
        }
    }

    #[inline]
    fn eval_stress_voigt_with_b(&self, bmat: &[f64], ue: &[f64], e_mod: f64) -> [f64; 6] {
        let mut eps = [0.0; 6];
        for r in 0..self.n_voigt {
            let row = &bmat[r * self.n_edof..(r + 1) * self.n_edof];
            let mut sum = 0.0;
            for j in 0..self.n_edof {
                sum += row[j] * ue[j];
            }
            eps[r] = sum;
        }
        let mut sig = [0.0; 6];
        if self.dim == 2 {
            let d = unit_constitutive_2d(self.nu, self.plane);
            for r in 0..3 {
                sig[r] = e_mod * (d[r][0] * eps[0] + d[r][1] * eps[1] + d[r][2] * eps[2]);
            }
        } else {
            let d = unit_constitutive_3d(self.nu);
            for r in 0..6 {
                let mut s = 0.0;
                for c in 0..6 {
                    s += d[r][c] * eps[c];
                }
                sig[r] = e_mod * s;
            }
        }
        sig
    }

    fn assemble_scaled_stiffness_triplets(&self, elem_moduli: &[f64]) -> Vec<(u32, u32, f64)> {
        let per_elem: Vec<Vec<(u32, u32, f64)>> = (0..self.n_elems)
            .into_par_iter()
            .map(|ei| {
                let ke = &self.ke_unit[ei];
                if ke.is_empty() {
                    return Vec::new();
                }
                let mod_e = elem_moduli[ei];
                let dofs = self.elem_dofs(ei);
                let mut local = Vec::with_capacity(self.n_edof * self.n_edof);
                for r in 0..self.n_edof {
                    let dr = dofs[r] as u32;
                    for c in 0..self.n_edof {
                        let v = mod_e * ke[r * self.n_edof + c];
                        local.push((dr, dofs[c] as u32, v));
                    }
                }
                local
            })
            .collect();
        let total: usize = per_elem.iter().map(|v| v.len()).sum();
        let mut out = Vec::with_capacity(total);
        for v in per_elem {
            out.extend(v);
        }
        out
    }

    fn assemble_scaled_mass_triplets(
        &self,
        elem_densities: &[f64],
        lumped: bool,
    ) -> Vec<(u32, u32, f64)> {
        let per_elem: Vec<Vec<(u32, u32, f64)>> = (0..self.n_elems)
            .into_par_iter()
            .map(|ei| {
                let rho_e = elem_densities[ei];
                if lumped {
                    let md = &self.me_lumped_diag[ei];
                    if md.is_empty() {
                        return Vec::new();
                    }
                    let dofs = self.elem_dofs(ei);
                    let mut local = Vec::with_capacity(self.n_edof);
                    for r in 0..self.n_edof {
                        local.push((dofs[r] as u32, dofs[r] as u32, rho_e * md[r]));
                    }
                    local
                } else {
                    let me = &self.me_unit[ei];
                    if me.is_empty() {
                        return Vec::new();
                    }
                    let dofs = self.elem_dofs(ei);
                    let mut local = Vec::with_capacity(self.n_edof * self.n_edof);
                    for r in 0..self.n_edof {
                        let dr = dofs[r] as u32;
                        for c in 0..self.n_edof {
                            local.push((dr, dofs[c] as u32, rho_e * me[r * self.n_edof + c]));
                        }
                    }
                    local
                }
            })
            .collect();
        let total: usize = per_elem.iter().map(|v| v.len()).sum();
        let mut out = Vec::with_capacity(total);
        for v in per_elem {
            out.extend(v);
        }
        out
    }

    fn assemble_scaled_conductivity_triplets(&self, elem_k: &[f64]) -> Vec<(u32, u32, f64)> {
        let nn = self.n_elem_nodes;
        let per_elem: Vec<Vec<(u32, u32, f64)>> = (0..self.n_elems)
            .into_par_iter()
            .map(|ei| {
                let kt = &self.kt_unit[ei];
                if kt.is_empty() {
                    return Vec::new();
                }
                let k_e = elem_k[ei];
                let el = &self.elems[ei];
                let mut local = Vec::with_capacity(nn * nn);
                for r in 0..nn {
                    let dr = el[r];
                    for c in 0..nn {
                        local.push((dr, el[c], k_e * kt[r * nn + c]));
                    }
                }
                local
            })
            .collect();
        let total: usize = per_elem.iter().map(|v| v.len()).sum();
        let mut out = Vec::with_capacity(total);
        for v in per_elem {
            out.extend(v);
        }
        out
    }
}

/// HRZ (Hinton–Rock–Zienkiewicz) positive diagonal mass lumping preserving total element mass per component.
fn hrz_lump(me_unit: &[f64], n_edof: usize, dpn: usize, volume: f64) -> Vec<f64> {
    let mut diag = vec![0.0; n_edof];
    for c in 0..dpn {
        let mut sum_diag = 0.0;
        let mut i = c;
        while i < n_edof {
            sum_diag += me_unit[i * n_edof + i].max(0.0);
            i += dpn;
        }
        let scale = if sum_diag > 0.0 { volume / sum_diag } else { 0.0 };
        let mut j = c;
        while j < n_edof {
            diag[j] = me_unit[j * n_edof + j].max(0.0) * scale;
            j += dpn;
        }
    }
    diag
}

#[inline]
fn quad_dot_sym(mat: &[f64], a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let mut sum = 0.0;
    for i in 0..n {
        let ai = a[i];
        if ai == 0.0 {
            continue;
        }
        let row = &mat[i * n..(i + 1) * n];
        let mut row_s = 0.0;
        for j in 0..n {
            row_s += row[j] * b[j];
        }
        sum += ai * row_s;
    }
    sum
}

/// Overflow-safe KS aggregation of scalar values `s` with reference scale `s_ref` and sharpness `rho_ks`.
fn ks_upper_and_weights(values: &[f64], rho_ks: f64, s_ref: f64) -> (f64, Vec<f64>) {
    if values.is_empty() {
        return (0.0, vec![]);
    }
    let sr = s_ref.abs().max(1e-30);
    let rho = rho_ks.max(1e-6);
    let m_hat = values.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b / sr));
    let mut weights = Vec::with_capacity(values.len());
    let mut sum = 0.0;
    for &v in values {
        let e = (rho * (v / sr - m_hat)).exp();
        weights.push(e);
        sum += e;
    }
    let ks = sr * (m_hat + sum.ln() / rho);
    if sum > 0.0 {
        for w in &mut weights {
            *w /= sum;
        }
    }
    (ks, weights)
}

/// Overflow-safe KS soft-min aggregation for maximizing minimum eigenvalues.
fn ks_lower_and_weights(values: &[f64], rho_ks: f64, s_ref: f64) -> (f64, Vec<f64>) {
    if values.is_empty() {
        return (0.0, vec![]);
    }
    let sr = s_ref.abs().max(1e-30);
    let rho = rho_ks.max(1e-6);
    let m_hat = values.iter().fold(f64::INFINITY, |a, &b| a.min(b / sr));
    let mut weights = Vec::with_capacity(values.len());
    let mut sum = 0.0;
    for &v in values {
        let e = (-rho * (v / sr - m_hat)).exp();
        weights.push(e);
        sum += e;
    }
    let ks = sr * (m_hat - sum.ln() / rho);
    if sum > 0.0 {
        for w in &mut weights {
            *w /= sum;
        }
    }
    (ks, weights)
}

fn pnorm_and_weights(values: &[f64], weights_in: Option<&[f64]>, p_norm: f64) -> (f64, Vec<f64>) {
    let n = values.len();
    if n == 0 {
        return (0.0, vec![]);
    }
    let p = p_norm.max(1.0);
    let m = values.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
    if m <= 0.0 {
        return (0.0, vec![0.0; n]);
    }
    let w_tot = weights_in.map_or(1.0, |ws| ws.iter().sum::<f64>().max(1e-300));
    let mut sum_p = 0.0;
    let mut ratios = Vec::with_capacity(n);
    for (i, &v) in values.iter().enumerate() {
        let wi = weights_in.map_or(1.0, |ws| ws[i] / w_tot);
        let r = v.max(0.0) / m;
        ratios.push((wi, r));
        sum_p += wi * r.powf(p);
    }
    if sum_p <= 0.0 {
        return (0.0, vec![0.0; n]);
    }
    let sigma_p = m * sum_p.powf(1.0 / p);
    let factor = sum_p.powf(1.0 / p - 1.0);
    let derivs: Vec<f64> = ratios
        .into_iter()
        .map(|(wi, r)| wi * r.powf(p - 1.0) * factor)
        .collect();
    (sigma_p, derivs)
}

// =================================================================================================
// Rotor Centrifugal Overspeed Stress Evaluator + Magnet Load Transfer
// =================================================================================================

/// Magnet-to-iron centrifugal load transfer model.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum MagnetLoadModel {
    /// Full continuum mesh bonding iron and magnets together across shared nodes (baseline).
    Bonded,
    /// Solves on iron skeleton elements only, transferring each magnet component's exact net
    /// centrifugal force $\mathbf{F}_{c,k}$ as a distributed outward radial bearing traction onto
    /// the pocket's outer iron interface edges ($\hat{\mathbf{n}}_{\text{out}}\cdot\hat{\mathbf{r}} > 0.1$).
    #[default]
    NoTensionRadialTransfer,
    /// Iterative semi-smooth active-set unilateral compression-only penalty springs across split
    /// iron-magnet interface nodes (`2..=max_iters` passes, zero tension on opening gaps).
    ActiveSetGapContact { penalty_factor: f64, max_iters: usize },
}

/// Shaft-bore boundary condition for rotor sector stress evaluation.
#[derive(Clone, Debug, PartialEq)]
pub enum ShaftBoreBc {
    /// Zero radial & tangential displacement (`u_x = u_y = 0`) at the listed shaft-bore nodes.
    Fixed { nodes: Vec<usize> },
    /// Prescribed radial interference displacement $\mathbf{u} = \delta_r \hat{\mathbf{r}}$ at shaft-bore nodes.
    ShrinkFitRadial { nodes: Vec<usize>, radial_interference_m: f64 },
    /// Free inner bore (e.g. rotating annular disk benchmark): removes only the single $k=0$
    /// rigid-body rotation mode by fixing tangential $u_\theta = 0$ at one low-boundary node.
    SuppressRigidRotation { low_boundary_node: usize },
}

/// Lamination steel material and geometry properties.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RotorMaterialSpec {
    pub e_pa: f64,
    pub nu: f64,
    pub rho_kg_m3: f64,
    pub yield_pa: f64,
    pub thickness_m: f64,
    pub plane: PlaneKind,
}

/// Permanent magnet elastic and inertial properties.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MagnetMaterialSpec {
    pub e_pa: f64,
    pub nu: f64,
    pub rho_kg_m3: f64,
}

/// Configuration for [`solve_rotor_centrifugal_stress`].
#[derive(Clone, Debug)]
pub struct RotorStressConfig<'a> {
    pub iron_regions: &'a [u32],
    pub magnet_regions: &'a [u32],
    pub omega_rad_s: f64,
    pub lamination: RotorMaterialSpec,
    pub magnet: MagnetMaterialSpec,
    pub bore_bc: ShaftBoreBc,
    pub cyclic: Option<&'a CyclicSymmetry>,
    pub load_model: MagnetLoadModel,
    pub ks_rho: f64,
    pub solver: SolidSolverOptions,
}

/// Output of [`solve_rotor_centrifugal_stress`].
#[derive(Clone, Debug)]
pub struct RotorStressResult {
    /// Full nodal displacements `[ux_0, uy_0, ...]` [m] (length `2 * mesh.nodes.len()`).
    pub displacements: Vec<f64>,
    /// Peak Gauss-point von Mises stress per mesh element [Pa] (0 outside iron regions).
    pub elem_von_mises: Vec<f64>,
    /// Centroid Cauchy stress `[sxx, syy, txy]` per element [Pa] (0 outside active regions).
    pub elem_stress_voigt: Vec<[f64; 3]>,
    pub max_von_mises_pa: f64,
    pub p99_von_mises_pa: f64,
    pub ks_von_mises_pa: f64,
    pub safety_factor: f64,
    /// Maximum outward radial displacement $u_r$ [m] on the outer iron perimeter ($r \approx r_{\max}$).
    pub radial_expansion_m: f64,
    pub solve_info: LinearSolveSummary,
}

/// Evaluates 2D (`Tri3` / `Tri6`) centrifugal overspeed stress on a rotor or annular sector mesh
/// with static $k=0$ cyclic symmetry and configurable magnet-to-bridge load transfer.
pub fn solve_rotor_centrifugal_stress(
    mesh: &Mesh,
    cfg: &RotorStressConfig<'_>,
) -> Result<RotorStressResult, String> {
    if !matches!(mesh.shape, ElemShape::Tri3 | ElemShape::Tri6) {
        return Err(format!(
            "solve_rotor_centrifugal_stress supports 2D Tri3/Tri6 meshes (got {:?})",
            mesh.shape
        ));
    }
    if cfg.iron_regions.is_empty() {
        return Err("solve_rotor_centrifugal_stress requires at least one iron region".into());
    }
    let iron_set: HashSet<u32> = cfg.iron_regions.iter().copied().collect();
    let mag_set: HashSet<u32> = cfg.magnet_regions.iter().copied().collect();
    let n_nodes = mesh.nodes.len();
    let n_elems = mesh.elems.len();
    let nn = mesh.shape.n_nodes();
    let thick = cfg.lamination.thickness_m;
    if !(thick > 0.0) {
        return Err("lamination thickness must be positive".into());
    }

    let mut iron_mask = vec![false; n_elems];
    let mut mag_mask = vec![false; n_elems];
    let mut any_mag = false;
    for ei in 0..n_elems {
        let reg = mesh.elem_region_of(ei);
        let is_iron = iron_set.contains(&reg);
        let is_mag = mag_set.contains(&reg);
        iron_mask[ei] = is_iron;
        if is_mag && !is_iron {
            mag_mask[ei] = true;
            any_mag = true;
        }
    }

    let (ws_iron, ws_mag) = match cfg.load_model {
        MagnetLoadModel::NoTensionRadialTransfer => {
            let ws_i = SolidFemWorkspace::new_with_needs(
                mesh,
                cfg.lamination.nu,
                cfg.lamination.plane,
                thick,
                0.0,
                WorkspaceNeeds::ELASTIC_ONLY,
                Some(&iron_mask),
            )?;
            (ws_i, None)
        }
        MagnetLoadModel::Bonded => {
            if !any_mag || (cfg.magnet.nu - cfg.lamination.nu).abs() < 1e-14 {
                let mut combined_mask = iron_mask;
                for (ei, &m) in mag_mask.iter().enumerate() {
                    combined_mask[ei] |= m;
                }
                let ws_i = SolidFemWorkspace::new_with_needs(
                    mesh,
                    cfg.lamination.nu,
                    cfg.lamination.plane,
                    thick,
                    0.0,
                    WorkspaceNeeds::ELASTIC_ONLY,
                    Some(&combined_mask),
                )?;
                (ws_i, None)
            } else {
                let ws_i = SolidFemWorkspace::new_with_needs(
                    mesh,
                    cfg.lamination.nu,
                    cfg.lamination.plane,
                    thick,
                    0.0,
                    WorkspaceNeeds::ELASTIC_ONLY,
                    Some(&iron_mask),
                )?;
                let ws_m = SolidFemWorkspace::new_with_needs(
                    mesh,
                    cfg.magnet.nu,
                    cfg.lamination.plane,
                    thick,
                    0.0,
                    WorkspaceNeeds::ELASTIC_ONLY,
                    Some(&mag_mask),
                )?;
                (ws_i, Some(ws_m))
            }
        }
        MagnetLoadModel::ActiveSetGapContact { .. } => {
            let ws_i = SolidFemWorkspace::new_with_needs(
                mesh,
                cfg.lamination.nu,
                cfg.lamination.plane,
                thick,
                0.0,
                WorkspaceNeeds::ELASTIC_ONLY,
                Some(&iron_mask),
            )?;
            let ws_m = if any_mag {
                Some(SolidFemWorkspace::new_with_needs(
                    mesh,
                    cfg.magnet.nu,
                    cfg.lamination.plane,
                    thick,
                    0.0,
                    WorkspaceNeeds::ELASTIC_ONLY,
                    Some(&mag_mask),
                )?)
            } else {
                None
            };
            (ws_i, ws_m)
        }
    };

    let bore_fixed = build_bore_dofs(&mesh.nodes, &cfg.bore_bc)?;
    let q_body = if mesh.shape == ElemShape::Tri3 {
        quad::triangle(2)
    } else {
        quad::triangle(4)
    };
    let omega2 = cfg.omega_rad_s * cfg.omega_rad_s;

    let mut cache = SolidSolverCache::default();
    let (u_full, solve_info, active_iron_only_nodes) = match cfg.load_model {
        MagnetLoadModel::Bonded => {
            let mut active_nodes = vec![false; n_nodes];
            let mut trips = Vec::new();
            let mut f = vec![0.0; 2 * n_nodes];
            for ei in 0..n_elems {
                let reg = mesh.elem_region_of(ei);
                let is_iron = iron_set.contains(&reg);
                let is_mag = mag_set.contains(&reg);
                if !is_iron && !is_mag {
                    continue;
                }
                for &nd in &mesh.elems[ei] {
                    active_nodes[nd as usize] = true;
                }
                let (e_mod, rho, ws_ref) = if is_iron {
                    (cfg.lamination.e_pa, cfg.lamination.rho_kg_m3, &ws_iron)
                } else {
                    (
                        cfg.magnet.e_pa,
                        cfg.magnet.rho_kg_m3,
                        ws_mag.as_ref().unwrap_or(&ws_iron),
                    )
                };
                let dofs = ws_ref.elem_dofs(ei);
                let ke = &ws_ref.ke_unit[ei];
                let ned = ws_ref.n_edof;
                for r in 0..ned {
                    for c in 0..ned {
                        trips.push((dofs[r] as u32, dofs[c] as u32, e_mod * ke[r * ned + c]));
                    }
                }
                add_centrifugal_elem_load(mesh, ei, nn, thick, rho * omega2, &q_body, &mut f);
            }
            let mut fixed = bore_fixed;
            for (ni, &act) in active_nodes.iter().enumerate() {
                if !act {
                    fixed.push((2 * ni, 0.0));
                    fixed.push((2 * ni + 1, 0.0));
                }
            }
            let red = CyclicStaticReduction::new(n_nodes, 2, &fixed, cfg.cyclic)?;
            let k_red = red.restrict_triplets(&trips);
            let rhs_red = red.lifted_rhs(&trips, &f);
            let fac = FactorizedSpd::build(
                red.n_reduced,
                &k_red,
                2,
                Some((&red, &mesh.nodes)),
                &cfg.solver,
                &mut cache,
            )?;
            let (q, info) = fac.solve(&rhs_red)?;
            let u = red.scatter(&q);
            (u, info, active_nodes)
        }
        MagnetLoadModel::NoTensionRadialTransfer => {
            let mut iron_nodes = vec![false; n_nodes];
            let mut trips = Vec::new();
            let mut f = vec![0.0; 2 * n_nodes];
            for ei in 0..n_elems {
                let reg = mesh.elem_region_of(ei);
                if !iron_set.contains(&reg) {
                    continue;
                }
                for &nd in &mesh.elems[ei] {
                    iron_nodes[nd as usize] = true;
                }
                let dofs = ws_iron.elem_dofs(ei);
                let ke = &ws_iron.ke_unit[ei];
                let ned = ws_iron.n_edof;
                for r in 0..ned {
                    for c in 0..ned {
                        trips.push((
                            dofs[r] as u32,
                            dofs[c] as u32,
                            cfg.lamination.e_pa * ke[r * ned + c],
                        ));
                    }
                }
                add_centrifugal_elem_load(
                    mesh,
                    ei,
                    nn,
                    thick,
                    cfg.lamination.rho_kg_m3 * omega2,
                    &q_body,
                    &mut f,
                );
            }

            if !mag_set.is_empty() {
                transfer_magnet_centrifugal_loads(
                    mesh,
                    &iron_set,
                    &mag_set,
                    thick,
                    cfg.magnet.rho_kg_m3 * omega2,
                    &q_body,
                    &mut f,
                )?;
            }

            let mut fixed = bore_fixed;
            for (ni, &act) in iron_nodes.iter().enumerate() {
                if !act {
                    fixed.push((2 * ni, 0.0));
                    fixed.push((2 * ni + 1, 0.0));
                }
            }
            let red = CyclicStaticReduction::new(n_nodes, 2, &fixed, cfg.cyclic)?;
            let k_red = red.restrict_triplets(&trips);
            let rhs_red = red.lifted_rhs(&trips, &f);
            let fac = FactorizedSpd::build(
                red.n_reduced,
                &k_red,
                2,
                Some((&red, &mesh.nodes)),
                &cfg.solver,
                &mut cache,
            )?;
            let (q, info) = fac.solve(&rhs_red)?;
            let u = red.scatter(&q);
            (u, info, iron_nodes)
        }
        MagnetLoadModel::ActiveSetGapContact { penalty_factor, max_iters } => {
            solve_rotor_active_set_gap_contact(
                mesh,
                &ws_iron,
                ws_mag.as_ref(),
                &iron_set,
                &mag_set,
                cfg,
                &bore_fixed,
                omega2,
                &q_body,
                penalty_factor.max(1.0),
                max_iters.clamp(1, 20),
                &mut cache,
            )?
        }
    };

    let mut elem_von_mises = vec![0.0; n_elems];
    let mut elem_stress_voigt = vec![[0.0; 3]; n_elems];
    let mut iron_gp_vm = Vec::new();
    let mut iron_gp_vol = Vec::new();
    let mut ue = vec![0.0; ws_iron.n_edof];

    for ei in 0..n_elems {
        let reg = mesh.elem_region_of(ei);
        let is_iron = iron_set.contains(&reg);
        let is_mag = mag_set.contains(&reg);
        if !is_iron && !(cfg.load_model == MagnetLoadModel::Bonded && is_mag) {
            continue;
        }
        let e_mod = if is_iron { cfg.lamination.e_pa } else { cfg.magnet.e_pa };
        let ws_ref = if is_iron {
            &ws_iron
        } else {
            ws_mag.as_ref().unwrap_or(&ws_iron)
        };
        ws_ref.gather_elem_u(ei, &u_full, &mut ue);
        let sig_cen = ws_ref.eval_stress_voigt_with_b(&ws_ref.b_centroid[ei], &ue, e_mod);
        elem_stress_voigt[ei] = [sig_cen[0], sig_cen[1], sig_cen[2]];

        let mut vm_peak = 0.0_f64;
        for (q, bmat) in ws_ref.gp_b[ei].iter().enumerate() {
            let sig = ws_ref.eval_stress_voigt_with_b(bmat, &ue, e_mod);
            let (s2, _) = von_mises_sq_and_grad(&sig, ws_ref.nu, Some(ws_ref.plane));
            let vm = s2.sqrt();
            vm_peak = vm_peak.max(vm);
            if is_iron {
                iron_gp_vm.push(vm);
                iron_gp_vol.push(ws_ref.gp_weights[ei][q]);
            }
        }
        if is_iron {
            elem_von_mises[ei] = vm_peak;
        }
    }

    let max_von_mises_pa = iron_gp_vm.iter().fold(0.0_f64, |a, &b| a.max(b));
    let p99_von_mises_pa = weighted_percentile(&iron_gp_vm, &iron_gp_vol, 0.99);
    let sig_ref = cfg.lamination.yield_pa.max(max_von_mises_pa).max(1.0);
    let (ks_von_mises_pa, _) = ks_upper_and_weights(&iron_gp_vm, cfg.ks_rho.max(1.0), sig_ref);
    let safety_factor = if max_von_mises_pa > 0.0 {
        cfg.lamination.yield_pa / max_von_mises_pa
    } else {
        f64::INFINITY
    };

    let mut r_max = 0.0_f64;
    for (ni, &act) in active_iron_only_nodes.iter().enumerate() {
        if act {
            let p = mesh.nodes[ni];
            r_max = r_max.max(p[0].hypot(p[1]));
        }
    }
    let outer_thresh = r_max * (1.0 - 1e-4);
    let mut radial_expansion_m = 0.0_f64;
    for (ni, &act) in active_iron_only_nodes.iter().enumerate() {
        if !act {
            continue;
        }
        let p = mesh.nodes[ni];
        let r = p[0].hypot(p[1]);
        if r > 1e-12 && r >= outer_thresh {
            let ur = (u_full[2 * ni] * p[0] + u_full[2 * ni + 1] * p[1]) / r;
            radial_expansion_m = radial_expansion_m.max(ur);
        }
    }

    Ok(RotorStressResult {
        displacements: u_full,
        elem_von_mises,
        elem_stress_voigt,
        max_von_mises_pa,
        p99_von_mises_pa,
        ks_von_mises_pa,
        safety_factor,
        radial_expansion_m,
        solve_info,
    })
}

fn build_bore_dofs(nodes: &[[f64; 3]], bc: &ShaftBoreBc) -> Result<Vec<(usize, f64)>, String> {
    let n_nodes = nodes.len();
    let mut out = Vec::new();
    match bc {
        ShaftBoreBc::Fixed { nodes: ids } => {
            for &ni in ids {
                if ni >= n_nodes {
                    return Err(format!("shaft bore node {ni} out of range ({n_nodes})"));
                }
                out.push((2 * ni, 0.0));
                out.push((2 * ni + 1, 0.0));
            }
        }
        ShaftBoreBc::ShrinkFitRadial { nodes: ids, radial_interference_m } => {
            for &ni in ids {
                if ni >= n_nodes {
                    return Err(format!("shrink-fit node {ni} out of range ({n_nodes})"));
                }
                let p = nodes[ni];
                let r = p[0].hypot(p[1]);
                let (ux, uy) = if r > 1e-15 {
                    (*radial_interference_m * p[0] / r, *radial_interference_m * p[1] / r)
                } else {
                    (0.0, 0.0)
                };
                out.push((2 * ni, ux));
                out.push((2 * ni + 1, uy));
            }
        }
        ShaftBoreBc::SuppressRigidRotation { low_boundary_node } => {
            if *low_boundary_node >= n_nodes {
                return Err(format!(
                    "low_boundary_node {low_boundary_node} out of range ({n_nodes})"
                ));
            }
            let p = nodes[*low_boundary_node];
            let r = p[0].hypot(p[1]);
            if r > 1e-15 && p[1].abs() <= p[0].abs() {
                out.push((2 * (*low_boundary_node) + 1, 0.0));
            } else {
                out.push((2 * (*low_boundary_node), 0.0));
            }
        }
    }
    Ok(out)
}

fn add_centrifugal_elem_load(
    mesh: &Mesh,
    ei: usize,
    nn: usize,
    thick: f64,
    rho_omega2: f64,
    q_body: &quad::QuadRule,
    f: &mut [f64],
) {
    let el = &mesh.elems[ei];
    let mut coords = [[0.0; 3]; 6];
    for a in 0..nn {
        coords[a] = mesh.nodes[el[a] as usize];
    }
    for (xi, &w) in q_body.pts.iter().zip(&q_body.w) {
        if let Ok((n, _, xq, det)) = eval_jacobian_2d(mesh.shape, &coords[..nn], *xi) {
            let wt = w * det * thick * rho_omega2;
            for a in 0..nn {
                let nd = el[a] as usize;
                f[2 * nd] += wt * n[a] * xq[0];
                f[2 * nd + 1] += wt * n[a] * xq[1];
            }
        }
    }
}

/// Evaluates 1D quadratic/linear edge shape functions on $s \in [0, 1]$ (`[c0, c1]` or `[c0, c1, mid]`).
#[inline]
fn edge_shape_01(n_edge_nodes: usize, s: f64) -> ([f64; 3], [f64; 3]) {
    if n_edge_nodes == 2 {
        ([1.0 - s, s, 0.0], [-1.0, 1.0, 0.0])
    } else {
        (
            [(1.0 - s) * (1.0 - 2.0 * s), s * (2.0 * s - 1.0), 4.0 * s * (1.0 - s)],
            [4.0 * s - 3.0, 4.0 * s - 1.0, 4.0 * (1.0 - 2.0 * s)],
        )
    }
}

struct SharedPmIronEdge {
    pm_elem: usize,
    edge_nodes: Vec<u32>,
    length: f64,
    out_normal: [f64; 2],
    radial_proj: f64,
}

fn collect_pm_iron_interface_edges(
    mesh: &Mesh,
    iron_set: &HashSet<u32>,
    mag_set: &HashSet<u32>,
) -> Vec<SharedPmIronEdge> {
    let is_tri6 = mesh.shape == ElemShape::Tri6;
    let lin = mesh.shape.linear();
    let faces = lin.faces();

    let mut edge_map: HashMap<(u32, u32), Vec<(usize, u32, Vec<u32>)>> = HashMap::new();
    for (ei, el) in mesh.elems.iter().enumerate() {
        let reg = mesh.elem_region_of(ei);
        if !iron_set.contains(&reg) && !mag_set.contains(&reg) {
            continue;
        }
        for (fi, f) in faces.iter().enumerate() {
            let a = el[f[0]];
            let b = el[f[1]];
            let key = (a.min(b), a.max(b));
            let mut enodes = vec![a, b];
            if is_tri6 {
                enodes.push(el[3 + fi]);
            }
            edge_map.entry(key).or_default().push((ei, reg, enodes));
        }
    }

    let mut out = Vec::new();
    for owners in edge_map.into_values() {
        if owners.len() != 2 {
            continue;
        }
        let pm_owner = if mag_set.contains(&owners[0].1) && iron_set.contains(&owners[1].1) {
            &owners[0]
        } else if mag_set.contains(&owners[1].1) && iron_set.contains(&owners[0].1) {
            &owners[1]
        } else {
            continue;
        };
        let pm_ei = pm_owner.0;
        let enodes = pm_owner.2.clone();
        let pa = mesh.nodes[enodes[0] as usize];
        let pb = mesh.nodes[enodes[1] as usize];
        let dx = pb[0] - pa[0];
        let dy = pb[1] - pa[1];
        let len = dx.hypot(dy);
        if len <= 1e-15 {
            continue;
        }
        let mut n_out = [dy / len, -dx / len];
        let mut pm_cen = [0.0; 2];
        for &nd in &mesh.elems[pm_ei][..3] {
            pm_cen[0] += mesh.nodes[nd as usize][0] / 3.0;
            pm_cen[1] += mesh.nodes[nd as usize][1] / 3.0;
        }
        let mid = [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])];
        if n_out[0] * (mid[0] - pm_cen[0]) + n_out[1] * (mid[1] - pm_cen[1]) < 0.0 {
            n_out = [-n_out[0], -n_out[1]];
        }
        let r = mid[0].hypot(mid[1]).max(1e-30);
        let proj = (n_out[0] * mid[0] + n_out[1] * mid[1]) / r;
        out.push(SharedPmIronEdge {
            pm_elem: pm_ei,
            edge_nodes: enodes,
            length: len,
            out_normal: n_out,
            radial_proj: proj,
        });
    }
    out
}

fn transfer_magnet_centrifugal_loads(
    mesh: &Mesh,
    iron_set: &HashSet<u32>,
    mag_set: &HashSet<u32>,
    thick: f64,
    rho_pm_omega2: f64,
    q_body: &quad::QuadRule,
    f: &mut [f64],
) -> Result<(), String> {
    let n_elems = mesh.elems.len();
    let nn = mesh.shape.n_nodes();
    let faces = mesh.shape.linear().faces();

    let mut mag_edge_elems: HashMap<(u32, u32, u32), Vec<usize>> = HashMap::new();
    for (ei, el) in mesh.elems.iter().enumerate() {
        let reg = mesh.elem_region_of(ei);
        if !mag_set.contains(&reg) {
            continue;
        }
        for f_loc in faces {
            let a = el[f_loc[0]];
            let b = el[f_loc[1]];
            mag_edge_elems
                .entry((reg, a.min(b), a.max(b)))
                .or_default()
                .push(ei);
        }
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_elems];
    for list in mag_edge_elems.into_values() {
        if list.len() == 2 {
            adj[list[0]].push(list[1]);
            adj[list[1]].push(list[0]);
        }
    }

    let mut comp_of = vec![usize::MAX; n_elems];
    let mut comps: Vec<Vec<usize>> = Vec::new();
    let mut queue = VecDeque::new();
    for ei in 0..n_elems {
        if !mag_set.contains(&mesh.elem_region_of(ei)) || comp_of[ei] != usize::MAX {
            continue;
        }
        let cid = comps.len();
        comp_of[ei] = cid;
        queue.push_back(ei);
        let mut mem = Vec::new();
        while let Some(cur) = queue.pop_front() {
            mem.push(cur);
            for &nb in &adj[cur] {
                if comp_of[nb] == usize::MAX {
                    comp_of[nb] = cid;
                    queue.push_back(nb);
                }
            }
        }
        comps.push(mem);
    }

    let shared_edges = collect_pm_iron_interface_edges(mesh, iron_set, mag_set);
    let mut comp_edges: Vec<Vec<&SharedPmIronEdge>> = vec![Vec::new(); comps.len()];
    for ed in &shared_edges {
        let cid = comp_of[ed.pm_elem];
        if cid < comp_edges.len() {
            comp_edges[cid].push(ed);
        }
    }

    let edge_rule = quad::segment(5);
    for (cid, mem) in comps.iter().enumerate() {
        let mut fc = [0.0; 2];
        for &ei in mem {
            let el = &mesh.elems[ei];
            let mut coords = [[0.0; 3]; 6];
            for a in 0..nn {
                coords[a] = mesh.nodes[el[a] as usize];
            }
            for (xi, &w) in q_body.pts.iter().zip(&q_body.w) {
                if let Ok((_, _, xq, det)) = eval_jacobian_2d(mesh.shape, &coords[..nn], *xi) {
                    let wt = w * det * thick * rho_pm_omega2;
                    fc[0] += wt * xq[0];
                    fc[1] += wt * xq[1];
                }
            }
        }
        if fc[0].hypot(fc[1]) <= 0.0 {
            continue;
        }

        let mut outer: Vec<(&SharedPmIronEdge, f64)> = comp_edges[cid]
            .iter()
            .filter(|e| e.radial_proj > 0.1)
            .map(|&e| (e, e.radial_proj))
            .collect();
        if outer.is_empty() {
            outer = comp_edges[cid]
                .iter()
                .filter(|e| e.radial_proj > 0.0)
                .map(|&e| (e, e.radial_proj.max(1e-3)))
                .collect();
        }
        if outer.is_empty() {
            return Err(format!(
                "magnet component {cid} has no radially outward iron interface edges to bear centrifugal load"
            ));
        }

        let mut edge_integrals: Vec<(Vec<(usize, f64)>, f64)> = Vec::with_capacity(outer.len());
        let mut total_weighted_area = 0.0;
        for (ed, w_proj) in &outer {
            let k = ed.edge_nodes.len();
            let mut node_weights = vec![0.0; k];
            let mut e_len_true = 0.0;
            for (s_pt, &wq) in edge_rule.pts.iter().zip(&edge_rule.w) {
                let s = s_pt[0];
                let (ne, dne) = edge_shape_01(k, s);
                let mut dx = [0.0; 2];
                for a in 0..k {
                    let p = mesh.nodes[ed.edge_nodes[a] as usize];
                    dx[0] += dne[a] * p[0];
                    dx[1] += dne[a] * p[1];
                }
                let ds = dx[0].hypot(dx[1]) * wq * thick;
                e_len_true += ds;
                for a in 0..k {
                    node_weights[a] += ne[a] * ds;
                }
            }
            total_weighted_area += *w_proj * e_len_true;
            let pairs: Vec<(usize, f64)> = ed
                .edge_nodes
                .iter()
                .zip(node_weights)
                .map(|(&nd, nw)| (nd as usize, nw))
                .collect();
            edge_integrals.push((pairs, *w_proj));
        }
        if total_weighted_area <= 1e-30 {
            return Err(format!("magnet component {cid} has zero outer contact area"));
        }
        for (pairs, w_proj) in edge_integrals {
            let tx = (w_proj / total_weighted_area) * fc[0];
            let ty = (w_proj / total_weighted_area) * fc[1];
            for (nd, nw) in pairs {
                f[2 * nd] += nw * tx;
                f[2 * nd + 1] += nw * ty;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn solve_rotor_active_set_gap_contact(
    mesh: &Mesh,
    ws_iron: &SolidFemWorkspace,
    ws_mag: Option<&SolidFemWorkspace>,
    iron_set: &HashSet<u32>,
    mag_set: &HashSet<u32>,
    cfg: &RotorStressConfig<'_>,
    bore_fixed: &[(usize, f64)],
    omega2: f64,
    q_body: &quad::QuadRule,
    penalty_factor: f64,
    max_iters: usize,
    cache: &mut SolidSolverCache,
) -> Result<(Vec<f64>, LinearSolveSummary, Vec<bool>), String> {
    let n_nodes = mesh.nodes.len();
    let n_elems = mesh.elems.len();
    let nn = mesh.shape.n_nodes();
    let thick = cfg.lamination.thickness_m;

    let mut is_iron_node = vec![false; n_nodes];
    let mut is_mag_node = vec![false; n_nodes];
    for ei in 0..n_elems {
        let reg = mesh.elem_region_of(ei);
        if iron_set.contains(&reg) {
            for &nd in &mesh.elems[ei] {
                is_iron_node[nd as usize] = true;
            }
        } else if mag_set.contains(&reg) {
            for &nd in &mesh.elems[ei] {
                is_mag_node[nd as usize] = true;
            }
        }
    }

    let mut dup_map: HashMap<usize, usize> = HashMap::new();
    let mut split_nodes = mesh.nodes.clone();
    let mut iface_nodes = Vec::new();
    for ni in 0..n_nodes {
        if is_iron_node[ni] && is_mag_node[ni] {
            let dup = split_nodes.len();
            split_nodes.push(mesh.nodes[ni]);
            dup_map.insert(ni, dup);
            iface_nodes.push(ni);
        }
    }

    let n_split = split_nodes.len();
    let ndof_split = 2 * n_split;
    let mut active_split = vec![false; n_split];
    for ni in 0..n_nodes {
        active_split[ni] = is_iron_node[ni] || (is_mag_node[ni] && !dup_map.contains_key(&ni));
    }
    for &dup in dup_map.values() {
        active_split[dup] = true;
    }

    let mut base_trips = Vec::new();
    let mut f = vec![0.0; ndof_split];
    for ei in 0..n_elems {
        let reg = mesh.elem_region_of(ei);
        let is_iron = iron_set.contains(&reg);
        let is_mag = mag_set.contains(&reg);
        if !is_iron && !is_mag {
            continue;
        }
        let (e_mod, rho, ws_ref) = if is_iron {
            (cfg.lamination.e_pa, cfg.lamination.rho_kg_m3, ws_iron)
        } else {
            (cfg.magnet.e_pa, cfg.magnet.rho_kg_m3, ws_mag.unwrap())
        };
        let mut dofs = Vec::with_capacity(ws_ref.n_edof);
        for &nd in &mesh.elems[ei] {
            let mnode = if is_mag {
                dup_map.get(&(nd as usize)).copied().unwrap_or(nd as usize)
            } else {
                nd as usize
            };
            dofs.push(2 * mnode);
            dofs.push(2 * mnode + 1);
        }
        let ke = &ws_ref.ke_unit[ei];
        let ned = ws_ref.n_edof;
        for r in 0..ned {
            for c in 0..ned {
                base_trips.push((dofs[r] as u32, dofs[c] as u32, e_mod * ke[r * ned + c]));
            }
        }
        let mut coords = [[0.0; 3]; 6];
        for a in 0..nn {
            coords[a] = mesh.nodes[mesh.elems[ei][a] as usize];
        }
        for (xi, &w) in q_body.pts.iter().zip(&q_body.w) {
            if let Ok((n, _, xq, det)) = eval_jacobian_2d(mesh.shape, &coords[..nn], *xi) {
                let wt = w * det * thick * rho * omega2;
                for a in 0..nn {
                    f[dofs[2 * a]] += wt * n[a] * xq[0];
                    f[dofs[2 * a + 1]] += wt * n[a] * xq[1];
                }
            }
        }
    }

    let shared_edges = collect_pm_iron_interface_edges(mesh, iron_set, mag_set);
    let mut node_n: HashMap<usize, [f64; 2]> = HashMap::new();
    let mut node_len: HashMap<usize, f64> = HashMap::new();
    let mut h_sum = 0.0;
    for ed in &shared_edges {
        h_sum += ed.length;
        let k = ed.edge_nodes.len();
        let weights: &[f64] = if k == 2 { &[0.5, 0.5] } else { &[1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0] };
        for (&nd, &w) in ed.edge_nodes.iter().zip(weights) {
            let nu = nd as usize;
            let e_len = w * ed.length;
            let n_acc = node_n.entry(nu).or_insert([0.0, 0.0]);
            n_acc[0] += e_len * ed.out_normal[0];
            n_acc[1] += e_len * ed.out_normal[1];
            *node_len.entry(nu).or_insert(0.0) += e_len;
        }
    }
    let h_avg = if !shared_edges.is_empty() {
        (h_sum / shared_edges.len() as f64).max(1e-9)
    } else {
        1e-3
    };
    for n in node_n.values_mut() {
        let l = n[0].hypot(n[1]).max(1e-30);
        n[0] /= l;
        n[1] /= l;
    }

    for &ni in &iface_nodes {
        let mi = dup_map[&ni];
        let l_trib = node_len.get(&ni).copied().unwrap_or(h_avg);
        let kw = 1e-5 * cfg.magnet.e_pa * thick * l_trib / h_avg;
        let d_ir = [2 * ni, 2 * ni + 1];
        let d_pm = [2 * mi, 2 * mi + 1];
        for a in 0..2 {
            for b in 0..2 {
                // Pre-populate 0.0 cross-component (x, y) slots so the sparsity pattern
                // stays invariant across active-set passes even as contact nodes switch.
                let (v_self, v_cross) = if a == b { (kw, -kw) } else { (0.0, 0.0) };
                base_trips.push((d_ir[a] as u32, d_ir[b] as u32, v_self));
                base_trips.push((d_pm[a] as u32, d_pm[b] as u32, v_self));
                base_trips.push((d_ir[a] as u32, d_pm[b] as u32, v_cross));
                base_trips.push((d_pm[a] as u32, d_ir[b] as u32, v_cross));
            }
        }
    }

    let mut fixed = bore_fixed.to_vec();
    for (ni, &act) in active_split.iter().enumerate() {
        if !act {
            fixed.push((2 * ni, 0.0));
            fixed.push((2 * ni + 1, 0.0));
        }
    }

    let ext_cyclic = cfg.cyclic.map(|cyc| {
        let mut pairs = cyc.pairs.clone();
        for &(lo, hi) in &cyc.pairs {
            if let (Some(&dl), Some(&dh)) = (dup_map.get(&lo), dup_map.get(&hi)) {
                pairs.push((dl, dh));
            }
        }
        CyclicSymmetry { n_sectors: cyc.n_sectors, pairs, dofs_per_node: 2 }
    });
    let red = CyclicStaticReduction::new(n_split, 2, &fixed, ext_cyclic.as_ref())?;

    let mut active_contact: HashSet<usize> = iface_nodes
        .iter()
        .copied()
        .filter(|&ni| {
            let nrm = node_n.get(&ni).copied().unwrap_or([0.0, 0.0]);
            let p = mesh.nodes[ni];
            let r = p[0].hypot(p[1]).max(1e-30);
            (nrm[0] * p[0] + nrm[1] * p[1]) / r > 0.1
        })
        .collect();

    let kn_base = penalty_factor * cfg.lamination.e_pa / h_avg;
    let mut u_split = vec![0.0; ndof_split];
    let mut last_info = LinearSolveSummary::default();

    for _pass in 0..max_iters {
        let mut trips = base_trips.clone();
        for &ni in &active_contact {
            let mi = dup_map[&ni];
            let nrm = node_n.get(&ni).copied().unwrap_or([0.0, 0.0]);
            let l_trib = node_len.get(&ni).copied().unwrap_or(h_avg);
            let kn = kn_base * thick * l_trib;
            let k_nn = [
                [kn * nrm[0] * nrm[0], kn * nrm[0] * nrm[1]],
                [kn * nrm[1] * nrm[0], kn * nrm[1] * nrm[1]],
            ];
            let d_ir = [2 * ni, 2 * ni + 1];
            let d_pm = [2 * mi, 2 * mi + 1];
            for a in 0..2 {
                for b in 0..2 {
                    let v = k_nn[a][b];
                    trips.push((d_ir[a] as u32, d_ir[b] as u32, v));
                    trips.push((d_pm[a] as u32, d_pm[b] as u32, v));
                    trips.push((d_ir[a] as u32, d_pm[b] as u32, -v));
                    trips.push((d_pm[a] as u32, d_ir[b] as u32, -v));
                }
            }
        }
        let k_red = red.restrict_triplets(&trips);
        let rhs_red = red.lifted_rhs(&trips, &f);
        let fac = FactorizedSpd::build(
            red.n_reduced,
            &k_red,
            2,
            Some((&red, &split_nodes)),
            &cfg.solver,
            cache,
        )?;
        let (q, info) = fac.solve(&rhs_red)?;
        last_info = info;
        u_split = red.scatter(&q);

        let mut next_active = HashSet::new();
        for &ni in &iface_nodes {
            let mi = dup_map[&ni];
            let nrm = node_n.get(&ni).copied().unwrap_or([0.0, 0.0]);
            let gn = (u_split[2 * mi] - u_split[2 * ni]) * nrm[0]
                + (u_split[2 * mi + 1] - u_split[2 * ni + 1]) * nrm[1];
            if gn > 0.0 {
                next_active.insert(ni);
            }
        }
        if next_active == active_contact {
            break;
        }
        active_contact = next_active;
    }

    Ok((u_split[..2 * n_nodes].to_vec(), last_info, is_iron_node))
}

fn weighted_percentile(values: &[f64], weights: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut pairs: Vec<(f64, f64)> = values
        .iter()
        .copied()
        .zip(weights.iter().copied())
        .collect();
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = pairs.iter().map(|p| p.1.max(0.0)).sum();
    if total <= 0.0 {
        let idx = ((pairs.len() as f64 - 1.0) * q.clamp(0.0, 1.0)).round() as usize;
        return pairs[idx.min(pairs.len() - 1)].0;
    }
    let target = q.clamp(0.0, 1.0) * total;
    let mut cum = 0.0;
    for (v, w) in &pairs {
        cum += w.max(0.0);
        if cum >= target {
            return *v;
        }
    }
    pairs.last().unwrap().0
}

// =================================================================================================
// 5A. Multi-Load Compliance + Exact Self-Adjoint Sensitivity
// =================================================================================================

/// Single load case for multi-load compliance evaluation.
#[derive(Clone, Copy, Debug)]
pub struct LoadCase<'a> {
    pub forces: &'a [f64],
    pub weight: f64,
}

/// Output of [`eval_compliance_unstructured`].
#[derive(Clone, Debug)]
pub struct ComplianceResult {
    pub compliance: f64,
    pub case_compliances: Vec<f64>,
    pub displacements: Vec<Vec<f64>>,
    /// Exact self-adjoint derivative $\partial c / \partial E_e$ [J / Pa].
    pub d_compliance_de: Vec<f64>,
    pub solve_info: LinearSolveSummary,
}

#[allow(clippy::too_many_arguments)]
fn assemble_and_factor_fixed_or_cyclic(
    ws: &SolidFemWorkspace,
    kind: MatrixKind,
    elem_scales: &[f64],
    extra_trips: &[(u32, u32, f64)],
    red: &CyclicStaticReduction,
    rhs_vectors: &[&[f64]],
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<(FactorizedSpd, Vec<Vec<f64>>), String> {
    if red.n_reduced == 0 {
        return Ok((FactorizedSpd::Empty, vec![vec![]; rhs_vectors.len()]));
    }
    let (unit_mats, dpn, stride_1d, ndof) = match kind {
        MatrixKind::Stiffness => (&ws.ke_unit, ws.dpn, ws.n_edof, ws.ndof()),
        MatrixKind::Thermal => {
            if ws.kt_unit.iter().all(|v| v.is_empty()) {
                return Err(
                    "thermal evaluation requires SolidFemWorkspace built with thermal operators"
                        .into(),
                );
            }
            (&ws.kt_unit, 1usize, ws.n_elem_nodes, ws.n_nodes)
        }
    };

    if red.pure_dirichlet {
        let extra_key: Vec<(u32, u32, u64)> = extra_trips
            .iter()
            .filter(|&&(_, _, v)| v != 0.0)
            .map(|&(i, j, v)| (i, j, v.to_bits()))
            .collect();

        let slot = match kind {
            MatrixKind::Stiffness => &mut cache.stiffness_pattern,
            MatrixKind::Thermal => &mut cache.thermal_pattern,
        };
        let needs_build = !matches!(
            slot.as_ref(),
            Some(pat)
                if pat.key.kind == kind
                    && pat.key.n_nodes == ws.n_nodes
                    && pat.key.n_elems == ws.n_elems
                    && pat.key.dpn == dpn
                    && pat.key.stride_1d == stride_1d
                    && pat.key.elems_hash == ws.elems_hash
                    && pat.key.n_reduced == red.n_reduced
                    && pat.key.dof_to_red == red.dof_to_red
                    && pat.key.extra_trips == extra_key
        );
        if needs_build {
            let key = FixedCscPatternKey {
                kind,
                n_nodes: ws.n_nodes,
                n_elems: ws.n_elems,
                dpn,
                stride_1d,
                elems_hash: ws.elems_hash,
                n_reduced: red.n_reduced,
                dof_to_red: red.dof_to_red.clone(),
                extra_trips: extra_key,
            };
            *slot = Some(FixedCscPattern::build(key, ws, red, extra_trips)?);
        }
        let pat = slot.as_mut().unwrap();
        pat.assemble_into(unit_mats, elem_scales);

        let rhs_list: Vec<Vec<f64>> = if red.zero_u_fixed {
            rhs_vectors.iter().map(|f| red.project_vector(f)).collect()
        } else {
            let mut k_u0 = vec![0.0; ndof];
            let mut ue0 = vec![0.0; stride_1d];
            let mut fe0 = vec![0.0; stride_1d];
            for ei in 0..ws.n_elems {
                let u_mat = &unit_mats[ei];
                if u_mat.is_empty() {
                    continue;
                }
                let mut any_nz = false;
                if kind == MatrixKind::Stiffness {
                    let mut p = 0;
                    for &nd in &ws.elems[ei] {
                        let base = nd as usize * ws.dpn;
                        for c in 0..ws.dpn {
                            let d = base + c;
                            let v = if red.is_fixed[d] { red.u_fixed[d] } else { 0.0 };
                            if v != 0.0 {
                                any_nz = true;
                            }
                            ue0[p] = v;
                            p += 1;
                        }
                    }
                } else {
                    for (a, &nd) in ws.elems[ei].iter().enumerate() {
                        let d = nd as usize;
                        let v = if red.is_fixed[d] { red.u_fixed[d] } else { 0.0 };
                        if v != 0.0 {
                            any_nz = true;
                        }
                        ue0[a] = v;
                    }
                }
                if !any_nz {
                    continue;
                }
                let s_e = elem_scales[ei];
                for r in 0..stride_1d {
                    let row = &u_mat[r * stride_1d..(r + 1) * stride_1d];
                    let mut sum = 0.0;
                    for c in 0..stride_1d {
                        sum += row[c] * ue0[c];
                    }
                    fe0[r] = s_e * sum;
                }
                if kind == MatrixKind::Stiffness {
                    ws.scatter_add_elem_u(ei, &fe0, &mut k_u0);
                } else {
                    for (a, &nd) in ws.elems[ei].iter().enumerate() {
                        k_u0[nd as usize] += fe0[a];
                    }
                }
            }
            for &(i, j, v) in extra_trips {
                let ju = j as usize;
                if red.is_fixed[ju] && red.u_fixed[ju] != 0.0 {
                    k_u0[i as usize] += v * red.u_fixed[ju];
                }
            }
            let mut f_eff = vec![0.0; ndof];
            rhs_vectors
                .iter()
                .map(|f| {
                    for d in 0..ndof {
                        f_eff[d] = f[d] - k_u0[d];
                    }
                    red.project_vector(&f_eff)
                })
                .collect()
        };

        let rbm_src = (dpn > 1).then_some((red, ws.nodes.as_slice()));
        let fac = FactorizedSpd::build_from_pattern(pat, dpn, rbm_src, solver_opts)?;
        return Ok((fac, rhs_list));
    }

    let mut trips = match kind {
        MatrixKind::Stiffness => ws.assemble_scaled_stiffness_triplets(elem_scales),
        MatrixKind::Thermal => ws.assemble_scaled_conductivity_triplets(elem_scales),
    };
    if !extra_trips.is_empty() {
        trips.extend_from_slice(extra_trips);
    }
    let k_red = red.restrict_triplets(&trips);
    let rhs_list: Vec<Vec<f64>> = if red.zero_u_fixed {
        rhs_vectors.iter().map(|f| red.project_vector(f)).collect()
    } else {
        rhs_vectors
            .iter()
            .map(|f| red.lifted_rhs(&trips, f))
            .collect()
    };
    let rbm_src = (dpn > 1).then_some((red, ws.nodes.as_slice()));
    let fac = FactorizedSpd::build(red.n_reduced, &k_red, dpn, rbm_src, solver_opts, cache)?;
    Ok((fac, rhs_list))
}

/// Evaluates multi-load-case weighted structural compliance $c = \sum_l w_l \mathbf{f}_l^T \mathbf{u}_l$
/// and exact discrete sensitivity $\partial c / \partial E_e = -\sum_l w_l \boldsymbol{\lambda}_{l,e}^T \hat{\mathbf{K}}_e \mathbf{u}_{l,e}$
/// (using the self-adjoint shortcut $\boldsymbol{\lambda}_l = \mathbf{u}_l$ when all Dirichlet
/// displacements are zero, and solving separate adjoints $\mathbf{K}_r \boldsymbol{\lambda}_{r,l} = \mathbf{T}^T \mathbf{f}_l$
/// when any prescribed Dirichlet displacement is nonzero).
pub fn eval_compliance_unstructured(
    ws: &SolidFemWorkspace,
    elem_moduli: &[f64],
    fixed_dofs: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    load_cases: &[LoadCase<'_>],
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<ComplianceResult, String> {
    if elem_moduli.len() != ws.n_elems {
        return Err(format!("elem_moduli length {} != n_elems {}", elem_moduli.len(), ws.n_elems));
    }
    if load_cases.is_empty() {
        return Err("eval_compliance_unstructured requires at least one load case".into());
    }
    let ndof = ws.ndof();
    for (li, lc) in load_cases.iter().enumerate() {
        if lc.forces.len() != ndof {
            return Err(format!("load case {li} length {} != ndof {ndof}", lc.forces.len()));
        }
    }

    let red = CyclicStaticReduction::new(ws.n_nodes, ws.dpn, fixed_dofs, cyclic)?;
    let f_refs: Vec<&[f64]> = load_cases.iter().map(|lc| lc.forces).collect();
    let (fac, rhs_list) = assemble_and_factor_fixed_or_cyclic(
        ws,
        MatrixKind::Stiffness,
        elem_moduli,
        &[],
        &red,
        &f_refs,
        solver_opts,
        cache,
    )?;
    let (q_list, mut solve_info) = fac.solve_multi(&rhs_list)?;

    let mut displacements = Vec::with_capacity(load_cases.len());
    let mut case_compliances = Vec::with_capacity(load_cases.len());
    let mut total_c = 0.0;
    for (lc, q) in load_cases.iter().zip(&q_list) {
        let u = red.scatter(q);
        let c_l: f64 = lc.forces.iter().zip(&u).map(|(f, ui)| f * ui).sum();
        case_compliances.push(c_l);
        total_c += lc.weight * c_l;
        displacements.push(u);
    }

    let adjoints_opt = if red.zero_u_fixed {
        None
    } else {
        let adj_rhs: Vec<Vec<f64>> = load_cases
            .iter()
            .map(|lc| red.project_vector(lc.forces))
            .collect();
        let (adj_q_list, adj_info) = fac.solve_multi(&adj_rhs)?;
        solve_info.iterations += adj_info.iterations;
        solve_info.relative_residual = solve_info.relative_residual.max(adj_info.relative_residual);
        Some(
            adj_q_list
                .iter()
                .map(|qa| red.scatter_adjoint(qa))
                .collect::<Vec<_>>(),
        )
    };

    let d_compliance_de: Vec<f64> = (0..ws.n_elems)
        .into_par_iter()
        .map(|ei| {
            let mut ue = vec![0.0; ws.n_edof];
            let mut le = vec![0.0; ws.n_edof];
            let ke = &ws.ke_unit[ei];
            let mut sum = 0.0;
            match &adjoints_opt {
                None => {
                    for (lc, u) in load_cases.iter().zip(&displacements) {
                        ws.gather_elem_u(ei, u, &mut ue);
                        sum -= lc.weight * quad_dot_sym(ke, &ue, &ue);
                    }
                }
                Some(adjs) => {
                    for ((lc, u), lam) in load_cases.iter().zip(&displacements).zip(adjs) {
                        ws.gather_elem_u(ei, u, &mut ue);
                        ws.gather_elem_u(ei, lam, &mut le);
                        sum -= lc.weight * quad_dot_sym(ke, &le, &ue);
                    }
                }
            }
            sum
        })
        .collect();

    Ok(ComplianceResult {
        compliance: total_c,
        case_compliances,
        displacements,
        d_compliance_de,
        solve_info,
    })
}

/// Convenience wrapper applying [`StiffnessInterpolation`] chain rule to return `(ComplianceResult, d_c_d_rho)`.
pub fn eval_compliance_density(
    ws: &SolidFemWorkspace,
    rho_phys: &[f64],
    interp: StiffnessInterpolation,
    fixed_dofs: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    load_cases: &[LoadCase<'_>],
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<(ComplianceResult, Vec<f64>), String> {
    if rho_phys.len() != ws.n_elems {
        return Err(format!("rho_phys length {} != n_elems {}", rho_phys.len(), ws.n_elems));
    }
    let mut moduli = Vec::with_capacity(ws.n_elems);
    let mut dmod = Vec::with_capacity(ws.n_elems);
    for &r in rho_phys {
        let (e, de) = interp.eval(r);
        moduli.push(e);
        dmod.push(de);
    }
    let res = eval_compliance_unstructured(
        ws,
        &moduli,
        fixed_dofs,
        cyclic,
        load_cases,
        solver_opts,
        cache,
    )?;
    let dc_drho: Vec<f64> = res
        .d_compliance_de
        .iter()
        .zip(&dmod)
        .map(|(dc_de, de)| dc_de * de)
        .collect();
    Ok((res, dc_drho))
}

// =================================================================================================
// 5B. qp-Relaxed KS / P-Norm von Mises Stress + Exact Discrete Adjoint
// =================================================================================================

/// Output of [`eval_ks_stress_unstructured`].
#[derive(Clone, Debug)]
pub struct StressEvalResult {
    pub aggregated_stress_pa: f64,
    pub max_stress_pa: f64,
    /// Peak $qp$-relaxed von Mises stress per element [Pa].
    pub elem_von_mises_pa: Vec<f64>,
    pub displacements: Vec<f64>,
    /// Exact discrete adjoint derivative $d\sigma_{\text{agg}} / d\bar{\rho}_e$ [Pa].
    pub d_stress_d_rho: Vec<f64>,
    pub solve_info: LinearSolveSummary,
}

/// Combined output of [`eval_compliance_and_ks_stress_unstructured`].
#[derive(Clone, Debug)]
pub struct ComplianceAndStressResult {
    pub compliance: f64,
    pub aggregated_stress_pa: f64,
    pub max_stress_pa: f64,
    /// Peak $qp$-relaxed von Mises stress per element [Pa].
    pub elem_von_mises_pa: Vec<f64>,
    pub displacements: Vec<f64>,
    /// Exact compliance sensitivity $dc / d\bar{\rho}_e$ [J] (empty when `need_grads == false`).
    pub d_compliance_d_rho: Vec<f64>,
    /// Exact discrete adjoint derivative $d\sigma_{\text{agg}} / d\bar{\rho}_e$ [Pa] (empty when `need_grads == false`).
    pub d_stress_d_rho: Vec<f64>,
    pub solve_info: LinearSolveSummary,
}

#[allow(clippy::too_many_arguments)]
fn eval_compliance_and_ks_stress_impl(
    ws: &SolidFemWorkspace,
    rho_phys: &[f64],
    interp: StiffnessInterpolation,
    q_stress: f64,
    agg: StressAggregation,
    fixed_dofs: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    loads: &[f64],
    need_compliance_grad: bool,
    need_grads: bool,
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<ComplianceAndStressResult, String> {
    if rho_phys.len() != ws.n_elems {
        return Err(format!("rho_phys length {} != n_elems {}", rho_phys.len(), ws.n_elems));
    }
    let ndof = ws.ndof();
    if loads.len() != ndof {
        return Err(format!("loads length {} != ndof {ndof}", loads.len()));
    }
    let e0_ref = match interp {
        StiffnessInterpolation::Simp { e0, .. } | StiffnessInterpolation::Ramp { e0, .. } => e0,
    };

    let mut moduli = Vec::with_capacity(ws.n_elems);
    let mut dmod = if need_grads {
        Vec::with_capacity(ws.n_elems)
    } else {
        Vec::new()
    };
    for &r in rho_phys {
        let (e, de) = interp.eval(r);
        moduli.push(e);
        if need_grads {
            dmod.push(de);
        }
    }

    let red = CyclicStaticReduction::new(ws.n_nodes, ws.dpn, fixed_dofs, cyclic)?;
    let (fac, rhs_list) = assemble_and_factor_fixed_or_cyclic(
        ws,
        MatrixKind::Stiffness,
        &moduli,
        &[],
        &red,
        &[loads],
        solver_opts,
        cache,
    )?;
    let (q, info_fwd) = fac.solve(&rhs_list[0])?;
    let u = red.scatter(&q);
    let compliance: f64 = loads.iter().zip(&u).map(|(f, ui)| f * ui).sum();

    let eps0 = 1e-12;
    let plane_opt = (ws.dim == 2).then_some(ws.plane);

    struct GpStressSample {
        sig0: [f64; 6],
        svm0: f64,
        eta: f64,
        d_eta: f64,
    }
    let mut gp_samples: Vec<Vec<GpStressSample>> = if need_grads {
        Vec::with_capacity(ws.n_elems)
    } else {
        Vec::new()
    };
    let mut all_stilde = Vec::new();
    let need_vols = matches!(agg, StressAggregation::PNorm { volume_weighted: true, .. });
    let mut all_vols = Vec::new();
    let mut elem_von_mises_pa = vec![0.0; ws.n_elems];
    let mut max_stress_pa = 0.0_f64;
    let mut ue = vec![0.0; ws.n_edof];

    for ei in 0..ws.n_elems {
        let r = rho_phys[ei].clamp(0.0, 1.0);
        let (eta, d_eta) = qp_relax_factor(r, q_stress);
        ws.gather_elem_u(ei, &u, &mut ue);
        let n_gp = ws.gp_b[ei].len();
        let mut e_samples = if need_grads {
            Vec::with_capacity(n_gp)
        } else {
            Vec::new()
        };
        let mut elem_max = 0.0_f64;
        for (q_idx, bmat) in ws.gp_b[ei].iter().enumerate() {
            let sig0 = ws.eval_stress_voigt_with_b(bmat, &ue, e0_ref);
            let (s2, _) = von_mises_sq_and_grad(&sig0, ws.nu, plane_opt);
            let svm0 = (s2 + eps0 * eps0).sqrt();
            let stilde = eta * svm0;
            elem_max = elem_max.max(stilde);
            max_stress_pa = max_stress_pa.max(stilde);
            all_stilde.push(stilde);
            if need_vols {
                all_vols.push(ws.gp_weights[ei][q_idx]);
            }
            if need_grads {
                e_samples.push(GpStressSample { sig0, svm0, eta, d_eta });
            }
        }
        elem_von_mises_pa[ei] = elem_max;
        if need_grads {
            gp_samples.push(e_samples);
        }
    }

    let (aggregated_stress_pa, gp_weights_agg) = match agg {
        StressAggregation::Ks { rho_ks, sigma_ref } => ks_upper_and_weights(&all_stilde, rho_ks, sigma_ref),
        StressAggregation::PNorm { p_norm, volume_weighted } => {
            let w_slice = volume_weighted.then_some(all_vols.as_slice());
            pnorm_and_weights(&all_stilde, w_slice, p_norm)
        }
    };

    if !need_grads {
        return Ok(ComplianceAndStressResult {
            compliance,
            aggregated_stress_pa,
            max_stress_pa,
            elem_von_mises_pa,
            displacements: u,
            d_compliance_d_rho: Vec::new(),
            d_stress_d_rho: Vec::new(),
            solve_info: info_fwd,
        });
    }

    let mut f_adj = vec![0.0; ndof];
    let mut d_explicit = vec![0.0; ws.n_elems];
    let mut gp_cursor = 0usize;
    let d2 = unit_constitutive_2d(ws.nu, ws.plane);
    let d3 = unit_constitutive_3d(ws.nu);
    let mut fe_adj = vec![0.0; ws.n_edof];

    for ei in 0..ws.n_elems {
        fe_adj.fill(0.0);
        for (q_idx, sample) in gp_samples[ei].iter().enumerate() {
            let w = gp_weights_agg[gp_cursor];
            gp_cursor += 1;
            d_explicit[ei] += w * sample.d_eta * sample.svm0;
            if w == 0.0 || sample.eta == 0.0 || sample.svm0 <= eps0 * 1.0001 {
                continue;
            }
            let (_, vs) = von_mises_sq_and_grad(&sample.sig0, ws.nu, plane_opt);
            let mut dt_vs = [0.0; 6];
            if ws.dim == 2 {
                for c in 0..3 {
                    dt_vs[c] = e0_ref
                        * (d2[0][c] * vs[0] + d2[1][c] * vs[1] + d2[2][c] * vs[2])
                        / sample.svm0;
                }
            } else {
                for c in 0..6 {
                    let mut sum = 0.0;
                    for r in 0..6 {
                        sum += d3[r][c] * vs[r];
                    }
                    dt_vs[c] = e0_ref * sum / sample.svm0;
                }
            }
            let scale = w * sample.eta;
            let bmat = &ws.gp_b[ei][q_idx];
            for j in 0..ws.n_edof {
                let mut sum = 0.0;
                for r in 0..ws.n_voigt {
                    sum += bmat[r * ws.n_edof + j] * dt_vs[r];
                }
                fe_adj[j] += scale * sum;
            }
        }
        ws.scatter_add_elem_u(ei, &fe_adj, &mut f_adj);
    }

    let rhs_adj_stress = red.project_vector(&f_adj);
    let (lam_stress, lam_comp_opt, info_adj) = if need_compliance_grad && !red.zero_u_fixed {
        let rhs_adj_comp = red.project_vector(loads);
        let (sols, info_a) = fac.solve_multi(&[rhs_adj_stress, rhs_adj_comp])?;
        (
            red.scatter_adjoint(&sols[0]),
            Some(red.scatter_adjoint(&sols[1])),
            info_a,
        )
    } else {
        let (q_adj, info_a) = fac.solve(&rhs_adj_stress)?;
        (red.scatter_adjoint(&q_adj), None, info_a)
    };

    let d_stress_d_rho: Vec<f64> = (0..ws.n_elems)
        .into_par_iter()
        .map(|ei| {
            let mut ue_l = vec![0.0; ws.n_edof];
            let mut le_l = vec![0.0; ws.n_edof];
            ws.gather_elem_u(ei, &u, &mut ue_l);
            ws.gather_elem_u(ei, &lam_stress, &mut le_l);
            let implicit = -dmod[ei] * quad_dot_sym(&ws.ke_unit[ei], &le_l, &ue_l);
            d_explicit[ei] + implicit
        })
        .collect();

    let d_compliance_d_rho = if need_compliance_grad {
        (0..ws.n_elems)
            .into_par_iter()
            .map(|ei| {
                let mut ue_l = vec![0.0; ws.n_edof];
                ws.gather_elem_u(ei, &u, &mut ue_l);
                let uku = match &lam_comp_opt {
                    None => quad_dot_sym(&ws.ke_unit[ei], &ue_l, &ue_l),
                    Some(lam_c) => {
                        let mut le_l = vec![0.0; ws.n_edof];
                        ws.gather_elem_u(ei, lam_c, &mut le_l);
                        quad_dot_sym(&ws.ke_unit[ei], &le_l, &ue_l)
                    }
                };
                -dmod[ei] * uku
            })
            .collect()
    } else {
        Vec::new()
    };

    Ok(ComplianceAndStressResult {
        compliance,
        aggregated_stress_pa,
        max_stress_pa,
        elem_von_mises_pa,
        displacements: u,
        d_compliance_d_rho,
        d_stress_d_rho,
        solve_info: LinearSolveSummary {
            backend: info_fwd.backend,
            iterations: info_fwd.iterations + info_adj.iterations,
            relative_residual: info_fwd.relative_residual.max(info_adj.relative_residual),
        },
    })
}

/// Evaluates $qp$-relaxed von Mises stress $\tilde{\sigma}_{e,q} = \eta(\bar{\rho}_e) \sigma_{\text{vM},0,e,q}$
/// with smooth overflow-safe KS or $P$-norm aggregation and exact discrete adjoint
/// $\mathbf{K}^T\boldsymbol{\lambda} = (\partial\sigma_{\text{agg}}/\partial\mathbf{u})^T$.
#[allow(clippy::too_many_arguments)]
pub fn eval_ks_stress_unstructured(
    ws: &SolidFemWorkspace,
    rho_phys: &[f64],
    interp: StiffnessInterpolation,
    q_stress: f64,
    agg: StressAggregation,
    fixed_dofs: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    loads: &[f64],
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<StressEvalResult, String> {
    let res = eval_compliance_and_ks_stress_impl(
        ws,
        rho_phys,
        interp,
        q_stress,
        agg,
        fixed_dofs,
        cyclic,
        loads,
        false,
        true,
        solver_opts,
        cache,
    )?;
    Ok(StressEvalResult {
        aggregated_stress_pa: res.aggregated_stress_pa,
        max_stress_pa: res.max_stress_pa,
        elem_von_mises_pa: res.elem_von_mises_pa,
        displacements: res.displacements,
        d_stress_d_rho: res.d_stress_d_rho,
        solve_info: res.solve_info,
    })
}

/// Evaluates structural compliance and $qp$-relaxed KS/$P$-norm von Mises stress from a single
/// stiffness assembly, factorization, and forward displacement solve, optionally computing both
/// exact discrete sensitivities when `need_grads == true`.
#[allow(clippy::too_many_arguments)]
pub fn eval_compliance_and_ks_stress_unstructured(
    ws: &SolidFemWorkspace,
    rho_phys: &[f64],
    interp: StiffnessInterpolation,
    q_stress: f64,
    agg: StressAggregation,
    fixed_dofs: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    loads: &[f64],
    need_grads: bool,
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<ComplianceAndStressResult, String> {
    eval_compliance_and_ks_stress_impl(
        ws,
        rho_phys,
        interp,
        q_stress,
        agg,
        fixed_dofs,
        cyclic,
        loads,
        true,
        need_grads,
        solver_opts,
        cache,
    )
}

#[inline]
fn qp_relax_factor(rho: f64, q_s: f64) -> (f64, f64) {
    const DELTA: f64 = 1e-4;
    let r = rho.clamp(0.0, 1.0);
    if q_s == 0.0 {
        return (1.0, 0.0);
    }
    if q_s > 0.0 && q_s < 1.0 {
        let d_q = DELTA.powf(q_s);
        let denom = (1.0 + DELTA).powf(q_s) - d_q;
        let val = ((r + DELTA).powf(q_s) - d_q) / denom;
        let deriv = q_s * (r + DELTA).powf(q_s - 1.0) / denom;
        return (val, deriv);
    }
    if r <= 0.0 {
        return (0.0, 0.0);
    }
    if (q_s - 1.0).abs() < 1e-15 {
        (r, 1.0)
    } else {
        (r.powf(q_s), q_s * r.powf(q_s - 1.0))
    }
}

// =================================================================================================
// 5C. Compliant Mechanisms + Exact Discrete Adjoint
// =================================================================================================

/// Input/output port spring stiffness added to the stiffness diagonal at `dof` [N/m].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortSpring {
    pub dof: usize,
    pub stiffness: f64,
}

/// Output of [`eval_compliant_mechanism_unstructured`].
#[derive(Clone, Debug)]
pub struct MechanismEvalResult {
    /// Output port displacement $u_{\text{out}} = \mathbf{L}^T \mathbf{u}$ [m].
    pub u_out: f64,
    pub input_compliance: f64,
    pub displacements: Vec<f64>,
    pub adjoint: Vec<f64>,
    /// Exact discrete adjoint derivative $\partial u_{\text{out}} / \partial E_e = -\boldsymbol{\lambda}_e^T \hat{\mathbf{K}}_e \mathbf{u}_e$.
    pub d_u_out_d_e: Vec<f64>,
    pub solve_info: LinearSolveSummary,
}

/// Evaluates compliant mechanism output displacement $u_{\text{out}} = \mathbf{L}^T\mathbf{u}$
/// with port spring stiffnesses $(k_{\text{in}}, k_{\text{out}})$ and exact adjoint sensitivity.
#[allow(clippy::too_many_arguments)]
pub fn eval_compliant_mechanism_unstructured(
    ws: &SolidFemWorkspace,
    elem_moduli: &[f64],
    fixed_dofs: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    input_loads: &[f64],
    output_extract: &[f64],
    port_springs: &[PortSpring],
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<MechanismEvalResult, String> {
    let ndof = ws.ndof();
    if elem_moduli.len() != ws.n_elems {
        return Err(format!("elem_moduli length {} != n_elems {}", elem_moduli.len(), ws.n_elems));
    }
    if input_loads.len() != ndof || output_extract.len() != ndof {
        return Err("input_loads and output_extract lengths must equal ndof".into());
    }

    let mut extra_trips = Vec::with_capacity(port_springs.len());
    for ps in port_springs {
        if ps.dof >= ndof {
            return Err(format!("port spring DOF {} out of range (ndof = {ndof})", ps.dof));
        }
        if ps.stiffness != 0.0 {
            extra_trips.push((ps.dof as u32, ps.dof as u32, ps.stiffness));
        }
    }

    let red = CyclicStaticReduction::new(ws.n_nodes, ws.dpn, fixed_dofs, cyclic)?;
    let (fac, mut rhs_list) = assemble_and_factor_fixed_or_cyclic(
        ws,
        MatrixKind::Stiffness,
        elem_moduli,
        &extra_trips,
        &red,
        &[input_loads],
        solver_opts,
        cache,
    )?;
    let rhs_fwd = rhs_list.pop().unwrap();
    let rhs_adj = red.project_vector(output_extract);
    let (sols, solve_info) = fac.solve_multi(&[rhs_fwd, rhs_adj])?;

    let u = red.scatter(&sols[0]);
    let lam = red.scatter_adjoint(&sols[1]);
    let u_out: f64 = output_extract.iter().zip(&u).map(|(l, ui)| l * ui).sum();
    let input_compliance: f64 = input_loads.iter().zip(&u).map(|(f, ui)| f * ui).sum();

    let d_u_out_d_e: Vec<f64> = (0..ws.n_elems)
        .into_par_iter()
        .map(|ei| {
            let mut ue = vec![0.0; ws.n_edof];
            let mut le = vec![0.0; ws.n_edof];
            ws.gather_elem_u(ei, &u, &mut ue);
            ws.gather_elem_u(ei, &lam, &mut le);
            -quad_dot_sym(&ws.ke_unit[ei], &le, &ue)
        })
        .collect();

    Ok(MechanismEvalResult {
        u_out,
        input_compliance,
        displacements: u,
        adjoint: lam,
        d_u_out_d_e,
        solve_info,
    })
}

// =================================================================================================
// 5D. Modal Eigenfrequency Maximization (RAMP + Soft-Min KS)
// =================================================================================================

/// Output of [`eval_modal_unstructured`].
#[derive(Clone, Debug)]
pub struct ModalEvalResult {
    /// Eigenvalues $\lambda_k = \omega_k^2$ [rad²/s²] ascending.
    pub omega2: Vec<f64>,
    /// Natural frequencies $f_k = \sqrt{\lambda_k}/(2\pi)$ [Hz] ascending.
    pub freqs_hz: Vec<f64>,
    /// Smooth soft-min KS aggregation over lowest `nev` $\omega_k^2$ (prevents mode switching).
    pub ks_omega2: f64,
    /// $\mathbf{M}$-orthonormal mode shapes scattered to full mesh DOFs.
    pub mode_shapes: Vec<Vec<f64>>,
    /// Exact sensitivity $d\lambda_{\text{KS}} / d\bar{\rho}_e$ [rad²/s²].
    pub d_ks_omega2_d_rho: Vec<f64>,
    /// Exact per-mode sensitivity $d\omega_k^2 / d\bar{\rho}_e$ for each returned mode $k$.
    pub d_omega2_d_rho: Vec<Vec<f64>>,
}

/// Evaluates the lowest `nev` natural modes $\mathbf{K}\boldsymbol{\phi}_k = \omega_k^2\mathbf{M}\boldsymbol{\phi}_k$
/// via [`sym_eigs`], smooth soft-min KS aggregation over modes, and exact Rayleigh-quotient
/// eigenfrequency sensitivities.
#[allow(clippy::too_many_arguments)]
pub fn eval_modal_unstructured(
    ws: &SolidFemWorkspace,
    rho_phys: &[f64],
    stiff_interp: StiffnessInterpolation,
    mass_interp: MassInterpolation,
    lumped_mass: bool,
    extra_nodal_masses: &[(usize, f64)],
    fixed_dofs: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    nev: usize,
    ks_rho: f64,
    eig_tol: f64,
    max_iter: usize,
) -> Result<ModalEvalResult, String> {
    if rho_phys.len() != ws.n_elems {
        return Err(format!("rho_phys length {} != n_elems {}", rho_phys.len(), ws.n_elems));
    }
    if nev == 0 {
        return Err("eval_modal_unstructured requires nev >= 1".into());
    }

    let mut moduli = Vec::with_capacity(ws.n_elems);
    let mut dmod = Vec::with_capacity(ws.n_elems);
    let mut densities = Vec::with_capacity(ws.n_elems);
    let mut ddens = Vec::with_capacity(ws.n_elems);
    for &r in rho_phys {
        let (e, de) = stiff_interp.eval(r);
        let (m, dm) = mass_interp.eval(r);
        moduli.push(e);
        dmod.push(de);
        densities.push(m);
        ddens.push(dm);
    }

    let k_trips = ws.assemble_scaled_stiffness_triplets(&moduli);
    let mut m_trips = ws.assemble_scaled_mass_triplets(&densities, lumped_mass);
    for &(node, mass_kg) in extra_nodal_masses {
        if node >= ws.n_nodes {
            return Err(format!("extra nodal mass node {node} out of range ({})", ws.n_nodes));
        }
        if mass_kg != 0.0 {
            for c in 0..ws.dpn {
                let d = (node * ws.dpn + c) as u32;
                m_trips.push((d, d, mass_kg));
            }
        }
    }

    let red = CyclicStaticReduction::new(ws.n_nodes, ws.dpn, fixed_dofs, cyclic)?;
    if red.n_reduced == 0 {
        return Err("all DOFs are constrained in modal evaluation".into());
    }
    let kr: Vec<(u32, u32, f64)> = red
        .restrict_triplets(&k_trips)
        .into_iter()
        .map(|(i, j, v)| (i as u32, j as u32, v))
        .collect();
    let mr: Vec<(u32, u32, f64)> = red
        .restrict_triplets(&m_trips)
        .into_iter()
        .map(|(i, j, v)| (i as u32, j as u32, v))
        .collect();

    let tk: f64 = kr.iter().filter(|e| e.0 == e.1).map(|e| e.2).sum();
    let tm: f64 = mr.iter().filter(|e| e.0 == e.1).map(|e| e.2).sum();
    let sigma = -1e-6 * tk.abs() / tm.abs().max(1e-300);

    let eig_res = sym_eigs(
        red.n_reduced,
        &kr,
        &mr,
        nev.min(red.n_reduced),
        sigma,
        None,
        eig_tol,
        max_iter,
    )?;

    let m_ret = eig_res.values.len();
    let omega2 = eig_res.values;
    let freqs_hz: Vec<f64> = omega2
        .iter()
        .map(|&w2| w2.max(0.0).sqrt() / (2.0 * PI))
        .collect();
    let lam_ref = omega2.first().copied().unwrap_or(1.0).abs().max(1.0);
    let (ks_omega2, mode_weights) = ks_lower_and_weights(&omega2, ks_rho.max(1.0), lam_ref);

    let mr_csr = CsrMatrix::<f64>::from_triplets(
        red.n_reduced,
        red.n_reduced,
        &mr.iter().map(|&(i, j, v)| (i as usize, j as usize, v)).collect::<Vec<_>>(),
    )?;
    let mut mode_shapes = Vec::with_capacity(m_ret);
    let mut mv = vec![0.0; red.n_reduced];
    for v_red in &eig_res.vectors {
        mr_csr.spmv(v_red, &mut mv);
        let mn = v_red.iter().zip(&mv).map(|(a, b)| a * b).sum::<f64>().max(1e-300).sqrt();
        let mut norm_v = v_red.clone();
        for x in &mut norm_v {
            *x /= mn;
        }
        mode_shapes.push(red.scatter_adjoint(&norm_v));
    }

    let d_omega2_d_rho: Vec<Vec<f64>> = (0..m_ret)
        .map(|k_idx| {
            let lam_k = omega2[k_idx];
            let phi = &mode_shapes[k_idx];
            (0..ws.n_elems)
                .into_par_iter()
                .map(|ei| {
                    let mut pe = vec![0.0; ws.n_edof];
                    ws.gather_elem_u(ei, phi, &mut pe);
                    let pkp = quad_dot_sym(&ws.ke_unit[ei], &pe, &pe);
                    let pmp = if lumped_mass {
                        let md = &ws.me_lumped_diag[ei];
                        pe.iter().zip(md).map(|(p, m)| p * p * m).sum()
                    } else {
                        quad_dot_sym(&ws.me_unit[ei], &pe, &pe)
                    };
                    dmod[ei] * pkp - lam_k * ddens[ei] * pmp
                })
                .collect()
        })
        .collect();

    let mut d_ks_omega2_d_rho = vec![0.0; ws.n_elems];
    for (k_idx, &wk) in mode_weights.iter().enumerate() {
        for ei in 0..ws.n_elems {
            d_ks_omega2_d_rho[ei] += wk * d_omega2_d_rho[k_idx][ei];
        }
    }

    Ok(ModalEvalResult {
        omega2,
        freqs_hz,
        ks_omega2,
        mode_shapes,
        d_ks_omega2_d_rho,
        d_omega2_d_rho,
    })
}

// =================================================================================================
// 5E. Steady Thermal Conduction & Coupled Thermo-Elasticity
// =================================================================================================

/// Robin convection boundary face/edge ($\mathbf{q}\cdot\hat{\mathbf{n}} = h(T - T_\infty)$).
#[derive(Clone, Debug)]
pub struct RobinFace {
    pub face: BFace,
    /// Convective heat transfer coefficient $h$ [W/(m²·K)].
    pub h_w_m2_k: f64,
    /// Ambient fluid temperature $T_\infty$ [K].
    pub t_inf_k: f64,
}

/// Output of [`eval_thermal_conduction_unstructured`].
#[derive(Clone, Debug)]
pub struct ThermalEvalResult {
    pub temperatures: Vec<f64>,
    /// Thermal compliance $\mathbf{q}_{\text{total}}^T \mathbf{T}$ [W·K].
    pub thermal_compliance: f64,
    pub ks_max_temp_k: f64,
    pub max_temp_k: f64,
    pub d_compliance_d_rho: Vec<f64>,
    pub d_ks_temp_d_rho: Vec<f64>,
    pub solve_info: LinearSolveSummary,
}

fn assemble_robin_faces(
    ws: &SolidFemWorkspace,
    robin_faces: &[RobinFace],
    trips: &mut Vec<(u32, u32, f64)>,
    q_rhs: &mut [f64],
) -> Result<(), String> {
    if robin_faces.is_empty() {
        return Ok(());
    }
    let edge_rule = quad::segment(5);
    let tri_rule = quad::triangle(4);
    for rf in robin_faces {
        if rf.h_w_m2_k == 0.0 {
            continue;
        }
        let fnodes = &rf.face.nodes;
        if ws.dim == 2 {
            let k = fnodes.len();
            if k != 2 && k != 3 {
                return Err(format!("2D Robin face expected 2 or 3 nodes, got {k}"));
            }
            for (s_pt, &wq) in edge_rule.pts.iter().zip(&edge_rule.w) {
                let (ne, dne) = edge_shape_01(k, s_pt[0]);
                let mut dx = [0.0; 2];
                for a in 0..k {
                    let p = ws.nodes[fnodes[a] as usize];
                    dx[0] += dne[a] * p[0];
                    dx[1] += dne[a] * p[1];
                }
                let ds = dx[0].hypot(dx[1]) * wq * ws.thickness;
                let h_ds = rf.h_w_m2_k * ds;
                for a in 0..k {
                    let na = fnodes[a];
                    q_rhs[na as usize] += h_ds * rf.t_inf_k * ne[a];
                    for b in 0..k {
                        trips.push((na, fnodes[b], h_ds * ne[a] * ne[b]));
                    }
                }
            }
        } else {
            let k = fnodes.len();
            if k != 3 && k != 6 {
                return Err(format!("3D Robin face expected 3 or 6 nodes, got {k}"));
            }
            let ordered = order_tri_face_nodes(ws, &rf.face)?;
            let fshape = if k == 3 { ElemShape::Tri3 } else { ElemShape::Tri6 };
            let mut n_ref = [0.0; 10];
            let mut dn_ref = [[0.0; 3]; 10];
            for (xi, &wq) in tri_rule.pts.iter().zip(&tri_rule.w) {
                shape_eval(fshape, *xi, &mut n_ref, &mut dn_ref);
                let mut e1 = [0.0; 3];
                let mut e2 = [0.0; 3];
                for a in 0..k {
                    let p = ws.nodes[ordered[a] as usize];
                    for r in 0..3 {
                        e1[r] += p[r] * dn_ref[a][0];
                        e2[r] += p[r] * dn_ref[a][1];
                    }
                }
                let cr = [
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0],
                ];
                let d_area = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt() * wq;
                let h_ds = rf.h_w_m2_k * d_area;
                for a in 0..k {
                    let na = ordered[a];
                    q_rhs[na as usize] += h_ds * rf.t_inf_k * n_ref[a];
                    for b in 0..k {
                        trips.push((na, ordered[b], h_ds * n_ref[a] * n_ref[b]));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Ensures `Tet10` boundary facet nodes are ordered `[c0, c1, c2, mid(c0,c1), mid(c1,c2), mid(c2,c0)]`
/// regardless of whether `BFace` came from `Mesh::finalize` (`mid_edges` order) or manual construction.
fn order_tri_face_nodes(ws: &SolidFemWorkspace, face: &BFace) -> Result<Vec<u32>, String> {
    let fnodes = &face.nodes;
    if fnodes.len() == 3 {
        return Ok(fnodes.clone());
    }
    let c = [fnodes[0], fnodes[1], fnodes[2]];
    let mut mids = [u32::MAX; 3];
    if let Some(el) = ws.elems.get(face.elem as usize)
        && el.len() == 10
    {
        let tet_mids = ElemShape::Tet10.mid_edges();
        for (edge_idx, &(ea, eb)) in [(c[0], c[1]), (c[1], c[2]), (c[2], c[0])].iter().enumerate() {
            for (mi, &[la, lb]) in tet_mids.iter().enumerate() {
                let (ga, gb) = (el[la], el[lb]);
                if (ga == ea && gb == eb) || (ga == eb && gb == ea) {
                    mids[edge_idx] = el[4 + mi];
                }
            }
        }
    }
    if mids.iter().all(|&m| m != u32::MAX) {
        return Ok(vec![c[0], c[1], c[2], mids[0], mids[1], mids[2]]);
    }
    let cand = &fnodes[3..6];
    for (edge_idx, &(ea, eb)) in [(c[0], c[1]), (c[1], c[2]), (c[2], c[0])].iter().enumerate() {
        let pa = ws.nodes[ea as usize];
        let pb = ws.nodes[eb as usize];
        let mid_pt = [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2])];
        let best = *cand
            .iter()
            .min_by(|&&m1, &&m2| {
                let p1 = ws.nodes[m1 as usize];
                let p2 = ws.nodes[m2 as usize];
                let d1 = (p1[0] - mid_pt[0]).powi(2) + (p1[1] - mid_pt[1]).powi(2) + (p1[2] - mid_pt[2]).powi(2);
                let d2 = (p2[0] - mid_pt[0]).powi(2) + (p2[1] - mid_pt[1]).powi(2) + (p2[2] - mid_pt[2]).powi(2);
                d1.total_cmp(&d2)
            })
            .unwrap();
        mids[edge_idx] = best;
    }
    Ok(vec![c[0], c[1], c[2], mids[0], mids[1], mids[2]])
}

/// Evaluates steady 2D/3D heat conduction $\mathbf{K}_T(\bar{\rho})\mathbf{T} = \mathbf{q}_{\text{total}}$
/// with optional Robin convection faces and nonzero Dirichlet temperatures, returning thermal
/// compliance, KS peak temperature $T_{\max}$, and exact discrete adjoint sensitivities for both.
#[allow(clippy::too_many_arguments)]
pub fn eval_thermal_conduction_unstructured(
    ws: &SolidFemWorkspace,
    rho_phys: &[f64],
    cond_interp: ConductivityInterpolation,
    nodal_heat_w: &[f64],
    elem_heat_gen_w_m3: Option<&[(f64, f64)]>,
    robin_faces: &[RobinFace],
    fixed_temps: &[(usize, f64)],
    ks_rho: f64,
    t_ref_scale: f64,
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<ThermalEvalResult, String> {
    if rho_phys.len() != ws.n_elems {
        return Err(format!("rho_phys length {} != n_elems {}", rho_phys.len(), ws.n_elems));
    }
    if nodal_heat_w.len() != ws.n_nodes {
        return Err(format!("nodal_heat_w length {} != n_nodes {}", nodal_heat_w.len(), ws.n_nodes));
    }
    if let Some(hg) = elem_heat_gen_w_m3
        && hg.len() != ws.n_elems
    {
        return Err(format!("elem_heat_gen length {} != n_elems {}", hg.len(), ws.n_elems));
    }

    let mut ks_cond = Vec::with_capacity(ws.n_elems);
    let mut dks_cond = Vec::with_capacity(ws.n_elems);
    for &r in rho_phys {
        let (k, dk) = cond_interp.eval(r);
        ks_cond.push(k);
        dks_cond.push(dk);
    }

    let mut robin_trips = Vec::new();
    let mut q_tot = nodal_heat_w.to_vec();
    if let Some(hg) = elem_heat_gen_w_m3 {
        if ws.m_scalar_load.iter().all(|v| v.is_empty()) {
            return Err("elem_heat_gen requires SolidFemWorkspace built with thermal operators".into());
        }
        for (ei, &(q_e, _)) in hg.iter().enumerate() {
            if q_e == 0.0 {
                continue;
            }
            for (a, &nd) in ws.elems[ei].iter().enumerate() {
                q_tot[nd as usize] += q_e * ws.m_scalar_load[ei][a];
            }
        }
    }
    assemble_robin_faces(ws, robin_faces, &mut robin_trips, &mut q_tot)?;

    let red = CyclicStaticReduction::new(ws.n_nodes, 1, fixed_temps, None)?;
    let (fac, rhs_list) = assemble_and_factor_fixed_or_cyclic(
        ws,
        MatrixKind::Thermal,
        &ks_cond,
        &robin_trips,
        &red,
        &[&q_tot],
        solver_opts,
        cache,
    )?;
    let (t_red, info_fwd) = fac.solve(&rhs_list[0])?;
    let temps = red.scatter(&t_red);

    let thermal_compliance: f64 = q_tot.iter().zip(&temps).map(|(q, t)| q * t).sum();
    let max_temp_k = temps.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let (ks_max_temp_k, dks_dt) = ks_upper_and_weights(&temps, ks_rho.max(1.0), t_ref_scale);

    let rhs_adj_comp = red.project_vector(&q_tot);
    let rhs_adj_ks = red.project_vector(&dks_dt);
    let (adj_sols, info_adj) = fac.solve_multi(&[rhs_adj_comp, rhs_adj_ks])?;
    let lam_comp = red.scatter_adjoint(&adj_sols[0]);
    let lam_ks = red.scatter_adjoint(&adj_sols[1]);

    let nn = ws.n_elem_nodes;
    let d_compliance_d_rho: Vec<f64> = (0..ws.n_elems)
        .into_par_iter()
        .map(|ei| {
            let mut te = vec![0.0; nn];
            let mut le = vec![0.0; nn];
            ws.gather_elem_scalar(ei, &temps, &mut te);
            ws.gather_elem_scalar(ei, &lam_comp, &mut le);
            let mut sens = -dks_cond[ei] * quad_dot_sym(&ws.kt_unit[ei], &le, &te);
            if let Some(hg) = elem_heat_gen_w_m3 {
                let dq = hg[ei].1;
                if dq != 0.0 {
                    let mq = &ws.m_scalar_load[ei];
                    for a in 0..nn {
                        sens += dq * mq[a] * (le[a] + te[a]);
                    }
                }
            }
            sens
        })
        .collect();

    let d_ks_temp_d_rho: Vec<f64> = (0..ws.n_elems)
        .into_par_iter()
        .map(|ei| {
            let mut te = vec![0.0; nn];
            let mut le = vec![0.0; nn];
            ws.gather_elem_scalar(ei, &temps, &mut te);
            ws.gather_elem_scalar(ei, &lam_ks, &mut le);
            let mut sens = -dks_cond[ei] * quad_dot_sym(&ws.kt_unit[ei], &le, &te);
            if let Some(hg) = elem_heat_gen_w_m3 {
                let dq = hg[ei].1;
                if dq != 0.0 {
                    let mq = &ws.m_scalar_load[ei];
                    for a in 0..nn {
                        sens += dq * mq[a] * le[a];
                    }
                }
            }
            sens
        })
        .collect();

    Ok(ThermalEvalResult {
        temperatures: temps,
        thermal_compliance,
        ks_max_temp_k,
        max_temp_k,
        d_compliance_d_rho,
        d_ks_temp_d_rho,
        solve_info: LinearSolveSummary {
            backend: info_fwd.backend,
            iterations: info_fwd.iterations + info_adj.iterations,
            relative_residual: info_fwd.relative_residual.max(info_adj.relative_residual),
        },
    })
}

/// Objective functional for coupled steady thermo-elasticity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ThermoElasticObjective {
    /// Mechanical compliance $\mathbf{f}_{\text{mech}}^T \mathbf{u}$ under combined mechanical + thermal loads.
    MechanicalCompliance,
    /// Total elastic + thermal work $\mathbf{u}^T \mathbf{K}_u \mathbf{u}$.
    TotalStrainWork,
    /// $qp$-relaxed KS or $P$-norm thermo-elastic von Mises stress (`agg`, `q_stress`).
    Stress(StressAggregation, f64),
}

/// Output of [`eval_thermo_elastic_unstructured`].
#[derive(Clone, Debug)]
pub struct ThermoElasticEvalResult {
    pub temperatures: Vec<f64>,
    pub displacements: Vec<f64>,
    pub objective: f64,
    pub max_temp_k: f64,
    pub max_stress_pa: f64,
    pub elem_von_mises_pa: Vec<f64>,
    /// Exact coupled two-field discrete adjoint sensitivity $dJ / d\bar{\rho}_e$.
    pub d_objective_d_rho: Vec<f64>,
    pub thermal_solve: LinearSolveSummary,
    pub mech_solve: LinearSolveSummary,
}

/// Coupled steady thermo-elastic evaluator solving $\mathbf{K}_T\mathbf{T} = \mathbf{q}$ followed
/// by $\mathbf{K}_u\mathbf{u} = \mathbf{f}_{\text{mech}} + \mathbf{f}_{\text{th}}(\mathbf{T}, \bar{\rho})$
/// and the exact two-field discrete adjoint ($\boldsymbol{\lambda}_u$, then $\boldsymbol{\lambda}_T$
/// driven by $\partial J/\partial\mathbf{T} + \mathbf{C}_{\text{th}}^T\boldsymbol{\lambda}_u$).
#[allow(clippy::too_many_arguments)]
pub fn eval_thermo_elastic_unstructured(
    ws: &SolidFemWorkspace,
    rho_phys: &[f64],
    stiff_interp: StiffnessInterpolation,
    cond_interp: ConductivityInterpolation,
    t_ref_k: f64,
    nodal_heat_w: &[f64],
    elem_heat_gen_w_m3: Option<&[(f64, f64)]>,
    robin_faces: &[RobinFace],
    fixed_temps: &[(usize, f64)],
    mech_loads: &[f64],
    fixed_disps: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    objective: ThermoElasticObjective,
    solver_opts: &SolidSolverOptions,
    thermal_cache: &mut SolidSolverCache,
    mech_cache: &mut SolidSolverCache,
) -> Result<ThermoElasticEvalResult, String> {
    if rho_phys.len() != ws.n_elems {
        return Err(format!("rho_phys length {} != n_elems {}", rho_phys.len(), ws.n_elems));
    }
    if nodal_heat_w.len() != ws.n_nodes {
        return Err(format!("nodal_heat_w length {} != n_nodes {}", nodal_heat_w.len(), ws.n_nodes));
    }
    if mech_loads.len() != ws.ndof() {
        return Err(format!("mech_loads length {} != ndof {}", mech_loads.len(), ws.ndof()));
    }
    if let Some(hg) = elem_heat_gen_w_m3
        && hg.len() != ws.n_elems
    {
        return Err(format!("elem_heat_gen length {} != n_elems {}", hg.len(), ws.n_elems));
    }

    let mut ks_cond = Vec::with_capacity(ws.n_elems);
    let mut dks_cond = Vec::with_capacity(ws.n_elems);
    let mut moduli = Vec::with_capacity(ws.n_elems);
    let mut dmod = Vec::with_capacity(ws.n_elems);
    for &r in rho_phys {
        let (k, dk) = cond_interp.eval(r);
        let (e, de) = stiff_interp.eval(r);
        ks_cond.push(k);
        dks_cond.push(dk);
        moduli.push(e);
        dmod.push(de);
    }

    if ws.alpha_th != 0.0 && ws.cth_unit.iter().all(|v| v.is_empty()) {
        return Err(
            "eval_thermo_elastic_unstructured requires SolidFemWorkspace built with thermo-elastic operators"
                .into(),
        );
    }

    let mut robin_trips = Vec::new();
    let mut q_tot = nodal_heat_w.to_vec();
    if let Some(hg) = elem_heat_gen_w_m3 {
        if ws.m_scalar_load.iter().all(|v| v.is_empty()) {
            return Err("elem_heat_gen requires SolidFemWorkspace built with thermal operators".into());
        }
        for (ei, &(q_e, _)) in hg.iter().enumerate() {
            if q_e != 0.0 {
                for (a, &nd) in ws.elems[ei].iter().enumerate() {
                    q_tot[nd as usize] += q_e * ws.m_scalar_load[ei][a];
                }
            }
        }
    }
    assemble_robin_faces(ws, robin_faces, &mut robin_trips, &mut q_tot)?;
    let thermal_cyclic = cyclic.map(|cyc| CyclicSymmetry {
        n_sectors: cyc.n_sectors,
        pairs: cyc.pairs.clone(),
        dofs_per_node: 1,
    });
    let red_t = CyclicStaticReduction::new(ws.n_nodes, 1, fixed_temps, thermal_cyclic.as_ref())?;
    let (fac_t, rhs_t_list) = assemble_and_factor_fixed_or_cyclic(
        ws,
        MatrixKind::Thermal,
        &ks_cond,
        &robin_trips,
        &red_t,
        &[&q_tot],
        solver_opts,
        thermal_cache,
    )?;
    let (t_red, info_t_fwd) = fac_t.solve(&rhs_t_list[0])?;
    let temps = red_t.scatter(&t_red);
    let max_temp_k = temps.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let delta_t: Vec<f64> = temps.iter().map(|&t| t - t_ref_k).collect();

    let nn = ws.n_elem_nodes;
    let mut f_tot = mech_loads.to_vec();
    let mut dte = vec![0.0; nn];
    let mut fe_th = vec![0.0; ws.n_edof];
    for ei in 0..ws.n_elems {
        if ws.alpha_th == 0.0 {
            continue;
        }
        ws.gather_elem_scalar(ei, &delta_t, &mut dte);
        let scale = moduli[ei] * ws.alpha_th;
        let cth = &ws.cth_unit[ei];
        for r in 0..ws.n_edof {
            let mut s = 0.0;
            for a in 0..nn {
                s += cth[r * nn + a] * dte[a];
            }
            fe_th[r] = scale * s;
        }
        ws.scatter_add_elem_u(ei, &fe_th, &mut f_tot);
    }

    let red_u = CyclicStaticReduction::new(ws.n_nodes, ws.dpn, fixed_disps, cyclic)?;
    let (fac_u, rhs_u_list) = assemble_and_factor_fixed_or_cyclic(
        ws,
        MatrixKind::Stiffness,
        &moduli,
        &[],
        &red_u,
        &[&f_tot],
        solver_opts,
        mech_cache,
    )?;
    let (q_u, info_u_fwd) = fac_u.solve(&rhs_u_list[0])?;
    let u = red_u.scatter(&q_u);

    let e0_ref = match stiff_interp {
        StiffnessInterpolation::Simp { e0, .. } | StiffnessInterpolation::Ramp { e0, .. } => e0,
    };
    let eps0 = 1e-12;
    let d2 = unit_constitutive_2d(ws.nu, ws.plane);
    let d3 = unit_constitutive_3d(ws.nu);
    let alpha_fac = if ws.dim == 2 && ws.plane == PlaneKind::Strain {
        1.0 + ws.nu
    } else {
        1.0
    };
    let d_alpha_2 = [
        (d2[0][0] + d2[0][1]) * alpha_fac * e0_ref * ws.alpha_th,
        (d2[1][0] + d2[1][1]) * alpha_fac * e0_ref * ws.alpha_th,
        (d2[2][0] + d2[2][1]) * alpha_fac * e0_ref * ws.alpha_th,
    ];
    let d_alpha_3 = [
        (d3[0][0] + d3[0][1] + d3[0][2]) * e0_ref * ws.alpha_th,
        (d3[1][0] + d3[1][1] + d3[1][2]) * e0_ref * ws.alpha_th,
        (d3[2][0] + d3[2][1] + d3[2][2]) * e0_ref * ws.alpha_th,
        0.0,
        0.0,
        0.0,
    ];

    let q_stress = match objective {
        ThermoElasticObjective::Stress(_, qs) => qs,
        _ => 0.0,
    };

    struct TeGp {
        sig0_3d_equiv: [f64; 6],
        svm0: f64,
        eta: f64,
        d_eta: f64,
    }
    let mut gp_data: Vec<Vec<TeGp>> = Vec::with_capacity(ws.n_elems);
    let mut all_stilde = Vec::new();
    let mut all_vols = Vec::new();
    let mut elem_von_mises_pa = vec![0.0; ws.n_elems];
    let mut max_stress_pa = 0.0_f64;
    let mut ue = vec![0.0; ws.n_edof];
    let vm_plane = if ws.dim == 2 && ws.plane == PlaneKind::Stress {
        Some(PlaneKind::Stress)
    } else {
        None
    };

    for ei in 0..ws.n_elems {
        let r = rho_phys[ei].clamp(0.0, 1.0);
        let (eta, d_eta) = qp_relax_factor(r, q_stress);
        ws.gather_elem_u(ei, &u, &mut ue);
        ws.gather_elem_scalar(ei, &delta_t, &mut dte);
        let n_gp = ws.gp_b[ei].len();
        let mut list = Vec::with_capacity(n_gp);
        let mut e_max = 0.0_f64;
        for q_idx in 0..n_gp {
            let dt_q: f64 = ws.gp_n[ei][q_idx]
                .iter()
                .zip(&dte)
                .map(|(na, d)| na * d)
                .sum();
            let sig_mech = ws.eval_stress_voigt_with_b(&ws.gp_b[ei][q_idx], &ue, e0_ref);
            let mut sig0 = [0.0; 6];
            if ws.dim == 2 {
                let sx = sig_mech[0] - d_alpha_2[0] * dt_q;
                let sy = sig_mech[1] - d_alpha_2[1] * dt_q;
                let txy = sig_mech[2] - d_alpha_2[2] * dt_q;
                if ws.plane == PlaneKind::Stress {
                    sig0[0] = sx;
                    sig0[1] = sy;
                    sig0[2] = txy;
                } else {
                    sig0[0] = sx;
                    sig0[1] = sy;
                    sig0[2] = ws.nu * (sx + sy) - e0_ref * ws.alpha_th * dt_q;
                    sig0[5] = txy;
                }
            } else {
                for r in 0..6 {
                    sig0[r] = sig_mech[r] - d_alpha_3[r] * dt_q;
                }
            }
            let (s2, _) = von_mises_sq_and_grad(&sig0, ws.nu, vm_plane);
            let svm0 = (s2 + eps0 * eps0).sqrt();
            let stilde = eta * svm0;
            e_max = e_max.max(stilde);
            max_stress_pa = max_stress_pa.max(stilde);
            all_stilde.push(stilde);
            all_vols.push(ws.gp_weights[ei][q_idx]);
            list.push(TeGp { sig0_3d_equiv: sig0, svm0, eta, d_eta });
        }
        elem_von_mises_pa[ei] = e_max;
        gp_data.push(list);
    }

    let mut dj_du = vec![0.0; ws.ndof()];
    let mut dj_dt = vec![0.0; ws.n_nodes];
    let mut dj_drho_expl = vec![0.0; ws.n_elems];

    let obj_val = match objective {
        ThermoElasticObjective::MechanicalCompliance => {
            dj_du.copy_from_slice(mech_loads);
            mech_loads.iter().zip(&u).map(|(f, ui)| f * ui).sum()
        }
        ThermoElasticObjective::TotalStrainWork => {
            let mut val = 0.0;
            for ei in 0..ws.n_elems {
                ws.gather_elem_u(ei, &u, &mut ue);
                let ku = quad_dot_sym(&ws.ke_unit[ei], &ue, &ue);
                val += moduli[ei] * ku;
                dj_drho_expl[ei] += dmod[ei] * ku;
                let mut fe_l = vec![0.0; ws.n_edof];
                let ke = &ws.ke_unit[ei];
                for r in 0..ws.n_edof {
                    let mut s = 0.0;
                    for c in 0..ws.n_edof {
                        s += ke[r * ws.n_edof + c] * ue[c];
                    }
                    fe_l[r] = 2.0 * moduli[ei] * s;
                }
                ws.scatter_add_elem_u(ei, &fe_l, &mut dj_du);
            }
            val
        }
        ThermoElasticObjective::Stress(agg, _) => {
            let (agg_val, gp_weights) = match agg {
                StressAggregation::Ks { rho_ks, sigma_ref } => {
                    ks_upper_and_weights(&all_stilde, rho_ks, sigma_ref)
                }
                StressAggregation::PNorm { p_norm, volume_weighted } => {
                    let w_slice = volume_weighted.then_some(all_vols.as_slice());
                    pnorm_and_weights(&all_stilde, w_slice, p_norm)
                }
            };
            let mut cursor = 0usize;
            for ei in 0..ws.n_elems {
                let mut fe_u = vec![0.0; ws.n_edof];
                let mut fe_t = vec![0.0; nn];
                for (q_idx, sample) in gp_data[ei].iter().enumerate() {
                    let w = gp_weights[cursor];
                    cursor += 1;
                    dj_drho_expl[ei] += w * sample.d_eta * sample.svm0;
                    if w == 0.0 || sample.eta == 0.0 || sample.svm0 <= eps0 * 1.0001 {
                        continue;
                    }
                    let (_, vs) = von_mises_sq_and_grad(&sample.sig0_3d_equiv, ws.nu, vm_plane);
                    let scale = w * sample.eta / sample.svm0;
                    if ws.dim == 2 {
                        let (vx, vy, vz, vxy) = if ws.plane == PlaneKind::Stress {
                            (vs[0], vs[1], 0.0, vs[2])
                        } else {
                            (vs[0] + ws.nu * vs[2], vs[1] + ws.nu * vs[2], vs[2], vs[5])
                        };
                        let mut dt_vs = [0.0; 3];
                        for c in 0..3 {
                            dt_vs[c] = e0_ref * (d2[0][c] * vx + d2[1][c] * vy + d2[2][c] * vxy);
                        }
                        let bmat = &ws.gp_b[ei][q_idx];
                        for j in 0..ws.n_edof {
                            let s = bmat[j] * dt_vs[0]
                                + bmat[ws.n_edof + j] * dt_vs[1]
                                + bmat[2 * ws.n_edof + j] * dt_vs[2];
                            fe_u[j] += scale * s;
                        }
                        let dsig_dt = -(vx * d_alpha_2[0]
                            + vy * d_alpha_2[1]
                            + vxy * d_alpha_2[2]
                            + vz * e0_ref * ws.alpha_th);
                        for a in 0..nn {
                            fe_t[a] += scale * dsig_dt * ws.gp_n[ei][q_idx][a];
                        }
                    } else {
                        let mut dt_vs = [0.0; 6];
                        for c in 0..6 {
                            let mut s = 0.0;
                            for r in 0..6 {
                                s += d3[r][c] * vs[r];
                            }
                            dt_vs[c] = e0_ref * s;
                        }
                        let bmat = &ws.gp_b[ei][q_idx];
                        for j in 0..ws.n_edof {
                            let mut s = 0.0;
                            for r in 0..6 {
                                s += bmat[r * ws.n_edof + j] * dt_vs[r];
                            }
                            fe_u[j] += scale * s;
                        }
                        let dsig_dt: f64 = -(0..6).map(|r| vs[r] * d_alpha_3[r]).sum::<f64>();
                        for a in 0..nn {
                            fe_t[a] += scale * dsig_dt * ws.gp_n[ei][q_idx][a];
                        }
                    }
                }
                ws.scatter_add_elem_u(ei, &fe_u, &mut dj_du);
                for (a, &nd) in ws.elems[ei].iter().enumerate() {
                    dj_dt[nd as usize] += fe_t[a];
                }
            }
            agg_val
        }
    };

    let rhs_adj_u = red_u.project_vector(&dj_du);
    let (q_adj_u, info_u_adj) = fac_u.solve(&rhs_adj_u)?;
    let lam_u = red_u.scatter_adjoint(&q_adj_u);

    let mut rhs_t_adj_full = dj_dt;
    let mut le_u = vec![0.0; ws.n_edof];
    for ei in 0..ws.n_elems {
        if ws.alpha_th == 0.0 {
            continue;
        }
        ws.gather_elem_u(ei, &lam_u, &mut le_u);
        let scale = moduli[ei] * ws.alpha_th;
        let cth = &ws.cth_unit[ei];
        for a in 0..nn {
            let mut s = 0.0;
            for r in 0..ws.n_edof {
                s += cth[r * nn + a] * le_u[r];
            }
            rhs_t_adj_full[ws.elems[ei][a] as usize] += scale * s;
        }
    }
    let rhs_t_adj_red = red_t.project_vector(&rhs_t_adj_full);
    let (q_adj_t, info_t_adj) = fac_t.solve(&rhs_t_adj_red)?;
    let lam_t = red_t.scatter_adjoint(&q_adj_t);

    let d_objective_d_rho: Vec<f64> = (0..ws.n_elems)
        .into_par_iter()
        .map(|ei| {
            let mut ue_l = vec![0.0; ws.n_edof];
            let mut le_l = vec![0.0; ws.n_edof];
            let mut te_l = vec![0.0; nn];
            let mut lt_l = vec![0.0; nn];
            let mut dte_l = vec![0.0; nn];
            ws.gather_elem_u(ei, &u, &mut ue_l);
            ws.gather_elem_u(ei, &lam_u, &mut le_l);
            ws.gather_elem_scalar(ei, &temps, &mut te_l);
            ws.gather_elem_scalar(ei, &lam_t, &mut lt_l);
            ws.gather_elem_scalar(ei, &delta_t, &mut dte_l);

            let ku_u = quad_dot_sym(&ws.ke_unit[ei], &le_l, &ue_l);
            let mut l_cth_dt = 0.0;
            if ws.alpha_th != 0.0 {
                let cth = &ws.cth_unit[ei];
                for r in 0..ws.n_edof {
                    let mut s = 0.0;
                    for a in 0..nn {
                        s += cth[r * nn + a] * dte_l[a];
                    }
                    l_cth_dt += ws.alpha_th * le_l[r] * s;
                }
            }
            let kt_t = quad_dot_sym(&ws.kt_unit[ei], &lt_l, &te_l);
            let mut sens = dj_drho_expl[ei] - dmod[ei] * (ku_u - l_cth_dt) - dks_cond[ei] * kt_t;
            if let Some(hg) = elem_heat_gen_w_m3 {
                let dq = hg[ei].1;
                if dq != 0.0 {
                    for a in 0..nn {
                        sens += dq * ws.m_scalar_load[ei][a] * lt_l[a];
                    }
                }
            }
            sens
        })
        .collect();

    Ok(ThermoElasticEvalResult {
        temperatures: temps,
        displacements: u,
        objective: obj_val,
        max_temp_k,
        max_stress_pa,
        elem_von_mises_pa,
        d_objective_d_rho,
        thermal_solve: LinearSolveSummary {
            backend: info_t_fwd.backend,
            iterations: info_t_fwd.iterations + info_t_adj.iterations,
            relative_residual: info_t_fwd.relative_residual.max(info_t_adj.relative_residual),
        },
        mech_solve: LinearSolveSummary {
            backend: info_u_fwd.backend,
            iterations: info_u_fwd.iterations + info_u_adj.iterations,
            relative_residual: info_u_fwd.relative_residual.max(info_u_adj.relative_residual),
        },
    })
}

// =================================================================================================
// Unit Tests
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn build_annular_sector_mesh(
        ri: f64,
        ro: f64,
        n_sectors: usize,
        nr: usize,
        nt: usize,
        quadratic: bool,
    ) -> (Mesh, Vec<(usize, usize)>, usize) {
        let alpha = 2.0 * PI / n_sectors as f64;
        let mut nodes = Vec::new();
        let mut grid = vec![vec![0u32; nt + 1]; nr + 1];
        for ir in 0..=nr {
            let r = ri + (ro - ri) * ir as f64 / nr as f64;
            for it in 0..=nt {
                let th = alpha * it as f64 / nt as f64;
                grid[ir][it] = nodes.len() as u32;
                nodes.push([r * th.cos(), r * th.sin(), 0.0]);
            }
        }
        let mut elems = Vec::with_capacity(2 * nr * nt);
        for ir in 0..nr {
            for it in 0..nt {
                let n00 = grid[ir][it];
                let n10 = grid[ir + 1][it];
                let n11 = grid[ir + 1][it + 1];
                let n01 = grid[ir][it + 1];
                elems.push(vec![n00, n10, n11]);
                elems.push(vec![n00, n11, n01]);
            }
        }
        let mut mesh = Mesh {
            nodes,
            elems,
            shape: ElemShape::Tri3,
            elem_region: vec![0; 2 * nr * nt],
            ..Default::default()
        };
        if quadratic {
            mesh.to_quadratic(ElemShape::Tri6, &|_| None);
            let mut seen = vec![false; mesh.nodes.len()];
            for el in &mesh.elems {
                for (mi, &[la, lb]) in ElemShape::Tri6.mid_edges().iter().enumerate() {
                    let mid = el[3 + mi] as usize;
                    if seen[mid] {
                        continue;
                    }
                    seen[mid] = true;
                    let pa = mesh.nodes[el[la] as usize];
                    let pb = mesh.nodes[el[lb] as usize];
                    let ra = pa[0].hypot(pa[1]);
                    let rb = pb[0].hypot(pb[1]);
                    if (ra - rb).abs() < 1e-10 {
                        let rm = 0.5 * (ra + rb);
                        let tha = pa[1].atan2(pa[0]);
                        let thb = pb[1].atan2(pb[0]);
                        let thm = 0.5 * (tha + thb);
                        mesh.nodes[mid] = [rm * thm.cos(), rm * thm.sin(), 0.0];
                    }
                }
            }
        }
        mesh.finalize();
        let pairs = pair_sector_nodes(&mesh.nodes, n_sectors, 1e-9);
        let inner_lo = grid[0][0] as usize;
        (mesh, pairs, inner_lo)
    }

    fn lame_rotating_disk_exact(
        r: f64,
        ri: f64,
        ro: f64,
        rho: f64,
        omega: f64,
        nu: f64,
        e_pa: f64,
    ) -> (f64, f64, f64) {
        let c = (3.0 + nu) / 8.0 * rho * omega * omega;
        let r2 = r * r;
        let ri2 = ri * ri;
        let ro2 = ro * ro;
        let sr = c * (ri2 + ro2 - (ri2 * ro2) / r2 - r2);
        let st = c * (ri2 + ro2 + (ri2 * ro2) / r2 - ((1.0 + 3.0 * nu) / (3.0 + nu)) * r2);
        let ur = (r / e_pa) * (st - nu * sr);
        (sr, st, ur)
    }

    #[test]
    fn lame_rotating_annular_disk_45deg_cyclic_tri3_and_tri6() {
        let (ri, ro, n_sectors) = (0.04, 0.12, 8);
        let (e_pa, nu, rho, omega, thick) = (210e9, 0.3, 7800.0, 1000.0, 0.01);

        let (mesh3, pairs3, inner_lo3) = build_annular_sector_mesh(ri, ro, n_sectors, 16, 8, false);
        let cyc3 = CyclicSymmetry { n_sectors, pairs: pairs3, dofs_per_node: 2 };
        let res3 = solve_rotor_centrifugal_stress(
            &mesh3,
            &RotorStressConfig {
                iron_regions: &[0],
                magnet_regions: &[],
                omega_rad_s: omega,
                lamination: RotorMaterialSpec {
                    e_pa,
                    nu,
                    rho_kg_m3: rho,
                    yield_pa: 350e6,
                    thickness_m: thick,
                    plane: PlaneKind::Stress,
                },
                magnet: MagnetMaterialSpec { e_pa: 150e9, nu: 0.25, rho_kg_m3: 7500.0 },
                bore_bc: ShaftBoreBc::SuppressRigidRotation { low_boundary_node: inner_lo3 },
                cyclic: Some(&cyc3),
                load_model: MagnetLoadModel::Bonded,
                ks_rho: 12.0,
                solver: SolidSolverOptions::default(),
            },
        )
        .unwrap();

        let ws3 = SolidFemWorkspace::new(&mesh3, nu, PlaneKind::Stress, thick, 0.0).unwrap();
        let max_s_ex = lame_rotating_disk_exact(ri, ri, ro, rho, omega, nu, e_pa).1;
        let mut l2_sr_3 = 0.0;
        let mut l2_st_3 = 0.0;
        for ei in 0..mesh3.elems.len() {
            let c = ws3.elem_centroids[ei];
            let r = c[0].hypot(c[1]);
            let (ct, st) = (c[0] / r, c[1] / r);
            let s = res3.elem_stress_voigt[ei];
            let sr = s[0] * ct * ct + s[1] * st * st + 2.0 * s[2] * ct * st;
            let stheta = s[0] * st * st + s[1] * ct * ct - 2.0 * s[2] * ct * st;
            let (sr_ex, st_ex, _) = lame_rotating_disk_exact(r, ri, ro, rho, omega, nu, e_pa);
            l2_sr_3 += (sr - sr_ex).powi(2);
            l2_st_3 += (stheta - st_ex).powi(2);
        }
        let rel_sr_3 = (l2_sr_3 / mesh3.elems.len() as f64).sqrt() / max_s_ex;
        let rel_st_3 = (l2_st_3 / mesh3.elems.len() as f64).sqrt() / max_s_ex;
        assert!(rel_sr_3 < 0.02 && rel_st_3 < 0.03, "Tri3 Lame error: sr={rel_sr_3}, st={rel_st_3}");

        let (mesh6, pairs6, inner_lo6) = build_annular_sector_mesh(ri, ro, n_sectors, 16, 8, true);
        let cyc6 = CyclicSymmetry { n_sectors, pairs: pairs6, dofs_per_node: 2 };
        let res6 = solve_rotor_centrifugal_stress(
            &mesh6,
            &RotorStressConfig {
                iron_regions: &[0],
                magnet_regions: &[],
                omega_rad_s: omega,
                lamination: RotorMaterialSpec {
                    e_pa,
                    nu,
                    rho_kg_m3: rho,
                    yield_pa: 350e6,
                    thickness_m: thick,
                    plane: PlaneKind::Stress,
                },
                magnet: MagnetMaterialSpec { e_pa: 150e9, nu: 0.25, rho_kg_m3: 7500.0 },
                bore_bc: ShaftBoreBc::SuppressRigidRotation { low_boundary_node: inner_lo6 },
                cyclic: Some(&cyc6),
                load_model: MagnetLoadModel::Bonded,
                ks_rho: 12.0,
                solver: SolidSolverOptions::default(),
            },
        )
        .unwrap();

        let ws6 = SolidFemWorkspace::new(&mesh6, nu, PlaneKind::Stress, thick, 0.0).unwrap();
        let mut l2_sr_6 = 0.0;
        let mut l2_st_6 = 0.0;
        for ei in 0..mesh6.elems.len() {
            let c = ws6.elem_centroids[ei];
            let r = c[0].hypot(c[1]);
            let (ct, st) = (c[0] / r, c[1] / r);
            let s = res6.elem_stress_voigt[ei];
            let sr = s[0] * ct * ct + s[1] * st * st + 2.0 * s[2] * ct * st;
            let stheta = s[0] * st * st + s[1] * ct * ct - 2.0 * s[2] * ct * st;
            let (sr_ex, st_ex, _) = lame_rotating_disk_exact(r, ri, ro, rho, omega, nu, e_pa);
            l2_sr_6 += (sr - sr_ex).powi(2);
            l2_st_6 += (stheta - st_ex).powi(2);
        }
        let rel_sr_6 = (l2_sr_6 / mesh6.elems.len() as f64).sqrt() / max_s_ex;
        let rel_st_6 = (l2_st_6 / mesh6.elems.len() as f64).sqrt() / max_s_ex;
        assert!(rel_sr_6 < 1e-3 && rel_st_6 < 1e-3, "Tri6 Lame error: sr={rel_sr_6}, st={rel_st_6}");
    }

    #[test]
    fn rotor_no_tension_vs_active_set_and_bonded() {
        let (ri, ro, n_sectors, nr, nt) = (0.03, 0.09, 8, 10, 10);
        let (mut mesh, pairs, _) = build_annular_sector_mesh(ri, ro, n_sectors, nr, nt, false);
        let alpha = 2.0 * PI / n_sectors as f64;
        for (ei, el) in mesh.elems.iter().enumerate() {
            let cx = (mesh.nodes[el[0] as usize][0]
                + mesh.nodes[el[1] as usize][0]
                + mesh.nodes[el[2] as usize][0])
                / 3.0;
            let cy = (mesh.nodes[el[0] as usize][1]
                + mesh.nodes[el[1] as usize][1]
                + mesh.nodes[el[2] as usize][1])
                / 3.0;
            let r = cx.hypot(cy);
            let th = cy.atan2(cx);
            mesh.elem_region[ei] = if r > 0.05 && r < 0.07 && th > 0.25 * alpha && th < 0.75 * alpha {
                2
            } else {
                1
            };
        }
        let bore_nodes: Vec<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, p)| (p[0].hypot(p[1]) - ri).abs() < 1e-9)
            .map(|(i, _)| i)
            .collect();
        let cyc = CyclicSymmetry { n_sectors, pairs, dofs_per_node: 2 };
        let base_cfg = |model: MagnetLoadModel| RotorStressConfig {
            iron_regions: &[1],
            magnet_regions: &[2],
            omega_rad_s: 1500.0,
            lamination: RotorMaterialSpec {
                e_pa: 200e9,
                nu: 0.28,
                rho_kg_m3: 7650.0,
                yield_pa: 350e6,
                thickness_m: 0.05,
                plane: PlaneKind::Stress,
            },
            magnet: MagnetMaterialSpec { e_pa: 150e9, nu: 0.25, rho_kg_m3: 7500.0 },
            bore_bc: ShaftBoreBc::Fixed { nodes: bore_nodes.clone() },
            cyclic: Some(&cyc),
            load_model: model,
            ks_rho: 12.0,
            solver: SolidSolverOptions::default(),
        };

        let r_bond = solve_rotor_centrifugal_stress(&mesh, &base_cfg(MagnetLoadModel::Bonded)).unwrap();
        let r_nt = solve_rotor_centrifugal_stress(
            &mesh,
            &base_cfg(MagnetLoadModel::NoTensionRadialTransfer),
        )
        .unwrap();
        let r_as = solve_rotor_centrifugal_stress(
            &mesh,
            &base_cfg(MagnetLoadModel::ActiveSetGapContact { penalty_factor: 100.0, max_iters: 5 }),
        )
        .unwrap();

        assert!(r_nt.max_von_mises_pa > 1.3 * r_bond.max_von_mises_pa);
        assert!(r_as.max_von_mises_pa > 1.3 * r_bond.max_von_mises_pa);
        // Active-set unilateral contact concentrates bearing pressure at the stiffer magnet
        // pocket corners as the outer iron bridge flexes (~17% higher peak on this coarse Tri3
        // mesh than uniform outward bearing traction, while both exceed Bonded by > 1.7x).
        let rel_diff = (r_nt.max_von_mises_pa - r_as.max_von_mises_pa).abs() / r_as.max_von_mises_pa;
        assert!(
            rel_diff < 0.22,
            "NoTension ({}) vs ActiveSet ({})",
            r_nt.max_von_mises_pa,
            r_as.max_von_mises_pa
        );
    }

    fn build_2d_cantilever_tri6() -> (Mesh, Vec<(usize, f64)>, Vec<f64>) {
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
        ];
        let tris = vec![vec![0, 1, 4], vec![0, 4, 3], vec![1, 2, 5], vec![1, 5, 4]];
        let mut mesh = Mesh {
            nodes: pts.to_vec(),
            elems: tris,
            shape: ElemShape::Tri3,
            elem_region: vec![0; 4],
            ..Default::default()
        };
        mesh.to_quadratic(ElemShape::Tri6, &|_| None);
        let mid_idx = mesh.elems[0][5] as usize;
        mesh.nodes[mid_idx][0] += 0.02;
        mesh.nodes[mid_idx][1] -= 0.015;
        mesh.finalize();

        let fixed = vec![(0, 0.0), (1, 0.0), (6, 0.0), (7, 0.0)];
        let mut loads = vec![0.0; 2 * mesh.nodes.len()];
        loads[2 * 2 + 1] = -1.0e4;
        loads[2 * 5] = 5.0e3;
        (mesh, fixed, loads)
    }

    fn build_3d_cube_tet10() -> (Mesh, Vec<(usize, f64)>, Vec<f64>) {
        let pts = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let mut tets = vec![
            vec![0, 1, 2, 6],
            vec![0, 2, 3, 6],
            vec![0, 3, 7, 6],
            vec![0, 7, 4, 6],
            vec![0, 4, 5, 6],
            vec![0, 5, 1, 6],
        ];
        for t in &mut tets {
            let p = |i: usize| pts[t[i] as usize];
            if crate::fe::tet_volume(p(0), p(1), p(2), p(3)) < 0.0 {
                t.swap(1, 2);
            }
        }
        let mut mesh = Mesh {
            nodes: pts,
            elems: tets,
            shape: ElemShape::Tet4,
            elem_region: vec![0; 6],
            ..Default::default()
        };
        mesh.to_quadratic(ElemShape::Tet10, &|_| None);
        mesh.finalize();
        let mut fixed = Vec::new();
        let mut loads = vec![0.0; 3 * mesh.nodes.len()];
        for (ni, p) in mesh.nodes.iter().enumerate() {
            if p[0] < 1e-10 {
                fixed.push((3 * ni, 0.0));
                fixed.push((3 * ni + 1, 0.0));
                fixed.push((3 * ni + 2, 0.0));
            }
            if p[0] > 1.0 - 1e-10 {
                loads[3 * ni + 2] = -2.0e4;
            }
        }
        (mesh, fixed, loads)
    }

    fn assert_fd_match(name: &str, rho: &[f64], eps: f64, mut f: impl FnMut(&[f64]) -> (f64, Vec<f64>)) {
        let (_, grad) = f(rho);
        let mut max_err = 0.0_f64;
        for i in 0..rho.len() {
            let mut rp = rho.to_vec();
            let mut rm = rho.to_vec();
            rp[i] += eps;
            rm[i] -= eps;
            let fd = (f(&rp).0 - f(&rm).0) / (2.0 * eps);
            let denom = grad[i].abs().max(fd.abs()).max(1e-12);
            max_err = max_err.max((grad[i] - fd).abs() / denom);
        }
        assert!(max_err < 1e-6, "FD check failed for {name}: max rel err = {max_err:.3e}");
    }

    #[test]
    fn exact_discrete_adjoints_vs_centered_fd() {
        let (mesh, fixed, loads) = build_2d_cantilever_tri6();
        let ws = SolidFemWorkspace::new(&mesh, 0.3, PlaneKind::Stress, 0.05, 1.2e-5).unwrap();
        let rho = [0.85, 0.65, 0.55, 0.75];
        let interp = StiffnessInterpolation::Simp { p: 3.0, e0: 100e9, e_min: 1e8 };
        let opts = SolidSolverOptions::default();

        let mut loads2 = vec![0.0; ws.ndof()];
        loads2[2 * 2] = 8.0e3;
        assert_fd_match("2D Tri6 multi-load compliance", &rho, 1e-6, |r| {
            let mut cache = SolidSolverCache::default();
            let (res, dc) = eval_compliance_density(
                &ws,
                r,
                interp,
                &fixed,
                None,
                &[
                    LoadCase { forces: &loads, weight: 1.0 },
                    LoadCase { forces: &loads2, weight: 0.5 },
                ],
                &opts,
                &mut cache,
            )
            .unwrap();
            (res.compliance, dc)
        });

        assert_fd_match("2D Tri6 qp-KS von Mises", &rho, 1e-6, |r| {
            let mut cache = SolidSolverCache::default();
            let res = eval_ks_stress_unstructured(
                &ws,
                r,
                interp,
                0.5,
                StressAggregation::Ks { rho_ks: 10.0, sigma_ref: 100e6 },
                &fixed,
                None,
                &loads,
                &opts,
                &mut cache,
            )
            .unwrap();
            (res.aggregated_stress_pa, res.d_stress_d_rho)
        });

        let mut l_vec = vec![0.0; ws.ndof()];
        l_vec[2 * 2 + 1] = 1.0;
        let ports = [
            PortSpring { dof: 2 * 5, stiffness: 1.0e7 },
            PortSpring { dof: 2 * 2 + 1, stiffness: 5.0e6 },
        ];
        assert_fd_match("2D Tri6 compliant mechanism", &rho, 1e-6, |r| {
            let mut cache = SolidSolverCache::default();
            let mut moduli = Vec::with_capacity(ws.n_elems);
            let mut dmod = Vec::with_capacity(ws.n_elems);
            for &rv in r {
                let (e, de) = interp.eval(rv);
                moduli.push(e);
                dmod.push(de);
            }
            let res = eval_compliant_mechanism_unstructured(
                &ws,
                &moduli,
                &fixed,
                None,
                &loads,
                &l_vec,
                &ports,
                &opts,
                &mut cache,
            )
            .unwrap();
            let grad: Vec<f64> = res.d_u_out_d_e.iter().zip(&dmod).map(|(g, d)| g * d).collect();
            (res.u_out, grad)
        });

        let ramp = StiffnessInterpolation::Ramp { q: 5.0, e0: 100e9, e_min: 1e8 };
        let mass_law = MassInterpolation::Linear { rho0: 7800.0, rho_min: 0.78 };
        assert_fd_match("2D Tri6 modal RAMP+KS", &rho, 1e-6, |r| {
            let res = eval_modal_unstructured(
                &ws,
                r,
                ramp,
                mass_law,
                false,
                &[(2, 2.5)],
                &fixed,
                None,
                3,
                15.0,
                1e-10,
                300,
            )
            .unwrap();
            (res.ks_omega2, res.d_ks_omega2_d_rho)
        });

        let cond_law = ConductivityInterpolation::Simp { p: 3.0, k0: 50.0, k_min: 0.05 };
        let mut q_nodal = vec![0.0; ws.n_nodes];
        q_nodal[2] = 200.0;
        q_nodal[5] = 150.0;
        let t_fixed = vec![(0, 300.0), (3, 300.0)];
        let robin_bf: Vec<RobinFace> = mesh
            .bfaces
            .iter()
            .filter(|bf| {
                let x0 = mesh.nodes[bf.nodes[0] as usize][0];
                let x1 = mesh.nodes[bf.nodes[1] as usize][0];
                x0 > 1.99 && x1 > 1.99
            })
            .cloned()
            .map(|face| RobinFace { face, h_w_m2_k: 250.0, t_inf_k: 295.0 })
            .collect();
        assert!(!robin_bf.is_empty());

        assert_fd_match("2D Tri6 thermal KS T_max", &rho, 1e-4, |r| {
            let mut cache = SolidSolverCache::default();
            let res = eval_thermal_conduction_unstructured(
                &ws,
                r,
                cond_law,
                &q_nodal,
                None,
                &robin_bf,
                &t_fixed,
                10.0,
                100.0,
                &opts,
                &mut cache,
            )
            .unwrap();
            (res.ks_max_temp_k, res.d_ks_temp_d_rho)
        });

        assert_fd_match("2D Tri6 thermal compliance with volumetric heat", &rho, 1e-4, |r| {
            let mut cache = SolidSolverCache::default();
            let hg: Vec<(f64, f64)> = r.iter().map(|&rv| (500.0 * rv * rv, 1000.0 * rv)).collect();
            let res = eval_thermal_conduction_unstructured(
                &ws,
                r,
                cond_law,
                &q_nodal,
                Some(&hg),
                &robin_bf,
                &t_fixed,
                10.0,
                100.0,
                &opts,
                &mut cache,
            )
            .unwrap();
            (res.thermal_compliance, res.d_compliance_d_rho)
        });

        assert_fd_match("2D Tri6 coupled thermo-elasticity", &rho, 1e-6, |r| {
            let mut tc = SolidSolverCache::default();
            let mut mc = SolidSolverCache::default();
            let res = eval_thermo_elastic_unstructured(
                &ws,
                r,
                interp,
                cond_law,
                293.15,
                &q_nodal,
                None,
                &robin_bf,
                &t_fixed,
                &loads,
                &fixed,
                None,
                ThermoElasticObjective::Stress(
                    StressAggregation::Ks { rho_ks: 8.0, sigma_ref: 100e6 },
                    0.5,
                ),
                &opts,
                &mut tc,
                &mut mc,
            )
            .unwrap();
            (res.objective, res.d_objective_d_rho)
        });

        let ws_pe = SolidFemWorkspace::new(&mesh, 0.3, PlaneKind::Strain, 0.05, 1.5e-5).unwrap();
        assert_fd_match("2D Tri6 plane-strain thermo-elastic KS stress", &rho, 1e-5, |r| {
            let mut tc = SolidSolverCache::default();
            let mut mc = SolidSolverCache::default();
            let res = eval_thermo_elastic_unstructured(
                &ws_pe,
                r,
                interp,
                cond_law,
                293.15,
                &q_nodal,
                None,
                &robin_bf,
                &t_fixed,
                &loads,
                &fixed,
                None,
                ThermoElasticObjective::Stress(
                    StressAggregation::Ks { rho_ks: 8.0, sigma_ref: 100e6 },
                    0.5,
                ),
                &opts,
                &mut tc,
                &mut mc,
            )
            .unwrap();
            (res.objective, res.d_objective_d_rho)
        });

        let (mesh3d, fixed3d, loads3d) = build_3d_cube_tet10();
        let ws3d = SolidFemWorkspace::new(&mesh3d, 0.33, PlaneKind::Stress, 1.0, 1.2e-5).unwrap();
        let rho3d = [0.8, 0.6, 0.9, 0.5, 0.7, 0.75];
        let interp3d = StiffnessInterpolation::Simp { p: 3.0, e0: 70e9, e_min: 70e6 };
        assert_fd_match("3D Tet10 qp P-norm stress", &rho3d, 1e-6, |r| {
            let mut cache = SolidSolverCache::default();
            let res = eval_ks_stress_unstructured(
                &ws3d,
                r,
                interp3d,
                0.5,
                StressAggregation::PNorm { p_norm: 8.0, volume_weighted: true },
                &fixed3d,
                None,
                &loads3d,
                &opts,
                &mut cache,
            )
            .unwrap();
            (res.aggregated_stress_pa, res.d_stress_d_rho)
        });

        let mut c_chol = SolidSolverCache::default();
        let mut c_amg = SolidSolverCache::default();
        let (r_chol, _) = eval_compliance_density(
            &ws3d,
            &rho3d,
            interp3d,
            &fixed3d,
            None,
            &[LoadCase { forces: &loads3d, weight: 1.0 }],
            &SolidSolverOptions { solver: SolidLinearSolver::SparseCholesky, ..Default::default() },
            &mut c_chol,
        )
        .unwrap();
        let (r_amg, _) = eval_compliance_density(
            &ws3d,
            &rho3d,
            interp3d,
            &fixed3d,
            None,
            &[LoadCase { forces: &loads3d, weight: 1.0 }],
            &SolidSolverOptions { solver: SolidLinearSolver::AmgCg, ..Default::default() },
            &mut c_amg,
        )
        .unwrap();
        assert!((r_chol.compliance - r_amg.compliance).abs() / r_chol.compliance < 1e-6);
    }

    #[test]
    fn free_thermo_elastic_expansion_has_zero_stress() {
        let (mesh3d, _, _) = build_3d_cube_tet10();
        let (e0, nu, alpha) = (70e9, 0.3, 2.0e-5);
        let dt = 100.0;
        let ws = SolidFemWorkspace::new(&mesh3d, nu, PlaneKind::Stress, 1.0, alpha).unwrap();
        let rho = vec![1.0; ws.n_elems];
        let interp = StiffnessInterpolation::Simp { p: 3.0, e0, e_min: 1e-6 * e0 };
        let cond = ConductivityInterpolation::Simp { p: 3.0, k0: 100.0, k_min: 0.1 };
        let t_fixed: Vec<(usize, f64)> = (0..ws.n_nodes).map(|i| (i, 293.15 + dt)).collect();
        let q_zero = vec![0.0; ws.n_nodes];
        let f_zero = vec![0.0; ws.ndof()];

        let n0 = 0;
        let nx = mesh3d
            .nodes
            .iter()
            .position(|p| p[0] > 0.99 && p[1] < 0.01 && p[2] < 0.01)
            .unwrap();
        let ny = mesh3d
            .nodes
            .iter()
            .position(|p| p[0] < 0.01 && p[1] > 0.99 && p[2] < 0.01)
            .unwrap();
        let free_bc = vec![
            (3 * n0, 0.0),
            (3 * n0 + 1, 0.0),
            (3 * n0 + 2, 0.0),
            (3 * nx + 1, 0.0),
            (3 * nx + 2, 0.0),
            (3 * ny + 2, 0.0),
        ];
        let mut tc = SolidSolverCache::default();
        let mut mc = SolidSolverCache::default();
        let free_res = eval_thermo_elastic_unstructured(
            &ws,
            &rho,
            interp,
            cond,
            293.15,
            &q_zero,
            None,
            &[],
            &t_fixed,
            &f_zero,
            &free_bc,
            None,
            ThermoElasticObjective::Stress(
                StressAggregation::Ks { rho_ks: 10.0, sigma_ref: 1e6 },
                0.5,
            ),
            &SolidSolverOptions::default(),
            &mut tc,
            &mut mc,
        )
        .unwrap();
        assert!(free_res.max_stress_pa < 1.0, "got {}", free_res.max_stress_pa);
        assert!((free_res.displacements[3 * nx] - alpha * dt).abs() < 1e-12);
    }

    #[test]
    fn nonzero_dirichlet_compliance_and_combined_stress_cache() {
        let (mesh, mut fixed, loads) = build_2d_cantilever_tri6();
        // Prescribe nonzero Dirichlet displacements on the clamped edge.
        fixed[0].1 = 1.5e-4;
        fixed[1].1 = -0.8e-4;
        fixed[2].1 = 0.9e-4;
        let ws = SolidFemWorkspace::new_elastic_only(&mesh, 0.3, PlaneKind::Stress, 0.05).unwrap();
        assert!(ws.me_unit[0].is_empty() && ws.kt_unit[0].is_empty() && ws.cth_unit[0].is_empty());
        let rho = [0.85, 0.65, 0.55, 0.75];
        let interp = StiffnessInterpolation::Simp { p: 3.0, e0: 100e9, e_min: 1e8 };
        let opts = SolidSolverOptions::default();

        let mut loads2 = vec![0.0; ws.ndof()];
        loads2[2 * 2] = 8.0e3;
        let mut shared_cache = SolidSolverCache::default();
        assert_fd_match("2D Tri6 nonzero Dirichlet multi-load compliance", &rho, 1e-6, |r| {
            let (res, dc) = eval_compliance_density(
                &ws,
                r,
                interp,
                &fixed,
                None,
                &[
                    LoadCase { forces: &loads, weight: 1.0 },
                    LoadCase { forces: &loads2, weight: 0.5 },
                ],
                &opts,
                &mut shared_cache,
            )
            .unwrap();
            (res.compliance, dc)
        });

        let agg = StressAggregation::Ks { rho_ks: 10.0, sigma_ref: 100e6 };
        let mut c_sep = SolidSolverCache::default();
        let (comp_sep, dc_sep) = eval_compliance_density(
            &ws,
            &rho,
            interp,
            &fixed,
            None,
            &[LoadCase { forces: &loads, weight: 1.0 }],
            &opts,
            &mut c_sep,
        )
        .unwrap();
        let stress_sep = eval_ks_stress_unstructured(
            &ws,
            &rho,
            interp,
            0.5,
            agg,
            &fixed,
            None,
            &loads,
            &opts,
            &mut c_sep,
        )
        .unwrap();

        let mut c_comb = SolidSolverCache::default();
        let comb_no_grad = eval_compliance_and_ks_stress_unstructured(
            &ws,
            &rho,
            interp,
            0.5,
            agg,
            &fixed,
            None,
            &loads,
            false,
            &opts,
            &mut c_comb,
        )
        .unwrap();
        assert!(comb_no_grad.d_compliance_d_rho.is_empty());
        assert!(comb_no_grad.d_stress_d_rho.is_empty());
        assert!((comb_no_grad.compliance - comp_sep.compliance).abs() < 1e-10);
        assert!((comb_no_grad.aggregated_stress_pa - stress_sep.aggregated_stress_pa).abs() < 1e-6);

        let comb_grad = eval_compliance_and_ks_stress_unstructured(
            &ws,
            &rho,
            interp,
            0.5,
            agg,
            &fixed,
            None,
            &loads,
            true,
            &opts,
            &mut c_comb,
        )
        .unwrap();
        assert!((comb_grad.compliance - comp_sep.compliance).abs() < 1e-10);
        assert!((comb_grad.aggregated_stress_pa - stress_sep.aggregated_stress_pa).abs() < 1e-6);
        for ei in 0..ws.n_elems {
            assert!((comb_grad.d_compliance_d_rho[ei] - dc_sep[ei]).abs() < 1e-8);
            assert!((comb_grad.d_stress_d_rho[ei] - stress_sep.d_stress_d_rho[ei]).abs() < 1e-4);
        }

        // FixedCscPattern cache reuse under AmgCg vs fresh cache
        let (mesh3d, fixed3d, loads3d) = build_3d_cube_tet10();
        let ws3d = SolidFemWorkspace::new_elastic_only(&mesh3d, 0.33, PlaneKind::Stress, 1.0).unwrap();
        let rho3d_a = [0.8, 0.6, 0.9, 0.5, 0.7, 0.75];
        let rho3d_b = [0.7, 0.85, 0.4, 0.9, 0.6, 0.5];
        let interp3d = StiffnessInterpolation::Simp { p: 3.0, e0: 70e9, e_min: 70e6 };
        let amg_opts = SolidSolverOptions { solver: SolidLinearSolver::AmgCg, ..Default::default() };
        let mut amg_cache = SolidSolverCache::default();
        let _ = eval_compliance_density(
            &ws3d,
            &rho3d_a,
            interp3d,
            &fixed3d,
            None,
            &[LoadCase { forces: &loads3d, weight: 1.0 }],
            &amg_opts,
            &mut amg_cache,
        )
        .unwrap();
        let (r_cached, _) = eval_compliance_density(
            &ws3d,
            &rho3d_b,
            interp3d,
            &fixed3d,
            None,
            &[LoadCase { forces: &loads3d, weight: 1.0 }],
            &amg_opts,
            &mut amg_cache,
        )
        .unwrap();
        let mut fresh_cache = SolidSolverCache::default();
        let (r_fresh, _) = eval_compliance_density(
            &ws3d,
            &rho3d_b,
            interp3d,
            &fixed3d,
            None,
            &[LoadCase { forces: &loads3d, weight: 1.0 }],
            &amg_opts,
            &mut fresh_cache,
        )
        .unwrap();
        assert!((r_cached.compliance - r_fresh.compliance).abs() / r_fresh.compliance < 1e-10);
    }

    #[test]
    fn qp_relax_smooth_and_scalar_cyclic_thermo_elastic() {
        let (v0, dv0) = qp_relax_factor(0.0, 0.5);
        assert_eq!(v0, 0.0);
        assert!(dv0.is_finite() && dv0 > 0.0 && dv0 < 200.0);
        let (v1, dv1) = qp_relax_factor(1.0, 0.5);
        assert!((v1 - 1.0).abs() < 1e-14 && dv1.is_finite());

        // Scalar cyclic reduction (dpn == 1) and thermo-elastic cyclic symmetry
        let (mesh, pairs, _) = build_annular_sector_mesh(0.04, 0.10, 8, 4, 4, true);
        let red1 = CyclicStaticReduction::new(
            mesh.nodes.len(),
            1,
            &[],
            Some(&CyclicSymmetry {
                n_sectors: 8,
                pairs: pairs.clone(),
                dofs_per_node: 1,
            }),
        )
        .unwrap();
        for &(lo, hi) in &pairs {
            let mut q = vec![0.0; red1.n_reduced];
            for (k, v) in q.iter_mut().enumerate() {
                *v = (k + 1) as f64;
            }
            let t = red1.scatter(&q);
            assert!((t[lo] - t[hi]).abs() < 1e-12);
        }

        let ws = SolidFemWorkspace::new(&mesh, 0.3, PlaneKind::Stress, 0.01, 1.2e-5).unwrap();
        let rho: Vec<f64> = (0..ws.n_elems)
            .map(|e| 0.4 + 0.5 * ((e as f64 * 0.7).sin().abs()))
            .collect();
        let interp = StiffnessInterpolation::Simp { p: 3.0, e0: 200e9, e_min: 200e6 };
        let cond = ConductivityInterpolation::Simp { p: 3.0, k0: 50.0, k_min: 0.05 };
        let mut fixed_t = Vec::new();
        let mut fixed_u = Vec::new();
        for (ni, p) in mesh.nodes.iter().enumerate() {
            let r = p[0].hypot(p[1]);
            if r < 0.0401 {
                fixed_t.push((ni, 350.0));
                fixed_u.push((2 * ni, 0.0));
                fixed_u.push((2 * ni + 1, 0.0));
            } else if r > 0.0999 {
                fixed_t.push((ni, 300.0));
            }
        }
        let q_zero = vec![0.0; ws.n_nodes];
        let f_zero = vec![0.0; ws.ndof()];
        let cyc = CyclicSymmetry { n_sectors: 8, pairs, dofs_per_node: 2 };
        let mut tc = SolidSolverCache::default();
        let mut mc = SolidSolverCache::default();
        let res = eval_thermo_elastic_unstructured(
            &ws,
            &rho,
            interp,
            cond,
            293.15,
            &q_zero,
            None,
            &[],
            &fixed_t,
            &f_zero,
            &fixed_u,
            Some(&cyc),
            ThermoElasticObjective::Stress(
                StressAggregation::Ks { rho_ks: 8.0, sigma_ref: 100e6 },
                0.5,
            ),
            &SolidSolverOptions::default(),
            &mut tc,
            &mut mc,
        )
        .unwrap();
        for &(lo, hi) in &cyc.pairs {
            assert!((res.temperatures[lo] - res.temperatures[hi]).abs() < 1e-10);
        }
        // Centered FD check on first 4 elements for coupled cyclic thermo-elasticity
        let h = 1e-6;
        for ei in 0..4 {
            let mut rp = rho.clone();
            let mut rm = rho.clone();
            rp[ei] += h;
            rm[ei] -= h;
            let fp = eval_thermo_elastic_unstructured(
                &ws,
                &rp,
                interp,
                cond,
                293.15,
                &q_zero,
                None,
                &[],
                &fixed_t,
                &f_zero,
                &fixed_u,
                Some(&cyc),
                ThermoElasticObjective::Stress(
                    StressAggregation::Ks { rho_ks: 8.0, sigma_ref: 100e6 },
                    0.5,
                ),
                &SolidSolverOptions::default(),
                &mut tc,
                &mut mc,
            )
            .unwrap()
            .objective;
            let fm = eval_thermo_elastic_unstructured(
                &ws,
                &rm,
                interp,
                cond,
                293.15,
                &q_zero,
                None,
                &[],
                &fixed_t,
                &f_zero,
                &fixed_u,
                Some(&cyc),
                ThermoElasticObjective::Stress(
                    StressAggregation::Ks { rho_ks: 8.0, sigma_ref: 100e6 },
                    0.5,
                ),
                &SolidSolverOptions::default(),
                &mut tc,
                &mut mc,
            )
            .unwrap()
            .objective;
            let fd = (fp - fm) / (2.0 * h);
            let adj = res.d_objective_d_rho[ei];
            let denom = adj.abs().max(fd.abs()).max(1e-6);
            assert!((adj - fd).abs() / denom < 1e-5, "cyclic TE FD mismatch at {ei}: adj={adj}, fd={fd}");
        }
    }
}

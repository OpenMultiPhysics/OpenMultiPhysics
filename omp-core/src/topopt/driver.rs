//! Shared Topology Optimization Driver & Linear-Algebra Utilities (`omp::topopt::driver`).
//!
//! Centralizes the common infrastructure shared across continuum, wave, fluid-CHT, and implicit
//! assembly topology optimization evaluators:
//!
//! 1. **Tetrahedral mesh orientation check ([`count_inverted_tets`]):** counts elements with
//!    non-positive or non-finite signed volume $V_e = \tfrac{1}{6}(\mathbf{b}-\mathbf{a})\cdot
//!    \bigl((\mathbf{c}-\mathbf{a})\times(\mathbf{d}-\mathbf{a})\bigr) \le 0$ [$\text{m}^3$] on
//!    `Tet4`/`Tet10` meshes while returning `0` on non-tetrahedral shapes (`Tri3`, `Quad4`,
//!    `Hex8`, etc.).
//! 2. **Generic sparse LU cache & zero-allocation solves ([`LuCache`], [`lu_solve_col`],
//!    [`lu_solve_multi_cols`], [`factor_lu_with_symbolic`]):** unifies real (`f64`) and complex
//!    (`C64`) `faer` sparse LU symbolic caching and in-place forward ($\mathbf{A}\mathbf{x} =
//!    \mathbf{b}$) and unconjugated transpose ($\mathbf{A}^\top\boldsymbol{\lambda} = \mathbf{r}$,
//!    as required by discrete Wirtinger and real adjoints) solves via
//!    `MatMut::from_column_major_slice_mut`.
//! 3. **Density-filter + Heaviside + MMA outer loop ([`DensityMmaConfig`], [`run_density_mma`],
//!    [`run_custom_mma_loop`]):** executes the standard filtered projection chain
//!    $$\tilde{\boldsymbol{\rho}} = \mathbf{H}\mathbf{x}, \qquad
//!      \bar{\boldsymbol{\rho}} = \frac{\tanh(\beta\eta) + \tanh(\beta(\tilde{\boldsymbol{\rho}}-\eta))}
//!      {\tanh(\beta\eta) + \tanh(\beta(1-\eta))},$$
//!    exact reverse-mode pullback
//!    $$\frac{\partial J}{\partial \mathbf{x}} = \mathbf{H}^\top\!\left(
//!      \frac{\partial J}{\partial \bar{\boldsymbol{\rho}}} \odot
//!      \frac{d\bar{\boldsymbol{\rho}}}{d\tilde{\boldsymbol{\rho}}}\right),$$
//!    geometric $\beta$-continuation, MMA / conservative GCMMA updates, optional feasible
//!    backtracking, cancellation, progress reporting, and convergence checks.

use std::fmt;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, Ordering};

use faer::MatMut;
use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
use faer::sparse::{SparseColMat, SparseColMatRef, SymbolicSparseColMatRef, Triplet};
use faer::traits::{ComplexField, math_utils::is_finite};

use crate::fe::{ElemShape, Mesh, tet_volume};
use crate::topopt::mma::{
    BetaSchedule, DensityFilter, HeavisideProjection, MmaConfig, MmaSolver,
};

// =================================================================================================
// 1. Tetrahedral Mesh Validation
// =================================================================================================

/// Counts tetrahedral elements with non-positive or non-finite signed volume (`tet_volume <= 0`)
/// in a `Tet4` or `Tet10` mesh.
///
/// Returns `0` for non-tetrahedral element shapes (`Tri3`, `Quad4`, `Hex8`, `Wedge6`, etc.).
pub(crate) fn count_inverted_tets(mesh: &Mesh) -> usize {
    if !matches!(mesh.shape, ElemShape::Tet4 | ElemShape::Tet10) {
        return 0;
    }
    mesh.elems
        .iter()
        .filter(|el| {
            if el.len() < 4 {
                return true;
            }
            let vol = tet_volume(
                mesh.nodes[el[0] as usize],
                mesh.nodes[el[1] as usize],
                mesh.nodes[el[2] as usize],
                mesh.nodes[el[3] as usize],
            );
            !vol.is_finite() || vol <= 0.0
        })
        .count()
}

// =================================================================================================
// 2. Generic Sparse LU Symbolic Cache & Zero-Allocation Solvers (`f64` and `C64`)
// =================================================================================================

/// Cached `faer` sparse LU symbolic factorization (`SymbolicLu<usize>`) reusable across Newton
/// iterations, frequency sweeps, and topology optimization steps on a fixed `(n, epoch, nnz)`
/// sparsity pattern for both real (`f64`) and complex (`C64`) matrices.
pub struct LuCache<T> {
    cached: Option<(usize, u64, usize, SymbolicLu<usize>)>,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for LuCache<T> {
    fn clone(&self) -> Self {
        Self {
            cached: self.cached.clone(),
            _marker: PhantomData,
        }
    }
}

impl<T> Default for LuCache<T> {
    fn default() -> Self {
        Self {
            cached: None,
            _marker: PhantomData,
        }
    }
}

impl<T> fmt::Debug for LuCache<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LuCache")
            .field("cached", &self.dims())
            .finish()
    }
}

impl<T> LuCache<T> {
    /// Creates an empty symbolic LU cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Discards the cached symbolic factorization.
    pub fn invalidate(&mut self) {
        self.cached = None;
    }

    /// Returns cached `(n, epoch, nnz)` metadata when populated.
    pub fn dims(&self) -> Option<(usize, u64, usize)> {
        self.cached.as_ref().map(|(n, ep, nnz, _)| (*n, *ep, *nnz))
    }

    /// Returns a cloned [`SymbolicLu`] matching `(n, epoch, nnz)`, recomputing it only when the
    /// pattern dimensions or epoch changed.
    pub fn get_or_build_symbolic(
        &mut self,
        n: usize,
        epoch: u64,
        sym_csc: SymbolicSparseColMatRef<'_, usize>,
    ) -> Result<SymbolicLu<usize>, String> {
        let nnz = sym_csc.compute_nnz();
        let reuse = matches!(
            &self.cached,
            Some((cn, cep, cnnz, _)) if *cn == n && *cep == epoch && *cnnz == nnz
        );
        if !reuse {
            let sym = SymbolicLu::try_new(sym_csc)
                .map_err(|e| format!("sparse symbolic LU failed: {e:?}"))?;
            self.cached = Some((n, epoch, nnz, sym));
        }
        Ok(self
            .cached
            .as_ref()
            .expect("cached symbolic LU")
            .3
            .clone())
    }
}

impl<T: ComplexField> LuCache<T> {
    /// Numerically factors a CSC matrix view using the cached symbolic pattern when `(n, epoch,
    /// nnz)` matches, falling back to a fresh symbolic factorization on structural mismatch.
    pub fn factor_ref(
        &mut self,
        n: usize,
        epoch: u64,
        mat: SparseColMatRef<'_, usize, T>,
    ) -> Result<Lu<usize, T>, String> {
        let sym_csc = mat.symbolic();
        let nnz = sym_csc.compute_nnz();
        let sym = self.get_or_build_symbolic(n, epoch, sym_csc)?;
        match Lu::try_new_with_symbolic(sym, mat) {
            Ok(lu) => Ok(lu),
            Err(_) => {
                let sym2 = SymbolicLu::try_new(sym_csc)
                    .map_err(|e| format!("sparse symbolic LU retry failed: {e:?}"))?;
                let lu2 = Lu::try_new_with_symbolic(sym2.clone(), mat)
                    .map_err(|e| format!("sparse numeric LU failed (singular matrix?): {e:?}"))?;
                self.cached = Some((n, epoch, nnz, sym2));
                Ok(lu2)
            }
        }
    }

    /// Assembles a square `n x n` CSC matrix from triplets and computes its sparse LU
    /// factorization using the cached symbolic pattern when `(n, epoch, nnz)` matches.
    pub fn factor_triplets(
        &mut self,
        n: usize,
        epoch: u64,
        triplets: &[Triplet<usize, usize, T>],
    ) -> Result<Lu<usize, T>, String> {
        let mat = SparseColMat::<usize, T>::try_new_from_triplets(n, n, triplets)
            .map_err(|e| format!("sparse matrix assembly failed: {e:?}"))?;
        self.factor_ref(n, epoch, mat.as_ref())
    }
}

/// Factors a CSC matrix against a pre-built symbolic LU pattern, retrying with a freshly computed
/// symbolic factorization if the cached ordering fails.
pub(crate) fn factor_lu_with_symbolic<T: ComplexField>(
    sym_csc: SymbolicSparseColMatRef<'_, usize>,
    vals: &[T],
    sym_lu: &SymbolicLu<usize>,
) -> Result<Lu<usize, T>, String> {
    let mat = SparseColMatRef::new(sym_csc, vals);
    match Lu::try_new_with_symbolic(sym_lu.clone(), mat) {
        Ok(lu) => Ok(lu),
        Err(_) => {
            let sym2 = SymbolicLu::try_new(sym_csc)
                .map_err(|e| format!("sparse symbolic LU retry failed: {e:?}"))?;
            Lu::try_new_with_symbolic(sym2, mat)
                .map_err(|e| format!("sparse numeric LU failed: {e:?}"))
        }
    }
}

/// Solves a single right-hand-side vector `A x = rhs` (`transpose == false`) or unconjugated
/// transpose `A^T x = rhs` (`transpose == true`) in-place over `rhs.to_vec()` via
/// `MatMut::from_column_major_slice_mut`, avoiding intermediate `faer::Mat` allocations.
///
/// Rejects any non-finite solution entry (`NaN` or `±inf` in real or imaginary parts) with
/// `err_msg`.
pub(crate) fn lu_solve_col<T: ComplexField + Copy>(
    lu: &Lu<usize, T>,
    rhs: &[T],
    transpose: bool,
    err_msg: &str,
) -> Result<Vec<T>, String> {
    let n = rhs.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut x = rhs.to_vec();
    let view = MatMut::from_column_major_slice_mut(&mut x, n, 1);
    if transpose {
        Solve::solve_transpose_in_place(lu, view);
    } else {
        Solve::solve_in_place(lu, view);
    }
    if x.iter().any(|v| !is_finite(v)) {
        return Err(err_msg.into());
    }
    Ok(x)
}

/// Solves multiple right-hand-side columns `A X = B` (`transpose == false`) or unconjugated
/// transpose `A^T X = B` (`transpose == true`) in a single contiguous column-major buffer via
/// `MatMut::from_column_major_slice_mut`.
///
/// Rejects any non-finite solution entry with `err_msg`.
pub(crate) fn lu_solve_multi_cols<T: ComplexField + Copy>(
    lu: &Lu<usize, T>,
    cols: &[&[T]],
    transpose: bool,
    err_msg: &str,
) -> Result<Vec<Vec<T>>, String> {
    if cols.is_empty() {
        return Ok(Vec::new());
    }
    let n = cols[0].len();
    if n == 0 {
        return Ok(vec![Vec::new(); cols.len()]);
    }
    let ncols = cols.len();
    let mut buf = Vec::with_capacity(n * ncols);
    for col in cols {
        if col.len() != n {
            return Err(format!(
                "sparse LU multi-RHS column length {} != expected {n}",
                col.len()
            ));
        }
        buf.extend_from_slice(col);
    }
    let view = MatMut::from_column_major_slice_mut(&mut buf, n, ncols);
    if transpose {
        Solve::solve_transpose_in_place(lu, view);
    } else {
        Solve::solve_in_place(lu, view);
    }
    let mut out = Vec::with_capacity(ncols);
    for c in 0..ncols {
        let slice = &buf[c * n..(c + 1) * n];
        if slice.iter().any(|v| !is_finite(v)) {
            return Err(err_msg.into());
        }
        out.push(slice.to_vec());
    }
    Ok(out)
}

// =================================================================================================
// 3. Shared Continuum Density MMA / GCMMA Outer Driver
// =================================================================================================

/// Configuration for [`run_density_mma`].
#[derive(Clone, Debug)]
pub struct DensityMmaConfig {
    /// Maximum outer MMA / GCMMA iterations (`>= 1`).
    pub max_iter: usize,
    /// Number of inequality constraints (`m >= 0`, each `g_k <= 0` feasible).
    pub n_constraints: usize,
    /// Per-iteration box move limit on design variables `x in [0, 1]`.
    pub move_limit: f64,
    /// Convergence tolerance on `max_i |x_new[i] - x[i]|`.
    pub tol_change: f64,
    /// Feasibility tolerance on `max_k g_k <= feas_tol`.
    pub feas_tol: f64,
    /// Earliest 0-based iteration index at which early convergence exit is permitted.
    pub min_iter: usize,
    /// Use conservative GCMMA inner loop (`MmaSolver::step_gcmma`, requires `post_step_eval`).
    pub conservative_gcmma: bool,
    /// Optional geometric Heaviside `beta`-continuation schedule. `None` passes filtered density
    /// directly (`rho_bar = x_tilde`).
    pub beta_schedule: Option<BetaSchedule>,
    /// Heaviside projection threshold `eta in [0, 1]` (used when `beta_schedule` is `Some`).
    pub eta: f64,
    /// Reset MMA asymptotes and best-iterate tracking whenever `beta_schedule.is_update_iter(iter)`
    /// fires.
    pub reset_on_beta_jump: bool,
    /// When `true`, evaluate the post-step candidate every iteration (supporting GCMMA,
    /// backtracking line search, post-step `history`, and best-feasible iterate tracking).
    /// When `false`, perform one physics evaluation per iteration before `mma.step`, recording the
    /// pre-step objective and returning the last evaluated `(x_tilde, rho_bar)`.
    pub post_step_eval: bool,
    /// Maximum backtracking halvings when `post_step_eval && !conservative_gcmma` and a feasible
    /// step increases the objective (`0` disables backtracking).
    pub backtrack_max_halvings: usize,
    /// Optional status label emitted to the progress callback each iteration.
    pub progress_label: Option<String>,
}

impl DensityMmaConfig {
    /// Direct single-evaluation-per-iteration MMA configuration (no post-step re-evaluation).
    pub fn direct(max_iter: usize, n_constraints: usize, move_limit: f64) -> Self {
        Self {
            max_iter,
            n_constraints,
            move_limit,
            tol_change: 1e-3,
            feas_tol: 1e-3,
            min_iter: 11,
            conservative_gcmma: false,
            beta_schedule: None,
            eta: 0.5,
            reset_on_beta_jump: false,
            post_step_eval: false,
            backtrack_max_halvings: 0,
            progress_label: None,
        }
    }
}

/// Output returned by the physics evaluation closure inside [`run_density_mma`].
#[derive(Clone, Debug)]
pub struct DensityMmaEval {
    /// Objective value minimized by MMA (may be normalized/scaled).
    pub mma_obj: f64,
    /// Physical objective recorded in [`DensityMmaOutcome::history`].
    pub record_obj: f64,
    /// Objective gradient wrt physical density `rho_bar` (empty when `need_grad == false`).
    pub grad_rho_bar: Vec<f64>,
    /// Inequality constraint values `g_k <= 0` (length `config.n_constraints`).
    pub constraints: Vec<f64>,
    /// Constraint gradients `dg_k / d(rho_bar)` (length `config.n_constraints` when
    /// `need_grad == true`, empty otherwise).
    pub constraint_grads_rho_bar: Vec<Vec<f64>>,
}

/// Output returned by [`run_density_mma`].
#[derive(Clone, Debug)]
pub struct DensityMmaOutcome {
    /// Final (or best feasible in `post_step_eval` mode) design vector `x in [0, 1]^n`.
    pub x: Vec<f64>,
    /// Filtered density `x_tilde` matching `rho_bar`.
    pub x_tilde: Vec<f64>,
    /// Physical density `rho_bar`.
    pub rho_bar: Vec<f64>,
    /// Objective history (one entry per completed outer iteration).
    pub history: Vec<f64>,
    /// `true` if early convergence criteria were satisfied before `max_iter`.
    pub converged: bool,
    /// Number of completed outer iterations (`history.len()`).
    pub iterations: usize,
}

#[inline]
fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(u, v)| (u - v).abs())
        .fold(0.0_f64, f64::max)
}

/// Runs a filtered continuum density-field MMA / GCMMA optimization loop with optional Heaviside
/// $\beta$-continuation, stage resets, feasible backtracking, cancellation, and progress reporting.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_density_mma<F, R, C>(
    cfg: &DensityMmaConfig,
    filter: &DensityFilter,
    x0: &[f64],
    cancel: Option<&AtomicBool>,
    progress: Option<&dyn Fn(f64, &str)>,
    stage_reset: R,
    can_converge: C,
    mut eval_fn: F,
) -> Result<DensityMmaOutcome, String>
where
    F: FnMut(usize, &[f64], bool) -> Result<DensityMmaEval, String>,
    R: Fn(usize) -> bool,
    C: Fn(usize) -> bool,
{
    if cfg.max_iter == 0 {
        return Err("DensityMmaConfig::max_iter must be >= 1".into());
    }
    let n_design = filter.n_elems();
    if x0.len() != n_design {
        return Err(format!(
            "initial density length {} != filter element count {n_design}",
            x0.len()
        ));
    }

    let mut x: Vec<f64> = x0.iter().map(|v| v.clamp(0.0, 1.0)).collect();
    let mut mma_cfg = MmaConfig::new(n_design, cfg.n_constraints);
    mma_cfg.move_limit = cfg.move_limit;
    mma_cfg.conservative = cfg.conservative_gcmma;
    let mut mma = MmaSolver::new(mma_cfg)?;

    let mut history = Vec::with_capacity(cfg.max_iter);
    let mut converged = false;
    let mut last_x_tilde = if cfg.post_step_eval {
        filter.forward(&x)
    } else {
        Vec::new()
    };
    let mut last_rho_bar = if cfg.post_step_eval {
        x.clone()
    } else {
        Vec::new()
    };
    let mut best_feas: Option<(f64, Vec<f64>, Vec<f64>, Vec<f64>)> = None;
    let mut best_infeas: Option<(f64, f64, Vec<f64>, Vec<f64>, Vec<f64>)> = None;

    for iter in 0..cfg.max_iter {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(crate::run::STOPPED.into());
        }
        if let (Some(cb), Some(label)) = (progress, cfg.progress_label.as_deref()) {
            cb(iter as f64 / cfg.max_iter as f64, label);
        }

        let beta_jump = cfg.reset_on_beta_jump
            && cfg.beta_schedule.is_some_and(|bs| bs.is_update_iter(iter));
        let ext_reset = stage_reset(iter);
        if beta_jump || ext_reset {
            mma.reset_asymptotes();
            best_feas = None;
            best_infeas = None;
        }

        let proj = match cfg.beta_schedule {
            Some(bs) => Some(HeavisideProjection::new(bs.beta_at(iter), cfg.eta)?),
            None => None,
        };

        let x_tilde = filter.forward(&x);
        let (rho_bar, drho_dtilde) = match proj {
            Some(p) => {
                let (rb, drb) = p.forward_with_grad(&x_tilde);
                (rb, Some(drb))
            }
            None => (x_tilde.clone(), None),
        };

        let ev = eval_fn(iter, &rho_bar, true)?;
        let pullback = |grad_rb: &[f64]| -> Vec<f64> {
            match &drho_dtilde {
                Some(drb) => {
                    let grad_tilde: Vec<f64> =
                        grad_rb.iter().zip(drb).map(|(g, d)| g * d).collect();
                    filter.backward(&grad_tilde)
                }
                None => filter.backward(grad_rb),
            }
        };
        let grad_x = pullback(&ev.grad_rho_bar);
        let g_grads: Vec<Vec<f64>> = ev
            .constraint_grads_rho_bar
            .iter()
            .map(|dg| pullback(dg))
            .collect();

        if !cfg.post_step_eval {
            history.push(ev.record_obj);
            last_x_tilde = x_tilde;
            last_rho_bar = rho_bar;

            let x_new = mma.step(&x, ev.mma_obj, &grad_x, &ev.constraints, &g_grads)?;
            let dx_max = max_abs_diff(&x_new, &x);
            let max_viol = ev
                .constraints
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            let feas = max_viol <= cfg.feas_tol;
            x = x_new;

            if iter >= cfg.min_iter
                && can_converge(iter)
                && !beta_jump
                && !ext_reset
                && dx_max <= cfg.tol_change
                && feas
            {
                converged = true;
                break;
            }
            continue;
        }

        let eval_candidate = |xc: &[f64],
                              eval_fn: &mut F|
         -> Result<(Vec<f64>, Vec<f64>, DensityMmaEval), String> {
            let xt = filter.forward(xc);
            let rb = match proj {
                Some(p) => p.forward(&xt),
                None => xt.clone(),
            };
            let ev_c = eval_fn(iter, &rb, false)?;
            Ok((xt, rb, ev_c))
        };

        let (x_new, obj_new, rec_new, xt_new, rb_new, g_new) = if cfg.conservative_gcmma {
            let mut last_eval: Option<(Vec<f64>, f64, f64, Vec<f64>, Vec<f64>, Vec<f64>)> = None;
            let xc_out =
                mma.step_gcmma(&x, ev.mma_obj, &grad_x, &ev.constraints, &g_grads, |xc| {
                    let (xt, rb, ev_c) = eval_candidate(xc, &mut eval_fn)?;
                    let o_c = ev_c.mma_obj;
                    let r_c = ev_c.record_obj;
                    let gc = ev_c.constraints;
                    last_eval = Some((xc.to_vec(), o_c, r_c, xt, rb, gc.clone()));
                    Ok((o_c, gc))
                })?;
            match last_eval {
                Some((xc, o_c, r_c, xt, rb, gc)) if xc == xc_out => {
                    (xc_out, o_c, r_c, xt, rb, gc)
                }
                _ => {
                    let (xt, rb, ev_c) = eval_candidate(&xc_out, &mut eval_fn)?;
                    (
                        xc_out,
                        ev_c.mma_obj,
                        ev_c.record_obj,
                        xt,
                        rb,
                        ev_c.constraints,
                    )
                }
            }
        } else {
            let mut xc_out = mma.step(&x, ev.mma_obj, &grad_x, &ev.constraints, &g_grads)?;
            let (mut xt, mut rb, ev_c) = eval_candidate(&xc_out, &mut eval_fn)?;
            let mut o_c = ev_c.mma_obj;
            let mut r_c = ev_c.record_obj;
            let mut gc = ev_c.constraints;
            let feas_cur = ev.constraints.iter().all(|&v| v <= cfg.feas_tol);
            let feas_cand = gc.iter().all(|&v| v <= cfg.feas_tol);
            if cfg.backtrack_max_halvings > 0
                && feas_cur
                && feas_cand
                && o_c > ev.mma_obj + 1e-6
                && !beta_jump
                && !ext_reset
            {
                let mut step = 0.5_f64;
                for _ in 0..cfg.backtrack_max_halvings {
                    let x_try: Vec<f64> = x
                        .iter()
                        .zip(&xc_out)
                        .map(|(&a, &b)| (a + step * (b - a)).clamp(0.0, 1.0))
                        .collect();
                    let (xt_try, rb_try, ev_try) = eval_candidate(&x_try, &mut eval_fn)?;
                    if ev_try.constraints.iter().all(|&v| v <= cfg.feas_tol)
                        && ev_try.mma_obj < o_c
                    {
                        xc_out = x_try;
                        xt = xt_try;
                        rb = rb_try;
                        o_c = ev_try.mma_obj;
                        r_c = ev_try.record_obj;
                        gc = ev_try.constraints;
                        if o_c <= ev.mma_obj + 1e-6 {
                            break;
                        }
                    }
                    step *= 0.5;
                }
            }
            (xc_out, o_c, r_c, xt, rb, gc)
        };

        history.push(rec_new);

        let max_viol = g_new.iter().copied().fold(0.0_f64, f64::max);
        if max_viol <= cfg.feas_tol {
            if best_feas.as_ref().is_none_or(|b| obj_new < b.0) {
                best_feas = Some((obj_new, x_new.clone(), xt_new.clone(), rb_new.clone()));
            }
        } else if best_infeas.as_ref().is_none_or(|b| {
            max_viol < b.0 - 1e-6 || ((max_viol - b.0).abs() <= 1e-6 && obj_new < b.1)
        }) {
            best_infeas = Some((
                max_viol,
                obj_new,
                x_new.clone(),
                xt_new.clone(),
                rb_new.clone(),
            ));
        }

        let dx_max = max_abs_diff(&x_new, &x);
        let feas = max_viol <= cfg.feas_tol;
        x = x_new;
        last_x_tilde = xt_new;
        last_rho_bar = rb_new;

        if iter >= cfg.min_iter
            && can_converge(iter)
            && !beta_jump
            && !ext_reset
            && dx_max <= cfg.tol_change
            && feas
        {
            converged = true;
            break;
        }
    }

    let (best_x, best_xt, best_rb) = if cfg.post_step_eval {
        if let Some((_, bx, bxt, brb)) = best_feas {
            (bx, bxt, brb)
        } else if let Some((_, _, bx, bxt, brb)) = best_infeas {
            (bx, bxt, brb)
        } else {
            (x, last_x_tilde, last_rho_bar)
        }
    } else {
        (x, last_x_tilde, last_rho_bar)
    };
    let iterations = history.len();
    Ok(DensityMmaOutcome {
        x: best_x,
        x_tilde: best_xt,
        rho_bar: best_rb,
        history,
        converged,
        iterations,
    })
}

/// Output of one custom-projection evaluation inside [`run_custom_mma_loop`], where the caller
/// computes gradients already pulled back to the design variable vector `x` (for specialized
/// chains such as Langelaar AM overhang filters or 3-field robust projections).
pub(crate) struct CustomMmaStep {
    /// Scaled objective passed to `MmaSolver::step`.
    pub mma_obj: f64,
    /// Unscaled objective recorded in `history`.
    pub record_obj: f64,
    /// Objective gradient wrt design vector `x`.
    pub grad_x: Vec<f64>,
    /// Inequality constraint values `g_k <= 0`.
    pub constraints: Vec<f64>,
    /// Constraint gradients `dg_k / dx`.
    pub constraint_grads_x: Vec<Vec<f64>>,
}

/// Runs a direct MMA loop for custom filter/projection chains (e.g. Langelaar AM overhang or
/// 3-field eroded/intermediate/dilated robust projections), sharing MMA initialization,
/// cancellation, progress reporting, and convergence checks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_custom_mma_loop<F>(
    x0: &[f64],
    max_iter: usize,
    n_constraints: usize,
    move_limit: f64,
    min_iter: usize,
    tol_change: f64,
    feas_tol: f64,
    cancel: Option<&AtomicBool>,
    progress: Option<&dyn Fn(f64, &str)>,
    progress_label: Option<&str>,
    mut eval_fn: F,
) -> Result<(Vec<f64>, Vec<f64>, bool), String>
where
    F: FnMut(usize, &[f64]) -> Result<CustomMmaStep, String>,
{
    if max_iter == 0 {
        return Err("run_custom_mma_loop: max_iter must be >= 1".into());
    }
    let mut x: Vec<f64> = x0.iter().map(|v| v.clamp(0.0, 1.0)).collect();
    let mut mma_cfg = MmaConfig::new(x.len(), n_constraints);
    mma_cfg.move_limit = move_limit;
    let mut mma = MmaSolver::new(mma_cfg)?;

    let mut history = Vec::with_capacity(max_iter);
    let mut converged = false;

    for iter in 0..max_iter {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(crate::run::STOPPED.into());
        }
        if let (Some(cb), Some(label)) = (progress, progress_label) {
            cb(iter as f64 / max_iter as f64, label);
        }

        let step = eval_fn(iter, &x)?;
        history.push(step.record_obj);

        let x_new = mma.step(
            &x,
            step.mma_obj,
            &step.grad_x,
            &step.constraints,
            &step.constraint_grads_x,
        )?;
        let chg = max_abs_diff(&x_new, &x);
        let max_viol = step.constraints.iter().copied().fold(0.0_f64, f64::max);
        x = x_new;

        if iter >= min_iter && chg <= tol_change && max_viol <= feas_tol {
            converged = true;
            break;
        }
    }

    Ok((x, history, converged))
}

// =================================================================================================
// 4. Unit Tests
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pde::sparse::C64;
    use crate::topopt::mma::ConeFilter;

    #[test]
    fn lu_solve_f64_forward_transpose_and_multi_cols() {
        // Non-symmetric 3x3 sparse system:
        // A = [[4, -1, 0], [2, 5, -1], [0, 3, 6]]
        let trips = vec![
            Triplet::new(0, 0, 4.0_f64),
            Triplet::new(0, 1, -1.0),
            Triplet::new(1, 0, 2.0),
            Triplet::new(1, 1, 5.0),
            Triplet::new(1, 2, -1.0),
            Triplet::new(2, 1, 3.0),
            Triplet::new(2, 2, 6.0),
        ];
        let x_true = [1.5_f64, -2.0, 0.75];
        let rhs = [
            4.0 * x_true[0] - 1.0 * x_true[1],
            2.0 * x_true[0] + 5.0 * x_true[1] - 1.0 * x_true[2],
            3.0 * x_true[1] + 6.0 * x_true[2],
        ];
        let y_true = [-0.5_f64, 1.25, 2.5];
        // A^T y_true:
        let rhs_t = [
            4.0 * y_true[0] + 2.0 * y_true[1],
            -1.0 * y_true[0] + 5.0 * y_true[1] + 3.0 * y_true[2],
            -1.0 * y_true[1] + 6.0 * y_true[2],
        ];

        let mut cache = LuCache::<f64>::new();
        let lu = cache.factor_triplets(3, 1, &trips).expect("f64 LU");
        assert_eq!(cache.dims(), Some((3, 1, 7)));

        let sol = lu_solve_col(&lu, &rhs, false, "non-finite").expect("forward solve");
        for i in 0..3 {
            assert!(
                (sol[i] - x_true[i]).abs() < 1e-12,
                "f64 forward mismatch at {i}: {} vs {}",
                sol[i],
                x_true[i]
            );
        }

        let sol_t = lu_solve_col(&lu, &rhs_t, true, "non-finite").expect("transpose solve");
        for i in 0..3 {
            assert!(
                (sol_t[i] - y_true[i]).abs() < 1e-12,
                "f64 transpose mismatch at {i}: {} vs {}",
                sol_t[i],
                y_true[i]
            );
        }

        // Multi-RHS solve reusing cached symbolic pattern
        let lu2 = cache.factor_triplets(3, 1, &trips).expect("cached f64 LU");
        let rhs2 = [rhs[0] * 2.0, rhs[1] * 2.0, rhs[2] * 2.0];
        let multi = lu_solve_multi_cols(&lu2, &[&rhs, &rhs2], false, "non-finite")
            .expect("multi-RHS solve");
        assert_eq!(multi.len(), 2);
        for i in 0..3 {
            assert!((multi[0][i] - x_true[i]).abs() < 1e-12);
            assert!((multi[1][i] - 2.0 * x_true[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn lu_solve_c64_forward_transpose_and_multi_cols() {
        // Non-Hermitian complex 3x3 system to verify unconjugated A^T (Wirtinger adjoint)
        let a00 = C64::new(3.0, 1.5);
        let a01 = C64::new(-0.5, 0.75);
        let a10 = C64::new(1.0, -0.25);
        let a11 = C64::new(4.0, -2.0);
        let a12 = C64::new(0.25, 1.0);
        let a21 = C64::new(-1.5, 0.5);
        let a22 = C64::new(2.5, 3.0);
        let trips = vec![
            Triplet::new(0, 0, a00),
            Triplet::new(0, 1, a01),
            Triplet::new(1, 0, a10),
            Triplet::new(1, 1, a11),
            Triplet::new(1, 2, a12),
            Triplet::new(2, 1, a21),
            Triplet::new(2, 2, a22),
        ];

        let u_true = [
            C64::new(1.0, -0.5),
            C64::new(-0.25, 2.0),
            C64::new(0.75, 0.5),
        ];
        let rhs = [
            a00 * u_true[0] + a01 * u_true[1],
            a10 * u_true[0] + a11 * u_true[1] + a12 * u_true[2],
            a21 * u_true[1] + a22 * u_true[2],
        ];
        let lam_true = [
            C64::new(0.5, 1.25),
            C64::new(-1.0, -0.5),
            C64::new(2.0, -1.5),
        ];
        // Unconjugated transpose A^T * lam_true:
        let rhs_t = [
            a00 * lam_true[0] + a10 * lam_true[1],
            a01 * lam_true[0] + a11 * lam_true[1] + a21 * lam_true[2],
            a12 * lam_true[1] + a22 * lam_true[2],
        ];

        let mut cache = LuCache::<C64>::new();
        let lu = cache.factor_triplets(3, 7, &trips).expect("C64 LU");
        let u = lu_solve_col(&lu, &rhs, false, "non-finite complex").expect("C64 forward");
        for i in 0..3 {
            assert!(
                (u[i] - u_true[i]).norm() < 1e-12,
                "C64 forward mismatch at {i}: {} vs {}",
                u[i],
                u_true[i]
            );
        }

        let lam_cols = lu_solve_multi_cols(&lu, &[&rhs_t], true, "non-finite complex")
            .expect("C64 transpose");
        for i in 0..3 {
            assert!(
                (lam_cols[0][i] - lam_true[i]).norm() < 1e-12,
                "C64 transpose mismatch at {i}: {} vs {}",
                lam_cols[0][i],
                lam_true[i]
            );
        }

        // Also verify factor_lu_with_symbolic round-trip on CSC parts
        let csc = SparseColMat::<usize, C64>::try_new_from_triplets(3, 3, &trips)
            .expect("CSC assembly");
        let sym_lu = cache
            .get_or_build_symbolic(3, 7, csc.symbolic())
            .expect("symbolic LU");
        let lu_sym = factor_lu_with_symbolic(csc.symbolic(), csc.val(), &sym_lu)
            .expect("factor_lu_with_symbolic");
        let u2 = lu_solve_col(&lu_sym, &rhs, false, "non-finite").expect("re-factored solve");
        for i in 0..3 {
            assert!((u2[i] - u_true[i]).norm() < 1e-12);
        }
    }

    #[test]
    fn count_inverted_tets_handles_tet4_tri3_and_hex8() {
        let tri_mesh = Mesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            elems: vec![vec![0, 1, 2], vec![1, 3, 2]],
            shape: ElemShape::Tri3,
            ..Mesh::default()
        };
        assert_eq!(count_inverted_tets(&tri_mesh), 0);

        let hex_mesh = Mesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0],
            ],
            elems: vec![vec![0, 1, 2, 3, 4, 5, 6, 7]],
            shape: ElemShape::Hex8,
            ..Mesh::default()
        };
        assert_eq!(count_inverted_tets(&hex_mesh), 0);

        let tet_mesh = Mesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            elems: vec![
                vec![0, 1, 2, 3], // +1/6 (valid)
                vec![0, 2, 1, 3], // -1/6 (inverted)
                vec![0, 1, 2],    // malformed (< 4 vertices)
            ],
            shape: ElemShape::Tet4,
            ..Mesh::default()
        };
        assert_eq!(count_inverted_tets(&tet_mesh), 2);
    }

    #[test]
    fn run_density_mma_convex_1d_and_2d_analytic() {
        // 1D strictly convex quadratic:
        //   min_{x in [0,1]^4} 0.5 * sum_i (x_i - t_i)^2
        //   s.t. (1/4) sum_i x_i <= 0.45
        // Unconstrained target t = [0.9, 0.8, 0.4, 0.3] has mean 0.60 > 0.45.
        // KKT optimal solution shifts by lambda = 0.15: x* = [0.75, 0.65, 0.25, 0.15] (mean 0.45).
        let target = [0.9_f64, 0.8, 0.4, 0.3];
        let v_max = 0.45;
        let x_star = [0.75_f64, 0.65, 0.25, 0.15];
        let n = target.len();
        let inv_n = 1.0 / n as f64;
        let filter = DensityFilter::Identity { n_elems: n };

        let mut cfg = DensityMmaConfig {
            max_iter: 60,
            n_constraints: 1,
            move_limit: 0.2,
            tol_change: 1e-5,
            feas_tol: 1e-4,
            min_iter: 5,
            conservative_gcmma: true,
            beta_schedule: None,
            eta: 0.5,
            reset_on_beta_jump: false,
            post_step_eval: true,
            backtrack_max_halvings: 0,
            progress_label: None,
        };
        let x0 = vec![0.45; n];
        let out = run_density_mma(
            &cfg,
            &filter,
            &x0,
            None,
            None,
            |_| false,
            |_| true,
            |_it, rho, need_grad| {
                let obj = 0.5
                    * rho
                        .iter()
                        .zip(&target)
                        .map(|(&r, &t)| (r - t) * (r - t))
                        .sum::<f64>();
                let vf = rho.iter().sum::<f64>() * inv_n;
                let g = vec![vf - v_max];
                let grad_rho_bar = if need_grad {
                    rho.iter().zip(&target).map(|(&r, &t)| r - t).collect()
                } else {
                    Vec::new()
                };
                let constraint_grads_rho_bar = if need_grad {
                    vec![vec![inv_n; n]]
                } else {
                    Vec::new()
                };
                Ok(DensityMmaEval {
                    mma_obj: obj,
                    record_obj: obj,
                    grad_rho_bar,
                    constraints: g,
                    constraint_grads_rho_bar,
                })
            },
        )
        .expect("1D convex GCMMA");

        assert!(out.history.len() >= 2);
        // Monotone descent under conservative GCMMA from feasible x0
        for w in out.history.windows(2) {
            assert!(
                w[1] <= w[0] + 1e-7,
                "GCMMA history increased: {} -> {}",
                w[0],
                w[1]
            );
        }
        let vf_final = out.rho_bar.iter().sum::<f64>() * inv_n;
        assert!(
            vf_final <= v_max + 1e-3,
            "volume constraint violated: {vf_final} > {v_max}"
        );
        for i in 0..n {
            assert!(
                (out.rho_bar[i] - x_star[i]).abs() < 2e-2,
                "1D KKT mismatch at {i}: {} vs {}",
                out.rho_bar[i],
                x_star[i]
            );
        }

        // 2D filtered + Heaviside continuation direct-mode test on a 4x3 grid
        let (nx, ny) = (4usize, 3usize);
        let n2 = nx * ny;
        let mut centroids = Vec::with_capacity(n2);
        for ix in 0..nx {
            for iy in 0..ny {
                centroids.push([ix as f64 + 0.5, iy as f64 + 0.5, 0.0]);
            }
        }
        let vols = vec![1.0; n2];
        let cone = ConeFilter::new(&centroids, &vols, 1.5).expect("2D cone filter");
        let filter2 = DensityFilter::Cone(cone);
        cfg = DensityMmaConfig::direct(30, 1, 0.2);
        cfg.beta_schedule = Some(BetaSchedule {
            beta_init: 1.0,
            beta_max: 4.0,
            factor: 2.0,
            step_iters: 10,
            start_iter: 10,
        });
        let inv_n2 = 1.0 / n2 as f64;
        // Linear reward favoring left columns (lower ix) subject to volume <= 0.5
        let weights: Vec<f64> = (0..n2).map(|k| -1.0 / (1.0 + (k / ny) as f64)).collect();
        let out2 = run_density_mma(
            &cfg,
            &filter2,
            &vec![0.5; n2],
            None,
            None,
            |_| false,
            |_| true,
            |_it, rho, need_grad| {
                let obj: f64 = rho.iter().zip(&weights).map(|(r, w)| r * w).sum();
                let vf = rho.iter().sum::<f64>() * inv_n2;
                Ok(DensityMmaEval {
                    mma_obj: obj,
                    record_obj: obj,
                    grad_rho_bar: if need_grad {
                        weights.clone()
                    } else {
                        Vec::new()
                    },
                    constraints: vec![vf - 0.5],
                    constraint_grads_rho_bar: if need_grad {
                        vec![vec![inv_n2; n2]]
                    } else {
                        Vec::new()
                    },
                })
            },
        )
        .expect("2D filtered Heaviside MMA");

        assert!(
            out2.history.last().copied().unwrap() < out2.history[0],
            "2D objective failed to descend: {} -> {}",
            out2.history[0],
            out2.history.last().copied().unwrap()
        );
        let vf2 = out2.rho_bar.iter().sum::<f64>() * inv_n2;
        assert!(vf2 <= 0.5 + 1e-2, "2D volume fraction exceeded bound: {vf2}");
    }
}

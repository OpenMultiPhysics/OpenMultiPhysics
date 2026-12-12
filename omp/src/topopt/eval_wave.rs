//! Frequency-domain complex wave topology optimization with exact Wirtinger discrete adjoints
//! (`omp::topopt::eval_wave`).
//!
//! Uses the $e^{+j\omega t}$ time-harmonic phasor convention throughout and provides:
//!
//! 1. **Complex Wirtinger Discrete Adjoint Core ([`SparseComplexCache`]):**
//!    Solves $\mathbf{A}(\bar{\rho})\mathbf{u} = \mathbf{b}$ and the unconjugated transpose system
//!    $\mathbf{A}^T\boldsymbol{\lambda} = (\partial J / \partial \mathbf{u})^T$ on a single
//!    `faer` sparse LU factorization (`Lu<usize, C64>`) with symbolic pattern caching
//!    (`SymbolicLu<usize>`) across frequencies and MMA iterations:
//!    $$\frac{dJ}{d\bar{\rho}_e} = \frac{\partial J}{\partial \bar{\rho}_e}
//!      - 2\,\operatorname{Re}\!\left(\boldsymbol{\lambda}_e^T
//!        \frac{\partial \mathbf{A}_e}{\partial \bar{\rho}_e}\mathbf{u}_e\right).$$
//! 2. **2D RF / Photonics Waveguides ([`RfTopOptProblem`], [`solve_rf_topopt`]):**
//!    Builds directly on the Q4 Helmholtz + Uniaxial PML (UPML) + discrete Total-Field /
//!    Scattered-Field (TF/SF) wave-port formulation of [`crate::pde::rf`], supporting `TE` ($E_z$)
//!    and `TM` ($H_z$) polarizations, multi-frequency weighted-sum / LogSumExp minimax sweeps,
//!    band-pass / band-stop filters, mode converters ($m_{\text{in}} \to m_{\text{out}}$), and
//!    4-sided UPML dielectric waveguide bends via [`MaterialLaw::ComplexDielectric`].
//! 3. **2D Acoustic Ducts, Mufflers & Sound Barriers ([`AcousticTopOptProblem`], [`solve_acoustic_topopt`]):**
//!    Solves $\nabla\cdot(\rho_{\text{eff}}^{-1}(\bar{\rho})\nabla p) + \omega^2\kappa_{\text{eff}}^{-1}(\bar{\rho})p = 0$
//!    with UPML absorbing ports/boundaries, rigid walls ($\partial p/\partial n = 0$), and
//!    RAMP/SIMP inverse-density and inverse-bulk-modulus interpolation (Dühring, Jensen & Sigmund
//!    2008) to maximize Transmission Loss $\text{TL}(f) = -10\log_{10}|T(f)|^2$ or minimize
//!    listener-zone mean squared pressure $\frac{1}{|\Omega_z|}\int_{\Omega_z}|p|^2\,dA$.
//! 4. **Mode A/B Implicit `TopOptPhysics` Adapters ([`RfWaveguideImplicitPhysics`],
//!    [`AcousticMufflerImplicitPhysics`]):**
//!    Connects differentiable 2D implicit SDF primitives (circles, capsules via [`sd_capsule_dual`]
//!    and [`smin_cubic`], and tensor-product cubic B-spline level-sets via [`cubic_bspline_weights`])
//!    to the complex Wirtinger discrete adjoint engine with exact analytical sensitivities.
//!
//! # References
//!
//! * D. H. Brandwood, "A complex gradient operator and its application in adaptive array theory",
//!   *IEE Proc. F* 130(1):11–16, 1983.
//! * S. D. Gedney, "An anisotropic perfectly matched layer-absorbing medium for the truncation of
//!   FDTD lattices", *IEEE Trans. Antennas Propag.* 44(12):1630–1639, 1996.
//! * J.-M. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley, 2014, Ch. 8–9.
//! * J. S. Jensen, O. Sigmund, "Topology optimization for nano-photonics",
//!   *Laser Photonics Rev.* 5(2):308–321, 2011.
//! * M. B. Dühring, J. S. Jensen, O. Sigmund, "Acoustic design by topology optimization",
//!   *J. Sound Vib.* 317(3–5):557–575, 2008.
//! * K. Svanberg, "The method of moving asymptotes" / "GCMMA", *IJNME* 24:359–373, 1987;
//!   *SIAM J. Optim.* 12(2):555–573, 2002.

use std::any::Any;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
use faer::sparse::{
    SparseColMat, SparseColMatRef, SymbolicSparseColMat, SymbolicSparseColMatRef, Triplet,
};
use faer::{Mat, Side};
use rayon::prelude::*;

use crate::fe::{ElemShape, Mesh};
use crate::geom::export_implicit::extract_contours_2d;
use crate::geom::implicit::{Implicit2D, cubic_bspline_weights, sd_capsule_dual, smin_cubic};
use crate::opt::ad::Dual64;
use crate::pde::rf::{C0, EPS0, Polarization, WR90_WIDTH_M};
use crate::pde::sparse::C64;
use crate::topopt::mma::{
    BetaSchedule, ConeFilter, DensityFilter, HeavisideProjection, MaterialLaw, MmaConfig,
    MmaSolver, UnstructuredHelmholtzFilter,
};
use crate::topopt::{
    ContourPoly, ConstraintMargin, EvalStageSpec, StageOutcome, TopOptPhysics, TopologySnapshot,
};

// ============================================================================
// 1. Complex Wirtinger Discrete Adjoint Solver & Symbolic Sparse Cache
// ============================================================================

/// Cached `faer` complex sparse LU symbolic factorization (`SymbolicLu`) reused across frequency
/// sweeps and topology optimization iterations on a fixed sparsity pattern.
#[derive(Clone, Default)]
pub struct SparseComplexCache {
    cached: Option<(usize, u64, usize, SymbolicLu<usize>)>,
}

impl fmt::Debug for SparseComplexCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let dims = self.cached.as_ref().map(|(n, ep, nnz, _)| (*n, *ep, *nnz));
        f.debug_struct("SparseComplexCache").field("cached", &dims).finish()
    }
}

impl SparseComplexCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn invalidate(&mut self) {
        self.cached = None;
    }

    /// Assembles `SparseColMat<usize, C64>` and computes numeric LU using the cached symbolic
    /// pattern when `(n, epoch, nnz)` matches.
    pub fn factor(
        &mut self,
        n: usize,
        epoch: u64,
        triplets: &[(usize, usize, C64)],
    ) -> Result<Lu<usize, C64>, String> {
        let t: Vec<Triplet<usize, usize, C64>> =
            triplets.iter().map(|&(i, j, v)| Triplet::new(i, j, v)).collect();
        let a = SparseColMat::<usize, C64>::try_new_from_triplets(n, n, &t)
            .map_err(|e| format!("complex sparse matrix assembly failed: {e:?}"))?;
        let nnz = a.compute_nnz();
        let reuse = matches!(
            &self.cached,
            Some((cn, cep, cnnz, _)) if *cn == n && *cep == epoch && *cnnz == nnz
        );
        if !reuse {
            let sym = SymbolicLu::try_new(a.symbolic())
                .map_err(|e| format!("complex symbolic LU failed: {e:?}"))?;
            self.cached = Some((n, epoch, nnz, sym));
        }
        let sym = self.cached.as_ref().expect("cached symbolic LU").3.clone();
        match Lu::try_new_with_symbolic(sym, a.as_ref()) {
            Ok(lu) => Ok(lu),
            Err(_) => {
                let sym2 = SymbolicLu::try_new(a.symbolic())
                    .map_err(|e| format!("complex symbolic LU retry failed: {e:?}"))?;
                let lu2 = Lu::try_new_with_symbolic(sym2.clone(), a.as_ref())
                    .map_err(|e| format!("complex numeric LU failed: {e:?}"))?;
                self.cached = Some((n, epoch, nnz, sym2));
                Ok(lu2)
            }
        }
    }

    /// Factors `A` once and solves the forward system `A u = b` and zero or more unconjugated
    /// transpose adjoint systems `A^T lambda_k = adj_rhs[k]`.
    pub fn solve_forward_and_adjoint(
        &mut self,
        n: usize,
        epoch: u64,
        triplets: &[(usize, usize, C64)],
        rhs_fwd: &[C64],
        adj_rhs: &[&[C64]],
    ) -> Result<(Vec<C64>, Vec<Vec<C64>>), String> {
        if rhs_fwd.len() != n {
            return Err(format!("forward RHS length {} != system size {n}", rhs_fwd.len()));
        }
        for (k, r) in adj_rhs.iter().enumerate() {
            if r.len() != n {
                return Err(format!("adjoint RHS[{k}] length {} != system size {n}", r.len()));
            }
        }
        if n == 0 {
            return Ok((Vec::new(), vec![Vec::new(); adj_rhs.len()]));
        }

        let lu = self.factor(n, epoch, triplets)?;
        let b_mat = Mat::<C64>::from_fn(n, 1, |i, _| rhs_fwd[i]);
        let u_mat = Solve::solve(&lu, &b_mat);
        let u: Vec<C64> = (0..n).map(|i| u_mat[(i, 0)]).collect();
        if u.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
            return Err("non-finite complex forward solution (singular wave matrix?)".into());
        }

        if adj_rhs.is_empty() {
            return Ok((u, Vec::new()));
        }

        let ncols = adj_rhs.len();
        let r_mat = Mat::<C64>::from_fn(n, ncols, |i, c| adj_rhs[c][i]);
        let lam_mat = Solve::solve_transpose(&lu, &r_mat);
        let mut lambdas = Vec::with_capacity(ncols);
        for c in 0..ncols {
            let col: Vec<C64> = (0..n).map(|i| lam_mat[(i, c)]).collect();
            if col.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
                return Err("non-finite complex adjoint solution".into());
            }
            lambdas.push(col);
        }
        Ok((u, lambdas))
    }

    fn get_or_build_sym_lu(
        &mut self,
        n: usize,
        epoch: u64,
        sym_csc: SymbolicSparseColMatRef<'_, usize>,
    ) -> Result<Arc<SymbolicLu<usize>>, String> {
        let nnz = sym_csc.row_idx().len();
        let reuse = matches!(
            &self.cached,
            Some((cn, cep, cnnz, _)) if *cn == n && *cep == epoch && *cnnz == nnz
        );
        if !reuse {
            let sym = SymbolicLu::try_new(sym_csc)
                .map_err(|e| format!("complex symbolic LU failed: {e:?}"))?;
            self.cached = Some((n, epoch, nnz, sym));
        }
        Ok(Arc::new(
            self.cached.as_ref().expect("cached symbolic LU").3.clone(),
        ))
    }

    fn factor_csc(
        &mut self,
        n: usize,
        epoch: u64,
        sym_csc: SymbolicSparseColMatRef<'_, usize>,
        vals: &[C64],
    ) -> Result<Lu<usize, C64>, String> {
        let a = SparseColMatRef::new(sym_csc, vals);
        let nnz = vals.len();
        let reuse = matches!(
            &self.cached,
            Some((cn, cep, cnnz, _)) if *cn == n && *cep == epoch && *cnnz == nnz
        );
        if !reuse {
            let sym = SymbolicLu::try_new(sym_csc)
                .map_err(|e| format!("complex symbolic LU failed: {e:?}"))?;
            self.cached = Some((n, epoch, nnz, sym));
        }
        let sym = self.cached.as_ref().expect("cached symbolic LU").3.clone();
        match Lu::try_new_with_symbolic(sym, a) {
            Ok(lu) => Ok(lu),
            Err(_) => {
                let sym2 = SymbolicLu::try_new(sym_csc)
                    .map_err(|e| format!("complex symbolic LU retry failed: {e:?}"))?;
                let lu2 = Lu::try_new_with_symbolic(sym2.clone(), a)
                    .map_err(|e| format!("complex numeric LU failed: {e:?}"))?;
                self.cached = Some((n, epoch, nnz, sym2));
                Ok(lu2)
            }
        }
    }
}

#[inline]
fn csc_slot(sym: SymbolicSparseColMatRef<'_, usize>, row: usize, col: usize) -> Option<usize> {
    let range = sym.col_range(col);
    let rows = &sym.row_idx()[range.clone()];
    rows.binary_search(&row).ok().map(|pos| range.start + pos)
}

fn build_q4_csc_pattern(
    nx_total: usize,
    ny_total: usize,
    nny: usize,
    ndof: usize,
    dirichlet_mask: &[bool],
    design_elems: &[(usize, usize)],
) -> Result<(SymbolicSparseColMat<usize>, Vec<[usize; 16]>), String> {
    let mut pattern_trips: Vec<Triplet<usize, usize, C64>> =
        Vec::with_capacity(nx_total * ny_total * 16 + ndof);
    let zero_c = C64::new(0.0, 0.0);
    for ix in 0..nx_total {
        for iy in 0..ny_total {
            let nodes = quad_nodes(ix, iy, nny);
            for r in 0..4 {
                let row = nodes[r];
                if dirichlet_mask[row] {
                    continue;
                }
                for c in 0..4 {
                    let col = nodes[c];
                    if !dirichlet_mask[col] {
                        pattern_trips.push(Triplet::new(row, col, zero_c));
                    }
                }
            }
        }
    }
    for d in 0..ndof {
        if dirichlet_mask[d] {
            pattern_trips.push(Triplet::new(d, d, C64::new(1.0, 0.0)));
        }
    }
    let pattern_mat = SparseColMat::<usize, C64>::try_new_from_triplets(ndof, ndof, &pattern_trips)
        .map_err(|e| format!("complex CSC pattern assembly failed: {e:?}"))?;
    let (sym_csc, _) = pattern_mat.into_parts();

    let mut design_csc_map = Vec::with_capacity(design_elems.len());
    for &(ix, iy) in design_elems {
        let nodes = quad_nodes(ix, iy, nny);
        let mut slots = [usize::MAX; 16];
        for r in 0..4 {
            let row = nodes[r];
            if dirichlet_mask[row] {
                continue;
            }
            for c in 0..4 {
                let col = nodes[c];
                if !dirichlet_mask[col] {
                    slots[r * 4 + c] = csc_slot(sym_csc.as_ref(), row, col)
                        .ok_or_else(|| "missing design CSC slot".to_string())?;
                }
            }
        }
        design_csc_map.push(slots);
    }

    Ok((sym_csc, design_csc_map))
}

fn factor_csc_with_sym(
    sym_csc: SymbolicSparseColMatRef<'_, usize>,
    vals: &[C64],
    sym_lu: &SymbolicLu<usize>,
) -> Result<Lu<usize, C64>, String> {
    let mat = SparseColMatRef::new(sym_csc, vals);
    match Lu::try_new_with_symbolic(sym_lu.clone(), mat) {
        Ok(lu) => Ok(lu),
        Err(_) => {
            let sym2 = SymbolicLu::try_new(sym_csc)
                .map_err(|e| format!("complex symbolic LU retry failed: {e:?}"))?;
            Lu::try_new_with_symbolic(sym2, mat)
                .map_err(|e| format!("complex numeric LU failed: {e:?}"))
        }
    }
}

fn solve_lu_col(
    lu: &Lu<usize, C64>,
    rhs: &[C64],
    transpose: bool,
    err_msg: &str,
) -> Result<Vec<C64>, String> {
    let n = rhs.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mat = Mat::<C64>::from_fn(n, 1, |i, _| rhs[i]);
    let sol = if transpose {
        Solve::solve_transpose(lu, &mat)
    } else {
        Solve::solve(lu, &mat)
    };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let v = sol[(i, 0)];
        if !v.re.is_finite() || !v.im.is_finite() {
            return Err(err_msg.into());
        }
        out.push(v);
    }
    Ok(out)
}

fn solve_lu_multi_cols(
    lu: &Lu<usize, C64>,
    cols: &[&[C64]],
    transpose: bool,
    err_msg: &str,
) -> Result<Vec<Vec<C64>>, String> {
    if cols.is_empty() {
        return Ok(Vec::new());
    }
    let n = cols[0].len();
    if n == 0 {
        return Ok(vec![Vec::new(); cols.len()]);
    }
    let ncols = cols.len();
    let mat = Mat::<C64>::from_fn(n, ncols, |i, c| cols[c][i]);
    let sol = if transpose {
        Solve::solve_transpose(lu, &mat)
    } else {
        Solve::solve(lu, &mat)
    };
    let mut out = Vec::with_capacity(ncols);
    for c in 0..ncols {
        let mut col = Vec::with_capacity(n);
        for i in 0..n {
            let v = sol[(i, c)];
            if !v.re.is_finite() || !v.im.is_finite() {
                return Err(err_msg.into());
            }
            col.push(v);
        }
        out.push(col);
    }
    Ok(out)
}

/// Solves $\mathbf{A}\mathbf{u} = \mathbf{b}$ and $\mathbf{A}^T\boldsymbol{\lambda} = (\partial J / \partial \mathbf{u})^T$
/// for a general complex sparse system, zeroing Dirichlet DOFs on the adjoint RHS so fixed
/// boundary entries satisfy $\lambda_d = 0$.
pub fn eval_complex_wirtinger_adjoint(
    n: usize,
    epoch: u64,
    triplets: &[(usize, usize, C64)],
    b: &[C64],
    dirichlet_dofs: &[usize],
    dj_du_transpose: &[C64],
    cache: &mut SparseComplexCache,
) -> Result<(Vec<C64>, Vec<C64>), String> {
    if dj_du_transpose.len() != n {
        return Err(format!(
            "dj_du_transpose length {} != system size {n}",
            dj_du_transpose.len()
        ));
    }
    let mut adj_rhs = dj_du_transpose.to_vec();
    for &d in dirichlet_dofs {
        if d < n {
            adj_rhs[d] = C64::new(0.0, 0.0);
        }
    }
    let (u, mut lams) = cache.solve_forward_and_adjoint(n, epoch, triplets, b, &[&adj_rhs])?;
    Ok((u, lams.pop().unwrap_or_default()))
}

/// Evaluates the exact real parameter sensitivity from Wirtinger complex element vectors:
/// $$\frac{dJ}{d\bar{\rho}_e} = \frac{\partial J}{\partial \bar{\rho}_e}
///   - 2\,\operatorname{Re}\!\left(\boldsymbol{\lambda}_e^T \left(\frac{\partial \mathbf{A}_e}{\partial \bar{\rho}_e}\mathbf{u}_e\right)\right).$$
#[inline]
pub fn wirtinger_elem_sensitivity(
    lam_e: &[C64; 4],
    da_u_e: &[C64; 4],
    dj_drho_explicit: f64,
) -> f64 {
    let mut dot = C64::new(0.0, 0.0);
    for r in 0..4 {
        dot += lam_e[r] * da_u_e[r];
    }
    dj_drho_explicit - 2.0 * dot.re
}

// ============================================================================
// 2. Shared Q4 Wave FEM, UPML, Regularization & Multi-Frequency Helpers
// ============================================================================

/// Regularization density filter selection for continuum wave topology optimization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WaveFilterKind {
    /// Volume-weighted linear radial cone filter ([`ConeFilter`]) with radius `r_min` [m].
    Cone { r_min: f64 },
    /// Scalar Helmholtz PDE filter ([`UnstructuredHelmholtzFilter`]) with radius `r_min` [m].
    Helmholtz { r_min: f64 },
    /// Unfiltered element-wise design densities.
    Identity,
}

/// Multi-frequency scalar objective aggregation across $K$ frequency samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MultiFreqAggregation {
    /// Direct sum $\sum_{k=1}^K \ell_k$ (weights are carried inside each sample).
    WeightedSum,
    /// Overflow-safe Kreisselmeier–Steinhauser / LogSumExp minimax upper bound:
    /// $m + \frac{1}{\alpha}\ln\sum_k \exp(\alpha(\ell_k - m))$.
    LogSumExp { alpha: f64 },
}

impl Default for MultiFreqAggregation {
    fn default() -> Self {
        Self::WeightedSum
    }
}

/// Shared continuum MMA / GCMMA + filter + Heaviside continuation configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct WaveOptimizerConfig {
    pub filter: WaveFilterKind,
    pub beta_schedule: BetaSchedule,
    pub eta: f64,
    pub max_iter: usize,
    pub tol_change: f64,
    pub move_limit: f64,
    pub conservative_gcmma: bool,
    pub max_vol_frac: Option<f64>,
    pub min_vol_frac: Option<f64>,
    pub init_rho: f64,
    pub initial_density: Option<Vec<f64>>,
}

impl WaveOptimizerConfig {
    pub fn with_cell_size(dx: f64) -> Self {
        Self {
            filter: WaveFilterKind::Cone { r_min: 1.5 * dx },
            beta_schedule: BetaSchedule {
                beta_init: 1.0,
                beta_max: 32.0,
                factor: 2.0,
                step_iters: 15,
                start_iter: 6,
            },
            eta: 0.5,
            max_iter: 40,
            tol_change: 1e-4,
            move_limit: 0.2,
            conservative_gcmma: false,
            max_vol_frac: None,
            min_vol_frac: None,
            init_rho: 0.5,
            initial_density: None,
        }
    }

    /// Resonant RF / photonic waveguide defaults using Svanberg (2002) conservative GCMMA
    /// and a damped move limit (`0.08`) to avoid overshooting Fabry–Pérot cavity resonances.
    pub fn rf_with_cell_size(dx: f64) -> Self {
        let mut cfg = Self::with_cell_size(dx);
        cfg.move_limit = 0.08;
        cfg.conservative_gcmma = true;
        cfg
    }
}

/// Reference Q4 bilinear element stiffness ($\hat{\mathbf{K}}_x, \hat{\mathbf{K}}_y$) and
/// consistent mass ($\hat{\mathbf{M}}$) matrices for uniform cell `(dx, dy)` using 2x2 Gauss
/// quadrature (exact match to `omp::pde::rf::solve_waveguide_single`).
#[derive(Clone, Copy, Debug)]
struct Q4RefMatrices {
    kx: [[f64; 4]; 4],
    ky: [[f64; 4]; 4],
    m: [[f64; 4]; 4],
}

impl Q4RefMatrices {
    fn new(dx: f64, dy: f64) -> Self {
        let gp = [-1.0 / 3.0_f64.sqrt(), 1.0 / 3.0_f64.sqrt()];
        let det_j = 0.25 * dx * dy;
        let mut kx = [[0.0_f64; 4]; 4];
        let mut ky = [[0.0_f64; 4]; 4];
        let mut m = [[0.0_f64; 4]; 4];
        for &xi in &gp {
            for &eta in &gp {
                let n = [
                    0.25 * (1.0 - xi) * (1.0 - eta),
                    0.25 * (1.0 + xi) * (1.0 - eta),
                    0.25 * (1.0 + xi) * (1.0 + eta),
                    0.25 * (1.0 - xi) * (1.0 + eta),
                ];
                let dnx = [
                    -0.5 * (1.0 - eta) / dx,
                    0.5 * (1.0 - eta) / dx,
                    0.5 * (1.0 + eta) / dx,
                    -0.5 * (1.0 + eta) / dx,
                ];
                let dny = [
                    -0.5 * (1.0 - xi) / dy,
                    -0.5 * (1.0 + xi) / dy,
                    0.5 * (1.0 + xi) / dy,
                    0.5 * (1.0 - xi) / dy,
                ];
                for r in 0..4 {
                    for c in 0..4 {
                        kx[r][c] += dnx[r] * dnx[c] * det_j;
                        ky[r][c] += dny[r] * dny[c] * det_j;
                        m[r][c] += n[r] * n[c] * det_j;
                    }
                }
            }
        }
        Self { kx, ky, m }
    }
}

#[inline]
fn quad_nodes(ix: usize, iy: usize, nny: usize) -> [usize; 4] {
    [
        ix * nny + iy,
        (ix + 1) * nny + iy,
        (ix + 1) * nny + (iy + 1),
        ix * nny + (iy + 1),
    ]
}

/// Evaluates 1D UPML stretching factor $s(\xi) = \kappa - j \frac{\sigma_{\max}}{k_0} \xi^p$
/// under the $e^{+j\omega t}$ convention (`sigma_max_norm` is $\sigma_{\max} / k_0$ or
/// $\sigma_{\max} \eta_0$ depending on formulation, wait: here we pass dimensionless
/// `sig_over_k0 = 0.8 * (p + 1) / (h * k0)` directly!).
#[inline]
fn upml_stretch(
    coord: f64,
    lo: f64,
    hi: f64,
    pml_lo: f64,
    pml_hi: f64,
    h: f64,
    order: u32,
    kappa: f64,
    k0: f64,
) -> C64 {
    let xi = if pml_lo > 0.0 && coord < lo {
        ((lo - coord) / pml_lo).clamp(0.0, 1.0)
    } else if pml_hi > 0.0 && coord > hi {
        ((coord - hi) / pml_hi).clamp(0.0, 1.0)
    } else {
        return C64::new(1.0, 0.0);
    };
    let p_ord = order.max(1) as f64;
    let sig_dimless = 0.8 * (p_ord + 1.0) / (h * k0.max(1e-30));
    C64::new(kappa, -sig_dimless * xi.powf(p_ord))
}

/// Solves 1D transverse FEM eigenproblem on `[0, W]` with `n_cells` elements, optional inhomogeneous
/// dielectric profile `eps_profile`, and `dirichlet_ends` (`(left_dirichlet, right_dirichlet)`).
///
/// Returns `(phi, m_phi, alpha_prop)` normalized so $\phi^T M_{\text{norm}} \phi = 1$, where
/// `alpha_prop = k0^2 * eps_eff - k_t^2 = beta_cont^2` enters the exact Q4 discrete dispersion
/// relation $\cos(\beta_h h) = (1 - \alpha_{\text{prop}} h^2 / 3) / (1 + \alpha_{\text{prop}} h^2 / 6)$.
fn transverse_wave_mode_1d(
    n_cells: usize,
    h: f64,
    pol: Polarization,
    eps_profile: &[f64],
    k0: f64,
    mode_idx: usize,
    dirichlet_lo: bool,
    dirichlet_hi: bool,
) -> Result<(Vec<f64>, Vec<f64>, f64), String> {
    if n_cells < 2 || eps_profile.len() != n_cells {
        return Err("transverse_wave_mode_1d: invalid cell count or profile length".into());
    }
    let nn = n_cells + 1;
    let mut a1 = vec![vec![0.0; nn]; nn];
    let mut b1 = vec![vec![0.0; nn]; nn];
    let k0_sq = k0 * k0;
    for i in 0..n_cells {
        let eps = eps_profile[i].max(1e-12);
        let w = h / 6.0;
        let ke = [[1.0 / h, -1.0 / h], [-1.0 / h, 1.0 / h]];
        let me = [[2.0 * w, w], [w, 2.0 * w]];
        let (ka_fac, ma_fac, b_fac) = match pol {
            Polarization::TeEz => (1.0, k0_sq * eps, 1.0),
            Polarization::TmHz => (1.0 / eps, k0_sq, 1.0 / eps),
        };
        for r in 0..2 {
            for c in 0..2 {
                a1[i + r][i + c] += ka_fac * ke[r][c] - ma_fac * me[r][c];
                b1[i + r][i + c] += b_fac * me[r][c];
            }
        }
    }

    let start = usize::from(dirichlet_lo);
    let end = nn - usize::from(dirichlet_hi);
    if end <= start {
        return Err("transverse_wave_mode_1d: zero interior DOFs".into());
    }
    let n_int = end - start;
    if mode_idx >= n_int {
        return Err(format!(
            "transverse mode index {mode_idx} exceeds available interior DOFs ({n_int})"
        ));
    }

    // Cholesky reduction of SPD B1: L C L^T = A1
    let mut l_mat = vec![vec![0.0; n_int]; n_int];
    for j in 0..n_int {
        let mut d = b1[start + j][start + j];
        for p in 0..j {
            d -= l_mat[j][p] * l_mat[j][p];
        }
        let dj = d.max(1e-30).sqrt();
        l_mat[j][j] = dj;
        for i in (j + 1)..n_int {
            let mut s = b1[start + i][start + j];
            for p in 0..j {
                s -= l_mat[i][p] * l_mat[j][p];
            }
            l_mat[i][j] = s / dj;
        }
    }
    let fwd = |rhs: &[f64]| -> Vec<f64> {
        let mut x = vec![0.0; n_int];
        for i in 0..n_int {
            let mut s = rhs[i];
            for p in 0..i {
                s -= l_mat[i][p] * x[p];
            }
            x[i] = s / l_mat[i][i];
        }
        x
    };
    let mut y_cols = vec![vec![0.0; n_int]; n_int];
    for j in 0..n_int {
        let col: Vec<f64> = (0..n_int).map(|i| a1[start + i][start + j]).collect();
        y_cols[j] = fwd(&col);
    }
    let mut c_mat = vec![vec![0.0; n_int]; n_int];
    for i in 0..n_int {
        let row: Vec<f64> = (0..n_int).map(|j| y_cols[j][i]).collect();
        c_mat[i] = fwd(&row);
    }

    let mat = Mat::<f64>::from_fn(n_int, n_int, |i, j| 0.5 * (c_mat[i][j] + c_mat[j][i]));
    let evd = mat
        .self_adjoint_eigen(Side::Lower)
        .map_err(|e| format!("transverse eigen failed: {e:?}"))?;
    let s_vals = evd.S().column_vector();
    let u_vecs = evd.U();
    let mut order: Vec<usize> = (0..n_int).collect();
    order.sort_by(|&a, &b| s_vals[a].total_cmp(&s_vals[b]));
    let pick = order[mode_idx];
    let alpha_prop = -s_vals[pick];

    let mut phi_int = vec![0.0; n_int];
    for i in (0..n_int).rev() {
        let mut s = u_vecs[(i, pick)];
        for p in (i + 1)..n_int {
            s -= l_mat[p][i] * phi_int[p];
        }
        phi_int[i] = s / l_mat[i][i];
    }

    let mut phi = vec![0.0; nn];
    for i in 0..n_int {
        phi[start + i] = phi_int[i];
    }
    let peak = phi
        .iter()
        .copied()
        .fold(0.0_f64, |acc, v| if v.abs() > acc.abs() { v } else { acc });
    if peak < 0.0 {
        for v in &mut phi {
            *v = -*v;
        }
    }

    let mut m_phi = vec![0.0; nn];
    for i in 0..nn {
        let mut s = 0.0;
        for j in 0..nn {
            s += b1[i][j] * phi[j];
        }
        m_phi[i] = s;
    }
    let norm2: f64 = phi.iter().zip(&m_phi).map(|(a, b)| a * b).sum();
    let inv_norm = 1.0 / norm2.max(1e-30).sqrt();
    for v in &mut phi {
        *v *= inv_norm;
    }
    for v in &mut m_phi {
        *v *= inv_norm;
    }
    Ok((phi, m_phi, alpha_prop))
}

/// Exact Q4 bilinear discrete axial propagation constant $\beta_h$ satisfying
/// $\cos(\beta_h h) = (1 - \alpha_{\text{prop}} h^2 / 3) / (1 + \alpha_{\text{prop}} h^2 / 6)$.
#[inline]
fn discrete_beta_q4(alpha_prop: f64, h: f64) -> C64 {
    let cos_bh = (1.0 - alpha_prop * h * h / 3.0) / (1.0 + alpha_prop * h * h / 6.0);
    if cos_bh.abs() <= 1.0 {
        C64::new(cos_bh.acos() / h, 0.0)
    } else if cos_bh > 1.0 {
        C64::new(0.0, -cos_bh.acosh() / h)
    } else {
        C64::new(PI / h, -(-cos_bh).acosh() / h)
    }
}

/// Injects discrete TF/SF wave-port excitation along axial slice `ix_p1` using assembled matrix
/// entries `a_raw` (`(row, col) -> val`).
fn assemble_tfsf_rhs_x(
    nny: usize,
    ny: usize,
    pml_x: usize,
    dx: f64,
    ix_p1: usize,
    beta_h: C64,
    phi_in: &[f64],
    a_lookup: &dyn Fn(usize, usize) -> C64,
    rhs: &mut [C64],
) {
    let x_p1 = (ix_p1 as f64 - pml_x as f64) * dx;
    for col_ix in (ix_p1 - 1)..=(ix_p1 + 1) {
        let x_col = (col_ix as f64 - pml_x as f64) * dx;
        let phase = (-C64::new(0.0, 1.0) * beta_h * (x_col - x_p1)).exp();
        for col_iy in 0..nny {
            let j = col_ix * nny + col_iy;
            let u_inc = phase * phi_in[col_iy];
            if col_ix >= ix_p1 {
                for i_iy in col_iy.saturating_sub(1)..=(col_iy + 1).min(ny) {
                    let i = (ix_p1 - 1) * nny + i_iy;
                    rhs[i] += a_lookup(i, j) * u_inc;
                }
            } else {
                for i_ix in ix_p1..=(ix_p1 + 1) {
                    for i_iy in col_iy.saturating_sub(1)..=(col_iy + 1).min(ny) {
                        let i = i_ix * nny + i_iy;
                        rhs[i] -= a_lookup(i, j) * u_inc;
                    }
                }
            }
        }
    }
}

/// Builds linear projection vector `v` (`S = v^T u`) for two-slice backward or forward directional
/// wave separation along x (slices `ix_slice - 1` and `ix_slice`) or y (slices `iy_slice - 1` and `iy_slice`).
fn build_port_projection_vector(
    ndof: usize,
    nnx: usize,
    nny: usize,
    step_h: f64,
    beta_out: C64,
    m_phi_out: &[f64],
    axis_is_y: bool,
    slice_idx: usize,
    coord_slice_a: f64,
    coord_ref: f64,
    backward_wave: bool,
    power_scale: f64,
) -> Vec<C64> {
    let mut v = vec![C64::new(0.0, 0.0); ndof];
    let ep = (C64::new(0.0, 1.0) * beta_out * step_h).exp();
    let em = (-C64::new(0.0, 1.0) * beta_out * step_h).exp();
    let denom = ep - em;
    let d_ref = coord_slice_a - coord_ref;

    let (w_a, w_b) = if denom.norm() > 1e-12 {
        let phase_ref = if backward_wave {
            (C64::new(0.0, 1.0) * beta_out * d_ref).exp()
        } else {
            (-C64::new(0.0, 1.0) * beta_out * d_ref).exp()
        };
        let alpha = C64::new(power_scale, 0.0) / (denom * phase_ref);
        if backward_wave {
            (-alpha * em, alpha)
        } else {
            (alpha * ep, -alpha)
        }
    } else {
        let phase_ref = if backward_wave {
            (C64::new(0.0, 1.0) * beta_out * (d_ref + step_h)).exp()
        } else {
            (-C64::new(0.0, 1.0) * beta_out * (d_ref + step_h)).exp()
        };
        (C64::new(0.0, 0.0), C64::new(power_scale, 0.0) / phase_ref)
    };

    if !axis_is_y {
        for iy in 0..nny {
            v[(slice_idx - 1) * nny + iy] = w_a * m_phi_out[iy];
            v[slice_idx * nny + iy] = w_b * m_phi_out[iy];
        }
    } else {
        for ix in 0..nnx {
            v[ix * nny + (slice_idx - 1)] = w_a * m_phi_out[ix];
            v[ix * nny + slice_idx] = w_b * m_phi_out[ix];
        }
    }
    v
}

fn build_tfsf_lookup_map(mut entries: Vec<(usize, usize, C64)>) -> Vec<(usize, usize, C64)> {
    entries.sort_unstable_by_key(|&(r, c, _)| (r, c));
    let mut merged: Vec<(usize, usize, C64)> = Vec::with_capacity(entries.len());
    for (r, c, v) in entries {
        if let Some(last) = merged.last_mut()
            && last.0 == r
            && last.1 == c
        {
            last.2 += v;
        } else {
            merged.push((r, c, v));
        }
    }
    merged
}

#[inline]
fn lookup_sorted_entry(entries: &[(usize, usize, C64)], row: usize, col: usize) -> C64 {
    match entries.binary_search_by_key(&(row, col), |&(r, c, _)| (r, c)) {
        Ok(idx) => entries[idx].2,
        Err(_) => C64::new(0.0, 0.0),
    }
}

fn aggregate_freq_grads(n_design: usize, per_freq_grads: &[Vec<f64>], weights: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; n_design];
    for (gf, &w) in per_freq_grads.iter().zip(weights) {
        for (dst, &g) in out.iter_mut().zip(gf) {
            *dst += w * g;
        }
    }
    out
}

#[inline]
fn dot_u_c64(a: &[C64], b: &[C64]) -> C64 {
    a.iter().zip(b).fold(C64::new(0.0, 0.0), |acc, (x, y)| acc + (*x) * (*y))
}

/// Builds a `DensityFilter` over active 2D Q4 design elements via `ConeFilter` or
/// `UnstructuredHelmholtzFilter` (`fe::Mesh`).
fn build_q4_design_filter(
    filter: WaveFilterKind,
    nnx: usize,
    nny: usize,
    pml_x: usize,
    pml_y: usize,
    dx: f64,
    dy: f64,
    design_elems: &[(usize, usize)],
) -> Result<DensityFilter, String> {
    let n = design_elems.len();
    if n == 0 {
        return Err("design domain contains zero active elements".into());
    }
    match filter {
        WaveFilterKind::Identity => Ok(DensityFilter::Identity { n_elems: n }),
        WaveFilterKind::Cone { r_min } => {
            let centroids: Vec<[f64; 3]> = design_elems
                .iter()
                .map(|&(ix, iy)| {
                    [
                        (ix as f64 - pml_x as f64 + 0.5) * dx,
                        (iy as f64 - pml_y as f64 + 0.5) * dy,
                        0.0,
                    ]
                })
                .collect();
            let vols = vec![dx * dy; n];
            Ok(DensityFilter::Cone(ConeFilter::new(&centroids, &vols, r_min)?))
        }
        WaveFilterKind::Helmholtz { r_min } => {
            let mut nodes = Vec::with_capacity(nnx * nny);
            for ix in 0..nnx {
                let x = (ix as f64 - pml_x as f64) * dx;
                for iy in 0..nny {
                    let y = (iy as f64 - pml_y as f64) * dy;
                    nodes.push([x, y, 0.0]);
                }
            }
            let elems: Vec<Vec<u32>> = design_elems
                .iter()
                .map(|&(ix, iy)| {
                    let q = quad_nodes(ix, iy, nny);
                    vec![q[0] as u32, q[1] as u32, q[2] as u32, q[3] as u32]
                })
                .collect();
            let mesh = Mesh {
                nodes,
                elems,
                shape: ElemShape::Quad4,
                elem_region: vec![0; n],
                ..Default::default()
            };
            Ok(DensityFilter::Helmholtz(UnstructuredHelmholtzFilter::new(&mesh, r_min)?))
        }
    }
}

/// Overflow-safe multi-frequency aggregation `(total_obj, d_total_d_loss)`.
fn aggregate_losses(losses: &[f64], agg: MultiFreqAggregation) -> Result<(f64, Vec<f64>), String> {
    if losses.is_empty() {
        return Err("at least one frequency is required".into());
    }
    match agg {
        MultiFreqAggregation::WeightedSum => {
            Ok((losses.iter().sum(), vec![1.0; losses.len()]))
        }
        MultiFreqAggregation::LogSumExp { alpha } => {
            if !(alpha > 0.0 && alpha.is_finite()) {
                return Err(format!("LogSumExp alpha must be > 0 and finite, got {alpha}"));
            }
            let m = losses.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = losses.iter().map(|&l| (alpha * (l - m)).exp()).collect();
            let s: f64 = exps.iter().sum();
            let val = m + s.ln() / alpha;
            let weights: Vec<f64> = exps.into_iter().map(|e| e / s).collect();
            Ok((val, weights))
        }
    }
}

/// Evaluates `mma_step` or `step_gcmma` cleanly for 0, 1, or 2 volume constraints, tracking the
/// best feasible iterate within each continuation stage and recording post-step objectives so
/// `history.last()` corresponds directly to the returned design.
#[allow(clippy::too_many_arguments)]
fn run_mma_wave_loop<F, R, C>(
    opt: &WaveOptimizerConfig,
    filter: &DensityFilter,
    n_design: usize,
    default_init: &[f64],
    stage_reset: R,
    can_converge: C,
    mut eval_fn: F,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, bool, usize), String>
where
    F: FnMut(usize, &[f64], bool) -> Result<(f64, Vec<f64>), String>,
    R: Fn(usize) -> bool,
    C: Fn(usize) -> bool,
{
    if opt.max_iter == 0 {
        return Err("WaveOptimizerConfig::max_iter must be >= 1".into());
    }
    let mut x = if let Some(init) = &opt.initial_density {
        if init.len() != n_design {
            return Err(format!(
                "initial_density length {} != design element count {n_design}",
                init.len()
            ));
        }
        init.iter().map(|v| v.clamp(0.0, 1.0)).collect()
    } else if default_init.len() == n_design {
        default_init.to_vec()
    } else {
        vec![opt.init_rho.clamp(0.0, 1.0); n_design]
    };

    let mut has_upper = false;
    let mut has_lower = false;
    let mut m_con = 0usize;
    if let Some(vmax) = opt.max_vol_frac {
        if !(0.0..=1.0).contains(&vmax) {
            return Err(format!("max_vol_frac must be in [0, 1], got {vmax}"));
        }
        has_upper = true;
        m_con += 1;
    }
    if let Some(vmin) = opt.min_vol_frac {
        if !(0.0..=1.0).contains(&vmin) {
            return Err(format!("min_vol_frac must be in [0, 1], got {vmin}"));
        }
        has_lower = true;
        m_con += 1;
    }
    if let (Some(vmin), Some(vmax)) = (opt.min_vol_frac, opt.max_vol_frac)
        && vmin > vmax
    {
        return Err(format!("min_vol_frac ({vmin}) > max_vol_frac ({vmax})"));
    }

    let mut cfg = MmaConfig::new(n_design, m_con);
    cfg.move_limit = opt.move_limit;
    cfg.conservative = opt.conservative_gcmma;
    let mut mma = MmaSolver::new(cfg)?;

    let mut history = Vec::with_capacity(opt.max_iter);
    let mut converged = false;
    let inv_n = 1.0 / n_design as f64;

    let build_constraints = |rb: &[f64], drb: &[f64], need_grad: bool| -> (Vec<f64>, Vec<Vec<f64>>) {
        let vf = rb.iter().sum::<f64>() * inv_n;
        let mut g = Vec::with_capacity(m_con);
        let mut dg = Vec::with_capacity(m_con);
        let grad_vf = if need_grad {
            let scaled: Vec<f64> = drb.iter().map(|&d| d * inv_n).collect();
            filter.backward(&scaled)
        } else {
            Vec::new()
        };
        if has_upper {
            g.push(vf - opt.max_vol_frac.unwrap());
            if need_grad {
                dg.push(grad_vf.clone());
            }
        }
        if has_lower {
            g.push(opt.min_vol_frac.unwrap() - vf);
            if need_grad {
                dg.push(grad_vf.iter().map(|&v| -v).collect());
            }
        }
        (g, dg)
    };

    let mut last_x_tilde = filter.forward(&x);
    let mut last_rho_bar = x.clone();
    let mut best_feas: Option<(f64, Vec<f64>, Vec<f64>, Vec<f64>)> = None;
    let mut best_infeas: Option<(f64, f64, Vec<f64>, Vec<f64>, Vec<f64>)> = None;

    for iter in 0..opt.max_iter {
        let beta_jump = opt.beta_schedule.is_update_iter(iter);
        let ext_reset = stage_reset(iter);
        if beta_jump || ext_reset {
            mma.reset_asymptotes();
            best_feas = None;
            best_infeas = None;
        }
        let beta = opt.beta_schedule.beta_at(iter);
        let proj = HeavisideProjection::new(beta, opt.eta)?;
        let x_tilde = filter.forward(&x);
        let (rho_bar, drho_dtilde) = proj.forward_with_grad(&x_tilde);
        let (obj, grad_rb) = eval_fn(iter, &rho_bar, true)?;

        let grad_tilde: Vec<f64> = grad_rb.iter().zip(&drho_dtilde).map(|(g, d)| g * d).collect();
        let grad_x = filter.backward(&grad_tilde);
        let (g_vals, g_grads) = build_constraints(&rho_bar, &drho_dtilde, true);

        let (x_new, obj_new, xt_new, rb_new, g_new) = if opt.conservative_gcmma {
            let mut last_eval: Option<(Vec<f64>, f64, Vec<f64>, Vec<f64>, Vec<f64>)> = None;
            let xc_out = mma.step_gcmma(&x, obj, &grad_x, &g_vals, &g_grads, |xc| {
                let xt = filter.forward(xc);
                let rb = proj.forward(&xt);
                let (o_c, _) = eval_fn(iter, &rb, false)?;
                let (gc, _) = build_constraints(&rb, &[], false);
                last_eval = Some((xc.to_vec(), o_c, xt, rb, gc.clone()));
                Ok((o_c, gc))
            })?;
            match last_eval {
                Some((xc, o_c, xt, rb, gc)) if xc == xc_out => (xc_out, o_c, xt, rb, gc),
                _ => {
                    let xt = filter.forward(&xc_out);
                    let rb = proj.forward(&xt);
                    let (o_c, _) = eval_fn(iter, &rb, false)?;
                    let (gc, _) = build_constraints(&rb, &[], false);
                    (xc_out, o_c, xt, rb, gc)
                }
            }
        } else {
            let mut xc_out = mma.step(&x, obj, &grad_x, &g_vals, &g_grads)?;
            let mut xt = filter.forward(&xc_out);
            let mut rb = proj.forward(&xt);
            let (mut o_c, _) = eval_fn(iter, &rb, false)?;
            let (mut gc, _) = build_constraints(&rb, &[], false);
            let feas_cur = g_vals.iter().all(|&v| v <= 1e-4);
            let feas_cand = gc.iter().all(|&v| v <= 1e-4);
            if feas_cur && feas_cand && o_c > obj + 1e-6 && !beta_jump && !ext_reset {
                let mut step = 0.5_f64;
                for _ in 0..4 {
                    let x_try: Vec<f64> = x
                        .iter()
                        .zip(&xc_out)
                        .map(|(&a, &b)| (a + step * (b - a)).clamp(0.0, 1.0))
                        .collect();
                    let xt_try = filter.forward(&x_try);
                    let rb_try = proj.forward(&xt_try);
                    let (o_try, _) = eval_fn(iter, &rb_try, false)?;
                    let (g_try, _) = build_constraints(&rb_try, &[], false);
                    if g_try.iter().all(|&v| v <= 1e-4) && o_try < o_c {
                        xc_out = x_try;
                        xt = xt_try;
                        rb = rb_try;
                        o_c = o_try;
                        gc = g_try;
                        if o_c <= obj + 1e-6 {
                            break;
                        }
                    }
                    step *= 0.5;
                }
            }
            (xc_out, o_c, xt, rb, gc)
        };

        history.push(obj_new);

        let max_viol = g_new.iter().copied().fold(0.0_f64, f64::max);
        if max_viol <= 1e-4 {
            if best_feas.as_ref().is_none_or(|b| obj_new < b.0) {
                best_feas = Some((obj_new, x_new.clone(), xt_new.clone(), rb_new.clone()));
            }
        } else if best_infeas.as_ref().is_none_or(|b| {
            max_viol < b.0 - 1e-6 || ((max_viol - b.0).abs() <= 1e-6 && obj_new < b.1)
        }) {
            best_infeas = Some((max_viol, obj_new, x_new.clone(), xt_new.clone(), rb_new.clone()));
        }

        let dx_max = x_new
            .iter()
            .zip(&x)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let feas = max_viol <= 1e-4;
        x = x_new;
        last_x_tilde = xt_new;
        last_rho_bar = rb_new;

        if iter >= 5
            && can_converge(iter)
            && !beta_jump
            && !ext_reset
            && dx_max <= opt.tol_change
            && feas
        {
            converged = true;
            break;
        }
    }

    let (best_x, best_xt, best_rb) = if let Some((_, bx, bxt, brb)) = best_feas {
        (bx, bxt, brb)
    } else if let Some((_, _, bx, bxt, brb)) = best_infeas {
        (bx, bxt, brb)
    } else {
        (x, last_x_tilde, last_rho_bar)
    };
    let iters_done = history.len();
    Ok((best_x, best_xt, best_rb, history, converged, iters_done))
}

// ============================================================================
// 3. RF / Photonics 2D Waveguide Inverse Design (`RfTopOptProblem`)
// ============================================================================

/// Location and orientation of Port 2 in an [`RfTopOptProblem`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RfPort2Placement {
    /// Port 2 on the right axial end (`x = x_p2`), matching [`crate::pde::rf::solve_waveguide_single`].
    RightWall,
    /// Port 2 on the top transverse end (`y = y_p2`), requiring `pml_y_cells >= 2` (e.g. $90^\circ$ bend).
    TopWall { port2_offset_cells: usize },
}

/// Per-frequency target objective for RF / photonics inverse design.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RfFreqTarget {
    /// Minimize $w (1 - |S_{21}|^2)$ (maximize transmitted power).
    MaximizeTransmission { weight: f64 },
    /// Minimize $w |S_{11}|^2$ (impedance match / minimize reflection).
    MinimizeReflection { weight: f64 },
    /// Minimize $w (1 - |S_{11}|^2)$ (stopband Bragg reflector; robust against intermediate loss).
    MaximizeReflection { weight: f64 },
    /// Minimize $w |S_{21}|^2$ (stopband transmission suppression).
    MinimizeTransmission { weight: f64 },
    /// Minimize $w (|S_{21}|^2 - T_{\text{tar}})^2$ (e.g. 50/50 splitter or attenuator).
    MatchTransmissionPower { target_t2: f64, weight: f64 },
    /// Minimize $w_{11}|S_{11} - S_{11}^{\text{tar}}|^2 + w_{21}|S_{21} - S_{21}^{\text{tar}}|^2$.
    MatchSParams {
        target_s11: C64,
        target_s21: C64,
        w11: f64,
        w21: f64,
    },
}

/// Single frequency specification in [`RfTopOptProblem`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RfFreqSpec {
    pub freq_hz: f64,
    pub target: RfFreqTarget,
}

/// Fixed dielectric / magnetic / lossy region outside (or pre-filling) the design box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RfFixedRegion {
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub eps_r: f64,
    pub mu_r: f64,
    pub sigma_e: f64,
}

/// Configuration for 2D RF / photonics waveguide topology optimization.
#[derive(Clone, Debug)]
pub struct RfTopOptProblem {
    /// Transverse waveguide / domain width $a$ [m] (default WR-90 `0.02286` m).
    pub width: f64,
    /// Physical axial length $L$ [m].
    pub length: f64,
    /// Physical mesh elements along $x$.
    pub nx_phys: usize,
    /// Physical mesh elements along $y$.
    pub ny_phys: usize,
    /// UPML cells at left ($x < 0$) and right ($x > L$) ends.
    pub pml_x_cells: usize,
    /// Optional UPML cells at bottom ($y < 0$) and top ($y > a$) (`0` = PEC/Neumann waveguide walls).
    pub pml_y_cells: usize,
    /// UPML polynomial grading order $p$.
    pub pml_order: u32,
    /// UPML real coordinate stretch $\kappa \ge 1$.
    pub pml_kappa: f64,
    /// Transverse polarization (`TeEz` or `TmHz`).
    pub polarization: Polarization,
    /// Input mode index at Port 1 (`>= 1` for `TeEz` PEC walls, `>= 0` for `TmHz` or 4-sided UPML).
    pub mode_in: usize,
    /// Output mode index at Port 2 (supports mode converters `mode_out != mode_in`).
    pub mode_out: usize,
    /// Cell offset inside `[0, nx_phys)` for TF/SF Port 1 excitation.
    pub port1_offset_cells: usize,
    /// Cell offset before `nx_phys` for right-wall Port 2 modal projection.
    pub port2_offset_cells: usize,
    /// Placement of Port 2 (`RightWall` or `TopWall`).
    pub port2_placement: RfPort2Placement,
    /// Interior design box `[x_d0, x_d1, y_d0, y_d1]` [m] inside `[0, L] x [0, width]`.
    pub design_box: [f64; 4],
    /// Fixed background dielectric/magnetic regions (e.g. dielectric input/output waveguides).
    pub fixed_regions: Vec<RfFixedRegion>,
    /// Background / void relative permittivity at $\bar{\rho} = 0$.
    pub eps_void: f64,
    /// Solid dielectric relative permittivity at $\bar{\rho} = 1$.
    pub eps_solid: f64,
    /// Artificial imaginary loss factor $\gamma_{\text{loss}}$ in `MaterialLaw::ComplexDielectric`.
    pub loss_imag: f64,
    /// Relative permeability inside the design region (default `1.0`).
    pub mu_r_design: f64,
    /// Target frequency sweep specifications.
    pub frequencies: Vec<RfFreqSpec>,
    /// Multi-frequency aggregation mode (`WeightedSum` or `LogSumExp`).
    pub aggregation: MultiFreqAggregation,
    /// Filter, Heaviside continuation, and MMA configuration.
    pub opt: WaveOptimizerConfig,
}

impl RfTopOptProblem {
    /// Standard X-band WR-90 (`a = 22.86 mm`, `TE_10`) band-pass / band-stop dielectric filter preset.
    pub fn wr90_bandpass_filter(pass_freqs_hz: &[f64], stop_freqs_hz: &[f64]) -> Self {
        let length = 0.05;
        let nx_phys = 40;
        let ny_phys = 14;
        let dx = length / nx_phys as f64;
        let mut frequencies = Vec::with_capacity(pass_freqs_hz.len() + stop_freqs_hz.len());
        let w_pass = if pass_freqs_hz.is_empty() {
            1.0
        } else {
            1.0 / pass_freqs_hz.len() as f64
        };
        let w_stop = if stop_freqs_hz.is_empty() {
            1.0
        } else {
            0.8 / stop_freqs_hz.len() as f64
        };
        for &f in pass_freqs_hz {
            frequencies.push(RfFreqSpec {
                freq_hz: f,
                target: RfFreqTarget::MaximizeTransmission { weight: w_pass },
            });
        }
        for &f in stop_freqs_hz {
            frequencies.push(RfFreqSpec {
                freq_hz: f,
                target: RfFreqTarget::MaximizeReflection { weight: w_stop },
            });
        }
        Self {
            width: WR90_WIDTH_M,
            length,
            nx_phys,
            ny_phys,
            pml_x_cells: 8,
            pml_y_cells: 0,
            pml_order: 3,
            pml_kappa: 1.0,
            polarization: Polarization::TeEz,
            mode_in: 1,
            mode_out: 1,
            port1_offset_cells: 4,
            port2_offset_cells: 3,
            port2_placement: RfPort2Placement::RightWall,
            design_box: [8.0 * dx, 32.0 * dx, 0.0, WR90_WIDTH_M],
            fixed_regions: Vec::new(),
            eps_void: 1.0,
            eps_solid: 6.0,
            loss_imag: 0.1,
            mu_r_design: 1.0,
            frequencies,
            aggregation: MultiFreqAggregation::WeightedSum,
            opt: WaveOptimizerConfig::rf_with_cell_size(dx),
        }
    }

    /// Standard X/Ku-band WR-90 mode converter preset (e.g. $\text{TE}_{10} \to \text{TE}_{20}$ at 15 GHz).
    pub fn wr90_mode_converter(freqs_hz: &[f64], mode_in: usize, mode_out: usize) -> Self {
        let length = 0.05;
        let nx_phys = 40;
        let ny_phys = 14;
        let dx = length / nx_phys as f64;
        let w = 1.0 / freqs_hz.len().max(1) as f64;
        let frequencies = freqs_hz
            .iter()
            .map(|&f| RfFreqSpec {
                freq_hz: f,
                target: RfFreqTarget::MaximizeTransmission { weight: w },
            })
            .collect();
        // Asymmetric initial density when converting between modes of different parity.
        let opt = WaveOptimizerConfig::rf_with_cell_size(dx);
        Self {
            width: WR90_WIDTH_M,
            length,
            nx_phys,
            ny_phys,
            pml_x_cells: 8,
            pml_y_cells: 0,
            pml_order: 3,
            pml_kappa: 1.0,
            polarization: Polarization::TeEz,
            mode_in,
            mode_out,
            port1_offset_cells: 4,
            port2_offset_cells: 3,
            port2_placement: RfPort2Placement::RightWall,
            design_box: [8.0 * dx, 32.0 * dx, 0.0, WR90_WIDTH_M],
            fixed_regions: Vec::new(),
            eps_void: 1.0,
            eps_solid: 4.0,
            loss_imag: 0.1,
            mu_r_design: 1.0,
            frequencies,
            aggregation: MultiFreqAggregation::WeightedSum,
            opt,
        }
    }

    /// 4-sided UPML 2D photonic $90^\circ$ dielectric waveguide bend preset.
    pub fn dielectric_bend_90(freqs_hz: &[f64], eps_core: f64) -> Self {
        let size = 4.0e-6;
        let n_phys = 28;
        let dx = size / n_phys as f64;
        let core_half_w = 0.20e-6;
        let d0 = 0.25 * size;
        let d1 = 0.75 * size;
        let w = 1.0 / freqs_hz.len().max(1) as f64;
        let frequencies = freqs_hz
            .iter()
            .map(|&f| RfFreqSpec {
                freq_hz: f,
                target: RfFreqTarget::MaximizeTransmission { weight: w },
            })
            .collect();
        let fixed_regions = vec![
            RfFixedRegion {
                x_min: -size,
                x_max: d0,
                y_min: 0.5 * size - core_half_w,
                y_max: 0.5 * size + core_half_w,
                eps_r: eps_core,
                mu_r: 1.0,
                sigma_e: 0.0,
            },
            RfFixedRegion {
                x_min: 0.5 * size - core_half_w,
                x_max: 0.5 * size + core_half_w,
                y_min: d1,
                y_max: 2.0 * size,
                eps_r: eps_core,
                mu_r: 1.0,
                sigma_e: 0.0,
            },
        ];
        Self {
            width: size,
            length: size,
            nx_phys: n_phys,
            ny_phys: n_phys,
            pml_x_cells: 6,
            pml_y_cells: 6,
            pml_order: 3,
            pml_kappa: 1.0,
            polarization: Polarization::TeEz,
            mode_in: 0,
            mode_out: 0,
            port1_offset_cells: 3,
            port2_offset_cells: 3,
            port2_placement: RfPort2Placement::TopWall { port2_offset_cells: 3 },
            design_box: [d0, d1, d0, d1],
            fixed_regions,
            eps_void: 1.0,
            eps_solid: eps_core,
            loss_imag: 0.1,
            mu_r_design: 1.0,
            frequencies,
            aggregation: MultiFreqAggregation::WeightedSum,
            opt: WaveOptimizerConfig::rf_with_cell_size(dx),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if !(self.width > 0.0 && self.length > 0.0 && self.width.is_finite() && self.length.is_finite()) {
            return Err("RfTopOptProblem width and length must be positive and finite".into());
        }
        if self.nx_phys < 8 || self.ny_phys < 2 {
            return Err("RfTopOptProblem requires nx_phys >= 8 and ny_phys >= 2".into());
        }
        if self.pml_x_cells < 2 || self.pml_order == 0 || self.pml_kappa < 1.0 {
            return Err("RfTopOptProblem invalid UPML parameters".into());
        }
        if self.eps_void <= 0.0 || self.eps_solid <= 0.0 || self.mu_r_design <= 0.0 || self.loss_imag < 0.0 {
            return Err("RfTopOptProblem material properties must satisfy eps > 0, mu_r > 0, loss_imag >= 0".into());
        }
        if self.frequencies.is_empty() || self.frequencies.iter().any(|f| !(f.freq_hz > 0.0 && f.freq_hz.is_finite())) {
            return Err("RfTopOptProblem requires positive finite frequencies".into());
        }
        if self.pml_y_cells == 0 && self.polarization == Polarization::TeEz && (self.mode_in == 0 || self.mode_out == 0) {
            return Err("PEC-wall TeEz waveguide mode requires mode >= 1".into());
        }
        if self.port1_offset_cells < 3 {
            return Err("port1_offset_cells must be >= 3".into());
        }
        match self.port2_placement {
            RfPort2Placement::RightWall => {
                if self.port2_offset_cells < 3
                    || self.port1_offset_cells + self.port2_offset_cells + 3 > self.nx_phys
                {
                    return Err("physical waveguide length too short for port1 and right port2".into());
                }
            }
            RfPort2Placement::TopWall { port2_offset_cells } => {
                if self.pml_y_cells < 2 {
                    return Err("TopWall Port 2 requires pml_y_cells >= 2".into());
                }
                if port2_offset_cells < 3 || port2_offset_cells + 2 >= self.ny_phys {
                    return Err("TopWall port2_offset_cells out of physical y bounds".into());
                }
                if self.port1_offset_cells + 3 >= self.nx_phys {
                    return Err("port1_offset_cells leaves no room before right boundary".into());
                }
            }
        }
        if self.design_box[0] >= self.design_box[1] || self.design_box[2] >= self.design_box[3] {
            return Err("design_box [x_d0, x_d1, y_d0, y_d1] must have positive extent".into());
        }
        Ok(())
    }
}

/// Precomputed per-frequency invariant matrices, port vectors, and UPML factors for [`RfTopOptProblem`].
struct RfFreqPlan {
    k0: f64,
    bg_vals: Vec<C64>,
    rhs: Vec<C64>,
    v11: Vec<C64>,
    v21: Vec<C64>,
    sy_over_sx: Vec<C64>,
    sx_over_sy: Vec<C64>,
    sx_sy: Vec<C64>,
    sig_loss_design: Vec<C64>,
}

/// Precomputed structured Q4 grid mapping, CSC pattern, and per-frequency plans for [`RfTopOptProblem`].
struct RfGridPlan {
    nx_total: usize,
    ny_total: usize,
    nnx: usize,
    nny: usize,
    ndof: usize,
    dx: f64,
    dy: f64,
    q4: Q4RefMatrices,
    design_elems: Vec<(usize, usize)>,
    design_id_grid: Vec<Option<usize>>,
    dirichlet_mask: Vec<bool>,
    ix_p1: usize,
    ix_m1: usize,
    p2_slice: usize,
    p2_is_y: bool,
    sym_csc: SymbolicSparseColMat<usize>,
    design_csc_map: Vec<[usize; 16]>,
    freq_plans: Vec<RfFreqPlan>,
    sym_lu: Option<Arc<SymbolicLu<usize>>>,
}

impl RfGridPlan {
    #[cfg(test)]
    fn build(prob: &RfTopOptProblem) -> Result<Self, String> {
        Self::build_with_freqs(prob, false)
    }

    fn build_base(prob: &RfTopOptProblem) -> Result<Self, String> {
        prob.validate()?;
        let dx = prob.length / prob.nx_phys as f64;
        let dy = prob.width / prob.ny_phys as f64;
        let nx_total = prob.nx_phys + 2 * prob.pml_x_cells;
        let ny_total = prob.ny_phys + 2 * prob.pml_y_cells;
        let nnx = nx_total + 1;
        let nny = ny_total + 1;
        let ndof = nnx * nny;

        let ix_p1 = prob.pml_x_cells + prob.port1_offset_cells;
        let ix_m1 = ix_p1 - 2;
        let (p2_slice, p2_is_y) = match prob.port2_placement {
            RfPort2Placement::RightWall => {
                (prob.pml_x_cells + prob.nx_phys - prob.port2_offset_cells, false)
            }
            RfPort2Placement::TopWall { port2_offset_cells } => {
                (prob.pml_y_cells + prob.ny_phys - port2_offset_cells, true)
            }
        };

        let mut design_elems = Vec::new();
        let mut design_id_grid = vec![None; nx_total * ny_total];
        for ix in prob.pml_x_cells..(prob.pml_x_cells + prob.nx_phys) {
            let xc = (ix as f64 - prob.pml_x_cells as f64 + 0.5) * dx;
            for iy in prob.pml_y_cells..(prob.pml_y_cells + prob.ny_phys) {
                let yc = (iy as f64 - prob.pml_y_cells as f64 + 0.5) * dy;
                if xc >= prob.design_box[0]
                    && xc <= prob.design_box[1]
                    && yc >= prob.design_box[2]
                    && yc <= prob.design_box[3]
                {
                    if ix <= ix_p1 {
                        return Err(
                            "RfTopOptProblem design_box must lie strictly downstream of Port 1 (ix > ix_p1)"
                                .into(),
                        );
                    }
                    if !p2_is_y && ix >= p2_slice - 1 {
                        return Err(
                            "RfTopOptProblem design_box must lie strictly upstream of right Port 2 (ix < p2_slice - 1)"
                                .into(),
                        );
                    }
                    if p2_is_y && iy >= p2_slice - 1 {
                        return Err(
                            "RfTopOptProblem design_box must lie strictly below top Port 2 (iy < p2_slice - 1)"
                                .into(),
                        );
                    }
                    let id = design_elems.len();
                    design_elems.push((ix, iy));
                    design_id_grid[ix * ny_total + iy] = Some(id);
                }
            }
        }
        if design_elems.is_empty() {
            return Err("RfTopOptProblem design_box contains zero elements".into());
        }

        let mut dirichlet_mask = vec![false; ndof];
        for iy in 0..nny {
            dirichlet_mask[iy] = true;
            dirichlet_mask[nx_total * nny + iy] = true;
        }
        if prob.pml_y_cells > 0 || prob.polarization == Polarization::TeEz {
            for ix in 0..nnx {
                dirichlet_mask[ix * nny] = true;
                dirichlet_mask[ix * nny + ny_total] = true;
            }
        }

        let (sym_csc, design_csc_map) = build_q4_csc_pattern(
            nx_total,
            ny_total,
            nny,
            ndof,
            &dirichlet_mask,
            &design_elems,
        )?;

        Ok(Self {
            nx_total,
            ny_total,
            nnx,
            nny,
            ndof,
            dx,
            dy,
            q4: Q4RefMatrices::new(dx, dy),
            design_elems,
            design_id_grid,
            dirichlet_mask,
            ix_p1,
            ix_m1,
            p2_slice,
            p2_is_y,
            sym_csc,
            design_csc_map,
            freq_plans: Vec::new(),
            sym_lu: None,
        })
    }

    fn build_with_freqs(prob: &RfTopOptProblem, build_sym_lu: bool) -> Result<Self, String> {
        let mut plan = Self::build_base(prob)?;
        let use_par = prob.frequencies.len() > 1 && rayon::current_thread_index().is_none();
        let freq_plans = if use_par {
            prob.frequencies
                .par_iter()
                .map(|spec| plan.build_freq_plan(prob, spec.freq_hz))
                .collect::<Result<Vec<_>, String>>()?
        } else {
            prob.frequencies
                .iter()
                .map(|spec| plan.build_freq_plan(prob, spec.freq_hz))
                .collect::<Result<Vec<_>, String>>()?
        };
        plan.freq_plans = freq_plans;
        if build_sym_lu {
            let sym = SymbolicLu::try_new(plan.sym_csc.as_ref())
                .map_err(|e| format!("complex symbolic LU failed: {e:?}"))?;
            plan.sym_lu = Some(Arc::new(sym));
        }
        Ok(plan)
    }

    fn background_props(&self, prob: &RfTopOptProblem, xc: f64, yc: f64) -> (f64, f64, f64) {
        let (mut eps_r, mut mu_r, mut sigma_e) = (1.0, 1.0, 0.0);
        for reg in &prob.fixed_regions {
            if xc >= reg.x_min && xc <= reg.x_max && yc >= reg.y_min && yc <= reg.y_max {
                eps_r = reg.eps_r;
                mu_r = reg.mu_r;
                sigma_e = reg.sigma_e;
            }
        }
        (eps_r, mu_r, sigma_e)
    }

    fn build_freq_plan(&self, prob: &RfTopOptProblem, freq_hz: f64) -> Result<RfFreqPlan, String> {
        let omega = 2.0 * PI * freq_hz;
        let k0 = omega / C0;
        let pml_x_len = prob.pml_x_cells as f64 * self.dx;
        let pml_y_len = prob.pml_y_cells as f64 * self.dy;

        let sx_all: Vec<C64> = (0..self.nx_total)
            .map(|ix| {
                let xc = (ix as f64 - prob.pml_x_cells as f64 + 0.5) * self.dx;
                upml_stretch(
                    xc,
                    0.0,
                    prob.length,
                    pml_x_len,
                    pml_x_len,
                    self.dx,
                    prob.pml_order,
                    prob.pml_kappa,
                    k0,
                )
            })
            .collect();
        let sy_all: Vec<C64> = (0..self.ny_total)
            .map(|iy| {
                if prob.pml_y_cells > 0 {
                    let yc = (iy as f64 - prob.pml_y_cells as f64 + 0.5) * self.dy;
                    upml_stretch(
                        yc,
                        0.0,
                        prob.width,
                        pml_y_len,
                        pml_y_len,
                        self.dy,
                        prob.pml_order,
                        prob.pml_kappa,
                        k0,
                    )
                } else {
                    C64::new(1.0, 0.0)
                }
            })
            .collect();

        let nnz = self.sym_csc.row_idx().len();
        let mut bg_vals = vec![C64::new(0.0, 0.0); nnz];
        for d in 0..self.ndof {
            if self.dirichlet_mask[d] {
                let slot = csc_slot(self.sym_csc.as_ref(), d, d)
                    .ok_or_else(|| "missing RF Dirichlet diagonal CSC slot".to_string())?;
                bg_vals[slot] = C64::new(1.0, 0.0);
            }
        }

        let mut eps_re_grid = vec![1.0_f64; self.nx_total * self.ny_total];
        let n_design = self.design_elems.len();
        let mut sy_over_sx = vec![C64::new(0.0, 0.0); n_design];
        let mut sx_over_sy = vec![C64::new(0.0, 0.0); n_design];
        let mut sx_sy = vec![C64::new(0.0, 0.0); n_design];
        let mut sig_loss_design = vec![C64::new(0.0, 0.0); n_design];

        let mut p1_mat_entries: Vec<(usize, usize, C64)> = Vec::new();
        let tfsf_ix_lo = self.ix_p1 - 1;
        let tfsf_ix_hi = self.ix_p1;

        for ix in 0..self.nx_total {
            let xc = (ix as f64 - prob.pml_x_cells as f64 + 0.5) * self.dx;
            let sx = sx_all[ix];
            for iy in 0..self.ny_total {
                let yc = (iy as f64 - prob.pml_y_cells as f64 + 0.5) * self.dy;
                let sy = sy_all[iy];
                let (eps_bg, mu_bg, sig_bg) = self.background_props(prob, xc, yc);

                if let Some(id) = self.design_id_grid[ix * self.ny_total + iy] {
                    sy_over_sx[id] = sy / sx;
                    sx_over_sy[id] = sx / sy;
                    sx_sy[id] = sx * sy;
                    sig_loss_design[id] = C64::new(0.0, -sig_bg / (omega * EPS0));
                    continue;
                }

                let eps_eff = C64::new(eps_bg, -sig_bg / (omega * EPS0));
                eps_re_grid[ix * self.ny_total + iy] = eps_eff.re;

                let (ax, ay, mc) = match prob.polarization {
                    Polarization::TeEz => {
                        let inv_mu = C64::new(1.0 / mu_bg, 0.0);
                        (
                            inv_mu * (sy / sx),
                            inv_mu * (sx / sy),
                            -eps_eff * (k0 * k0) * sx * sy,
                        )
                    }
                    Polarization::TmHz => {
                        let inv_eps = C64::new(1.0, 0.0) / eps_eff;
                        (
                            inv_eps * (sy / sx),
                            inv_eps * (sx / sy),
                            -C64::new(mu_bg * k0 * k0, 0.0) * sx * sy,
                        )
                    }
                };
                let nodes = quad_nodes(ix, iy, self.nny);
                let record_tfsf = ix >= tfsf_ix_lo && ix <= tfsf_ix_hi;
                for r in 0..4 {
                    let row = nodes[r];
                    let row_dir = self.dirichlet_mask[row];
                    for c in 0..4 {
                        let col = nodes[c];
                        let val =
                            ax * self.q4.kx[r][c] + ay * self.q4.ky[r][c] + mc * self.q4.m[r][c];
                        if record_tfsf {
                            p1_mat_entries.push((row, col, val));
                        }
                        if !row_dir
                            && !self.dirichlet_mask[col]
                            && let Some(slot) = csc_slot(self.sym_csc.as_ref(), row, col)
                        {
                            bg_vals[slot] += val;
                        }
                    }
                }
            }
        }

        // Port 1 transverse mode along y at ix_p1
        let eps_p1: Vec<f64> = (0..self.ny_total)
            .map(|iy| eps_re_grid[self.ix_p1 * self.ny_total + iy])
            .collect();
        let (dir_y_lo, dir_y_hi) = if prob.pml_y_cells > 0 || prob.polarization == Polarization::TeEz {
            (true, true)
        } else {
            (false, false)
        };
        let mode_in_idx = if prob.pml_y_cells == 0 && prob.polarization == Polarization::TeEz {
            prob.mode_in - 1
        } else {
            prob.mode_in
        };
        let (phi_in, m_phi_in, alpha_in) = transverse_wave_mode_1d(
            self.ny_total,
            self.dy,
            prob.polarization,
            &eps_p1,
            k0,
            mode_in_idx,
            dir_y_lo,
            dir_y_hi,
        )?;
        let beta_in = discrete_beta_q4(alpha_in, self.dx);

        // Port 2 transverse mode
        let (m_phi_out, beta_out, step_p2, coord_p2_a, coord_ref) = if !self.p2_is_y {
            let eps_p2: Vec<f64> = (0..self.ny_total)
                .map(|iy| eps_re_grid[self.p2_slice * self.ny_total + iy])
                .collect();
            let mode_out_idx = if prob.pml_y_cells == 0 && prob.polarization == Polarization::TeEz {
                prob.mode_out - 1
            } else {
                prob.mode_out
            };
            let (_, m_phi_out, alpha_out) = transverse_wave_mode_1d(
                self.ny_total,
                self.dy,
                prob.polarization,
                &eps_p2,
                k0,
                mode_out_idx,
                dir_y_lo,
                dir_y_hi,
            )?;
            let beta_out = discrete_beta_q4(alpha_out, self.dx);
            let x_p1 = (self.ix_p1 as f64 - prob.pml_x_cells as f64) * self.dx;
            let x_p2_a = (self.p2_slice as f64 - prob.pml_x_cells as f64 - 1.0) * self.dx;
            (m_phi_out, beta_out, self.dx, x_p2_a, x_p1)
        } else {
            let eps_p2: Vec<f64> = (0..self.nx_total)
                .map(|ix| eps_re_grid[ix * self.ny_total + self.p2_slice])
                .collect();
            let (_, m_phi_out, alpha_out) = transverse_wave_mode_1d(
                self.nx_total,
                self.dx,
                prob.polarization,
                &eps_p2,
                k0,
                prob.mode_out,
                true,
                true,
            )?;
            let beta_out = discrete_beta_q4(alpha_out, self.dy);
            let y_p2_a = (self.p2_slice as f64 - prob.pml_y_cells as f64 - 1.0) * self.dy;
            let y_ref = 0.5 * prob.width;
            (m_phi_out, beta_out, self.dy, y_p2_a, y_ref)
        };

        // Discrete TF/SF RHS
        let mut rhs = vec![C64::new(0.0, 0.0); self.ndof];
        let p1_sorted = build_tfsf_lookup_map(p1_mat_entries);
        let lookup = |r: usize, c: usize| lookup_sorted_entry(&p1_sorted, r, c);
        assemble_tfsf_rhs_x(
            self.nny,
            self.ny_total,
            prob.pml_x_cells,
            self.dx,
            self.ix_p1,
            beta_in,
            &phi_in,
            &lookup,
            &mut rhs,
        );
        for d in 0..self.ndof {
            if self.dirichlet_mask[d] {
                rhs[d] = C64::new(0.0, 0.0);
            }
        }

        let x_p1 = (self.ix_p1 as f64 - prob.pml_x_cells as f64) * self.dx;
        let x_m1_a = (self.ix_m1 as f64 - prob.pml_x_cells as f64 - 1.0) * self.dx;
        let v11 = build_port_projection_vector(
            self.ndof,
            self.nnx,
            self.nny,
            self.dx,
            beta_in,
            &m_phi_in,
            false,
            self.ix_m1,
            x_m1_a,
            x_p1,
            true,
            1.0,
        );
        let g_pow = if (beta_in - beta_out).norm() <= 1e-12 * beta_in.norm().max(1.0) {
            1.0
        } else if beta_in.re > 0.0 && beta_out.re > 0.0 {
            (beta_out.re / beta_in.re).sqrt()
        } else {
            0.0
        };
        let v21 = build_port_projection_vector(
            self.ndof,
            self.nnx,
            self.nny,
            step_p2,
            beta_out,
            &m_phi_out,
            self.p2_is_y,
            self.p2_slice,
            coord_p2_a,
            coord_ref,
            false,
            g_pow,
        );

        Ok(RfFreqPlan {
            k0,
            bg_vals,
            rhs,
            v11,
            v21,
            sy_over_sx,
            sx_over_sy,
            sx_sy,
            sig_loss_design,
        })
    }

    fn assemble_design_csc(
        &self,
        prob: &RfTopOptProblem,
        fp: &RfFreqPlan,
        rho_bar: &[f64],
    ) -> Result<Vec<C64>, String> {
        if rho_bar.len() != self.design_elems.len() {
            return Err(format!(
                "rho_bar length {} != design_elems length {}",
                rho_bar.len(),
                self.design_elems.len()
            ));
        }
        let law = MaterialLaw::ComplexDielectric {
            eps_void: prob.eps_void,
            eps_solid: prob.eps_solid,
            loss_imag: prob.loss_imag,
        };
        let k0_sq = fp.k0 * fp.k0;
        let mut vals = fp.bg_vals.clone();
        for (k, &rho) in rho_bar.iter().enumerate() {
            let (er, _) = law.eval_complex(rho);
            let eps_eff = er + fp.sig_loss_design[k];
            let (ax, ay, mc) = match prob.polarization {
                Polarization::TeEz => {
                    let inv_mu = C64::new(1.0 / prob.mu_r_design, 0.0);
                    (
                        inv_mu * fp.sy_over_sx[k],
                        inv_mu * fp.sx_over_sy[k],
                        -eps_eff * k0_sq * fp.sx_sy[k],
                    )
                }
                Polarization::TmHz => {
                    let inv_eps = C64::new(1.0, 0.0) / eps_eff;
                    (
                        inv_eps * fp.sy_over_sx[k],
                        inv_eps * fp.sx_over_sy[k],
                        -C64::new(prob.mu_r_design * k0_sq, 0.0) * fp.sx_sy[k],
                    )
                }
            };
            let slots = &self.design_csc_map[k];
            for r in 0..4 {
                for c in 0..4 {
                    let slot = slots[r * 4 + c];
                    if slot != usize::MAX {
                        vals[slot] +=
                            ax * self.q4.kx[r][c] + ay * self.q4.ky[r][c] + mc * self.q4.m[r][c];
                    }
                }
            }
        }
        Ok(vals)
    }

    fn accumulate_grad(
        &self,
        prob: &RfTopOptProblem,
        fp: &RfFreqPlan,
        rho_bar: &[f64],
        u: &[C64],
        lam: &[C64],
        c_scale: C64,
        grad_out: &mut [f64],
    ) {
        let law = MaterialLaw::ComplexDielectric {
            eps_void: prob.eps_void,
            eps_solid: prob.eps_solid,
            loss_imag: prob.loss_imag,
        };
        let k0_sq = fp.k0 * fp.k0;
        for (k, &(ix, iy)) in self.design_elems.iter().enumerate() {
            let (er, d_eps) = law.eval_complex(rho_bar[k]);
            let nodes = quad_nodes(ix, iy, self.nny);
            let ue = [u[nodes[0]], u[nodes[1]], u[nodes[2]], u[nodes[3]]];
            let le = [
                c_scale * lam[nodes[0]],
                c_scale * lam[nodes[1]],
                c_scale * lam[nodes[2]],
                c_scale * lam[nodes[3]],
            ];
            let mut dau = [C64::new(0.0, 0.0); 4];
            match prob.polarization {
                Polarization::TeEz => {
                    let c_m = -d_eps * k0_sq * fp.sx_sy[k];
                    for r in 0..4 {
                        let mut s = C64::new(0.0, 0.0);
                        for c in 0..4 {
                            s += C64::new(self.q4.m[r][c], 0.0) * ue[c];
                        }
                        dau[r] = c_m * s;
                    }
                }
                Polarization::TmHz => {
                    let eps_eff = er + fp.sig_loss_design[k];
                    let d_inv = -d_eps / (eps_eff * eps_eff);
                    let ax = d_inv * fp.sy_over_sx[k];
                    let ay = d_inv * fp.sx_over_sy[k];
                    for r in 0..4 {
                        let mut sx_u = C64::new(0.0, 0.0);
                        let mut sy_u = C64::new(0.0, 0.0);
                        for c in 0..4 {
                            sx_u += C64::new(self.q4.kx[r][c], 0.0) * ue[c];
                            sy_u += C64::new(self.q4.ky[r][c], 0.0) * ue[c];
                        }
                        dau[r] = ax * sx_u + ay * sy_u;
                    }
                }
            }
            grad_out[k] += wirtinger_elem_sensitivity(&le, &dau, 0.0);
        }
    }
}

/// Single-frequency S-parameter metrics returned by RF evaluators.
#[derive(Clone, Copy, Debug)]
pub struct RfFreqSample {
    pub freq_hz: f64,
    pub s11: C64,
    pub s21: C64,
    pub s11_sq: f64,
    pub s21_sq: f64,
    pub s11_db: f64,
    pub s21_db: f64,
    pub loss: f64,
}

/// Single-frequency RF evaluation with separate exact gradients for $|S_{11}|^2$ and $|S_{21}|^2$.
#[derive(Clone, Debug)]
pub struct RfSingleFreqEval {
    pub sample: RfFreqSample,
    pub d_s11_sq_d_rho: Vec<f64>,
    pub d_s21_sq_d_rho: Vec<f64>,
    pub field: Vec<C64>,
    pub nx_total: usize,
    pub ny_total: usize,
    pub dx: f64,
    pub dy: f64,
}

/// Evaluates a single RF frequency at physical densities `rho_bar` and computes exact Wirtinger
/// gradients $d|S_{11}|^2/d\bar{\rho}$ and $d|S_{21}|^2/d\bar{\rho}$ (when `need_grads` is true)
/// using a single sparse LU factorization.
pub fn eval_rf_single_frequency(
    prob: &RfTopOptProblem,
    rho_bar: &[f64],
    freq_hz: f64,
    need_grads: bool,
    cache: &mut SparseComplexCache,
) -> Result<RfSingleFreqEval, String> {
    let plan = RfGridPlan::build_base(prob)?;
    let fp = plan.build_freq_plan(prob, freq_hz)?;
    let vals = plan.assemble_design_csc(prob, &fp, rho_bar)?;
    let epoch = ((plan.nx_total as u64) << 32) ^ (plan.ny_total as u64);
    let lu = cache.factor_csc(plan.ndof, epoch, plan.sym_csc.as_ref(), &vals)?;
    let u = solve_lu_col(
        &lu,
        &fp.rhs,
        false,
        "non-finite complex forward solution (singular wave matrix?)",
    )?;

    let s11 = dot_u_c64(&fp.v11, &u);
    let s21 = dot_u_c64(&fp.v21, &u);
    let s11_sq = s11.norm_sqr();
    let s21_sq = s21.norm_sqr();
    let mut g11 = vec![0.0; plan.design_elems.len()];
    let mut g21 = vec![0.0; plan.design_elems.len()];

    if need_grads {
        let mut r11 = vec![C64::new(0.0, 0.0); plan.ndof];
        let mut r21 = vec![C64::new(0.0, 0.0); plan.ndof];
        for i in 0..plan.ndof {
            if !plan.dirichlet_mask[i] {
                r11[i] = fp.v11[i];
                r21[i] = fp.v21[i];
            }
        }
        let lams = solve_lu_multi_cols(
            &lu,
            &[&r11, &r21],
            true,
            "non-finite complex adjoint solution",
        )?;
        plan.accumulate_grad(prob, &fp, rho_bar, &u, &lams[0], s11.conj(), &mut g11);
        plan.accumulate_grad(prob, &fp, rho_bar, &u, &lams[1], s21.conj(), &mut g21);
    }

    Ok(RfSingleFreqEval {
        sample: RfFreqSample {
            freq_hz,
            s11,
            s21,
            s11_sq,
            s21_sq,
            s11_db: 10.0 * s11_sq.max(1e-300).log10(),
            s21_db: 10.0 * s21_sq.max(1e-300).log10(),
            loss: 1.0 - s21_sq,
        },
        d_s11_sq_d_rho: g11,
        d_s21_sq_d_rho: g21,
        field: u,
        nx_total: plan.nx_total,
        ny_total: plan.ny_total,
        dx: plan.dx,
        dy: plan.dy,
    })
}

/// Multi-frequency evaluation result for [`RfTopOptProblem`].
#[derive(Clone, Debug)]
pub struct RfObjectiveEval {
    pub objective: f64,
    pub grad_rho_bar: Vec<f64>,
    pub samples: Vec<RfFreqSample>,
    pub mid_field: Vec<C64>,
}

fn rf_loss_and_adj_weights(s11: C64, s21: C64, target: RfFreqTarget) -> (f64, C64, C64) {
    let s11_sq = s11.norm_sqr();
    let s21_sq = s21.norm_sqr();
    match target {
        RfFreqTarget::MaximizeTransmission { weight } => (
            weight * (1.0 - s21_sq),
            C64::new(0.0, 0.0),
            C64::new(-weight, 0.0) * s21.conj(),
        ),
        RfFreqTarget::MinimizeReflection { weight } => (
            weight * s11_sq,
            C64::new(weight, 0.0) * s11.conj(),
            C64::new(0.0, 0.0),
        ),
        RfFreqTarget::MaximizeReflection { weight } => (
            weight * (1.0 - s11_sq),
            C64::new(-weight, 0.0) * s11.conj(),
            C64::new(0.0, 0.0),
        ),
        RfFreqTarget::MinimizeTransmission { weight } => (
            weight * s21_sq,
            C64::new(0.0, 0.0),
            C64::new(weight, 0.0) * s21.conj(),
        ),
        RfFreqTarget::MatchTransmissionPower { target_t2, weight } => {
            let diff = s21_sq - target_t2;
            (
                weight * diff * diff,
                C64::new(0.0, 0.0),
                C64::new(2.0 * weight * diff, 0.0) * s21.conj(),
            )
        }
        RfFreqTarget::MatchSParams { target_s11, target_s21, w11, w21 } => {
            let d11 = s11 - target_s11;
            let d21 = s21 - target_s21;
            (
                w11 * d11.norm_sqr() + w21 * d21.norm_sqr(),
                C64::new(w11, 0.0) * d11.conj(),
                C64::new(w21, 0.0) * d21.conj(),
            )
        }
    }
}

struct RfCachedFreq {
    lu: Lu<usize, C64>,
    u: Vec<C64>,
    c11: C64,
    c21: C64,
}

struct RfPrimalCache {
    rho_bar: Vec<f64>,
    loss_imag: f64,
    freqs: Vec<RfCachedFreq>,
    objective: f64,
    samples: Vec<RfFreqSample>,
    mid_field: Vec<C64>,
}

fn solve_rf_single_adjoint(
    prob: &RfTopOptProblem,
    plan: &RfGridPlan,
    fp: &RfFreqPlan,
    lu: &Lu<usize, C64>,
    u: &[C64],
    rho_bar: &[f64],
    c11: C64,
    c21: C64,
) -> Result<Vec<f64>, String> {
    let mut gf = vec![0.0; plan.design_elems.len()];
    if c11 == C64::new(0.0, 0.0) && c21 == C64::new(0.0, 0.0) {
        return Ok(gf);
    }
    let mut adj_rhs = vec![C64::new(0.0, 0.0); plan.ndof];
    for i in 0..plan.ndof {
        if !plan.dirichlet_mask[i] {
            adj_rhs[i] = c11 * fp.v11[i] + c21 * fp.v21[i];
        }
    }
    let lam = solve_lu_col(lu, &adj_rhs, true, "non-finite complex adjoint solution")?;
    plan.accumulate_grad(prob, fp, rho_bar, u, &lam, C64::new(1.0, 0.0), &mut gf);
    Ok(gf)
}

fn eval_rf_with_plan(
    prob: &RfTopOptProblem,
    plan: &RfGridPlan,
    rho_bar: &[f64],
    need_grads: bool,
    sym_lu: &Arc<SymbolicLu<usize>>,
    primal_cache: Option<&mut Option<RfPrimalCache>>,
) -> Result<RfObjectiveEval, String> {
    let nf = prob.frequencies.len();
    let mid_idx = nf / 2;
    let use_par = nf > 1 && rayon::current_thread_index().is_none();

    if let Some(Some(pc)) = primal_cache.as_deref()
        && pc.rho_bar == rho_bar
        && pc.loss_imag == prob.loss_imag
    {
        if !need_grads {
            return Ok(RfObjectiveEval {
                objective: pc.objective,
                grad_rho_bar: vec![0.0; plan.design_elems.len()],
                samples: pc.samples.clone(),
                mid_field: pc.mid_field.clone(),
            });
        }
        let losses: Vec<f64> = pc.samples.iter().map(|s| s.loss).collect();
        let (objective, agg_w) = aggregate_losses(&losses, prob.aggregation)?;
        let per_freq_grads = if use_par {
            plan.freq_plans
                .par_iter()
                .zip(&pc.freqs)
                .map(|(fp, cf)| {
                    solve_rf_single_adjoint(prob, plan, fp, &cf.lu, &cf.u, rho_bar, cf.c11, cf.c21)
                })
                .collect::<Result<Vec<_>, String>>()?
        } else {
            plan.freq_plans
                .iter()
                .zip(&pc.freqs)
                .map(|(fp, cf)| {
                    solve_rf_single_adjoint(prob, plan, fp, &cf.lu, &cf.u, rho_bar, cf.c11, cf.c21)
                })
                .collect::<Result<Vec<_>, String>>()?
        };
        let grad_rho_bar = aggregate_freq_grads(plan.design_elems.len(), &per_freq_grads, &agg_w);
        return Ok(RfObjectiveEval {
            objective,
            grad_rho_bar,
            samples: pc.samples.clone(),
            mid_field: pc.mid_field.clone(),
        });
    }

    let keep_cache = primal_cache.is_some();
    let eval_one = |k: usize, fp: &RfFreqPlan, spec: &RfFreqSpec| -> Result<(RfFreqSample, Vec<f64>, Option<Vec<C64>>, Option<RfCachedFreq>), String> {
        let vals = plan.assemble_design_csc(prob, fp, rho_bar)?;
        let lu = factor_csc_with_sym(plan.sym_csc.as_ref(), &vals, sym_lu.as_ref())?;
        let u = solve_lu_col(
            &lu,
            &fp.rhs,
            false,
            "non-finite complex forward solution (singular wave matrix?)",
        )?;
        let s11 = dot_u_c64(&fp.v11, &u);
        let s21 = dot_u_c64(&fp.v21, &u);
        let s11_sq = s11.norm_sqr();
        let s21_sq = s21.norm_sqr();
        let (loss, c11, c21) = rf_loss_and_adj_weights(s11, s21, spec.target);
        let sample = RfFreqSample {
            freq_hz: spec.freq_hz,
            s11,
            s21,
            s11_sq,
            s21_sq,
            s11_db: 10.0 * s11_sq.max(1e-300).log10(),
            s21_db: 10.0 * s21_sq.max(1e-300).log10(),
            loss,
        };
        let gf = if need_grads {
            solve_rf_single_adjoint(prob, plan, fp, &lu, &u, rho_bar, c11, c21)?
        } else {
            Vec::new()
        };
        let field_opt = if !keep_cache && k == mid_idx {
            Some(u.clone())
        } else {
            None
        };
        let cached = if keep_cache {
            Some(RfCachedFreq {
                lu,
                u,
                c11,
                c21,
            })
        } else {
            None
        };
        Ok((sample, gf, field_opt, cached))
    };

    let items = if use_par {
        plan.freq_plans
            .par_iter()
            .zip(&prob.frequencies)
            .enumerate()
            .map(|(k, (fp, spec))| eval_one(k, fp, spec))
            .collect::<Result<Vec<_>, String>>()?
    } else {
        plan.freq_plans
            .iter()
            .zip(&prob.frequencies)
            .enumerate()
            .map(|(k, (fp, spec))| eval_one(k, fp, spec))
            .collect::<Result<Vec<_>, String>>()?
    };

    let mut losses = Vec::with_capacity(nf);
    let mut samples = Vec::with_capacity(nf);
    let mut per_freq_grads = if need_grads {
        Vec::with_capacity(nf)
    } else {
        Vec::new()
    };
    let mut mid_field = Vec::new();
    let mut cached_freqs = if keep_cache {
        Vec::with_capacity(nf)
    } else {
        Vec::new()
    };

    for (k, (sample, gf, field_opt, cached_opt)) in items.into_iter().enumerate() {
        losses.push(sample.loss);
        samples.push(sample);
        if need_grads {
            per_freq_grads.push(gf);
        }
        if let Some(cf) = cached_opt {
            if k == mid_idx {
                mid_field = cf.u.clone();
            }
            cached_freqs.push(cf);
        } else if let Some(f) = field_opt {
            mid_field = f;
        }
    }

    let (objective, agg_w) = aggregate_losses(&losses, prob.aggregation)?;
    let grad_rho_bar = if need_grads {
        aggregate_freq_grads(plan.design_elems.len(), &per_freq_grads, &agg_w)
    } else {
        vec![0.0; plan.design_elems.len()]
    };

    if let Some(pc_slot) = primal_cache {
        *pc_slot = Some(RfPrimalCache {
            rho_bar: rho_bar.to_vec(),
            loss_imag: prob.loss_imag,
            freqs: cached_freqs,
            objective,
            samples: samples.clone(),
            mid_field: mid_field.clone(),
        });
    }

    Ok(RfObjectiveEval {
        objective,
        grad_rho_bar,
        samples,
        mid_field,
    })
}

/// Evaluates the multi-frequency objective and exact Wirtinger gradient for [`RfTopOptProblem`].
pub fn eval_rf_objective(
    prob: &RfTopOptProblem,
    rho_bar: &[f64],
    need_grads: bool,
    cache: &mut SparseComplexCache,
) -> Result<RfObjectiveEval, String> {
    let plan = RfGridPlan::build_with_freqs(prob, false)?;
    let epoch = ((plan.nx_total as u64) << 32) ^ (plan.ny_total as u64);
    let sym_lu = cache.get_or_build_sym_lu(plan.ndof, epoch, plan.sym_csc.as_ref())?;
    eval_rf_with_plan(prob, &plan, rho_bar, need_grads, &sym_lu, None)
}

/// Output of [`solve_rf_topopt`].
#[derive(Clone, Debug)]
pub struct RfTopOptResult {
    pub design_rho: Vec<f64>,
    pub filtered_rho: Vec<f64>,
    pub physical_rho: Vec<f64>,
    pub design_elem_coords: Vec<[f64; 2]>,
    pub design_elem_indices: Vec<(usize, usize)>,
    pub objective: f64,
    pub objective_history: Vec<f64>,
    pub volume_fraction: f64,
    pub initial_samples: Vec<RfFreqSample>,
    pub samples: Vec<RfFreqSample>,
    pub field: Vec<C64>,
    pub nx_total: usize,
    pub ny_total: usize,
    pub dx: f64,
    pub dy: f64,
    pub converged: bool,
    pub iterations: usize,
}

#[inline]
fn rf_iter_loss_imag(base_loss_imag: f64, iter: usize, max_iter: usize) -> f64 {
    if base_loss_imag <= 0.0 || max_iter <= 1 {
        return 0.0;
    }
    let lossless_tail = (max_iter / 10).max(2).min(max_iter - 1);
    let cutoff = max_iter - lossless_tail;
    if iter >= cutoff {
        0.0
    } else {
        base_loss_imag * (1.0 - iter as f64 / cutoff as f64)
    }
}

/// Runs density-filtered, Heaviside-projected MMA/GCMMA optimization on [`RfTopOptProblem`].
pub fn solve_rf_topopt(prob: &RfTopOptProblem) -> Result<RfTopOptResult, String> {
    let plan = RfGridPlan::build_with_freqs(prob, true)?;
    let sym_lu = plan
        .sym_lu
        .as_ref()
        .expect("RfGridPlan::build_with_freqs(true) populates sym_lu")
        .clone();
    let filter = build_q4_design_filter(
        prob.opt.filter,
        plan.nnx,
        plan.nny,
        prob.pml_x_cells,
        prob.pml_y_cells,
        plan.dx,
        plan.dy,
        &plan.design_elems,
    )?;
    let n_design = plan.design_elems.len();
    let default_init: Vec<f64> = if prob.mode_in != prob.mode_out {
        plan.design_elems
            .iter()
            .map(|&(_, iy)| {
                let yc = (iy as f64 - prob.pml_y_cells as f64 + 0.5) * plan.dy;
                if yc < 0.5 * prob.width { 0.65 } else { 0.35 }
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut primal_cache: Option<RfPrimalCache> = None;
    let mut initial_samples: Option<Vec<RfFreqSample>> = None;
    let mut iter_prob = prob.clone();
    let max_iter = prob.opt.max_iter;
    let base_loss = prob.loss_imag;
    let (x, x_tilde, rho_bar, mut history, converged, iterations) = run_mma_wave_loop(
        &prob.opt,
        &filter,
        n_design,
        &default_init,
        |iter| {
            iter > 0
                && rf_iter_loss_imag(base_loss, iter - 1, max_iter) > 0.0
                && rf_iter_loss_imag(base_loss, iter, max_iter) == 0.0
        },
        |iter| rf_iter_loss_imag(base_loss, iter, max_iter) == 0.0,
        |iter, rb, need_grad| {
            iter_prob.loss_imag = rf_iter_loss_imag(base_loss, iter, max_iter);
            let ev = eval_rf_with_plan(
                &iter_prob,
                &plan,
                rb,
                need_grad,
                &sym_lu,
                Some(&mut primal_cache),
            )?;
            if iter == 0 && initial_samples.is_none() {
                initial_samples = Some(ev.samples.clone());
            }
            Ok((ev.objective, ev.grad_rho_bar))
        },
    )?;
    let mut lossless_prob = prob.clone();
    lossless_prob.loss_imag = 0.0;
    let final_eval = eval_rf_with_plan(
        &lossless_prob,
        &plan,
        &rho_bar,
        false,
        &sym_lu,
        Some(&mut primal_cache),
    )?;
    if let Some(last) = history.last_mut() {
        *last = final_eval.objective;
    }
    let coords = plan
        .design_elems
        .iter()
        .map(|&(ix, iy)| {
            [
                (ix as f64 - prob.pml_x_cells as f64 + 0.5) * plan.dx,
                (iy as f64 - prob.pml_y_cells as f64 + 0.5) * plan.dy,
            ]
        })
        .collect();
    let volume_fraction = rho_bar.iter().sum::<f64>() / n_design as f64;
    Ok(RfTopOptResult {
        design_rho: x,
        filtered_rho: x_tilde,
        physical_rho: rho_bar,
        design_elem_coords: coords,
        design_elem_indices: plan.design_elems,
        objective: final_eval.objective,
        objective_history: history,
        volume_fraction,
        initial_samples: initial_samples.unwrap_or_default(),
        samples: final_eval.samples,
        field: final_eval.mid_field,
        nx_total: plan.nx_total,
        ny_total: plan.ny_total,
        dx: plan.dx,
        dy: plan.dy,
        converged,
        iterations,
    })
}



// ============================================================================
// 4. Acoustic 2D Duct / Muffler / Barrier Inverse Design (`AcousticTopOptProblem`)
// ============================================================================

/// Inverse density and inverse bulk modulus interpolation law (Dühring, Jensen & Sigmund 2008).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AcousticMaterialLaw {
    /// Rational Approximation of Material Properties (Stolpe & Svanberg 2001):
    /// $g(\bar{\rho}) = \frac{\bar{\rho}}{1 + q(1 - \bar{\rho})}$.
    Ramp { q: f64 },
    /// Power-law SIMP: $g(\bar{\rho}) = \bar{\rho}^p$.
    Simp { p: f64 },
    /// Linear interpolation between $(\rho_0^{-1}, K_0^{-1})$ and $(\rho_s^{-1}, K_s^{-1})$.
    Linear,
}

impl AcousticMaterialLaw {
    /// Returns `(inv_rho_eff, d_inv_rho_eff_d_rho, inv_k_eff, d_inv_k_eff_d_rho)`.
    pub fn eval(
        self,
        rho_bar: f64,
        rho_air: f64,
        k_air: f64,
        rho_solid: f64,
        k_solid: f64,
    ) -> (f64, f64, f64, f64) {
        let (inv_r0, inv_rs) = (1.0 / rho_air, 1.0 / rho_solid);
        let (inv_k0, inv_ks) = (1.0 / k_air, 1.0 / k_solid);
        let (law_r, law_k) = match self {
            AcousticMaterialLaw::Ramp { q } => (
                MaterialLaw::Ramp { e0: inv_rs, e_min: inv_r0, q },
                MaterialLaw::Ramp { e0: inv_ks, e_min: inv_k0, q },
            ),
            AcousticMaterialLaw::Simp { p } => (
                MaterialLaw::Simp { e0: inv_rs, e_min: inv_r0, p },
                MaterialLaw::Simp { e0: inv_ks, e_min: inv_k0, p },
            ),
            AcousticMaterialLaw::Linear => (
                MaterialLaw::Simp { e0: inv_rs, e_min: inv_r0, p: 1.0 },
                MaterialLaw::Simp { e0: inv_ks, e_min: inv_k0, p: 1.0 },
            ),
        };
        let (ir, dir) = law_r.eval(rho_bar);
        let (ik, dik) = law_k.eval(rho_bar);
        (ir, dir, ik, dik)
    }
}

/// Acoustic domain boundary and excitation configuration.
#[derive(Clone, Debug, PartialEq)]
pub enum AcousticBoundaryConfig {
    /// 2D duct with rigid top/bottom walls ($\partial p/\partial n = 0$), UPML inlet/outlet,
    /// TF/SF mode excitation (`mode_in = 0` plane wave), and modal transmission extraction.
    Duct {
        mode_in: usize,
        mode_out: usize,
        port1_offset_cells: usize,
        port2_offset_cells: usize,
    },
    /// 2D semi-infinite half-space over rigid ground ($y = 0$), left/right/top UPMLs,
    /// monopole source $j\omega Q \delta(\mathbf{x} - \mathbf{x}_s)$, and listener integration box.
    HalfSpaceBarrier {
        source_xy: [f64; 2],
        /// 2D source strength per unit depth $Q$ [m^2/s].
        source_q_m2_s: f64,
        /// Listener zone `[x_min, x_max, y_min, y_max]` [m].
        listener_box: [f64; 4],
    },
}

/// Objective function for [`AcousticTopOptProblem`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AcousticObjective {
    /// Minimize $w |T(f)|^2$ (reactive muffler / silencer).
    MinimizeTransmittedPower { weight: f64 },
    /// Minimize $w \cdot 10\log_{10}(|T(f)|^2 + \epsilon) = -w\,\text{TL}(f)$.
    MaximizeTransmissionLoss { reg_eps: f64, weight: f64 },
    /// Minimize $w \cdot \frac{1}{|\Omega_z|}\int_{\Omega_z} |p|^2 \, dA$ (sound barrier / baffle).
    MinimizeZonePressureSq { weight: f64 },
}

/// Frequency sample for [`AcousticTopOptProblem`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticFreqSpec {
    pub freq_hz: f64,
    pub weight: f64,
}

/// Configuration for 2D acoustic Helmholtz duct / muffler / barrier topology optimization.
#[derive(Clone, Debug)]
pub struct AcousticTopOptProblem {
    pub length: f64,
    pub height: f64,
    pub nx_phys: usize,
    pub ny_phys: usize,
    pub pml_cells: usize,
    pub pml_order: u32,
    pub pml_kappa: f64,
    /// Fluid (air) density $\rho_0$ [kg/m^3] (default `1.225`).
    pub rho_air: f64,
    /// Fluid (air) sound speed $c_0$ [m/s] (default `343.0`).
    pub c_air: f64,
    /// Rigid solid obstacle density $\rho_s \gg \rho_0$ [kg/m^3] (default `2700.0`).
    pub rho_solid: f64,
    /// Rigid solid bulk modulus $K_s \gg K_0$ [Pa] (default `70.0e9`).
    pub k_solid: f64,
    pub material_law: AcousticMaterialLaw,
    pub boundary: AcousticBoundaryConfig,
    /// Union of rectangular design regions `[x_d0, x_d1, y_d0, y_d1]` [m].
    pub design_boxes: Vec<[f64; 4]>,
    /// Optional keep-out air corridors `[x_0, x_1, y_0, y_1]` [m] subtracted from `design_boxes`.
    pub passive_air_boxes: Vec<[f64; 4]>,
    pub objective: AcousticObjective,
    pub frequencies: Vec<AcousticFreqSpec>,
    pub aggregation: MultiFreqAggregation,
    pub opt: WaveOptimizerConfig,
}

impl AcousticTopOptProblem {
    /// 2D reactive acoustic duct muffler preset (`1.0 m x 0.30 m`) with an unobstructed central
    /// air corridor (`y in [0.30 H, 0.70 H]`) and upper/lower side-branch design chambers.
    pub fn duct_muffler_2d(freqs_hz: &[f64], max_vol_frac: f64) -> Self {
        let length = 1.0;
        let height = 0.30;
        let nx_phys = 32;
        let ny_phys = 10;
        let dx = length / nx_phys as f64;
        let w = 1.0 / freqs_hz.len().max(1) as f64;
        let frequencies = freqs_hz
            .iter()
            .map(|&f| AcousticFreqSpec { freq_hz: f, weight: w })
            .collect();
        let mut opt = WaveOptimizerConfig::with_cell_size(dx);
        opt.max_vol_frac = Some(max_vol_frac);
        opt.init_rho = (0.85 * max_vol_frac).clamp(0.1, 0.8);
        Self {
            length,
            height,
            nx_phys,
            ny_phys,
            pml_cells: 6,
            pml_order: 3,
            pml_kappa: 1.0,
            rho_air: 1.225,
            c_air: 343.0,
            rho_solid: 2700.0,
            k_solid: 70.0e9,
            material_law: AcousticMaterialLaw::Ramp { q: 3.0 },
            boundary: AcousticBoundaryConfig::Duct {
                mode_in: 0,
                mode_out: 0,
                port1_offset_cells: 4,
                port2_offset_cells: 3,
            },
            design_boxes: vec![[8.0 * dx, 24.0 * dx, 0.0, height]],
            passive_air_boxes: vec![[8.0 * dx, 24.0 * dx, 0.30 * height, 0.70 * height]],
            objective: AcousticObjective::MinimizeTransmittedPower { weight: 1.0 },
            frequencies,
            aggregation: MultiFreqAggregation::WeightedSum,
            opt,
        }
    }

    /// 2D outdoor acoustic sound barrier preset (`2.4 m x 1.2 m`) over rigid ground ($y=0$)
    /// with 3-sided UPML, left-side monopole source, central barrier design box, and right-side
    /// listener zone.
    pub fn sound_barrier_2d(freqs_hz: &[f64], max_vol_frac: f64) -> Self {
        let length = 2.4;
        let height = 1.2;
        let nx_phys = 24;
        let ny_phys = 12;
        let dx = length / nx_phys as f64;
        let w = 1.0 / freqs_hz.len().max(1) as f64;
        let frequencies = freqs_hz
            .iter()
            .map(|&f| AcousticFreqSpec { freq_hz: f, weight: w })
            .collect();
        let mut opt = WaveOptimizerConfig::with_cell_size(dx);
        opt.max_vol_frac = Some(max_vol_frac);
        opt.init_rho = (0.9 * max_vol_frac).clamp(0.1, 0.8);
        Self {
            length,
            height,
            nx_phys,
            ny_phys,
            pml_cells: 6,
            pml_order: 3,
            pml_kappa: 1.0,
            rho_air: 1.225,
            c_air: 343.0,
            rho_solid: 2700.0,
            k_solid: 70.0e9,
            material_law: AcousticMaterialLaw::Ramp { q: 3.0 },
            boundary: AcousticBoundaryConfig::HalfSpaceBarrier {
                source_xy: [0.4, 0.2],
                source_q_m2_s: 1e-2,
                listener_box: [1.6, 2.2, 0.0, 0.5],
            },
            design_boxes: vec![[1.0, 1.4, 0.0, 0.6]],
            passive_air_boxes: Vec::new(),
            objective: AcousticObjective::MinimizeZonePressureSq { weight: 1.0 },
            frequencies,
            aggregation: MultiFreqAggregation::WeightedSum,
            opt,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if !(self.length > 0.0 && self.height > 0.0 && self.length.is_finite() && self.height.is_finite()) {
            return Err("AcousticTopOptProblem length and height must be positive and finite".into());
        }
        if self.nx_phys < 8 || self.ny_phys < 2 {
            return Err("AcousticTopOptProblem requires nx_phys >= 8 and ny_phys >= 2".into());
        }
        if self.pml_cells < 2 || self.pml_order == 0 || self.pml_kappa < 1.0 {
            return Err("AcousticTopOptProblem invalid UPML parameters".into());
        }
        if !(self.rho_air > 0.0 && self.c_air > 0.0 && self.rho_solid > 0.0 && self.k_solid > 0.0) {
            return Err("AcousticTopOptProblem densities, sound speed, and bulk modulus must be > 0".into());
        }
        if self.frequencies.is_empty() || self.frequencies.iter().any(|f| !(f.freq_hz > 0.0 && f.freq_hz.is_finite())) {
            return Err("AcousticTopOptProblem requires positive finite frequencies".into());
        }
        match &self.boundary {
            AcousticBoundaryConfig::Duct {
                port1_offset_cells,
                port2_offset_cells,
                ..
            } => {
                if *port1_offset_cells < 3
                    || *port2_offset_cells < 3
                    || port1_offset_cells + port2_offset_cells + 3 > self.nx_phys
                {
                    return Err("Acoustic duct length too short for TF/SF port1 and port2".into());
                }
                if matches!(self.objective, AcousticObjective::MinimizeZonePressureSq { .. }) {
                    return Err("MinimizeZonePressureSq requires HalfSpaceBarrier boundary config".into());
                }
            }
            AcousticBoundaryConfig::HalfSpaceBarrier {
                source_xy,
                listener_box,
                ..
            } => {
                if !(0.0..=self.length).contains(&source_xy[0])
                    || !(0.0..=self.height).contains(&source_xy[1])
                {
                    return Err("HalfSpaceBarrier source_xy must lie inside physical domain".into());
                }
                if listener_box[0] >= listener_box[1] || listener_box[2] >= listener_box[3] {
                    return Err("HalfSpaceBarrier listener_box must have positive extent".into());
                }
                if !matches!(self.objective, AcousticObjective::MinimizeZonePressureSq { .. }) {
                    return Err("HalfSpaceBarrier requires MinimizeZonePressureSq objective".into());
                }
            }
        }
        if self.design_boxes.is_empty() {
            return Err("AcousticTopOptProblem requires at least one design box".into());
        }
        Ok(())
    }
}

fn point_in_boxes(xc: f64, yc: f64, boxes: &[[f64; 4]]) -> bool {
    boxes
        .iter()
        .any(|b| xc >= b[0] && xc <= b[1] && yc >= b[2] && yc <= b[3])
}

struct AcousticFreqPlan {
    freq_hz: f64,
    omega: f64,
    bg_vals: Vec<C64>,
    rhs: Vec<C64>,
    duct_vecs: Option<(Vec<C64>, Vec<C64>)>,
    sy_over_sx: Vec<C64>,
    sx_over_sy: Vec<C64>,
    sx_sy: Vec<C64>,
}

struct AcousticGridPlan {
    nx_total: usize,
    ny_total: usize,
    pml_x: usize,
    pml_y_top: usize,
    nnx: usize,
    nny: usize,
    ndof: usize,
    dx: f64,
    dy: f64,
    q4: Q4RefMatrices,
    design_elems: Vec<(usize, usize)>,
    design_id_grid: Vec<Option<usize>>,
    zone_elems: Vec<(usize, usize)>,
    zone_area: f64,
    dirichlet_mask: Vec<bool>,
    sym_csc: SymbolicSparseColMat<usize>,
    design_csc_map: Vec<[usize; 16]>,
    freq_plans: Vec<AcousticFreqPlan>,
    sym_lu: Option<Arc<SymbolicLu<usize>>>,
}

struct AcousticCachedFreq {
    lu: Lu<usize, C64>,
    p: Vec<C64>,
}

struct AcousticPrimalCache {
    rho_bar: Vec<f64>,
    freqs: Vec<AcousticCachedFreq>,
    objective: f64,
    samples: Vec<AcousticFreqSample>,
    mid_field: Vec<C64>,
}

impl AcousticGridPlan {
    #[cfg(test)]
    fn build(prob: &AcousticTopOptProblem) -> Result<Self, String> {
        Self::build_with_freqs(prob, false)
    }

    fn build_base(prob: &AcousticTopOptProblem) -> Result<Self, String> {
        prob.validate()?;
        let dx = prob.length / prob.nx_phys as f64;
        let dy = prob.height / prob.ny_phys as f64;
        let pml_x = prob.pml_cells;
        let pml_y_top = match prob.boundary {
            AcousticBoundaryConfig::Duct { .. } => 0,
            AcousticBoundaryConfig::HalfSpaceBarrier { .. } => prob.pml_cells,
        };
        let nx_total = prob.nx_phys + 2 * pml_x;
        let ny_total = prob.ny_phys + pml_y_top;
        let nnx = nx_total + 1;
        let nny = ny_total + 1;
        let ndof = nnx * nny;

        let mut design_elems = Vec::new();
        let mut design_id_grid = vec![None; nx_total * ny_total];
        let mut zone_elems = Vec::new();
        let mut zone_area = 0.0;

        let (src_cell, duct_ports) = match &prob.boundary {
            AcousticBoundaryConfig::Duct {
                port1_offset_cells,
                port2_offset_cells,
                ..
            } => {
                let ix_p1 = pml_x + port1_offset_cells;
                let ix_m1 = ix_p1 - 2;
                let ix_p2 = pml_x + prob.nx_phys - port2_offset_cells;
                (None, Some((ix_m1, ix_p1, ix_p2)))
            }
            AcousticBoundaryConfig::HalfSpaceBarrier { source_xy, .. } => {
                let ex = ((source_xy[0] / dx).floor() as usize).min(prob.nx_phys - 1) + pml_x;
                let ey = ((source_xy[1] / dy).floor() as usize).min(prob.ny_phys - 1);
                (Some((ex, ey)), None)
            }
        };

        for ix in pml_x..(pml_x + prob.nx_phys) {
            let xc = (ix as f64 - pml_x as f64 + 0.5) * dx;
            for iy in 0..prob.ny_phys {
                let yc = (iy as f64 + 0.5) * dy;
                if point_in_boxes(xc, yc, &prob.design_boxes)
                    && !point_in_boxes(xc, yc, &prob.passive_air_boxes)
                {
                    if let Some((_ix_m1, ix_p1, ix_p2)) = duct_ports
                        && (ix <= ix_p1 || ix >= ix_p2 - 1)
                    {
                        return Err(
                            "AcousticTopOptProblem design region must lie strictly between duct ports"
                                .into(),
                        );
                    }
                    if let Some((sx, sy)) = src_cell
                        && ix == sx
                        && iy == sy
                    {
                        return Err(
                            "AcousticTopOptProblem design region cannot contain monopole source"
                                .into(),
                        );
                    }
                    let id = design_elems.len();
                    design_elems.push((ix, iy));
                    design_id_grid[ix * ny_total + iy] = Some(id);
                }
                if let AcousticBoundaryConfig::HalfSpaceBarrier { listener_box, .. } =
                    &prob.boundary
                    && xc >= listener_box[0]
                    && xc <= listener_box[1]
                    && yc >= listener_box[2]
                    && yc <= listener_box[3]
                {
                    zone_elems.push((ix, iy));
                    zone_area += dx * dy;
                }
            }
        }
        if design_elems.is_empty() {
            return Err("AcousticTopOptProblem design region contains zero elements".into());
        }
        if matches!(
            prob.boundary,
            AcousticBoundaryConfig::HalfSpaceBarrier { .. }
        ) && zone_elems.is_empty()
        {
            return Err("HalfSpaceBarrier listener_box contains zero elements".into());
        }

        let mut dirichlet_mask = vec![false; ndof];
        for iy in 0..nny {
            dirichlet_mask[iy] = true;
            dirichlet_mask[nx_total * nny + iy] = true;
        }
        if pml_y_top > 0 {
            for ix in 0..nnx {
                dirichlet_mask[ix * nny + ny_total] = true;
            }
        }

        let (sym_csc, design_csc_map) = build_q4_csc_pattern(
            nx_total,
            ny_total,
            nny,
            ndof,
            &dirichlet_mask,
            &design_elems,
        )?;

        Ok(Self {
            nx_total,
            ny_total,
            pml_x,
            pml_y_top,
            nnx,
            nny,
            ndof,
            dx,
            dy,
            q4: Q4RefMatrices::new(dx, dy),
            design_elems,
            design_id_grid,
            zone_elems,
            zone_area,
            dirichlet_mask,
            sym_csc,
            design_csc_map,
            freq_plans: Vec::new(),
            sym_lu: None,
        })
    }

    fn build_with_freqs(prob: &AcousticTopOptProblem, build_sym_lu: bool) -> Result<Self, String> {
        let mut plan = Self::build_base(prob)?;
        let use_par = prob.frequencies.len() > 1 && rayon::current_thread_index().is_none();
        let freq_plans = if use_par {
            prob.frequencies
                .par_iter()
                .map(|&spec| plan.build_freq_plan(prob, spec.freq_hz))
                .collect::<Result<Vec<_>, String>>()?
        } else {
            prob.frequencies
                .iter()
                .map(|&spec| plan.build_freq_plan(prob, spec.freq_hz))
                .collect::<Result<Vec<_>, String>>()?
        };
        plan.freq_plans = freq_plans;
        if build_sym_lu {
            let sym = SymbolicLu::try_new(plan.sym_csc.as_ref())
                .map_err(|e| format!("complex symbolic LU failed: {e:?}"))?;
            plan.sym_lu = Some(Arc::new(sym));
        }
        Ok(plan)
    }

    fn build_freq_plan(
        &self,
        prob: &AcousticTopOptProblem,
        freq_hz: f64,
    ) -> Result<AcousticFreqPlan, String> {
        let omega = 2.0 * PI * freq_hz;
        let k0 = omega / prob.c_air;
        let k_air = prob.rho_air * prob.c_air * prob.c_air;
        let inv_rho_air = 1.0 / prob.rho_air;
        let inv_k_air = 1.0 / k_air;
        let pml_x_len = self.pml_x as f64 * self.dx;
        let pml_y_len = self.pml_y_top as f64 * self.dy;

        let sx_all: Vec<C64> = (0..self.nx_total)
            .map(|ix| {
                let xc = (ix as f64 - self.pml_x as f64 + 0.5) * self.dx;
                upml_stretch(
                    xc,
                    0.0,
                    prob.length,
                    pml_x_len,
                    pml_x_len,
                    self.dx,
                    prob.pml_order,
                    prob.pml_kappa,
                    k0,
                )
            })
            .collect();
        let sy_all: Vec<C64> = (0..self.ny_total)
            .map(|iy| {
                if self.pml_y_top > 0 {
                    let yc = (iy as f64 + 0.5) * self.dy;
                    upml_stretch(
                        yc,
                        0.0,
                        prob.height,
                        0.0,
                        pml_y_len,
                        self.dy,
                        prob.pml_order,
                        prob.pml_kappa,
                        k0,
                    )
                } else {
                    C64::new(1.0, 0.0)
                }
            })
            .collect();

        let nnz = self.sym_csc.row_idx().len();
        let mut bg_vals = vec![C64::new(0.0, 0.0); nnz];
        for d in 0..self.ndof {
            if self.dirichlet_mask[d] {
                let slot = csc_slot(self.sym_csc.as_ref(), d, d)
                    .ok_or_else(|| "missing acoustic Dirichlet diagonal CSC slot".to_string())?;
                bg_vals[slot] = C64::new(1.0, 0.0);
            }
        }

        let n_design = self.design_elems.len();
        let mut sy_over_sx = vec![C64::new(0.0, 0.0); n_design];
        let mut sx_over_sy = vec![C64::new(0.0, 0.0); n_design];
        let mut sx_sy = vec![C64::new(0.0, 0.0); n_design];

        let mut p1_mat_entries: Vec<(usize, usize, C64)> = Vec::new();
        let ix_p1_opt = match prob.boundary {
            AcousticBoundaryConfig::Duct {
                port1_offset_cells, ..
            } => Some(self.pml_x + port1_offset_cells),
            AcousticBoundaryConfig::HalfSpaceBarrier { .. } => None,
        };

        for ix in 0..self.nx_total {
            let sx = sx_all[ix];
            for iy in 0..self.ny_total {
                let sy = sy_all[iy];
                if let Some(id) = self.design_id_grid[ix * self.ny_total + iy] {
                    sy_over_sx[id] = sy / sx;
                    sx_over_sy[id] = sx / sy;
                    sx_sy[id] = sx * sy;
                    continue;
                }

                let ax = C64::new(inv_rho_air, 0.0) * (sy / sx);
                let ay = C64::new(inv_rho_air, 0.0) * (sx / sy);
                let mc = -C64::new(omega * omega * inv_k_air, 0.0) * sx * sy;
                let nodes = quad_nodes(ix, iy, self.nny);
                let record_tfsf = ix_p1_opt
                    .map(|ip1| ix >= ip1 - 1 && ix <= ip1)
                    .unwrap_or(false);
                for r in 0..4 {
                    let row = nodes[r];
                    let row_dir = self.dirichlet_mask[row];
                    for c in 0..4 {
                        let col = nodes[c];
                        let val =
                            ax * self.q4.kx[r][c] + ay * self.q4.ky[r][c] + mc * self.q4.m[r][c];
                        if record_tfsf {
                            p1_mat_entries.push((row, col, val));
                        }
                        if !row_dir
                            && !self.dirichlet_mask[col]
                            && let Some(slot) = csc_slot(self.sym_csc.as_ref(), row, col)
                        {
                            bg_vals[slot] += val;
                        }
                    }
                }
            }
        }

        let mut rhs = vec![C64::new(0.0, 0.0); self.ndof];
        let mut duct_vecs: Option<(Vec<C64>, Vec<C64>)> = None;

        match &prob.boundary {
            AcousticBoundaryConfig::Duct {
                mode_in,
                mode_out,
                port1_offset_cells,
                port2_offset_cells,
            } => {
                let eps_air = vec![1.0; self.ny_total];
                let (phi_in, m_phi_in, alpha_in) = transverse_wave_mode_1d(
                    self.ny_total,
                    self.dy,
                    Polarization::TmHz,
                    &eps_air,
                    k0,
                    *mode_in,
                    false,
                    false,
                )?;
                let (_, m_phi_out, alpha_out) = transverse_wave_mode_1d(
                    self.ny_total,
                    self.dy,
                    Polarization::TmHz,
                    &eps_air,
                    k0,
                    *mode_out,
                    false,
                    false,
                )?;
                let beta_in = discrete_beta_q4(alpha_in, self.dx);
                let beta_out = discrete_beta_q4(alpha_out, self.dx);
                let ix_p1 = self.pml_x + port1_offset_cells;
                let ix_m1 = ix_p1 - 2;
                let ix_p2 = self.pml_x + prob.nx_phys - port2_offset_cells;
                let p1_sorted = build_tfsf_lookup_map(p1_mat_entries);
                let lookup = |r: usize, c: usize| lookup_sorted_entry(&p1_sorted, r, c);
                assemble_tfsf_rhs_x(
                    self.nny,
                    self.ny_total,
                    self.pml_x,
                    self.dx,
                    ix_p1,
                    beta_in,
                    &phi_in,
                    &lookup,
                    &mut rhs,
                );
                let x_p1 = (ix_p1 as f64 - self.pml_x as f64) * self.dx;
                let x_m1_a = (ix_m1 as f64 - self.pml_x as f64 - 1.0) * self.dx;
                let x_p2_a = (ix_p2 as f64 - self.pml_x as f64 - 1.0) * self.dx;
                let v_r = build_port_projection_vector(
                    self.ndof,
                    self.nnx,
                    self.nny,
                    self.dx,
                    beta_in,
                    &m_phi_in,
                    false,
                    ix_m1,
                    x_m1_a,
                    x_p1,
                    true,
                    1.0,
                );
                let g_pow = if (beta_in - beta_out).norm() <= 1e-12 * beta_in.norm().max(1.0) {
                    1.0
                } else if beta_in.re > 0.0 && beta_out.re > 0.0 {
                    (beta_out.re / beta_in.re).sqrt()
                } else {
                    0.0
                };
                let v_t = build_port_projection_vector(
                    self.ndof,
                    self.nnx,
                    self.nny,
                    self.dx,
                    beta_out,
                    &m_phi_out,
                    false,
                    ix_p2,
                    x_p2_a,
                    x_p1,
                    false,
                    g_pow,
                );
                duct_vecs = Some((v_r, v_t));
            }
            AcousticBoundaryConfig::HalfSpaceBarrier {
                source_xy,
                source_q_m2_s,
                ..
            } => {
                let ex = ((source_xy[0] / self.dx).floor() as usize).min(prob.nx_phys - 1);
                let ey = ((source_xy[1] / self.dy).floor() as usize).min(prob.ny_phys - 1);
                let xi_s =
                    (2.0 * (source_xy[0] - ex as f64 * self.dx) / self.dx - 1.0).clamp(-1.0, 1.0);
                let eta_s =
                    (2.0 * (source_xy[1] - ey as f64 * self.dy) / self.dy - 1.0).clamp(-1.0, 1.0);
                let ns = [
                    0.25 * (1.0 - xi_s) * (1.0 - eta_s),
                    0.25 * (1.0 + xi_s) * (1.0 - eta_s),
                    0.25 * (1.0 + xi_s) * (1.0 + eta_s),
                    0.25 * (1.0 - xi_s) * (1.0 + eta_s),
                ];
                let nodes = quad_nodes(ex + self.pml_x, ey, self.nny);
                let amp = C64::new(0.0, omega * source_q_m2_s);
                for k in 0..4 {
                    rhs[nodes[k]] += amp * ns[k];
                }
            }
        }

        for d in 0..self.ndof {
            if self.dirichlet_mask[d] {
                rhs[d] = C64::new(0.0, 0.0);
            }
        }

        Ok(AcousticFreqPlan {
            freq_hz,
            omega,
            bg_vals,
            rhs,
            duct_vecs,
            sy_over_sx,
            sx_over_sy,
            sx_sy,
        })
    }

    fn assemble_design_csc(
        &self,
        prob: &AcousticTopOptProblem,
        fp: &AcousticFreqPlan,
        rho_bar: &[f64],
    ) -> Result<Vec<C64>, String> {
        if rho_bar.len() != self.design_elems.len() {
            return Err(format!(
                "rho_bar length {} != design_elems length {}",
                rho_bar.len(),
                self.design_elems.len()
            ));
        }
        let k_air = prob.rho_air * prob.c_air * prob.c_air;
        let om2 = fp.omega * fp.omega;
        let mut vals = fp.bg_vals.clone();
        for (k, &rho) in rho_bar.iter().enumerate() {
            let (ir, _, ik, _) = prob.material_law.eval(
                rho,
                prob.rho_air,
                k_air,
                prob.rho_solid,
                prob.k_solid,
            );
            let ax = C64::new(ir, 0.0) * fp.sy_over_sx[k];
            let ay = C64::new(ir, 0.0) * fp.sx_over_sy[k];
            let mc = -C64::new(om2 * ik, 0.0) * fp.sx_sy[k];
            let slots = &self.design_csc_map[k];
            for r in 0..4 {
                for c in 0..4 {
                    let slot = slots[r * 4 + c];
                    if slot != usize::MAX {
                        vals[slot] +=
                            ax * self.q4.kx[r][c] + ay * self.q4.ky[r][c] + mc * self.q4.m[r][c];
                    }
                }
            }
        }
        Ok(vals)
    }

    fn sample_and_adj_rhs(
        &self,
        prob: &AcousticTopOptProblem,
        fp: &AcousticFreqPlan,
        spec: AcousticFreqSpec,
        p: &[C64],
        need_grads: bool,
    ) -> Result<(AcousticFreqSample, Vec<C64>), String> {
        match (&prob.objective, &fp.duct_vecs) {
            (
                AcousticObjective::MinimizeTransmittedPower { weight }
                | AcousticObjective::MaximizeTransmissionLoss { weight, .. },
                Some((v_r, v_t)),
            ) => {
                let r_c = dot_u_c64(v_r, p);
                let t_c = dot_u_c64(v_t, p);
                let t2 = t_c.norm_sqr();
                let tl_db = -10.0 * t2.max(1e-300).log10();
                let (loss, scale) = match prob.objective {
                    AcousticObjective::MinimizeTransmittedPower { .. } => {
                        (spec.weight * weight * t2, spec.weight * weight)
                    }
                    AcousticObjective::MaximizeTransmissionLoss { reg_eps, .. } => {
                        let reg = reg_eps.max(1e-16);
                        let val = 10.0 * (t2 + reg).log10();
                        let s = 10.0 / ((t2 + reg) * std::f64::consts::LN_10);
                        (spec.weight * weight * val, spec.weight * weight * s)
                    }
                    _ => unreachable!(),
                };
                let mut adj = if need_grads {
                    vec![C64::new(0.0, 0.0); self.ndof]
                } else {
                    Vec::new()
                };
                if need_grads {
                    let c_adj = C64::new(scale, 0.0) * t_c.conj();
                    for i in 0..self.ndof {
                        if !self.dirichlet_mask[i] {
                            adj[i] = c_adj * v_t[i];
                        }
                    }
                }
                Ok((
                    AcousticFreqSample {
                        freq_hz: fp.freq_hz,
                        reflection: Some(r_c),
                        transmission: Some(t_c),
                        tl_db: Some(tl_db),
                        zone_p2_mean: None,
                        zone_spl_db: None,
                        loss,
                    },
                    adj,
                ))
            }
            (AcousticObjective::MinimizeZonePressureSq { weight }, None) => {
                let mut p_m_p = 0.0_f64;
                let mut adj = if need_grads {
                    vec![C64::new(0.0, 0.0); self.ndof]
                } else {
                    Vec::new()
                };
                let inv_area = 1.0 / self.zone_area.max(1e-30);
                for &(ix, iy) in &self.zone_elems {
                    let nodes = quad_nodes(ix, iy, self.nny);
                    let mut pe = [C64::new(0.0, 0.0); 4];
                    for r in 0..4 {
                        pe[r] = p[nodes[r]];
                    }
                    for r in 0..4 {
                        let mut m_pe = C64::new(0.0, 0.0);
                        for c in 0..4 {
                            m_pe += C64::new(self.q4.m[r][c], 0.0) * pe[c];
                        }
                        p_m_p += (pe[r].conj() * m_pe).re;
                        if need_grads && !self.dirichlet_mask[nodes[r]] {
                            adj[nodes[r]] += m_pe.conj();
                        }
                    }
                }
                let p2_mean = p_m_p * inv_area;
                let p_ref2 = 4.0e-10;
                let spl_db = 10.0 * ((0.5 * p2_mean).max(1e-300) / p_ref2).log10();
                let factor = spec.weight * weight * inv_area;
                if need_grads {
                    for v in &mut adj {
                        *v *= factor;
                    }
                }
                Ok((
                    AcousticFreqSample {
                        freq_hz: fp.freq_hz,
                        reflection: None,
                        transmission: None,
                        tl_db: None,
                        zone_p2_mean: Some(p2_mean),
                        zone_spl_db: Some(spl_db),
                        loss: factor * p_m_p,
                    },
                    adj,
                ))
            }
            _ => Err("incompatible AcousticObjective and AcousticBoundaryConfig".into()),
        }
    }

    fn solve_single_adjoint(
        &self,
        prob: &AcousticTopOptProblem,
        fp: &AcousticFreqPlan,
        lu: &Lu<usize, C64>,
        p: &[C64],
        rho_bar: &[f64],
        adj_rhs: &[C64],
    ) -> Result<Vec<f64>, String> {
        let lam = solve_lu_col(
            lu,
            adj_rhs,
            true,
            "non-finite complex acoustic adjoint solution",
        )?;
        let k_air = prob.rho_air * prob.c_air * prob.c_air;
        let om2 = fp.omega * fp.omega;
        let mut grad = vec![0.0; self.design_elems.len()];
        for (d_idx, &(ix, iy)) in self.design_elems.iter().enumerate() {
            let (_, d_inv_r, _, d_inv_k) = prob.material_law.eval(
                rho_bar[d_idx],
                prob.rho_air,
                k_air,
                prob.rho_solid,
                prob.k_solid,
            );
            let nodes = quad_nodes(ix, iy, self.nny);
            let pe = [p[nodes[0]], p[nodes[1]], p[nodes[2]], p[nodes[3]]];
            let le = [lam[nodes[0]], lam[nodes[1]], lam[nodes[2]], lam[nodes[3]]];
            let ax = C64::new(d_inv_r, 0.0) * fp.sy_over_sx[d_idx];
            let ay = C64::new(d_inv_r, 0.0) * fp.sx_over_sy[d_idx];
            let mc = -C64::new(om2 * d_inv_k, 0.0) * fp.sx_sy[d_idx];
            let mut dau = [C64::new(0.0, 0.0); 4];
            for r in 0..4 {
                let mut sx_p = C64::new(0.0, 0.0);
                let mut sy_p = C64::new(0.0, 0.0);
                let mut m_p = C64::new(0.0, 0.0);
                for c in 0..4 {
                    sx_p += C64::new(self.q4.kx[r][c], 0.0) * pe[c];
                    sy_p += C64::new(self.q4.ky[r][c], 0.0) * pe[c];
                    m_p += C64::new(self.q4.m[r][c], 0.0) * pe[c];
                }
                dau[r] = ax * sx_p + ay * sy_p + mc * m_p;
            }
            grad[d_idx] = wirtinger_elem_sensitivity(&le, &dau, 0.0);
        }
        Ok(grad)
    }

    fn eval_objective(
        &self,
        prob: &AcousticTopOptProblem,
        rho_bar: &[f64],
        need_grads: bool,
        sym_lu: &Arc<SymbolicLu<usize>>,
        primal_cache: Option<&mut Option<AcousticPrimalCache>>,
    ) -> Result<AcousticObjectiveEval, String> {
        let nf = prob.frequencies.len();
        let mid_idx = nf / 2;
        let use_par = nf > 1 && rayon::current_thread_index().is_none();

        if let Some(Some(pc)) = primal_cache.as_deref()
            && pc.rho_bar == rho_bar
        {
            if !need_grads {
                return Ok(AcousticObjectiveEval {
                    objective: pc.objective,
                    grad_rho_bar: vec![0.0; self.design_elems.len()],
                    samples: pc.samples.clone(),
                    mid_field: pc.mid_field.clone(),
                });
            }
            let losses: Vec<f64> = pc.samples.iter().map(|s| s.loss).collect();
            let (objective, agg_w) = aggregate_losses(&losses, prob.aggregation)?;
            let eval_adj = |fp: &AcousticFreqPlan,
                            spec: &AcousticFreqSpec,
                            cf: &AcousticCachedFreq|
             -> Result<Vec<f64>, String> {
                let (_, adj_rhs) = self.sample_and_adj_rhs(prob, fp, *spec, &cf.p, true)?;
                self.solve_single_adjoint(prob, fp, &cf.lu, &cf.p, rho_bar, &adj_rhs)
            };
            let per_freq_grads = if use_par {
                self.freq_plans
                    .par_iter()
                    .zip(&prob.frequencies)
                    .zip(&pc.freqs)
                    .map(|((fp, spec), cf)| eval_adj(fp, spec, cf))
                    .collect::<Result<Vec<_>, String>>()?
            } else {
                self.freq_plans
                    .iter()
                    .zip(&prob.frequencies)
                    .zip(&pc.freqs)
                    .map(|((fp, spec), cf)| eval_adj(fp, spec, cf))
                    .collect::<Result<Vec<_>, String>>()?
            };
            let grad_rho_bar =
                aggregate_freq_grads(self.design_elems.len(), &per_freq_grads, &agg_w);
            return Ok(AcousticObjectiveEval {
                objective,
                grad_rho_bar,
                samples: pc.samples.clone(),
                mid_field: pc.mid_field.clone(),
            });
        }

        let keep_cache = primal_cache.is_some();
        let eval_one = |k: usize,
                        fp: &AcousticFreqPlan,
                        spec: AcousticFreqSpec|
         -> Result<
            (
                AcousticFreqSample,
                Vec<f64>,
                Option<Vec<C64>>,
                Option<AcousticCachedFreq>,
            ),
            String,
        > {
            let vals = self.assemble_design_csc(prob, fp, rho_bar)?;
            let lu = factor_csc_with_sym(self.sym_csc.as_ref(), &vals, sym_lu.as_ref())?;
            let p = solve_lu_col(
                &lu,
                &fp.rhs,
                false,
                "non-finite acoustic pressure solution",
            )?;
            let (sample, adj_rhs) = self.sample_and_adj_rhs(prob, fp, spec, &p, need_grads)?;
            let gf = if need_grads {
                self.solve_single_adjoint(prob, fp, &lu, &p, rho_bar, &adj_rhs)?
            } else {
                Vec::new()
            };
            let field_opt = if !keep_cache && k == mid_idx {
                Some(p.clone())
            } else {
                None
            };
            let cached = if keep_cache {
                Some(AcousticCachedFreq { lu, p })
            } else {
                None
            };
            Ok((sample, gf, field_opt, cached))
        };

        let items = if use_par {
            self.freq_plans
                .par_iter()
                .zip(&prob.frequencies)
                .enumerate()
                .map(|(k, (fp, &spec))| eval_one(k, fp, spec))
                .collect::<Result<Vec<_>, String>>()?
        } else {
            self.freq_plans
                .iter()
                .zip(&prob.frequencies)
                .enumerate()
                .map(|(k, (fp, &spec))| eval_one(k, fp, spec))
                .collect::<Result<Vec<_>, String>>()?
        };

        let mut losses = Vec::with_capacity(nf);
        let mut samples = Vec::with_capacity(nf);
        let mut per_freq_grads = if need_grads {
            Vec::with_capacity(nf)
        } else {
            Vec::new()
        };
        let mut mid_field = Vec::new();
        let mut cached_freqs = if keep_cache {
            Vec::with_capacity(nf)
        } else {
            Vec::new()
        };

        for (k, (sample, gf, field_opt, cached_opt)) in items.into_iter().enumerate() {
            losses.push(sample.loss);
            samples.push(sample);
            if need_grads {
                per_freq_grads.push(gf);
            }
            if let Some(cf) = cached_opt {
                if k == mid_idx {
                    mid_field = cf.p.clone();
                }
                cached_freqs.push(cf);
            } else if let Some(f) = field_opt {
                mid_field = f;
            }
        }

        let (objective, agg_w) = aggregate_losses(&losses, prob.aggregation)?;
        let grad_rho_bar = if need_grads {
            aggregate_freq_grads(self.design_elems.len(), &per_freq_grads, &agg_w)
        } else {
            vec![0.0; self.design_elems.len()]
        };

        if let Some(pc_slot) = primal_cache {
            *pc_slot = Some(AcousticPrimalCache {
                rho_bar: rho_bar.to_vec(),
                freqs: cached_freqs,
                objective,
                samples: samples.clone(),
                mid_field: mid_field.clone(),
            });
        }

        Ok(AcousticObjectiveEval {
            objective,
            grad_rho_bar,
            samples,
            mid_field,
        })
    }
}

/// Single-frequency acoustic output metrics.
#[derive(Clone, Copy, Debug)]
pub struct AcousticFreqSample {
    pub freq_hz: f64,
    pub reflection: Option<C64>,
    pub transmission: Option<C64>,
    pub tl_db: Option<f64>,
    pub zone_p2_mean: Option<f64>,
    pub zone_spl_db: Option<f64>,
    pub loss: f64,
}

/// Multi-frequency evaluation result for [`AcousticTopOptProblem`].
#[derive(Clone, Debug)]
pub struct AcousticObjectiveEval {
    pub objective: f64,
    pub grad_rho_bar: Vec<f64>,
    pub samples: Vec<AcousticFreqSample>,
    pub mid_field: Vec<C64>,
}

/// Evaluates the multi-frequency objective and exact Wirtinger gradient for [`AcousticTopOptProblem`].
pub fn eval_acoustic_objective(
    prob: &AcousticTopOptProblem,
    rho_bar: &[f64],
    need_grads: bool,
    cache: &mut SparseComplexCache,
) -> Result<AcousticObjectiveEval, String> {
    let plan = AcousticGridPlan::build_with_freqs(prob, false)?;
    let epoch = ((plan.nx_total as u64) << 32) ^ (plan.ny_total as u64);
    let sym_lu = cache.get_or_build_sym_lu(plan.ndof, epoch, plan.sym_csc.as_ref())?;
    plan.eval_objective(prob, rho_bar, need_grads, &sym_lu, None)
}

/// Output of [`solve_acoustic_topopt`].
#[derive(Clone, Debug)]
pub struct AcousticTopOptResult {
    pub design_rho: Vec<f64>,
    pub filtered_rho: Vec<f64>,
    pub physical_rho: Vec<f64>,
    pub design_elem_coords: Vec<[f64; 2]>,
    pub design_elem_indices: Vec<(usize, usize)>,
    pub objective: f64,
    pub objective_history: Vec<f64>,
    pub volume_fraction: f64,
    pub initial_samples: Vec<AcousticFreqSample>,
    pub samples: Vec<AcousticFreqSample>,
    pub field: Vec<C64>,
    pub nx_total: usize,
    pub ny_total: usize,
    pub dx: f64,
    pub dy: f64,
    pub converged: bool,
    pub iterations: usize,
}

/// Runs density-filtered, Heaviside-projected MMA/GCMMA optimization on [`AcousticTopOptProblem`].
pub fn solve_acoustic_topopt(prob: &AcousticTopOptProblem) -> Result<AcousticTopOptResult, String> {
    let plan = AcousticGridPlan::build_with_freqs(prob, true)?;
    let sym_lu = plan
        .sym_lu
        .as_ref()
        .expect("AcousticGridPlan::build_with_freqs(true) populates sym_lu")
        .clone();
    let filter = build_q4_design_filter(
        prob.opt.filter,
        plan.nnx,
        plan.nny,
        plan.pml_x,
        0,
        plan.dx,
        plan.dy,
        &plan.design_elems,
    )?;
    let n_design = plan.design_elems.len();
    let mut primal_cache: Option<AcousticPrimalCache> = None;
    let mut initial_samples: Option<Vec<AcousticFreqSample>> = None;
    let (x, x_tilde, rho_bar, mut history, converged, iterations) = run_mma_wave_loop(
        &prob.opt,
        &filter,
        n_design,
        &[],
        |_| false,
        |_| true,
        |iter, rb, need_grad| {
            let ev = plan.eval_objective(
                prob,
                rb,
                need_grad,
                &sym_lu,
                Some(&mut primal_cache),
            )?;
            if iter == 0 && initial_samples.is_none() {
                initial_samples = Some(ev.samples.clone());
            }
            Ok((ev.objective, ev.grad_rho_bar))
        },
    )?;
    let final_eval = plan.eval_objective(
        prob,
        &rho_bar,
        false,
        &sym_lu,
        Some(&mut primal_cache),
    )?;
    if let Some(last) = history.last_mut() {
        *last = final_eval.objective;
    }
    let coords = plan
        .design_elems
        .iter()
        .map(|&(ix, iy)| {
            [
                (ix as f64 - plan.pml_x as f64 + 0.5) * plan.dx,
                (iy as f64 + 0.5) * plan.dy,
            ]
        })
        .collect();
    let volume_fraction = rho_bar.iter().sum::<f64>() / n_design as f64;
    Ok(AcousticTopOptResult {
        design_rho: x,
        filtered_rho: x_tilde,
        physical_rho: rho_bar,
        design_elem_coords: coords,
        design_elem_indices: plan.design_elems,
        objective: final_eval.objective,
        objective_history: history,
        volume_fraction,
        initial_samples: initial_samples.unwrap_or_default(),
        samples: final_eval.samples,
        field: final_eval.mid_field,
        nx_total: plan.nx_total,
        ny_total: plan.ny_total,
        dx: plan.dx,
        dy: plan.dy,
        converged,
        iterations,
    })
}

// ============================================================================
// 5. Mode A/B Implicit `TopOptPhysics` Adapters (Exact SDF + Wirtinger Adjoint)
// ============================================================================

/// Mode A / Mode B implicit SDF parameterization over a 2D wave design domain.
#[derive(Clone, Debug, PartialEq)]
pub enum ImplicitWaveParametrization {
    /// Mode A: `n_circles` smooth-unioned circular posts/resonators (`[cx, cy, r]` per circle).
    Circles {
        n_circles: usize,
        r_min: f64,
        r_max: f64,
        blend_k: f64,
    },
    /// Mode A: `n_capsules` smooth-unioned 2D capsules (`[ax, ay, bx, by, r]` per capsule).
    Capsules {
        n_capsules: usize,
        r_min: f64,
        r_max: f64,
        blend_k: f64,
    },
    /// Mode B: Free-form `nu x nv` tensor-product cubic B-spline level-set field ($\phi < 0$ solid).
    BSplineLevelSet {
        nu: usize,
        nv: usize,
        coeff_min: f64,
        coeff_max: f64,
    },
}

impl ImplicitWaveParametrization {
    fn var_bounds(&self, bbox: [f64; 4]) -> Vec<(String, f64, f64)> {
        let [x0, x1, y0, y1] = bbox;
        match *self {
            ImplicitWaveParametrization::Circles { n_circles, r_min, r_max, .. } => {
                let mut out = Vec::with_capacity(n_circles * 3);
                for k in 0..n_circles {
                    out.push((format!("circle_{k}_cx"), x0, x1));
                    out.push((format!("circle_{k}_cy"), y0, y1));
                    out.push((format!("circle_{k}_r"), r_min, r_max));
                }
                out
            }
            ImplicitWaveParametrization::Capsules { n_capsules, r_min, r_max, .. } => {
                let mut out = Vec::with_capacity(n_capsules * 5);
                for k in 0..n_capsules {
                    out.push((format!("cap_{k}_ax"), x0, x1));
                    out.push((format!("cap_{k}_ay"), y0, y1));
                    out.push((format!("cap_{k}_bx"), x0, x1));
                    out.push((format!("cap_{k}_by"), y0, y1));
                    out.push((format!("cap_{k}_r"), r_min, r_max));
                }
                out
            }
            ImplicitWaveParametrization::BSplineLevelSet { nu, nv, coeff_min, coeff_max } => {
                let mut out = Vec::with_capacity(nu * nv);
                for i in 0..nu {
                    for j in 0..nv {
                        out.push((format!("bspline_{i}_{j}"), coeff_min, coeff_max));
                    }
                }
                out
            }
        }
    }

    fn default_baseline(&self, bbox: [f64; 4]) -> Vec<f64> {
        let [x0, x1, y0, y1] = bbox;
        match *self {
            ImplicitWaveParametrization::Circles { n_circles, r_min, r_max, .. } => {
                let mut th = Vec::with_capacity(n_circles * 3);
                let r = 0.5 * (r_min + r_max);
                for k in 0..n_circles {
                    let frac = (k as f64 + 1.0) / (n_circles as f64 + 1.0);
                    th.push(x0 + frac * (x1 - x0));
                    th.push(0.5 * (y0 + y1));
                    th.push(r);
                }
                th
            }
            ImplicitWaveParametrization::Capsules { n_capsules, r_min, r_max, .. } => {
                let mut th = Vec::with_capacity(n_capsules * 5);
                let r = 0.5 * (r_min + r_max);
                for k in 0..n_capsules {
                    let frac = (k as f64 + 1.0) / (n_capsules as f64 + 1.0);
                    let cx = x0 + frac * (x1 - x0);
                    th.push(cx);
                    th.push(y0 + 0.25 * (y1 - y0));
                    th.push(cx);
                    th.push(y0 + 0.75 * (y1 - y0));
                    th.push(r);
                }
                th
            }
            ImplicitWaveParametrization::BSplineLevelSet { nu, nv, .. } => {
                vec![0.0; nu * nv]
            }
        }
    }

    /// Evaluates smooth element densities `rho_bar` and optional element-wise parameter Jacobians
    /// (`J_rho_theta[elem * n_vars + var]`) via exact analytic SDF + smooth Heaviside chain rule.
    fn eval_element_densities(
        &self,
        bbox: [f64; 4],
        centroids: &[[f64; 2]],
        interface_width: f64,
        theta: &[f64],
        need_grads: bool,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let n_vars = match *self {
            ImplicitWaveParametrization::Circles { n_circles, .. } => n_circles * 3,
            ImplicitWaveParametrization::Capsules { n_capsules, .. } => n_capsules * 5,
            ImplicitWaveParametrization::BSplineLevelSet { nu, nv, .. } => nu * nv,
        };
        if n_vars == 0 {
            return Err("ImplicitWaveParametrization has zero variables".into());
        }
        if theta.len() != n_vars {
            return Err(format!("expected {n_vars} parameters, got {}", theta.len()));
        }
        let h_band = interface_width.max(1e-9);
        let n_elems = centroids.len();
        let mut rho_bar = vec![0.0_f64; n_elems];
        let mut jac = if need_grads {
            vec![0.0_f64; n_elems * n_vars]
        } else {
            Vec::new()
        };

        let [x0, x1, y0, y1] = bbox;
        let span_x = (x1 - x0).max(1e-12);
        let span_y = (y1 - y0).max(1e-12);

        for (ei, &[px, py]) in centroids.iter().enumerate() {
            let phi = match *self {
                ImplicitWaveParametrization::Circles { n_circles, blend_k, .. } => {
                    let mut vals = Vec::with_capacity(n_circles);
                    let mut p_grads = if need_grads {
                        Vec::with_capacity(n_circles)
                    } else {
                        Vec::new()
                    };
                    for k in 0..n_circles {
                        let (cx, cy, r) = (theta[3 * k], theta[3 * k + 1], theta[3 * k + 2]);
                        let dx = px - cx;
                        let dy = py - cy;
                        let eps_r = 1e-12 * r.abs().max(1e-6);
                        let dist = (dx * dx + dy * dy + eps_r * eps_r).sqrt();
                        vals.push(dist - r);
                        if need_grads {
                            p_grads.push([-dx / dist, -dy / dist, -1.0]);
                        }
                    }
                    let (phi_tot, w_nodes) = fold_smin_with_weights(&vals, blend_k);
                    let rb = smooth_sdf_to_density(phi_tot, h_band);
                    if need_grads {
                        let drb_dphi = -2.0 / h_band * rb * (1.0 - rb);
                        for k in 0..n_circles {
                            let wk = drb_dphi * w_nodes[k];
                            for p in 0..3 {
                                jac[ei * n_vars + 3 * k + p] = wk * p_grads[k][p];
                            }
                        }
                    }
                    rb
                }
                ImplicitWaveParametrization::Capsules { n_capsules, blend_k, .. } => {
                    let mut vals = Vec::with_capacity(n_capsules);
                    let mut p_grads = if need_grads {
                        Vec::with_capacity(n_capsules)
                    } else {
                        Vec::new()
                    };
                    let p_dual = [Dual64::<5>::constant(px), Dual64::<5>::constant(py)];
                    for k in 0..n_capsules {
                        let b = 5 * k;
                        let a_d = [
                            Dual64::from_var(theta[b], 0),
                            Dual64::from_var(theta[b + 1], 1),
                        ];
                        let b_d = [
                            Dual64::from_var(theta[b + 2], 2),
                            Dual64::from_var(theta[b + 3], 3),
                        ];
                        let r_d = Dual64::from_var(theta[b + 4], 4);
                        let sd = sd_capsule_dual(p_dual, a_d, b_d, r_d);
                        vals.push(sd.val);
                        if need_grads {
                            p_grads.push(sd.grad);
                        }
                    }
                    let (phi_tot, w_nodes) = fold_smin_with_weights(&vals, blend_k);
                    let rb = smooth_sdf_to_density(phi_tot, h_band);
                    if need_grads {
                        let drb_dphi = -2.0 / h_band * rb * (1.0 - rb);
                        for k in 0..n_capsules {
                            let wk = drb_dphi * w_nodes[k];
                            for p in 0..5 {
                                jac[ei * n_vars + 5 * k + p] = wk * p_grads[k][p];
                            }
                        }
                    }
                    rb
                }
                ImplicitWaveParametrization::BSplineLevelSet { nu, nv, .. } => {
                    let u = ((px - x0) / span_x).clamp(0.0, 1.0);
                    let v = ((py - y0) / span_y).clamp(0.0, 1.0);
                    let su = u * (nu.saturating_sub(1)) as f64;
                    let sv = v * (nv.saturating_sub(1)) as f64;
                    let iu = (su.floor() as isize).min(nu.saturating_sub(2) as isize).max(0);
                    let iv = (sv.floor() as isize).min(nv.saturating_sub(2) as isize).max(0);
                    let tu = (su - iu as f64).clamp(0.0, 1.0);
                    let tv = (sv - iv as f64).clamp(0.0, 1.0);
                    let wu = cubic_bspline_weights(tu);
                    let wv = cubic_bspline_weights(tv);
                    let max_u = (nu - 1) as isize;
                    let max_v = (nv - 1) as isize;
                    let mut phi_val = 0.0;
                    for a in 0..4isize {
                        let ci = (iu + a - 1).clamp(0, max_u) as usize;
                        let wa = wu[a as usize];
                        for b in 0..4isize {
                            let cj = (iv + b - 1).clamp(0, max_v) as usize;
                            phi_val += wa * wv[b as usize] * theta[ci * nv + cj];
                        }
                    }
                    let rb = smooth_sdf_to_density(phi_val, h_band);
                    if need_grads {
                        let drb_dphi = -2.0 / h_band * rb * (1.0 - rb);
                        for a in 0..4isize {
                            let ci = (iu + a - 1).clamp(0, max_u) as usize;
                            let wa = wu[a as usize];
                            for b in 0..4isize {
                                let cj = (iv + b - 1).clamp(0, max_v) as usize;
                                jac[ei * n_vars + ci * nv + cj] += drb_dphi * wa * wv[b as usize];
                            }
                        }
                    }
                    rb
                }
            };
            rho_bar[ei] = phi;
        }
        Ok((rho_bar, jac))
    }
}

#[inline]
fn smooth_sdf_to_density(phi: f64, h_band: f64) -> f64 {
    let arg = (2.0 * phi / h_band).clamp(-60.0, 60.0);
    1.0 / (1.0 + arg.exp())
}

#[inline]
fn smin_cubic_pair_derivs(a: f64, b: f64, k: f64) -> (f64, f64, f64) {
    let val = smin_cubic(a, b, k);
    if k <= 0.0 {
        return if a <= b { (val, 1.0, 0.0) } else { (val, 0.0, 1.0) };
    }
    let ad = (a - b).abs();
    if ad >= k {
        return if a <= b { (val, 1.0, 0.0) } else { (val, 0.0, 1.0) };
    }
    let h = (k - ad) / k;
    let half_h2 = 0.5 * h * h;
    if a <= b {
        (val, 1.0 - half_h2, half_h2)
    } else {
        (val, half_h2, 1.0 - half_h2)
    }
}

fn fold_smin_with_weights(vals: &[f64], k: f64) -> (f64, Vec<f64>) {
    let m = vals.len();
    if m == 0 {
        return (1.0, Vec::new());
    }
    if m == 1 {
        return (vals[0], vec![1.0]);
    }
    let mut cur = vals[0];
    let mut pairs = Vec::with_capacity(m - 1);
    for &v in &vals[1..] {
        let (nxt, da, db) = smin_cubic_pair_derivs(cur, v, k);
        pairs.push((da, db));
        cur = nxt;
    }
    let mut weights = vec![0.0; m];
    let mut w_cur = 1.0;
    for i in (1..m).rev() {
        let (da, db) = pairs[i - 1];
        weights[i] = w_cur * db;
        w_cur *= da;
    }
    weights[0] = w_cur;
    (cur, weights)
}

#[inline]
fn chain_elem_grad_to_theta(grad_rho: &[f64], jac: &[f64], n_vars: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; n_vars];
    for (ei, &ge) in grad_rho.iter().enumerate() {
        let row = &jac[ei * n_vars..(ei + 1) * n_vars];
        for j in 0..n_vars {
            out[j] += ge * row[j];
        }
    }
    out
}

fn build_wave_snapshot(
    bbox: [f64; 4],
    nx_phys: usize,
    ny_phys: usize,
    pml_x: usize,
    pml_y_lo: usize,
    nx_total: usize,
    ny_total: usize,
    dx: f64,
    dy: f64,
    design_elems: &[(usize, usize)],
    rho_bar: &[f64],
    field: &[C64],
    region_name: &str,
    primary_label: &str,
    overlay_name: &str,
    summary_metrics: BTreeMap<String, f64>,
) -> TopologySnapshot {
    let mut primary_field = vec![0.0_f64; nx_phys * ny_phys];
    let mut rho_col_major = vec![0.0_f64; nx_phys * ny_phys];
    for (id, &(ix, iy)) in design_elems.iter().enumerate() {
        let px = ix - pml_x;
        let py = iy - pml_y_lo;
        if px < nx_phys && py < ny_phys {
            primary_field[py * nx_phys + px] = rho_bar[id];
            rho_col_major[px * ny_phys + py] = rho_bar[id];
        }
    }
    let mut mag_grid = vec![0.0_f64; nx_phys * ny_phys];
    let nny = ny_total + 1;
    if !field.is_empty() && field.len() == (nx_total + 1) * nny {
        for px in 0..nx_phys {
            let ix = px + pml_x;
            for py in 0..ny_phys {
                let iy = py + pml_y_lo;
                let n = quad_nodes(ix, iy, nny);
                let avg = 0.25 * (field[n[0]].norm() + field[n[1]].norm() + field[n[2]].norm() + field[n[3]].norm());
                mag_grid[py * nx_phys + px] = avg;
            }
        }
    }
    let mut overlay_fields = BTreeMap::new();
    overlay_fields.insert(overlay_name.to_string(), mag_grid);

    let iso_sdf = Implicit2D::DensityGrid2D {
        origin: [0.5 * dx, 0.5 * dy],
        dx,
        dy,
        nx: nx_phys,
        ny: ny_phys,
        rho: rho_col_major,
        iso: 0.5,
    };
    let raw_contours = extract_contours_2d(
        &iso_sdf,
        [[bbox[0], bbox[2]], [bbox[1], bbox[3]]],
        nx_phys.max(4),
        ny_phys.max(4),
        0.0,
        0,
    );
    let contours = raw_contours
        .into_iter()
        .map(|c| ContourPoly {
            region: region_name.to_string(),
            closed: c.closed,
            pts: c.points,
        })
        .collect();

    TopologySnapshot {
        bbox_2d: ([0.0, 0.0], [nx_phys as f64 * dx, ny_phys as f64 * dy]),
        grid_nx: nx_phys,
        grid_ny: ny_phys,
        primary_field,
        primary_label: primary_label.to_string(),
        overlay_fields,
        contours,
        summary_metrics,
        mesh_3d: None,
    }
}

struct ImplicitStageState {
    theta: Vec<f64>,
    rho_bar: Vec<f64>,
    jac: Vec<f64>,
    area_fraction: f64,
    area_grad: Vec<f64>,
}

struct ImplicitWaveCore {
    name: String,
    sdf_bbox: [f64; 4],
    centroids: Vec<[f64; 2]>,
    param: ImplicitWaveParametrization,
    interface_width: f64,
    max_area_frac: Option<f64>,
    baseline_theta: Vec<f64>,
}

impl ImplicitWaveCore {
    fn new(
        name: impl Into<String>,
        sdf_bbox: [f64; 4],
        centroids: Vec<[f64; 2]>,
        param: ImplicitWaveParametrization,
        interface_width: f64,
        max_area_frac: Option<f64>,
        baseline_theta: Option<Vec<f64>>,
    ) -> Result<Self, String> {
        let name = name.into();
        let default_base = param.default_baseline(sdf_bbox);
        let baseline = baseline_theta.unwrap_or(default_base);
        if baseline.len() != param.var_bounds(sdf_bbox).len() {
            return Err(format!("{name} baseline length mismatch"));
        }
        Ok(Self {
            name,
            sdf_bbox,
            centroids,
            param,
            interface_width,
            max_area_frac,
            baseline_theta: baseline,
        })
    }

    fn compute_state(&self, theta: &[f64], need_grads: bool) -> Result<ImplicitStageState, String> {
        let (rho_bar, jac) = self.param.eval_element_densities(
            self.sdf_bbox,
            &self.centroids,
            self.interface_width,
            theta,
            need_grads,
        )?;
        let inv_n = 1.0 / rho_bar.len() as f64;
        let area_fraction = rho_bar.iter().sum::<f64>() * inv_n;
        let area_grad = if need_grads {
            chain_elem_grad_to_theta(&vec![inv_n; rho_bar.len()], &jac, theta.len())
        } else {
            Vec::new()
        };
        Ok(ImplicitStageState {
            theta: theta.to_vec(),
            rho_bar,
            jac,
            area_fraction,
            area_grad,
        })
    }

    fn eval_stage0(
        &self,
        theta: &[f64],
        need_grads: bool,
        state: &mut Box<dyn Any + Send>,
    ) -> Result<StageOutcome, String> {
        let t0 = Instant::now();
        let st = self.compute_state(theta, need_grads)?;
        let mut constraints = Vec::new();
        let mut constraint_grads = Vec::new();
        if let Some(vmax) = self.max_area_frac {
            constraints.push(ConstraintMargin::le(
                "max_area_fraction",
                st.area_fraction,
                vmax,
                "-",
            ));
            constraint_grads.push(if need_grads {
                Some(st.area_grad.clone())
            } else {
                None
            });
        }
        let mut metrics = BTreeMap::new();
        metrics.insert("exact_build".to_string(), 1.0);
        metrics.insert("area_fraction".to_string(), st.area_fraction);
        *state = Box::new(st);

        Ok(StageOutcome {
            objectives: BTreeMap::new(),
            objective_grads: BTreeMap::new(),
            constraints,
            constraint_grads,
            metrics,
            snapshot: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

/// Mode A / Mode B implicit geometry [`TopOptPhysics`] adapter for 2D RF waveguides (e.g.,
/// parameterized dielectric resonator posts or B-spline level-sets).
pub struct RfWaveguideImplicitPhysics {
    prob: RfTopOptProblem,
    plan: RfGridPlan,
    core: ImplicitWaveCore,
}

impl RfWaveguideImplicitPhysics {
    pub fn new(
        name: impl Into<String>,
        prob: RfTopOptProblem,
        param: ImplicitWaveParametrization,
        interface_width: f64,
        max_area_frac: Option<f64>,
        baseline_theta: Option<Vec<f64>>,
    ) -> Result<Self, String> {
        let plan = RfGridPlan::build_with_freqs(&prob, true)?;
        let centroids: Vec<[f64; 2]> = plan
            .design_elems
            .iter()
            .map(|&(ix, iy)| {
                [
                    (ix as f64 - prob.pml_x_cells as f64 + 0.5) * plan.dx,
                    (iy as f64 - prob.pml_y_cells as f64 + 0.5) * plan.dy,
                ]
            })
            .collect();
        let core = ImplicitWaveCore::new(
            name,
            prob.design_box,
            centroids,
            param,
            interface_width.max(0.5 * plan.dx.min(plan.dy)),
            max_area_frac,
            baseline_theta,
        )?;
        Ok(Self { prob, plan, core })
    }

    fn eval_stage1(
        &self,
        theta: &[f64],
        need_grads: bool,
        state: &mut Box<dyn Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String> {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let t0 = Instant::now();
        let st_guard;
        let st = match state.downcast_ref::<ImplicitStageState>() {
            Some(s) if s.theta.as_slice() == theta && (!need_grads || !s.jac.is_empty()) => s,
            _ => {
                st_guard = self.core.compute_state(theta, need_grads)?;
                &st_guard
            }
        };

        let sym_lu = self
            .plan
            .sym_lu
            .as_ref()
            .expect("RfWaveguideImplicitPhysics builds sym_lu");
        let ev = eval_rf_with_plan(
            &self.prob,
            &self.plan,
            &st.rho_bar,
            need_grads,
            sym_lu,
            None,
        )?;

        let mut objectives = BTreeMap::new();
        objectives.insert("wave_objective".to_string(), ev.objective);
        objectives.insert("dielectric_area_fraction".to_string(), st.area_fraction);

        let mut objective_grads = BTreeMap::new();
        if need_grads {
            let g_wave = chain_elem_grad_to_theta(&ev.grad_rho_bar, &st.jac, theta.len());
            objective_grads.insert("wave_objective".to_string(), g_wave);
            objective_grads.insert("dielectric_area_fraction".to_string(), st.area_grad.clone());
        }

        let mut metrics = BTreeMap::new();
        if let Some(mid) = ev.samples.get(ev.samples.len() / 2) {
            metrics.insert("s21_db".to_string(), mid.s21_db);
            metrics.insert("s11_db".to_string(), mid.s11_db);
            metrics.insert("s21_sq".to_string(), mid.s21_sq);
            metrics.insert("s11_sq".to_string(), mid.s11_sq);
        }

        let snapshot = Some(build_wave_snapshot(
            self.prob.design_box,
            self.prob.nx_phys,
            self.prob.ny_phys,
            self.prob.pml_x_cells,
            self.prob.pml_y_cells,
            self.plan.nx_total,
            self.plan.ny_total,
            self.plan.dx,
            self.plan.dy,
            &self.plan.design_elems,
            &st.rho_bar,
            &ev.mid_field,
            "dielectric",
            "dielectric_density",
            "field_mag",
            metrics.clone(),
        ));

        Ok(StageOutcome {
            objectives,
            objective_grads,
            constraints: Vec::new(),
            constraint_grads: Vec::new(),
            metrics,
            snapshot,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

impl TopOptPhysics for RfWaveguideImplicitPhysics {
    fn name(&self) -> &str {
        &self.core.name
    }

    fn stages(&self) -> Vec<EvalStageSpec> {
        vec![
            EvalStageSpec {
                name: "Implicit SDF Evaluation & Area Gate".to_string(),
                nominal_ms: 0.5,
                gate: true,
            },
            EvalStageSpec {
                name: "2D RF Waveguide Complex Helmholtz + Wirtinger Adjoint".to_string(),
                nominal_ms: 25.0,
                gate: false,
            },
        ]
    }

    fn objective_specs(&self) -> Vec<(String, bool, String)> {
        vec![
            ("wave_objective".to_string(), true, "-".to_string()),
            ("dielectric_area_fraction".to_string(), true, "-".to_string()),
        ]
    }

    fn var_bounds(&self) -> Vec<(String, f64, f64)> {
        self.core.param.var_bounds(self.core.sdf_bbox)
    }

    fn baseline(&self) -> Option<Vec<f64>> {
        Some(self.core.baseline_theta.clone())
    }

    fn eval_stage(
        &self,
        stage_idx: usize,
        theta: &[f64],
        need_grads: bool,
        state: &mut Box<dyn Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String> {
        match stage_idx {
            0 => self.core.eval_stage0(theta, need_grads, state),
            1 => self.eval_stage1(theta, need_grads, state, cancel),
            _ => Err(format!("RfWaveguideImplicitPhysics: invalid stage {stage_idx}")),
        }
    }
}

/// Mode A / Mode B implicit geometry [`TopOptPhysics`] adapter for 2D acoustic mufflers and
/// sound barriers (e.g., parameterized rigid baffle capsules or B-spline level-sets).
pub struct AcousticMufflerImplicitPhysics {
    prob: AcousticTopOptProblem,
    plan: AcousticGridPlan,
    core: ImplicitWaveCore,
}

impl AcousticMufflerImplicitPhysics {
    pub fn new(
        name: impl Into<String>,
        prob: AcousticTopOptProblem,
        param: ImplicitWaveParametrization,
        interface_width: f64,
        max_area_frac: Option<f64>,
        baseline_theta: Option<Vec<f64>>,
    ) -> Result<Self, String> {
        let plan = AcousticGridPlan::build_with_freqs(&prob, true)?;
        let centroids: Vec<[f64; 2]> = plan
            .design_elems
            .iter()
            .map(|&(ix, iy)| {
                [
                    (ix as f64 - plan.pml_x as f64 + 0.5) * plan.dx,
                    (iy as f64 + 0.5) * plan.dy,
                ]
            })
            .collect();
        let mut sdf_bbox = prob.design_boxes[0];
        for b in &prob.design_boxes[1..] {
            sdf_bbox[0] = sdf_bbox[0].min(b[0]);
            sdf_bbox[1] = sdf_bbox[1].max(b[1]);
            sdf_bbox[2] = sdf_bbox[2].min(b[2]);
            sdf_bbox[3] = sdf_bbox[3].max(b[3]);
        }
        let core = ImplicitWaveCore::new(
            name,
            sdf_bbox,
            centroids,
            param,
            interface_width.max(0.5 * plan.dx.min(plan.dy)),
            max_area_frac,
            baseline_theta,
        )?;
        Ok(Self { prob, plan, core })
    }

    fn eval_stage1(
        &self,
        theta: &[f64],
        need_grads: bool,
        state: &mut Box<dyn Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String> {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let t0 = Instant::now();
        let st_guard;
        let st = match state.downcast_ref::<ImplicitStageState>() {
            Some(s) if s.theta.as_slice() == theta && (!need_grads || !s.jac.is_empty()) => s,
            _ => {
                st_guard = self.core.compute_state(theta, need_grads)?;
                &st_guard
            }
        };

        let sym_lu = self
            .plan
            .sym_lu
            .as_ref()
            .expect("AcousticMufflerImplicitPhysics builds sym_lu");
        let ev = self.plan.eval_objective(
            &self.prob,
            &st.rho_bar,
            need_grads,
            sym_lu,
            None,
        )?;

        let mut objectives = BTreeMap::new();
        objectives.insert("acoustic_objective".to_string(), ev.objective);
        objectives.insert("solid_area_fraction".to_string(), st.area_fraction);

        let mut objective_grads = BTreeMap::new();
        if need_grads {
            let g_ac = chain_elem_grad_to_theta(&ev.grad_rho_bar, &st.jac, theta.len());
            objective_grads.insert("acoustic_objective".to_string(), g_ac);
            objective_grads.insert("solid_area_fraction".to_string(), st.area_grad.clone());
        }

        let mut metrics = BTreeMap::new();
        if let Some(mid) = ev.samples.get(ev.samples.len() / 2) {
            if let Some(tl) = mid.tl_db {
                metrics.insert("tl_db".to_string(), tl);
            }
            if let Some(spl) = mid.zone_spl_db {
                metrics.insert("zone_spl_db".to_string(), spl);
            }
            if let Some(p2) = mid.zone_p2_mean {
                metrics.insert("zone_p2_mean".to_string(), p2);
            }
        }

        let snapshot = Some(build_wave_snapshot(
            self.core.sdf_bbox,
            self.prob.nx_phys,
            self.prob.ny_phys,
            self.plan.pml_x,
            0,
            self.plan.nx_total,
            self.plan.ny_total,
            self.plan.dx,
            self.plan.dy,
            &self.plan.design_elems,
            &st.rho_bar,
            &ev.mid_field,
            "baffle_solid",
            "solid_density",
            "pressure_mag",
            metrics.clone(),
        ));

        Ok(StageOutcome {
            objectives,
            objective_grads,
            constraints: Vec::new(),
            constraint_grads: Vec::new(),
            metrics,
            snapshot,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

impl TopOptPhysics for AcousticMufflerImplicitPhysics {
    fn name(&self) -> &str {
        &self.core.name
    }

    fn stages(&self) -> Vec<EvalStageSpec> {
        vec![
            EvalStageSpec {
                name: "Implicit SDF Evaluation & Area Gate".to_string(),
                nominal_ms: 0.5,
                gate: true,
            },
            EvalStageSpec {
                name: "2D Acoustic Helmholtz + Wirtinger Adjoint".to_string(),
                nominal_ms: 25.0,
                gate: false,
            },
        ]
    }

    fn objective_specs(&self) -> Vec<(String, bool, String)> {
        vec![
            ("acoustic_objective".to_string(), true, "-".to_string()),
            ("solid_area_fraction".to_string(), true, "-".to_string()),
        ]
    }

    fn var_bounds(&self) -> Vec<(String, f64, f64)> {
        self.core.param.var_bounds(self.core.sdf_bbox)
    }

    fn baseline(&self) -> Option<Vec<f64>> {
        Some(self.core.baseline_theta.clone())
    }

    fn eval_stage(
        &self,
        stage_idx: usize,
        theta: &[f64],
        need_grads: bool,
        state: &mut Box<dyn Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String> {
        match stage_idx {
            0 => self.core.eval_stage0(theta, need_grads, state),
            1 => self.eval_stage1(theta, need_grads, state, cancel),
            _ => Err(format!("AcousticMufflerImplicitPhysics: invalid stage {stage_idx}")),
        }
    }
}

// ============================================================================
// 6. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pde::rf::{deembed_to_dut, slab_fabry_perot_exact};

    fn assert_fd_match(name: &str, x: &[f64], eps: f64, tol: f64, mut f: impl FnMut(&[f64]) -> (f64, Vec<f64>)) {
        let (_, grad) = f(x);
        let mut max_rel = 0.0_f64;
        let step = (x.len() / 12).max(1);
        for idx in (0..x.len()).step_by(step) {
            let mut xp = x.to_vec();
            let mut xm = x.to_vec();
            xp[idx] += eps;
            xm[idx] -= eps;
            let fd = (f(&xp).0 - f(&xm).0) / (2.0 * eps);
            let denom = grad[idx].abs().max(fd.abs()).max(1e-12);
            max_rel = max_rel.max((grad[idx] - fd).abs() / denom);
        }
        assert!(
            max_rel < tol,
            "FD check failed for {name}: max rel err = {max_rel:.3e} >= {tol:.3e}"
        );
    }

    fn pseudo_rand(seed: u64, n: usize, lo: f64, hi: f64) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 11) as f64) / ((1u64 << 53) as f64);
                lo + (hi - lo) * u
            })
            .collect()
    }

    #[test]
    fn rf_wirtinger_adjoints_match_centered_fd() {
        // 1) TE_Ez mode 1 -> 2 with lossy dielectric
        let mut prob_te = RfTopOptProblem::wr90_mode_converter(&[15.0e9], 1, 2);
        prob_te.nx_phys = 24;
        prob_te.ny_phys = 8;
        let dx = prob_te.length / prob_te.nx_phys as f64;
        prob_te.design_box = [6.0 * dx, 14.0 * dx, 0.0, prob_te.width];
        prob_te.loss_imag = 0.35;
        let plan_te = RfGridPlan::build(&prob_te).unwrap();
        let rho_te = pseudo_rand(42, plan_te.design_elems.len(), 0.15, 0.85);
        let mut cache = SparseComplexCache::new();

        assert_fd_match("RF TE |S11|^2", &rho_te, 1e-5, 1e-6, |r| {
            let ev = eval_rf_single_frequency(&prob_te, r, 15.0e9, true, &mut cache).unwrap();
            (ev.sample.s11_sq, ev.d_s11_sq_d_rho)
        });
        assert_fd_match("RF TE |S21|^2", &rho_te, 1e-5, 1e-6, |r| {
            let ev = eval_rf_single_frequency(&prob_te, r, 15.0e9, true, &mut cache).unwrap();
            (ev.sample.s21_sq, ev.d_s21_sq_d_rho)
        });

        // 2) TM_Hz mode 0 -> 1 with lossy dielectric + multi-freq LSE
        let mut prob_tm = prob_te.clone();
        prob_tm.polarization = Polarization::TmHz;
        prob_tm.mode_in = 0;
        prob_tm.mode_out = 1;
        prob_tm.frequencies = vec![
            RfFreqSpec {
                freq_hz: 10.0e9,
                target: RfFreqTarget::MaximizeTransmission { weight: 1.0 },
            },
            RfFreqSpec {
                freq_hz: 14.0e9,
                target: RfFreqTarget::MinimizeReflection { weight: 0.7 },
            },
        ];
        prob_tm.aggregation = MultiFreqAggregation::LogSumExp { alpha: 6.0 };
        assert_fd_match("RF TM |S21|^2", &rho_te, 1e-6, 1e-6, |r| {
            let ev = eval_rf_single_frequency(&prob_tm, r, 14.0e9, true, &mut cache).unwrap();
            (ev.sample.s21_sq, ev.d_s21_sq_d_rho)
        });
        assert_fd_match("RF TM LSE multi-freq", &rho_te, 1e-5, 1e-6, |r| {
            let ev = eval_rf_objective(&prob_tm, r, true, &mut cache).unwrap();
            (ev.objective, ev.grad_rho_bar)
        });

        // 3) 4-sided UPML 90-deg dielectric waveguide bend
        let mut prob_bend = RfTopOptProblem::dielectric_bend_90(&[C0 / 1.55e-6], 12.0);
        prob_bend.nx_phys = 18;
        prob_bend.ny_phys = 18;
        let plan_bend = RfGridPlan::build(&prob_bend).unwrap();
        let rho_bend = pseudo_rand(77, plan_bend.design_elems.len(), 0.2, 0.8);
        assert_fd_match("RF 90-deg bend |S21|^2", &rho_bend, 1e-5, 1e-6, |r| {
            let ev = eval_rf_objective(&prob_bend, r, true, &mut cache).unwrap();
            (ev.objective, ev.grad_rho_bar)
        });
    }

    #[test]
    fn acoustic_wirtinger_adjoints_match_centered_fd() {
        let mut cache = SparseComplexCache::new();
        // 1) Acoustic duct muffler (RAMP and SIMP)
        for law in [
            AcousticMaterialLaw::Ramp { q: 3.0 },
            AcousticMaterialLaw::Simp { p: 3.0 },
        ] {
            let mut prob = AcousticTopOptProblem::duct_muffler_2d(&[600.0, 800.0], 0.5);
            prob.nx_phys = 22;
            prob.ny_phys = 8;
            let dx = prob.length / prob.nx_phys as f64;
            prob.design_boxes = vec![[6.0 * dx, 14.0 * dx, 0.0, prob.height]];
            prob.passive_air_boxes = vec![[6.0 * dx, 14.0 * dx, 0.3 * prob.height, 0.7 * prob.height]];
            prob.material_law = law;
            let plan = AcousticGridPlan::build(&prob).unwrap();
            let rho = pseudo_rand(19, plan.design_elems.len(), 0.15, 0.85);
            assert_fd_match("Acoustic duct |T|^2", &rho, 1e-5, 1e-6, |r| {
                let ev = eval_acoustic_objective(&prob, r, true, &mut cache).unwrap();
                (ev.objective, ev.grad_rho_bar)
            });

            prob.objective = AcousticObjective::MaximizeTransmissionLoss {
                reg_eps: 1e-4,
                weight: 1.0,
            };
            assert_fd_match("Acoustic duct TL", &rho, 1e-5, 1e-6, |r| {
                let ev = eval_acoustic_objective(&prob, r, true, &mut cache).unwrap();
                (ev.objective, ev.grad_rho_bar)
            });
        }

        // 2) Acoustic half-space sound barrier listener-zone integral
        let mut prob_sb = AcousticTopOptProblem::sound_barrier_2d(&[450.0], 0.5);
        prob_sb.nx_phys = 18;
        prob_sb.ny_phys = 10;
        let plan_sb = AcousticGridPlan::build(&prob_sb).unwrap();
        let rho_sb = pseudo_rand(99, plan_sb.design_elems.len(), 0.15, 0.85);
        assert_fd_match("Acoustic barrier zone |p|^2", &rho_sb, 1e-5, 1e-6, |r| {
            let ev = eval_acoustic_objective(&prob_sb, r, true, &mut cache).unwrap();
            (ev.objective, ev.grad_rho_bar)
        });
    }

    #[test]
    fn rf_empty_wr90_passivity_and_fabry_perot_slab() {
        let mut prob = RfTopOptProblem::wr90_bandpass_filter(&[10.0e9], &[]);
        prob.nx_phys = 60;
        prob.ny_phys = 16;
        prob.pml_x_cells = 10;
        prob.loss_imag = 0.0;
        prob.eps_solid = 4.0;
        let dx = prob.length / prob.nx_phys as f64;
        // Slab from cell 20..32 (12 cells = 0.01 m)
        let d0 = 20.0 * dx;
        let d1 = 32.0 * dx;
        prob.design_box = [d0, d1, 0.0, prob.width];
        let plan = RfGridPlan::build(&prob).unwrap();
        let mut cache = SparseComplexCache::new();

        // Empty air guide check: 10-cell cubic UPML has a discrete truncation reflection floor of
        // ~1e-5 (-49 dB), consistent with `omp::pde::rf`'s -49.9 dB WR-90 benchmark.
        let air = vec![0.0; plan.design_elems.len()];
        let ev_air = eval_rf_single_frequency(&prob, &air, 10.0e9, false, &mut cache).unwrap();
        let p_sum_air = ev_air.sample.s11_sq + ev_air.sample.s21_sq;
        assert!(ev_air.sample.s11_sq < 1e-4, "empty guide reflection {}", ev_air.sample.s11_sq);
        assert!((p_sum_air - 1.0).abs() < 1e-4, "empty guide passivity {p_sum_air}");

        // Full-height slab vs exact analytical Fabry-Perot
        let solid = vec![1.0; plan.design_elems.len()];
        let ev_slab = eval_rf_single_frequency(&prob, &solid, 10.0e9, false, &mut cache).unwrap();
        let p_sum_slab = ev_slab.sample.s11_sq + ev_slab.sample.s21_sq;
        // Q4 spatial dispersion inside an eps_r = 4 dielectric slab (~12 elements/width) introduces
        // ~0.3% discrete port-projection mismatch.
        assert!((p_sum_slab - 1.0).abs() < 5e-3, "lossless slab passivity {p_sum_slab}");

        let slab_len = d1 - d0;
        let x_p1 = prob.port1_offset_cells as f64 * dx;
        let d_p1_to_dut = d0 - x_p1;
        let k0 = 2.0 * PI * 10.0e9 / C0;
        let kc = PI / prob.width;
        let beta0 = C64::new((k0 * k0 - kc * kc).sqrt(), 0.0);
        let (s11_de, s21_de) =
            deembed_to_dut(ev_slab.sample.s11, ev_slab.sample.s21, beta0, d_p1_to_dut, slab_len);
        let (s11_ex, s21_ex) = slab_fabry_perot_exact(
            10.0e9,
            prob.width,
            1,
            slab_len,
            4.0,
            1.0,
            Polarization::TeEz,
        );
        let err_s11 = (s11_de.norm() - s11_ex.norm()).abs();
        let err_s21 = (s21_de.norm() - s21_ex.norm()).abs();
        // Q4 spatial dispersion inside an eps_r = 4 dielectric slab (~12 elements/width) yields ~0.8% magnitude error.
        assert!(err_s11 < 1.5e-2 && err_s21 < 1.5e-2, "Fabry-Perot mismatch: {err_s11}, {err_s21}");
    }

    #[test]
    fn bounded_15_iter_rf_and_acoustic_topopt_converge() {
        // 1) WR-90 Mode Converter (TE10 -> TE20)
        let mut prob_mc = RfTopOptProblem::wr90_mode_converter(&[15.0e9], 1, 2);
        prob_mc.nx_phys = 28;
        prob_mc.ny_phys = 10;
        let dx_rf = prob_mc.length / prob_mc.nx_phys as f64;
        prob_mc.design_box = [6.0 * dx_rf, 20.0 * dx_rf, 0.0, prob_mc.width];
        prob_mc.opt.filter = WaveFilterKind::Cone { r_min: 1.5 * dx_rf };
        prob_mc.opt.max_iter = 15;
        let res_mc = solve_rf_topopt(&prob_mc).unwrap();
        assert!(
            res_mc.objective < res_mc.objective_history[0] - 0.1,
            "WR-90 mode converter did not improve: {:?}",
            res_mc.objective_history
        );

        // 2) Acoustic Open-Corridor Reactive Muffler
        let mut prob_ac = AcousticTopOptProblem::duct_muffler_2d(&[600.0], 0.60);
        prob_ac.nx_phys = 24;
        prob_ac.ny_phys = 8;
        let dx_ac = prob_ac.length / prob_ac.nx_phys as f64;
        prob_ac.design_boxes = vec![[6.0 * dx_ac, 18.0 * dx_ac, 0.0, prob_ac.height]];
        prob_ac.passive_air_boxes = vec![[6.0 * dx_ac, 18.0 * dx_ac, 0.3 * prob_ac.height, 0.7 * prob_ac.height]];
        prob_ac.opt.filter = WaveFilterKind::Cone { r_min: 1.5 * dx_ac };
        prob_ac.opt.max_iter = 15;
        let res_ac = solve_acoustic_topopt(&prob_ac).unwrap();
        assert!(
            res_ac.objective < res_ac.objective_history[0] * 0.5,
            "Acoustic muffler did not reduce |T|^2: {:?}",
            res_ac.objective_history
        );
        assert!(res_ac.volume_fraction <= 0.605, "volume violated: {}", res_ac.volume_fraction);
        assert!(
            (res_ac.objective - *res_ac.objective_history.last().unwrap()).abs() < 1e-12,
            "Acoustic final objective {} != last history {}",
            res_ac.objective,
            res_ac.objective_history.last().unwrap()
        );
    }

    #[test]
    fn wr90_bandpass_and_mode_converter_24x12_converge_passively_and_consistently() {
        // Matches `topopt_wave_inverse_design` Case 0 (24x12, Vf=0.50, 20 iters)
        let mut prob_bp = RfTopOptProblem::wr90_bandpass_filter(&[10.0e9], &[8.2e9, 11.5e9]);
        prob_bp.nx_phys = 24;
        prob_bp.ny_phys = 12;
        prob_bp.port1_offset_cells = 3;
        prob_bp.port2_offset_cells = 3;
        let dx = prob_bp.length / prob_bp.nx_phys as f64;
        prob_bp.design_box = [0.20 * prob_bp.length, 0.80 * prob_bp.length, 0.0, prob_bp.width];
        prob_bp.opt.max_iter = 20;
        prob_bp.opt.max_vol_frac = Some(0.50);
        prob_bp.opt.init_rho = 0.425;
        prob_bp.opt.filter = WaveFilterKind::Cone { r_min: 1.5 * dx };
        prob_bp.opt.beta_schedule = BetaSchedule {
            beta_init: 1.0,
            beta_max: 16.0,
            factor: 2.0,
            step_iters: 6,
            start_iter: 6,
        };
        let res_bp = solve_rf_topopt(&prob_bp).unwrap();
        assert!(
            (res_bp.objective - *res_bp.objective_history.last().unwrap()).abs() < 1e-12,
            "BP objective {} != last history {}",
            res_bp.objective,
            res_bp.objective_history.last().unwrap()
        );
        assert!(
            res_bp.objective < res_bp.objective_history[0] - 0.5,
            "BP did not improve cleanly: {:?}",
            res_bp.objective_history
        );
        assert!(res_bp.samples[0].s21_sq > 0.90, "BP passband |S21|^2 too low: {}", res_bp.samples[0].s21_sq);
        assert!(res_bp.samples[1].s11_sq > 0.80 && res_bp.samples[2].s11_sq > 0.80);
        for s in &res_bp.samples {
            let p_sum = s.s11_sq + s.s21_sq;
            assert!(
                (0.99..=1.0055).contains(&p_sum),
                "BP lossless passivity violated at {:.2} GHz: |S11|^2+|S21|^2 = {p_sum}",
                s.freq_hz * 1e-9
            );
        }

        // Matches `topopt_wave_inverse_design` Case 1 (24x12, Vf=0.50, 20 iters)
        let mut prob_mc = RfTopOptProblem::wr90_mode_converter(&[15.0e9], 1, 2);
        prob_mc.nx_phys = 24;
        prob_mc.ny_phys = 12;
        prob_mc.port1_offset_cells = 3;
        prob_mc.port2_offset_cells = 3;
        prob_mc.design_box = [0.20 * prob_mc.length, 0.80 * prob_mc.length, 0.0, prob_mc.width];
        prob_mc.opt.max_iter = 20;
        prob_mc.opt.max_vol_frac = Some(0.50);
        prob_mc.opt.init_rho = 0.425;
        prob_mc.opt.filter = WaveFilterKind::Cone { r_min: 1.5 * dx };
        prob_mc.opt.beta_schedule = prob_bp.opt.beta_schedule;
        let res_mc = solve_rf_topopt(&prob_mc).unwrap();
        assert!(
            (res_mc.objective - *res_mc.objective_history.last().unwrap()).abs() < 1e-12,
            "MC objective {} != last history {}",
            res_mc.objective,
            res_mc.objective_history.last().unwrap()
        );
        assert!(res_mc.samples[0].s21_sq > 0.90, "MC |S21|^2 too low: {}", res_mc.samples[0].s21_sq);
        assert!(res_mc.samples[0].s11_sq + res_mc.samples[0].s21_sq <= 1.005);
    }

    #[test]
    fn implicit_topopt_physics_adapters_and_grads() {
        let cancel = AtomicBool::new(false);

        // 1) RF Mode A Circles adapter
        let mut rf_prob = RfTopOptProblem::wr90_bandpass_filter(&[10.0e9], &[]);
        rf_prob.nx_phys = 24;
        rf_prob.ny_phys = 8;
        let dx = rf_prob.length / rf_prob.nx_phys as f64;
        let design_box_rf = [6.0 * dx, 18.0 * dx, 0.0, rf_prob.width];
        rf_prob.design_box = design_box_rf;
        let rf_phys = RfWaveguideImplicitPhysics::new(
            "rf_posts",
            rf_prob,
            ImplicitWaveParametrization::Circles {
                n_circles: 2,
                r_min: 0.0015,
                r_max: 0.006,
                blend_k: 0.002,
            },
            1.5 * dx,
            Some(0.65),
            None,
        )
        .unwrap();
        let eval_rf = |th: &[f64]| {
            let mut st: Box<dyn Any + Send> = Box::new(());
            let o0 = rf_phys.eval_stage(0, th, true, &mut st, &cancel).unwrap();
            let o1 = rf_phys.eval_stage(1, th, true, &mut st, &cancel).unwrap();
            assert!(o1.snapshot.is_some());
            (
                o1.objectives["wave_objective"],
                o1.objective_grads["wave_objective"].clone(),
                o0.constraints[0].violation,
                o0.constraint_grads[0].clone().unwrap(),
            )
        };
        // Baseline places circular posts on the WR-90 TE10 mirror plane cy = width / 2, where
        // symmetry enforces dJ/d(cy) == 0 (FD eps=1e-6 yields ~5e-11 cancellation noise). Check
        // exact symmetry on baseline, then verify all 6 parameters against FD at an asymmetric point.
        let base_rf = rf_phys.baseline().unwrap();
        let (_, g_base, _, _) = eval_rf(&base_rf);
        assert!(g_base[1].abs() < 1e-12 && g_base[4].abs() < 1e-12);

        let [x0, x1, y0, y1] = design_box_rf;
        let theta_rf = vec![
            x0 + 0.30 * (x1 - x0),
            y0 + 0.37 * (y1 - y0),
            0.0035,
            x0 + 0.72 * (x1 - x0),
            y0 + 0.64 * (y1 - y0),
            0.0042,
        ];
        assert_fd_match("RfWaveguideImplicitPhysics wave_obj", &theta_rf, 1e-6, 1e-5, |t| {
            let (v, g, _, _) = eval_rf(t);
            (v, g)
        });
        assert_fd_match("RfWaveguideImplicitPhysics area_con", &theta_rf, 1e-6, 1e-6, |t| {
            let (_, _, c, cg) = eval_rf(t);
            (c, cg)
        });

        // 2) Acoustic Mode A Capsules adapter
        let mut ac_prob = AcousticTopOptProblem::duct_muffler_2d(&[600.0], 0.65);
        ac_prob.nx_phys = 22;
        ac_prob.ny_phys = 8;
        let dx_ac = ac_prob.length / ac_prob.nx_phys as f64;
        ac_prob.design_boxes = vec![[6.0 * dx_ac, 16.0 * dx_ac, 0.0, ac_prob.height]];
        ac_prob.passive_air_boxes = vec![[6.0 * dx_ac, 16.0 * dx_ac, 0.3 * ac_prob.height, 0.7 * ac_prob.height]];
        let ac_phys = AcousticMufflerImplicitPhysics::new(
            "muffler_capsules",
            ac_prob,
            ImplicitWaveParametrization::Capsules {
                n_capsules: 2,
                r_min: 0.015,
                r_max: 0.06,
                blend_k: 0.02,
            },
            1.5 * dx_ac,
            Some(0.65),
            None,
        )
        .unwrap();
        let theta_ac = ac_phys.baseline().unwrap();
        assert_fd_match("AcousticMufflerImplicitPhysics wave_obj", &theta_ac, 1e-6, 1e-5, |t| {
            let mut st: Box<dyn Any + Send> = Box::new(());
            let _ = ac_phys.eval_stage(0, t, true, &mut st, &cancel).unwrap();
            let o1 = ac_phys.eval_stage(1, t, true, &mut st, &cancel).unwrap();
            (
                o1.objectives["acoustic_objective"],
                o1.objective_grads["acoustic_objective"].clone(),
            )
        });

        // 3) Mode B B-spline level-set adapter
        let mut rf_b = RfTopOptProblem::wr90_bandpass_filter(&[10.0e9], &[]);
        rf_b.nx_phys = 22;
        rf_b.ny_phys = 8;
        let dx_b = rf_b.length / rf_b.nx_phys as f64;
        rf_b.design_box = [6.0 * dx_b, 16.0 * dx_b, 0.0, rf_b.width];
        let bspline_phys = RfWaveguideImplicitPhysics::new(
            "rf_bspline",
            rf_b,
            ImplicitWaveParametrization::BSplineLevelSet {
                nu: 4,
                nv: 4,
                coeff_min: -0.005,
                coeff_max: 0.005,
            },
            1.5 * dx_b,
            None,
            None,
        )
        .unwrap();
        let theta_bs = pseudo_rand(314, 16, -0.002, 0.002);
        assert_fd_match("RfWaveguideImplicitPhysics BSpline", &theta_bs, 1e-6, 1e-5, |t| {
            let mut st: Box<dyn Any + Send> = Box::new(());
            let _ = bspline_phys.eval_stage(0, t, true, &mut st, &cancel).unwrap();
            let o1 = bspline_phys.eval_stage(1, t, true, &mut st, &cancel).unwrap();
            (
                o1.objectives["wave_objective"],
                o1.objective_grads["wave_objective"].clone(),
            )
        });
    }

    #[test]
    fn rf_rightwall_inhomogeneous_port_gpow_and_match_sparams_single_adjoint() {
        // 1) RightWall port with dielectric output waveguide (beta_out != beta_in even for mode 1 -> 1)
        //    verifies g_pow = sqrt(beta_out.re / beta_in.re) != 1.0 and MatchSParams single adjoint vs FD.
        let mut prob = RfTopOptProblem::wr90_bandpass_filter(&[10.0e9, 11.0e9], &[]);
        prob.nx_phys = 28;
        prob.ny_phys = 10;
        let dx = prob.length / prob.nx_phys as f64;
        prob.port1_offset_cells = 3;
        prob.port2_offset_cells = 3;
        prob.design_box = [6.0 * dx, 18.0 * dx, 0.0, prob.width];
        // Dielectric slab in output waveguide section (x >= 20 * dx) -> beta_out > beta_in
        prob.fixed_regions.push(RfFixedRegion {
            x_min: 19.0 * dx,
            x_max: prob.length + 1.0,
            y_min: 0.0,
            y_max: prob.width,
            eps_r: 2.25,
            mu_r: 1.0,
            sigma_e: 0.0,
        });
        prob.frequencies = vec![
            RfFreqSpec {
                freq_hz: 10.0e9,
                target: RfFreqTarget::MatchSParams {
                    target_s11: C64::new(0.1, -0.2),
                    target_s21: C64::new(0.7, 0.3),
                    w11: 0.6,
                    w21: 1.0,
                },
            },
            RfFreqSpec {
                freq_hz: 11.0e9,
                target: RfFreqTarget::MaximizeTransmission { weight: 0.8 },
            },
        ];
        let plan = RfGridPlan::build_with_freqs(&prob, false).unwrap();
        let rho = pseudo_rand(101, plan.design_elems.len(), 0.2, 0.8);
        let mut cache = SparseComplexCache::new();
        assert_fd_match("RF RightWall MatchSParams + g_pow", &rho, 3e-5, 1e-5, |r| {
            let ev = eval_rf_objective(&prob, r, true, &mut cache).unwrap();
            (ev.objective, ev.grad_rho_bar)
        });

        // Verify g_pow != 1.0 on air -> dielectric output port (uniform air interface gives |S11|^2+|S21|^2 ~ 1)
        let air = vec![0.0; plan.design_elems.len()];
        let ev_air = eval_rf_single_frequency(&prob, &air, 10.0e9, false, &mut cache).unwrap();
        let p_sum = ev_air.sample.s11_sq + ev_air.sample.s21_sq;
        assert!(
            (p_sum - 1.0).abs() < 1e-2,
            "air-to-dielectric RightWall port passivity failed (wrong g_pow?): |S11|^2+|S21|^2 = {p_sum}"
        );
    }

    #[test]
    fn solve_rf_and_acoustic_populate_initial_samples() {
        let mut prob_rf = RfTopOptProblem::wr90_bandpass_filter(&[10.0e9], &[]);
        prob_rf.nx_phys = 20;
        prob_rf.ny_phys = 8;
        let dx_rf = prob_rf.length / prob_rf.nx_phys as f64;
        prob_rf.design_box = [6.0 * dx_rf, 14.0 * dx_rf, 0.0, prob_rf.width];
        prob_rf.opt.max_iter = 4;
        let res_rf = solve_rf_topopt(&prob_rf).unwrap();
        assert_eq!(res_rf.initial_samples.len(), 1);
        assert!(res_rf.initial_samples[0].s21_sq.is_finite());

        let mut prob_ac = AcousticTopOptProblem::duct_muffler_2d(&[600.0, 800.0], 0.5);
        prob_ac.nx_phys = 20;
        prob_ac.ny_phys = 8;
        let dx_ac = prob_ac.length / prob_ac.nx_phys as f64;
        prob_ac.design_boxes = vec![[6.0 * dx_ac, 14.0 * dx_ac, 0.0, prob_ac.height]];
        prob_ac.passive_air_boxes = vec![[6.0 * dx_ac, 14.0 * dx_ac, 0.3 * prob_ac.height, 0.7 * prob_ac.height]];
        prob_ac.opt.max_iter = 4;
        let res_ac = solve_acoustic_topopt(&prob_ac).unwrap();
        assert_eq!(res_ac.initial_samples.len(), 2);
        assert!(res_ac.initial_samples[0].tl_db.is_some());
    }
}

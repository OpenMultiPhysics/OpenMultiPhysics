//! GPU-friendly polynomial-smoothed Multigrid V-cycle preconditioner (`omp_core::pde::gpu::multigrid`).
//!
//! Designed for massively parallel execution on `wgpu` (WGSL) and `CubeCL` compute devices with
//! zero sequential triangular solves:
//!
//! * **Hierarchy setup (host, built once):**
//!   - [`GpuMgHierarchy::SmoothedAggregation`]: smoothed-aggregation AMG (Vanek, Mandel & Brezina
//!     1996, *Computing* 56:179-196; Vanek, Brezina & Mandel 2001, *Numer. Math.* 88:559-579) with
//!     an automatic unsmoothed safeguard for strongly nonsymmetric operators (Sala & Tuminaro 2008,
//!     *SIAM J. Sci. Comput.* 31:143-166).
//!   - [`GpuMgHierarchy::Structured3d`]: 3D trilinear geometric prolongation with Galerkin coarse
//!     operators `A_c = P^T A P`.
//! * **Pure-SpMV polynomial smoothers (`S = S^T`):**
//!   - [`GpuSmoother::DampedJacobi`]: weighted Jacobi `omega = omega_factor / rho_upper`.
//!   - [`GpuSmoother::L1Jacobi`]: l1-Jacobi scaling `d_i = sum_j |a_ij|` (Baker, Falgout, Kolev & Yang
//!     2011, *SIAM J. Sci. Comput.* 33:2864-2887, eq. 2.5), guaranteeing `0 < lambda(D_l1^{-1} A) <= 1`
//!     for every symmetric positive definite matrix.
//!   - [`GpuSmoother::Chebyshev1`]: first-kind Chebyshev polynomial smoother on `[upper/30, upper]`
//!     (Adams, Brezina, Hu & Tuminaro 2003, *J. Comput. Phys.* 188:593-610).
//!   - [`GpuSmoother::Chebyshev4`]: fourth-kind Chebyshev polynomial smoother on `(0, upper]` (Lottes
//!     2023, *Numer. Linear Algebra Appl.* 30(6):e2518), requiring no lower spectral bound estimate
//!     and preserving strict error contraction across the entire spectrum.
//! * **Storage formats:** CSR and column-major coalesced ELLPACK ([`EllMatrix`], Bell & Garland 2009,
//!   *SC09*), with automatic per-level selection (`MatrixFormat::Auto`) and memory-budget accounting
//!   for `10^5`–`10^7` DOFs.
//! * **Execution & fallback:** Dispatches level SpMVs through a registered [`GpuSpmvHook`] when active
//!   and falls back seamlessly to rayon-parallel CPU CSR/ELL SpMV otherwise.

use std::sync::OnceLock;
use std::time::Instant;

use rayon::prelude::*;

use super::policy::{Device, GpuError, Precision, auto_min_nnz, disabled_by_env, wants_gpu};
use crate::pde::amg::{Prolongation, nonsymmetry};
use crate::pde::krylov::{LinearOperator, Preconditioner, SolveStats, SolverOptions, StopReason, cg};
use crate::pde::precond::Jacobi;
use crate::pde::sparse::{CsrMatrix, ROW_CHUNK, RealDirectLu, Scalar, VEC_CHUNK, axpy, norm2};

// =====================================================================================================================
// GPU Preconditioner & Smoother Policy
// =====================================================================================================================

/// Top-level GPU preconditioner selection for sparse SPD Krylov solves.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum GpuPreconditioner {
    /// Diagonal Jacobi scaling (`z = D^{-1} r`).
    #[default]
    Jacobi,
    /// Symmetric polynomial-smoothed Multigrid V-cycle (`B_MG = B_MG^T > 0`).
    Multigrid(GpuMultigridOptions),
}

impl GpuPreconditioner {
    /// Diagonal Jacobi preconditioner.
    pub fn jacobi() -> Self {
        Self::Jacobi
    }

    /// Default GPU-friendly Multigrid V-cycle preconditioner (4th-kind Chebyshev with l1 scaling).
    pub fn multigrid() -> Self {
        Self::Multigrid(GpuMultigridOptions::default())
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Jacobi => "jacobi",
            Self::Multigrid(_) => "multigrid",
        }
    }
}

/// Hierarchy construction mode for [`GpuMultigrid`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GpuMgHierarchy {
    /// Smoothed-aggregation AMG (Vanek et al. 1996) for general CSR matrices.
    #[default]
    Auto,
    /// Smoothed-aggregation AMG explicitly selected.
    SmoothedAggregation,
    /// Geometric trilinear coarsening on an interior 3D structured grid (`i + nx * (j + ny * k)`).
    Structured3d { nx: usize, ny: usize, nz: usize },
}

/// Pure-SpMV level smoother (zero sequential triangular solves; symmetric when pre == post).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GpuSmoother {
    /// Weighted Jacobi with `omega = omega_factor / gershgorin_bound(D^{-1} A)`.
    DampedJacobi { sweeps: usize, omega_factor: f64 },
    /// Baker et al. (2011) l1-Jacobi with `d_i = sum_j |a_ij|`, guaranteeing `lambda(D_l1^{-1} A) <= 1`.
    L1Jacobi { sweeps: usize, omega: f64 },
    /// First-kind Chebyshev polynomial of `degree` on `[upper / 30, upper]` (Adams et al. 2003).
    Chebyshev1 { degree: usize },
    /// Fourth-kind Chebyshev polynomial of `degree` on `(0, upper]` (Lottes 2023).
    /// When `l1_scaling` is `true`, scales by `D_l1^{-1}` with `upper = 1.0`.
    Chebyshev4 { degree: usize, l1_scaling: bool },
}

impl Default for GpuSmoother {
    fn default() -> Self {
        Self::Chebyshev4 { degree: 2, l1_scaling: true }
    }
}

/// Sparse storage format selected per multigrid level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MatrixFormat {
    /// Use `Ell` when `max_row_len <= 1.5 * avg_row_len` (and `nrows >= 64`), else `Csr`.
    #[default]
    Auto,
    /// Compressed sparse row on every level.
    Csr,
    /// Column-major coalesced ELLPACK on every level (falls back to CSR if ncols == 0).
    Ell,
}

/// Configuration for building a [`GpuMultigrid`] V-cycle preconditioner.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuMultigridOptions {
    pub hierarchy: GpuMgHierarchy,
    pub smoother: GpuSmoother,
    pub format: MatrixFormat,
    /// Initial strength-of-connection threshold for SA-AMG (halved per level).
    pub theta: f64,
    /// Maximum hierarchy depth including the coarsest level.
    pub max_levels: usize,
    /// Stop coarsening once `nrows <= coarse_size`.
    pub coarse_size: usize,
    /// Prolongator smoothing policy for SA-AMG.
    pub prolongation: Prolongation,
    /// Optional near-nullspace vectors (defaults to the constant vector).
    pub near_nullspace: Option<Vec<Vec<f64>>>,
    /// Precision metadata used for memory-budget estimates and optional GPU SpMV hooks.
    pub precision: Precision,
}

impl Default for GpuMultigridOptions {
    fn default() -> Self {
        Self {
            hierarchy: GpuMgHierarchy::Auto,
            smoother: GpuSmoother::default(),
            format: MatrixFormat::Auto,
            theta: 0.08,
            max_levels: 25,
            coarse_size: 256,
            prolongation: Prolongation::Auto,
            near_nullspace: None,
            precision: Precision::Auto,
        }
    }
}

// =====================================================================================================================
// Optional External GPU SpMV Kernel Hook (wgpu / CubeCL)
// =====================================================================================================================

/// Optional device SpMV kernel hooks registered by native GPU backends (`wgpu` WGSL or `CubeCL`),
/// keeping `omp-core` and `omp-fmu` free of GPU runtime dependencies.
#[derive(Clone, Copy)]
pub struct GpuSpmvHook {
    pub name: &'static str,
    pub upload_csr: fn(&CsrMatrix<f64>, Precision) -> Result<u64, GpuError>,
    pub upload_ell: Option<fn(&EllMatrix, Precision) -> Result<u64, GpuError>>,
    pub spmv_f64: fn(u64, &[f64], &mut [f64]) -> Result<(), GpuError>,
    pub release: fn(u64),
}

static SPMV_HOOK: OnceLock<GpuSpmvHook> = OnceLock::new();

/// Registers an external GPU SpMV kernel implementation for multigrid level operators.
pub fn register_spmv_hook(hook: GpuSpmvHook) {
    let _ = SPMV_HOOK.set(hook);
}

/// Returns the globally registered GPU SpMV hook, if any.
pub fn spmv_hook() -> Option<&'static GpuSpmvHook> {
    SPMV_HOOK.get()
}

// =====================================================================================================================
// ELLPACK Storage Format (Bell & Garland 2009)
// =====================================================================================================================

/// Column-major (slot-major) ELLPACK sparse matrix for coalesced GPU/SIMD SpMV.
///
/// Entry `k in 0..width` of row `i in 0..nrows` is stored at `k * stride + i`, padded with
/// `(col_idx = 0, val = 0.0)` so warps/subgroups execute branch-free coalesced loads.
#[derive(Clone, Debug, PartialEq)]
pub struct EllMatrix {
    nrows: usize,
    ncols: usize,
    width: usize,
    stride: usize,
    col_idx: Vec<u32>,
    vals: Vec<f64>,
}

impl EllMatrix {
    /// Converts a CSR matrix to column-major ELLPACK storage.
    pub fn from_csr(a: &CsrMatrix<f64>) -> Result<Self, String> {
        let nrows = a.nrows();
        let ncols = a.ncols();
        if ncols > u32::MAX as usize {
            return Err(format!("ELL: ncols {ncols} exceeds u32 indexing"));
        }
        let width = (0..nrows).map(|i| a.row(i).0.len()).max().unwrap_or(0);
        let stride = nrows;
        let len = width.checked_mul(stride).ok_or_else(|| "ELL: dimensions overflow usize".to_string())?;
        let mut col_idx = vec![0u32; len];
        let mut vals = vec![0.0f64; len];
        for i in 0..nrows {
            let (cols, vs) = a.row(i);
            for (slot, (&c, &v)) in cols.iter().zip(vs).enumerate() {
                let idx = slot * stride + i;
                col_idx[idx] = c as u32;
                vals[idx] = v;
            }
        }
        Ok(Self { nrows, ncols, width, stride, col_idx, vals })
    }

    pub fn nrows(&self) -> usize {
        self.nrows
    }

    pub fn ncols(&self) -> usize {
        self.ncols
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn stride(&self) -> usize {
        self.stride
    }

    pub fn col_idx(&self) -> &[u32] {
        &self.col_idx
    }

    pub fn values(&self) -> &[f64] {
        &self.vals
    }

    /// Stored bytes for `(col_idx, vals)` under the requested precision.
    pub fn storage_bytes(&self, prec: Precision) -> usize {
        let es = if prec == Precision::F64 { 8 } else { 4 };
        self.col_idx.len() * (4 + es)
    }

    /// Evaluates `y = A x` in parallel over row chunks.
    pub fn spmv(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.ncols, "EllMatrix::spmv: x length mismatch");
        assert_eq!(y.len(), self.nrows, "EllMatrix::spmv: y length mismatch");
        if self.nrows == 0 || self.width == 0 || self.ncols == 0 {
            y.fill(0.0);
            return;
        }
        let width = self.width;
        let stride = self.stride;
        let col_idx = &self.col_idx;
        let vals = &self.vals;
        if self.nrows < 2 * ROW_CHUNK {
            for (i, yi) in y.iter_mut().enumerate() {
                let mut s = 0.0;
                for k in 0..width {
                    let idx = k * stride + i;
                    s += vals[idx] * x[col_idx[idx] as usize];
                }
                *yi = s;
            }
        } else {
            y.par_chunks_mut(ROW_CHUNK).enumerate().for_each(|(chunk, yc)| {
                let base = chunk * ROW_CHUNK;
                for (off, yi) in yc.iter_mut().enumerate() {
                    let i = base + off;
                    let mut s = 0.0;
                    for k in 0..width {
                        let idx = k * stride + i;
                        s += vals[idx] * x[col_idx[idx] as usize];
                    }
                    *yi = s;
                }
            });
        }
    }
}

// =====================================================================================================================
// Level Operator & Memory Budget Diagnostics
// =====================================================================================================================

/// Matrix operator on one multigrid level (`A_l`, `P_l`, or `R_l`) with optional ELL storage and GPU handle.
struct LevelOp {
    csr: CsrMatrix<f64>,
    ell: Option<EllMatrix>,
    gpu_handle: Option<u64>,
}

impl LevelOp {
    fn new(
        csr: CsrMatrix<f64>,
        fmt: MatrixFormat,
        prec: Precision,
        hook: Option<&GpuSpmvHook>,
    ) -> Result<Self, String> {
        let ell = if should_use_ell(&csr, fmt) { Some(EllMatrix::from_csr(&csr)?) } else { None };
        let gpu_handle = if let Some(h) = hook {
            if let (Some(upload_ell), Some(ell_mat)) = (h.upload_ell, &ell) {
                upload_ell(ell_mat, prec).ok()
            } else {
                (h.upload_csr)(&csr, prec).ok()
            }
        } else {
            None
        };
        Ok(Self { csr, ell, gpu_handle })
    }

    fn spmv(&self, hook: Option<&GpuSpmvHook>, x: &[f64], y: &mut [f64]) {
        if let (Some(h), Some(handle)) = (hook, self.gpu_handle)
            && (h.spmv_f64)(handle, x, y).is_ok()
        {
            return;
        }
        if let Some(ell) = &self.ell {
            ell.spmv(x, y);
        } else {
            self.csr.spmv(x, y);
        }
    }

    fn residual(&self, hook: Option<&GpuSpmvHook>, b: &[f64], x: &[f64], r: &mut [f64]) {
        if (hook.is_some() && self.gpu_handle.is_some()) || self.ell.is_some() {
            self.spmv(hook, x, r);
            if r.len() < 2 * VEC_CHUNK {
                for (ri, bi) in r.iter_mut().zip(b) {
                    *ri = *bi - *ri;
                }
            } else {
                r.par_chunks_mut(VEC_CHUNK).zip(b.par_chunks(VEC_CHUNK)).for_each(|(rc, bc)| {
                    for (ri, bi) in rc.iter_mut().zip(bc) {
                        *ri = *bi - *ri;
                    }
                });
            }
        } else {
            self.csr.residual(b, x, r);
        }
    }

    fn storage_bytes(&self, prec: Precision) -> usize {
        let es = if prec == Precision::F64 { 8 } else { 4 };
        if let Some(ell) = &self.ell {
            ell.storage_bytes(prec)
        } else {
            (self.csr.nrows() + 1) * 4 + self.csr.nnz() * (4 + es)
        }
    }

    fn release(&mut self, hook: Option<&GpuSpmvHook>) {
        if let (Some(h), Some(handle)) = (hook, self.gpu_handle.take()) {
            (h.release)(handle);
        }
    }
}

fn should_use_ell(a: &CsrMatrix<f64>, fmt: MatrixFormat) -> bool {
    if a.nrows() == 0 || a.ncols() == 0 || a.nnz() == 0 {
        return false;
    }
    match fmt {
        MatrixFormat::Csr => false,
        MatrixFormat::Ell => true,
        MatrixFormat::Auto => {
            if a.nrows() < 64 {
                return false;
            }
            let max_len = (0..a.nrows()).map(|i| a.row(i).0.len()).max().unwrap_or(0);
            let avg_len = a.nnz() as f64 / a.nrows() as f64;
            max_len > 0 && (max_len as f64) <= 1.5 * avg_len
        }
    }
}

/// Per-level summary and memory budget of [`GpuMultigrid`].
#[derive(Clone, Debug, Default)]
pub struct GpuMultigridInfo {
    /// `(nrows, nnz(A_l), uses_ell)` per level from finest to coarsest.
    pub levels: Vec<(usize, usize, bool)>,
    /// `sum nnz(A_l) / nnz(A_0)`.
    pub operator_complexity: f64,
    /// `sum n_l / n_0`.
    pub grid_complexity: f64,
    /// Estimated GPU buffer footprint [bytes] for `A_l`, `P_l`, `R_l`, diagonals, and work vectors.
    pub device_bytes_f32: usize,
    pub device_bytes_f64: usize,
    /// Hierarchy setup time on host [s].
    pub setup_time: f64,
    /// Active GPU SpMV hook name (`"cpu"` when executing entirely on host).
    pub backend: String,
}

struct MgLevel {
    a: LevelOp,
    p: LevelOp,
    r: LevelOp,
    inv_d: Vec<f64>,
    inv_l1: Vec<f64>,
    gersh_d: f64,
}

// =====================================================================================================================
// GpuMultigrid Preconditioner
// =====================================================================================================================

/// Symmetric polynomial-smoothed Multigrid V-cycle preconditioner for GPU-friendly CSR/ELL PCG.
pub struct GpuMultigrid {
    levels: Vec<MgLevel>,
    coarse_a: CsrMatrix<f64>,
    coarse_lu: RealDirectLu,
    opts: GpuMultigridOptions,
    hook: Option<GpuSpmvHook>,
    info: GpuMultigridInfo,
}

impl Drop for GpuMultigrid {
    fn drop(&mut self) {
        let hook = self.hook.as_ref();
        for lev in &mut self.levels {
            lev.a.release(hook);
            lev.p.release(hook);
            lev.r.release(hook);
        }
    }
}

impl GpuMultigrid {
    /// Builds a multigrid hierarchy on host and optionally binds the globally registered GPU SpMV hook.
    pub fn new(a: &CsrMatrix<f64>, opts: &GpuMultigridOptions, device: Device) -> Result<Self, String> {
        let hook = if !disabled_by_env() && wants_gpu(device, a.nrows(), a.nnz(), auto_min_nnz()) {
            spmv_hook().copied()
        } else {
            None
        };
        Self::with_spmv_hook(a, opts, hook)
    }

    /// Builds a multigrid hierarchy with an explicit optional [`GpuSpmvHook`] (useful for tests or
    /// custom CubeCL/wgpu dispatchers).
    pub fn with_spmv_hook(
        a: &CsrMatrix<f64>,
        opts: &GpuMultigridOptions,
        hook: Option<GpuSpmvHook>,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let n0 = a.nrows();
        if a.ncols() != n0 {
            return Err("GpuMultigrid: matrix must be square".into());
        }
        if n0 == 0 {
            return Err("GpuMultigrid: empty matrix".into());
        }
        let mut near_null: Vec<Vec<f64>> = match &opts.near_nullspace {
            Some(v) if !v.is_empty() => {
                if v.iter().any(|c| c.len() != n0) {
                    return Err("GpuMultigrid: near-nullspace vectors must match matrix dimension".into());
                }
                v.clone()
            }
            _ => vec![vec![1.0; n0]],
        };
        let smooth_p = match opts.prolongation {
            Prolongation::Smoothed => true,
            Prolongation::Unsmoothed => false,
            Prolongation::Auto => nonsymmetry(a) <= 0.75,
        };

        let mut dims = match opts.hierarchy {
            GpuMgHierarchy::Structured3d { nx, ny, nz } => {
                if nx.checked_mul(ny).and_then(|v| v.checked_mul(nz)) != Some(n0) {
                    return Err(format!(
                        "GpuMultigrid: Structured3d({nx}, {ny}, {nz}) does not match nrows {n0}"
                    ));
                }
                Some((nx, ny, nz))
            }
            GpuMgHierarchy::Auto | GpuMgHierarchy::SmoothedAggregation => None,
        };

        let mut a_cur = a.clone();
        let mut levels = Vec::new();
        let max_levels = opts.max_levels.max(1);
        let coarse_size = opts.coarse_size.max(1);

        for lvl in 0..max_levels.saturating_sub(1) {
            let n = a_cur.nrows();
            if n <= coarse_size {
                break;
            }
            let diag = a_cur.diagonal();
            if let Some(i) = diag.iter().position(|&d| d == 0.0 || !d.is_finite()) {
                return Err(format!("GpuMultigrid: zero or non-finite diagonal at level {lvl}, row {i}"));
            }
            let inv_d: Vec<f64> = diag.iter().map(|&d| 1.0 / d).collect();
            let l1 = l1_diagonal(&a_cur);
            if let Some(i) = l1.iter().position(|&d| d <= 0.0 || !d.is_finite()) {
                return Err(format!("GpuMultigrid: zero l1 diagonal at level {lvl}, row {i}"));
            }
            let inv_l1: Vec<f64> = l1.iter().map(|&d| 1.0 / d).collect();
            let (rho_d, gersh_d) = spectral_radius_dinv_a(&a_cur, &inv_d);

            let p_csr = if let Some((nx, ny, nz)) = dims {
                if nx.min(ny).min(nz) <= 1 && nx.max(ny).max(nz) <= 2 {
                    break;
                }
                let (p, next_dims) = gmg_trilinear_prolongation_3d(nx, ny, nz)?;
                if p.ncols() == 0 || p.ncols() >= n {
                    break;
                }
                dims = Some(next_dims);
                p
            } else {
                let theta = opts.theta * 0.5f64.powi(lvl as i32);
                let (s_ptr, s_col, s_val) = strength(&a_cur, &diag, theta);
                let (agg, n_agg) = aggregate(n, &s_ptr, &s_col, &s_val);
                if n_agg == 0 || (n_agg as f64) > 0.95 * (n as f64) {
                    break;
                }
                let (t, next_null) = tentative(&agg, n_agg, &near_null)?;
                near_null = next_null;
                if smooth_p {
                    let omega = 4.0 / (3.0 * rho_d);
                    let mut at = a_cur.matmul(&t);
                    scale_rows_in_place(&mut at, &inv_d, -omega);
                    t.add_scaled(1.0, &at, 1.0)?
                } else {
                    t
                }
            };

            let r_csr = p_csr.transpose();
            let ap = a_cur.matmul(&p_csr);
            let a_next = r_csr.matmul(&ap);

            let h_ref = hook.as_ref();
            let a_op = LevelOp::new(a_cur, opts.format, opts.precision, h_ref)?;
            let p_op = LevelOp::new(p_csr, MatrixFormat::Csr, opts.precision, h_ref)?;
            let r_op = LevelOp::new(r_csr, MatrixFormat::Csr, opts.precision, h_ref)?;
            levels.push(MgLevel { a: a_op, p: p_op, r: r_op, inv_d, inv_l1, gersh_d });
            a_cur = a_next;
        }

        let coarse_lu = f64::direct_lu(&a_cur)
            .map_err(|e| format!("GpuMultigrid: coarsest direct factorization ({} rows): {e}", a_cur.nrows()))?;

        let mut info = GpuMultigridInfo {
            levels: levels.iter().map(|l| (l.a.csr.nrows(), l.a.csr.nnz(), l.a.ell.is_some())).collect(),
            backend: hook.as_ref().map(|h| h.name.to_string()).unwrap_or_else(|| "cpu".to_string()),
            ..Default::default()
        };
        info.levels.push((a_cur.nrows(), a_cur.nnz(), false));
        let nnz0 = info.levels[0].1.max(1) as f64;
        let n0f = info.levels[0].0.max(1) as f64;
        info.operator_complexity = info.levels.iter().map(|l| l.1 as f64).sum::<f64>() / nnz0;
        info.grid_complexity = info.levels.iter().map(|l| l.0 as f64).sum::<f64>() / n0f;
        let sum_n: usize = info.levels.iter().map(|l| l.0).sum();
        let bytes_for = |prec: Precision| -> usize {
            let es = if prec == Precision::F64 { 8 } else { 4 };
            let mats: usize = levels
                .iter()
                .map(|l| l.a.storage_bytes(prec) + l.p.storage_bytes(prec) + l.r.storage_bytes(prec))
                .sum();
            let coarse_bytes = (a_cur.nrows() + 1) * 4 + a_cur.nnz() * (4 + es);
            let vecs = sum_n * 12 * es;
            mats + coarse_bytes + vecs
        };
        info.device_bytes_f32 = bytes_for(Precision::F32);
        info.device_bytes_f64 = bytes_for(Precision::F64);
        info.setup_time = t0.elapsed().as_secs_f64();

        Ok(Self { levels, coarse_a: a_cur, coarse_lu, opts: opts.clone(), hook, info })
    }

    pub fn info(&self) -> &GpuMultigridInfo {
        &self.info
    }

    pub fn num_levels(&self) -> usize {
        self.levels.len() + 1
    }

    pub fn nrows(&self) -> usize {
        self.levels.first().map(|l| l.a.csr.nrows()).unwrap_or(self.coarse_a.nrows())
    }

    pub fn smoother(&self) -> GpuSmoother {
        self.opts.smoother
    }

    /// Evaluates the level-0 matrix-vector product `y = A x` through the active operator (GPU hook / ELL / CSR).
    pub fn spmv(&self, x: &[f64], y: &mut [f64]) {
        if let Some(l0) = self.levels.first() {
            l0.a.spmv(self.hook.as_ref(), x, y);
        } else {
            self.coarse_a.spmv(x, y);
        }
    }

    /// Applies one symmetric V-cycle `x <- x + B_MG (b - A x)`.
    pub fn cycle(&self, b: &[f64], x: &mut [f64]) {
        let initial_zero = x.iter().all(|&v| v == 0.0);
        self.cycle_level(0, b, x, initial_zero);
    }

    fn cycle_level(&self, l: usize, b: &[f64], x: &mut [f64], x_is_zero: bool) {
        if l == self.levels.len() {
            x.copy_from_slice(b);
            f64::direct_lu_solve(&self.coarse_lu, x);
            return;
        }
        let lev = &self.levels[l];
        let hook = self.hook.as_ref();
        self.smooth(lev, b, x, x_is_zero);

        let n = lev.a.csr.nrows();
        let mut r = vec![0.0; n];
        lev.a.residual(hook, b, x, &mut r);

        let nc = lev.r.csr.nrows();
        let mut bc = vec![0.0; nc];
        lev.r.spmv(hook, &r, &mut bc);

        let mut xc = vec![0.0; nc];
        self.cycle_level(l + 1, &bc, &mut xc, true);

        lev.p.spmv(hook, &xc, &mut r);
        axpy(1.0, &r, x);

        self.smooth(lev, b, x, false);
    }

    fn smooth(&self, lev: &MgLevel, b: &[f64], x: &mut [f64], x_is_zero: bool) {
        let n = lev.a.csr.nrows();
        let hook = self.hook.as_ref();
        match self.opts.smoother {
            GpuSmoother::DampedJacobi { sweeps, omega_factor } => {
                if sweeps == 0 {
                    return;
                }
                let omega = omega_factor / lev.gersh_d;
                let mut r = vec![0.0; n];
                for s in 0..sweeps {
                    if x_is_zero && s == 0 {
                        r.copy_from_slice(b);
                    } else {
                        lev.a.residual(hook, b, x, &mut r);
                    }
                    scaled_axpy(x, &r, &lev.inv_d, omega);
                }
            }
            GpuSmoother::L1Jacobi { sweeps, omega } => {
                if sweeps == 0 {
                    return;
                }
                let mut r = vec![0.0; n];
                for s in 0..sweeps {
                    if x_is_zero && s == 0 {
                        r.copy_from_slice(b);
                    } else {
                        lev.a.residual(hook, b, x, &mut r);
                    }
                    scaled_axpy(x, &r, &lev.inv_l1, omega);
                }
            }
            GpuSmoother::Chebyshev1 { degree } => {
                let deg = degree.max(1);
                let upper = lev.gersh_d;
                let lower = upper / 30.0;
                let theta = 0.5 * (upper + lower);
                let delta = 0.5 * (upper - lower);
                let sigma = theta / delta;
                let mut r = vec![0.0; n];
                if x_is_zero {
                    r.copy_from_slice(b);
                } else {
                    lev.a.residual(hook, b, x, &mut r);
                }
                scale_in_place(&mut r, &lev.inv_d, 1.0);
                let mut d: Vec<f64> = r.iter().map(|&ri| ri / theta).collect();
                let mut ad = vec![0.0; n];
                let mut rho_k = 1.0 / sigma;
                for _ in 1..deg {
                    axpy(1.0, &d, x);
                    lev.a.spmv(hook, &d, &mut ad);
                    scale_in_place(&mut ad, &lev.inv_d, 1.0);
                    axpy(-1.0, &ad, &mut r);
                    let rho_new = 1.0 / (2.0 * sigma - rho_k);
                    let c1 = rho_new * rho_k;
                    let c2 = 2.0 * rho_new / delta;
                    cheb_update_dir(&mut d, &r, c1, c2);
                    rho_k = rho_new;
                }
                axpy(1.0, &d, x);
            }
            GpuSmoother::Chebyshev4 { degree, l1_scaling } => {
                let deg = degree.max(1);
                let (inv_diag, upper) = if l1_scaling { (&lev.inv_l1, 1.0) } else { (&lev.inv_d, lev.gersh_d) };
                let inv_upper = 1.0 / upper;
                let mut r = vec![0.0; n];
                let mut z = vec![0.0; n];
                for j in 1..=deg {
                    if x_is_zero && j == 1 {
                        r.copy_from_slice(b);
                    } else {
                        lev.a.residual(hook, b, x, &mut r);
                    }
                    let jf = j as f64;
                    let cz = if j == 1 { 0.0 } else { (2.0 * jf - 3.0) / (2.0 * jf + 1.0) };
                    let cr = ((8.0 * jf - 4.0) / (2.0 * jf + 1.0)) * inv_upper;
                    cheb4_update(&mut z, &r, inv_diag, cz, cr, x);
                }
            }
        }
    }

    /// Mixed-precision solver: runs the inner V-cycle and inner PCG in `f32` (simulating GPUs
    /// without `SHADER_F64`) wrapped in a true `f64` iterative refinement loop (Higham 2002, ch. 12).
    pub fn solve_mixed_f32(&self, a: &CsrMatrix<f64>, b: &[f64], x: &mut [f64], opts: &SolverOptions) -> SolveStats {
        let t0 = Instant::now();
        let n = a.nrows();
        let bnorm = norm2(b);
        let scale_h = if bnorm > 0.0 { bnorm } else { 1.0 };
        let mut r = vec![0.0; n];
        a.residual(b, x, &mut r);
        let mut rn = norm2(&r);
        let target = if bnorm > 0.0 { (opts.rtol * bnorm).max(opts.atol) } else { (opts.rtol * rn).max(opts.atol) };
        let mut hist = Vec::new();
        if opts.history {
            hist.push(rn / scale_h);
        }
        let mut total_its = 0usize;
        let mut outer = 0usize;
        let mut breakdown = None;
        let f32_scale = a.values().iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);

        while rn > target && total_its < opts.max_iter && outer < 20 {
            outer += 1;
            let want = (0.5 * target / rn).max(1e-4);
            let mut ri: Vec<f32> = r.iter().map(|&v| (v / rn) as f32).collect();
            let mut ei = vec![0.0f32; n];
            let mut zi = vec![0.0f32; n];
            self.cycle_f32(0, &ri, &mut zi, f32_scale);
            let mut pi = zi.clone();
            let mut rz: f64 = ri.iter().zip(&zi).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
            let max_in = opts.max_iter - total_its;
            let mut it = 0usize;
            while it < max_in {
                let mut qi = vec![0.0f32; n];
                spmv_f32_scaled(a, f32_scale, &pi, &mut qi);
                let pq: f64 = pi.iter().zip(&qi).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                if !(pq > 0.0) || !pq.is_finite() {
                    break;
                }
                let alpha = (rz / pq) as f32;
                for (((e, &p), r_el), &q) in ei.iter_mut().zip(&pi).zip(ri.iter_mut()).zip(&qi) {
                    *e += alpha * p;
                    *r_el -= alpha * q;
                }
                it += 1;
                let ri_norm = ri.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
                if ri_norm <= want {
                    break;
                }
                zi.fill(0.0);
                self.cycle_f32(0, &ri, &mut zi, f32_scale);
                let rz_new: f64 = ri.iter().zip(&zi).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                if rz.abs() <= 1e-300 {
                    break;
                }
                let beta = (rz_new / rz) as f32;
                rz = rz_new;
                for (p, &z) in pi.iter_mut().zip(&zi) {
                    *p = z + beta * *p;
                }
            }
            total_its += it;
            let corr_scale = rn / f32_scale;
            let trial: Vec<f64> = x.iter().zip(&ei).map(|(&xi, &e)| xi + corr_scale * f64::from(e)).collect();
            a.residual(b, &trial, &mut r);
            let rn_new = norm2(&r);
            if rn_new.is_finite() && rn_new < rn {
                x.copy_from_slice(&trial);
                rn = rn_new;
                if opts.history {
                    hist.push(rn / scale_h);
                }
            } else {
                a.residual(b, x, &mut r);
                breakdown = Some("mixed-precision f32 multigrid refinement stalled".into());
                break;
            }
        }
        let converged = breakdown.is_none() && rn <= target;
        let reason = match breakdown {
            Some(m) if !converged => StopReason::Breakdown(m),
            _ if converged => StopReason::Converged,
            _ => StopReason::MaxIterations,
        };
        SolveStats {
            method: format!("cg+mg-f32-refined({})", self.num_levels()),
            converged,
            reason,
            iterations: total_its,
            residual_norm: rn,
            rhs_norm: bnorm,
            relative_residual: rn / scale_h,
            history: hist,
            solve_time: t0.elapsed().as_secs_f64(),
        }
    }

    fn cycle_f32(&self, l: usize, b: &[f32], x: &mut [f32], a0_scale: f64) {
        if l == self.levels.len() {
            // All levels operate on A_{l,s} = A_l / a0_scale, so A_{L,s}^{-1} b_L = a0_scale A_L^{-1} b_L.
            let mut x64: Vec<f64> = b.iter().map(|&v| f64::from(v) * a0_scale).collect();
            f64::direct_lu_solve(&self.coarse_lu, &mut x64);
            for (dst, src) in x.iter_mut().zip(x64) {
                *dst = src as f32;
            }
            return;
        }
        let lev = &self.levels[l];
        self.smooth_f32(lev, b, x, a0_scale);

        let n = lev.a.csr.nrows();
        let mut ax = vec![0.0f32; n];
        spmv_f32_scaled(&lev.a.csr, a0_scale, x, &mut ax);
        let mut r = vec![0.0f32; n];
        for ((ri, &bi), &axi) in r.iter_mut().zip(b).zip(&ax) {
            *ri = bi - axi;
        }
        let nc = lev.r.csr.nrows();
        let mut bc = vec![0.0f32; nc];
        spmv_f32_scaled(&lev.r.csr, 1.0, &r, &mut bc);

        let mut xc = vec![0.0f32; nc];
        self.cycle_f32(l + 1, &bc, &mut xc, a0_scale);

        let mut corr = vec![0.0f32; n];
        spmv_f32_scaled(&lev.p.csr, 1.0, &xc, &mut corr);
        for (xi, &ci) in x.iter_mut().zip(&corr) {
            *xi += ci;
        }
        self.smooth_f32(lev, b, x, a0_scale);
    }

    fn smooth_f32(&self, lev: &MgLevel, b: &[f32], x: &mut [f32], a_scale: f64) {
        let n = lev.a.csr.nrows();
        let mut ax = vec![0.0f32; n];
        match self.opts.smoother {
            GpuSmoother::DampedJacobi { sweeps, omega_factor } => {
                let omega = (omega_factor / lev.gersh_d) as f32;
                for _ in 0..sweeps {
                    spmv_f32_scaled(&lev.a.csr, a_scale, x, &mut ax);
                    for (((xi, &bi), &axi), &inv_di) in x.iter_mut().zip(b).zip(&ax).zip(&lev.inv_d) {
                        let inv_d = (inv_di * a_scale) as f32;
                        *xi += omega * inv_d * (bi - axi);
                    }
                }
            }
            GpuSmoother::L1Jacobi { sweeps, omega } => {
                let w = omega as f32;
                for _ in 0..sweeps {
                    spmv_f32_scaled(&lev.a.csr, a_scale, x, &mut ax);
                    for (((xi, &bi), &axi), &inv_l1i) in x.iter_mut().zip(b).zip(&ax).zip(&lev.inv_l1) {
                        let inv_d = (inv_l1i * a_scale) as f32;
                        *xi += w * inv_d * (bi - axi);
                    }
                }
            }
            GpuSmoother::Chebyshev1 { degree } => {
                let deg = degree.max(1);
                let upper = lev.gersh_d;
                let lower = upper / 30.0;
                let theta = (0.5 * (upper + lower)) as f32;
                let delta = (0.5 * (upper - lower)) as f32;
                let sigma = theta / delta;
                spmv_f32_scaled(&lev.a.csr, a_scale, x, &mut ax);
                let mut r: Vec<f32> =
                    b.iter().zip(&ax).zip(&lev.inv_d).map(|((&bi, &axi), &di)| (bi - axi) * ((di * a_scale) as f32)).collect();
                let mut d: Vec<f32> = r.iter().map(|&ri| ri / theta).collect();
                let mut ad = vec![0.0f32; n];
                let mut rho_k = 1.0f32 / sigma;
                for _ in 1..deg {
                    for (xi, &di) in x.iter_mut().zip(&d) {
                        *xi += di;
                    }
                    spmv_f32_scaled(&lev.a.csr, a_scale, &d, &mut ad);
                    for ((ri, &adi), &di) in r.iter_mut().zip(&ad).zip(&lev.inv_d) {
                        *ri -= adi * ((di * a_scale) as f32);
                    }
                    let rho_new = 1.0f32 / (2.0f32 * sigma - rho_k);
                    let c1 = rho_new * rho_k;
                    let c2 = 2.0f32 * rho_new / delta;
                    for (di, &ri) in d.iter_mut().zip(&r) {
                        *di = c1 * *di + c2 * ri;
                    }
                    rho_k = rho_new;
                }
                for (xi, &di) in x.iter_mut().zip(&d) {
                    *xi += di;
                }
            }
            GpuSmoother::Chebyshev4 { degree, l1_scaling } => {
                let deg = degree.max(1);
                let (inv_diag, upper) = if l1_scaling { (&lev.inv_l1, 1.0) } else { (&lev.inv_d, lev.gersh_d) };
                let inv_upper = 1.0 / upper;
                let mut z = vec![0.0f32; n];
                for j in 1..=deg {
                    spmv_f32_scaled(&lev.a.csr, a_scale, x, &mut ax);
                    let jf = j as f64;
                    let cz = if j == 1 { 0.0f32 } else { ((2.0 * jf - 3.0) / (2.0 * jf + 1.0)) as f32 };
                    let cr = (((8.0 * jf - 4.0) / (2.0 * jf + 1.0)) * inv_upper) as f32;
                    for ((((zi, xi), &bi), &axi), &inv_di) in
                        z.iter_mut().zip(x.iter_mut()).zip(b).zip(&ax).zip(inv_diag)
                    {
                        let inv_d = (inv_di * a_scale) as f32;
                        *zi = cz * *zi + cr * inv_d * (bi - axi);
                        *xi += *zi;
                    }
                }
            }
        }
    }
}

impl Preconditioner<f64> for GpuMultigrid {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        z.fill(0.0);
        self.cycle_level(0, r, z, true);
    }

    fn name(&self) -> String {
        let h = match self.opts.hierarchy {
            GpuMgHierarchy::Structured3d { .. } => "gmg",
            GpuMgHierarchy::Auto | GpuMgHierarchy::SmoothedAggregation => "sa-amg",
        };
        let s = match self.opts.smoother {
            GpuSmoother::DampedJacobi { .. } => "jacobi",
            GpuSmoother::L1Jacobi { .. } => "l1-jacobi",
            GpuSmoother::Chebyshev1 { degree } => {
                return format!("{h}-cheb1({degree},{}lvl@{})", self.num_levels(), self.info.backend);
            }
            GpuSmoother::Chebyshev4 { degree, l1_scaling } => {
                let tag = if l1_scaling { "cheb4-l1" } else { "cheb4" };
                return format!("{h}-{tag}({degree},{}lvl@{})", self.num_levels(), self.info.backend);
            }
        };
        format!("{h}-{s}({}lvl@{})", self.num_levels(), self.info.backend)
    }
}

// =====================================================================================================================
// Unified Preconditioned PCG Entry Point
// =====================================================================================================================

/// Solves symmetric positive definite `A x = b` using PCG with either [`GpuPreconditioner::Jacobi`] or
/// [`GpuPreconditioner::Multigrid`].
///
/// For `Jacobi`, dispatches to the registered native GPU backend when `device` allows and falls back
/// to CPU PCG otherwise. For `Multigrid`, builds [`GpuMultigrid`] once on host, binds the registered
/// [`GpuSpmvHook`] when active, and runs PCG (with CPU rayon fallback when no GPU hook is present).
pub fn solve_pcg(
    a: &CsrMatrix<f64>,
    b: &[f64],
    x: &mut [f64],
    precond: &GpuPreconditioner,
    opts: &SolverOptions,
    device: Device,
) -> Result<SolveStats, String> {
    if a.nrows() != a.ncols() || b.len() != a.nrows() || x.len() != a.ncols() {
        return Err(format!("solve_pcg: mismatched dimensions {}x{}, b {}, x {}", a.nrows(), a.ncols(), b.len(), x.len()));
    }
    match precond {
        GpuPreconditioner::Jacobi => {
            if let Some(stats) = super::try_solve(a, b, x, super::GpuKrylov::Cg, true, opts, device) {
                return Ok(stats);
            }
            let jac = Jacobi::new(a)?;
            Ok(cg(a, b, x, &jac, opts))
        }
        GpuPreconditioner::Multigrid(mg_opts) => {
            let t0 = Instant::now();
            let mg = GpuMultigrid::new(a, mg_opts, device)?;
            if mg.hook.is_some() {
                let op = Level0Operator { mg: &mg };
                let stats = cg(&op, b, x, &mg, opts);
                super::record_gpu_telemetry(t0);
                Ok(stats)
            } else {
                Ok(cg(a, b, x, &mg, opts))
            }
        }
    }
}

struct Level0Operator<'a> {
    mg: &'a GpuMultigrid,
}

impl LinearOperator<f64> for Level0Operator<'_> {
    fn nrows(&self) -> usize {
        self.mg.nrows()
    }
    fn ncols(&self) -> usize {
        self.mg.nrows()
    }
    fn apply(&self, x: &[f64], y: &mut [f64]) {
        self.mg.spmv(x, y);
    }
}

// =====================================================================================================================
// Vector & Hierarchy Helpers
// =====================================================================================================================

fn spmv_f32_scaled(a: &CsrMatrix<f64>, scale: f64, x: &[f32], y: &mut [f32]) {
    let inv_s = 1.0 / scale;
    let rp = a.row_ptr();
    let ci = a.col_idx();
    let va = a.values();
    for (i, yi) in y.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for k in rp[i]..rp[i + 1] {
            let aij = (va[k] * inv_s) as f32;
            sum += aij * x[ci[k]];
        }
        *yi = sum;
    }
}

fn scaled_axpy(x: &mut [f64], r: &[f64], inv_d: &[f64], omega: f64) {
    if x.len() < 2 * VEC_CHUNK {
        for ((xi, &ri), &di) in x.iter_mut().zip(r).zip(inv_d) {
            *xi += omega * di * ri;
        }
    } else {
        x.par_chunks_mut(VEC_CHUNK).zip(r.par_chunks(VEC_CHUNK)).zip(inv_d.par_chunks(VEC_CHUNK)).for_each(
            |((xc, rc), dc)| {
                for ((xi, &ri), &di) in xc.iter_mut().zip(rc).zip(dc) {
                    *xi += omega * di * ri;
                }
            },
        );
    }
}

fn scale_in_place(v: &mut [f64], inv_d: &[f64], factor: f64) {
    if v.len() < 2 * VEC_CHUNK {
        for (vi, &di) in v.iter_mut().zip(inv_d) {
            *vi *= factor * di;
        }
    } else {
        v.par_chunks_mut(VEC_CHUNK).zip(inv_d.par_chunks(VEC_CHUNK)).for_each(|(vc, dc)| {
            for (vi, &di) in vc.iter_mut().zip(dc) {
                *vi *= factor * di;
            }
        });
    }
}

fn cheb_update_dir(d: &mut [f64], r: &[f64], c1: f64, c2: f64) {
    if d.len() < 2 * VEC_CHUNK {
        for (di, &ri) in d.iter_mut().zip(r) {
            *di = c1 * *di + c2 * ri;
        }
    } else {
        d.par_chunks_mut(VEC_CHUNK).zip(r.par_chunks(VEC_CHUNK)).for_each(|(dc, rc)| {
            for (di, &ri) in dc.iter_mut().zip(rc) {
                *di = c1 * *di + c2 * ri;
            }
        });
    }
}

fn cheb4_update(z: &mut [f64], r: &[f64], inv_d: &[f64], cz: f64, cr: f64, x: &mut [f64]) {
    if x.len() < 2 * VEC_CHUNK {
        for (((zi, &ri), &di), xi) in z.iter_mut().zip(r).zip(inv_d).zip(x.iter_mut()) {
            let z_new = cz * *zi + cr * di * ri;
            *zi = z_new;
            *xi += z_new;
        }
    } else {
        z.par_chunks_mut(VEC_CHUNK)
            .zip(r.par_chunks(VEC_CHUNK))
            .zip(inv_d.par_chunks(VEC_CHUNK))
            .zip(x.par_chunks_mut(VEC_CHUNK))
            .for_each(|(((zc, rc), dc), xc)| {
                for (((zi, &ri), &di), xi) in zc.iter_mut().zip(rc).zip(dc).zip(xc.iter_mut()) {
                    let z_new = cz * *zi + cr * di * ri;
                    *zi = z_new;
                    *xi += z_new;
                }
            });
    }
}

fn l1_diagonal(a: &CsrMatrix<f64>) -> Vec<f64> {
    (0..a.nrows())
        .map(|i| {
            let (_, v) = a.row(i);
            v.iter().map(|x| x.abs()).sum::<f64>()
        })
        .collect()
}

fn scale_rows_in_place(a: &mut CsrMatrix<f64>, inv_d: &[f64], factor: f64) {
    let row_ptr = a.row_ptr().to_vec();
    let vals = a.values_mut();
    for (w, &di) in row_ptr.windows(2).zip(inv_d) {
        let s = factor * di;
        for v in &mut vals[w[0]..w[1]] {
            *v *= s;
        }
    }
}

fn spectral_radius_dinv_a(a: &CsrMatrix<f64>, inv_d: &[f64]) -> (f64, f64) {
    let n = a.nrows();
    let gersh = (0..n)
        .map(|i| {
            let (_, v) = a.row(i);
            v.iter().map(|x| x.abs()).sum::<f64>() * inv_d[i].abs()
        })
        .fold(0.0f64, f64::max);
    let mut x: Vec<f64> =
        (0..n).map(|i| 1.0 + 0.5 * (((i as u64).wrapping_mul(2654435761) % 1000) as f64 / 1000.0 - 0.5)).collect();
    let mut y = vec![0.0; n];
    let mut lam = 0.0;
    for _ in 0..20 {
        a.spmv(&x, &mut y);
        for (yi, &di) in y.iter_mut().zip(inv_d) {
            *yi *= di;
        }
        let xn = norm2(&x);
        let yn = norm2(&y);
        if yn == 0.0 || xn == 0.0 {
            break;
        }
        lam = yn / xn;
        let s = 1.0 / yn;
        for (xi, &yi) in x.iter_mut().zip(&y) {
            *xi = yi * s;
        }
    }
    if !(lam > 0.0) || !lam.is_finite() {
        lam = gersh;
    }
    let rho = lam.min(gersh).max(1e-300);
    let gersh_safe = gersh.max(rho);
    (rho, gersh_safe)
}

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

fn aggregate(n: usize, ptr: &[usize], col: &[usize], val: &[f64]) -> (Vec<usize>, usize) {
    const NONE: usize = usize::MAX;
    let mut agg = vec![NONE; n];
    let mut n_agg = 0usize;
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
    let mut bc_rows: Vec<Vec<f64>> = Vec::new();
    let mut nc = 0usize;
    for mem in &members {
        let m = mem.len();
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
        return Err("GpuMultigrid: empty coarse space".into());
    }
    let t = CsrMatrix::from_triplets(n, nc, &trips)?;
    let bc: Vec<Vec<f64>> = (0..k).map(|c| bc_rows.iter().map(|row| row[c]).collect()).collect();
    Ok((t, bc))
}

fn p1d_weights(nf: usize) -> Vec<Vec<(usize, f64)>> {
    if nf <= 2 {
        return vec![vec![(0, 1.0)]; nf];
    }
    let mut rows = vec![Vec::new(); nf];
    for (ic, pos) in (1..nf).step_by(2).enumerate() {
        rows[pos].push((ic, 1.0));
        if pos > 0 {
            rows[pos - 1].push((ic, 0.5));
        }
        if pos + 1 < nf {
            rows[pos + 1].push((ic, 0.5));
        }
    }
    rows
}

fn gmg_trilinear_prolongation_3d(
    nx: usize,
    ny: usize,
    nz: usize,
) -> Result<(CsrMatrix<f64>, (usize, usize, usize)), String> {
    let wx = p1d_weights(nx);
    let wy = p1d_weights(ny);
    let wz = p1d_weights(nz);
    let cx = if nx <= 2 { 1 } else { nx / 2 };
    let cy = if ny <= 2 { 1 } else { ny / 2 };
    let cz = if nz <= 2 { 1 } else { nz / 2 };
    let nf = nx * ny * nz;
    let nc = cx * cy * cz;
    let mut trips = Vec::with_capacity(nf * 8);
    for (kz, zw) in wz.iter().enumerate() {
        for (jy, yw) in wy.iter().enumerate() {
            for (ix, xw) in wx.iter().enumerate() {
                let f_idx = ix + nx * (jy + ny * kz);
                for &(kc, wk) in zw {
                    for &(jc, wj) in yw {
                        for &(ic, wi) in xw {
                            trips.push((f_idx, ic + cx * (jc + cy * kc), wi * wj * wk));
                        }
                    }
                }
            }
        }
    }
    let p = CsrMatrix::from_triplets(nf, nc, &trips)?;
    Ok((p, (cx, cy, cz)))
}

// =====================================================================================================================
// Unit Tests
// =====================================================================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pde::sparse::{dot, gallery};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn det_vec(n: usize, seed: u64) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let x = ((i as u64).wrapping_mul(6364136223846793005).wrapping_add(seed) >> 33) as f64;
                (x / (u32::MAX as f64)) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn multigrid_vcycle_exact_symmetry_and_spd() {
        let a = gallery::poisson_3d::<f64>(10, 10, 10);
        let n = a.nrows();
        let u = det_vec(n, 17);
        let v = det_vec(n, 99);

        let smoothers = [
            GpuSmoother::DampedJacobi { sweeps: 1, omega_factor: 4.0 / 3.0 },
            GpuSmoother::L1Jacobi { sweeps: 1, omega: 4.0 / 3.0 },
            GpuSmoother::Chebyshev1 { degree: 2 },
            GpuSmoother::Chebyshev1 { degree: 3 },
            GpuSmoother::Chebyshev4 { degree: 2, l1_scaling: false },
            GpuSmoother::Chebyshev4 { degree: 2, l1_scaling: true },
            GpuSmoother::Chebyshev4 { degree: 3, l1_scaling: true },
        ];
        let hierarchies = [
            GpuMgHierarchy::SmoothedAggregation,
            GpuMgHierarchy::Structured3d { nx: 10, ny: 10, nz: 10 },
        ];

        let mut bu = vec![0.0; n];
        let mut bv = vec![0.0; n];
        for &hierarchy in &hierarchies {
            for &smoother in &smoothers {
                let opts = GpuMultigridOptions {
                    hierarchy,
                    smoother,
                    coarse_size: 64,
                    ..Default::default()
                };
                let mg = GpuMultigrid::new(&a, &opts, Device::Cpu).expect("multigrid build");
                assert!(mg.num_levels() >= 2);
                mg.apply(&u, &mut bu);
                mg.apply(&v, &mut bv);

                let u_bv = dot(&u, &bv);
                let bu_v = dot(&bu, &v);
                let scale = u_bv.abs().max(bu_v.abs()).max(1e-30);
                let rel_sym = (u_bv - bu_v).abs() / scale;
                assert!(
                    rel_sym < 1e-12,
                    "V-cycle symmetry violated ({hierarchy:?}, {smoother:?}): rel_sym = {rel_sym:.3e}"
                );

                let u_bu = dot(&u, &bu);
                assert!(u_bu > 0.0, "V-cycle not positive definite ({hierarchy:?}, {smoother:?}): {u_bu}");
            }
        }
    }

    #[test]
    fn multigrid_poisson3d_h_independent_vs_jacobi() {
        let opts = SolverOptions { rtol: 1e-8, max_iter: 2000, ..Default::default() };
        let mut jac_its = Vec::new();
        let mut sa_cheb4_its = Vec::new();
        let mut gmg_cheb4_its = Vec::new();
        let mut sa_cheb1_its = Vec::new();

        for &n in &[8usize, 16, 24] {
            let a = gallery::poisson_3d::<f64>(n, n, n);
            let nn = a.nrows();
            let b = det_vec(nn, 1234 + n as u64);

            let mut xj = vec![0.0; nn];
            let sj = solve_pcg(&a, &b, &mut xj, &GpuPreconditioner::Jacobi, &opts, Device::Cpu).expect("jacobi pcg");
            assert!(sj.converged);
            jac_its.push(sj.iterations);

            let sa_opts = GpuMultigridOptions {
                hierarchy: GpuMgHierarchy::SmoothedAggregation,
                smoother: GpuSmoother::Chebyshev4 { degree: 2, l1_scaling: true },
                ..Default::default()
            };
            let mut xs = vec![0.0; nn];
            let ss = solve_pcg(&a, &b, &mut xs, &GpuPreconditioner::Multigrid(sa_opts), &opts, Device::Cpu)
                .expect("sa cheb4 pcg");
            assert!(ss.converged);
            assert!(ss.relative_residual <= 1e-8);
            sa_cheb4_its.push(ss.iterations);

            let gmg_opts = GpuMultigridOptions {
                hierarchy: GpuMgHierarchy::Structured3d { nx: n, ny: n, nz: n },
                smoother: GpuSmoother::Chebyshev4 { degree: 2, l1_scaling: true },
                ..Default::default()
            };
            let mut xg = vec![0.0; nn];
            let sg = solve_pcg(&a, &b, &mut xg, &GpuPreconditioner::Multigrid(gmg_opts), &opts, Device::Cpu)
                .expect("gmg cheb4 pcg");
            assert!(sg.converged);
            gmg_cheb4_its.push(sg.iterations);

            let c1_opts = GpuMultigridOptions {
                hierarchy: GpuMgHierarchy::SmoothedAggregation,
                smoother: GpuSmoother::Chebyshev1 { degree: 2 },
                ..Default::default()
            };
            let mut xc1 = vec![0.0; nn];
            let sc1 = solve_pcg(&a, &b, &mut xc1, &GpuPreconditioner::Multigrid(c1_opts), &opts, Device::Cpu)
                .expect("sa cheb1 pcg");
            assert!(sc1.converged);
            sa_cheb1_its.push(sc1.iterations);
        }

        // Jacobi grows O(1/h) while Multigrid stays h-independent with >=10x fewer iterations at 24^3
        assert!(jac_its[2] >= 2 * jac_its[0], "Jacobi must grow with grid refinement: {jac_its:?}");
        assert!(sa_cheb4_its.iter().all(|&i| i <= 12), "SA-Cheb4 iterations {sa_cheb4_its:?}");
        assert!(gmg_cheb4_its.iter().all(|&i| i <= 10), "GMG-Cheb4 iterations {gmg_cheb4_its:?}");
        assert!(sa_cheb1_its.iter().all(|&i| i <= 20), "SA-Cheb1 iterations {sa_cheb1_its:?}");
        assert!(sa_cheb4_its[2] <= sa_cheb4_its[0] + 2, "SA-Cheb4 growth {sa_cheb4_its:?}");
        assert!(gmg_cheb4_its[2] <= gmg_cheb4_its[0] + 2, "GMG-Cheb4 growth {gmg_cheb4_its:?}");
        assert!(jac_its[2] >= 10 * sa_cheb4_its[2], "expected >=10x reduction: jac={jac_its:?} mg={sa_cheb4_its:?}");
    }

    #[test]
    fn multigrid_ell_spmv_and_anisotropic_convergence() {
        let a = gallery::poisson_3d::<f64>(16, 16, 16);
        let n = a.nrows();
        let x = det_vec(n, 555);
        let mut y_csr = vec![0.0; n];
        let mut y_ell = vec![0.0; n];
        a.spmv(&x, &mut y_csr);
        let ell = EllMatrix::from_csr(&a).expect("ell");
        assert_eq!(ell.width(), 7);
        ell.spmv(&x, &mut y_ell);
        let max_y = y_csr.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let max_diff = y_csr.iter().zip(&y_ell).fold(0.0f64, |m, (p, q)| m.max((p - q).abs()));
        assert!(max_diff <= 1e-14 * max_y, "ELL vs CSR SpMV mismatch {max_diff:.3e}");

        // Anisotropic 3D diffusion -(u_xx + u_yy + 10 u_zz) on 12^3
        let nx = 12usize;
        let nn = nx * nx * nx;
        let mut trips = Vec::with_capacity(7 * nn);
        let kz = 10.0;
        for k in 0..nx {
            for j in 0..nx {
                for i in 0..nx {
                    let p = i + nx * (j + nx * k);
                    trips.push((p, p, 4.0 + 2.0 * kz));
                    if i > 0 {
                        trips.push((p, p - 1, -1.0));
                    }
                    if i + 1 < nx {
                        trips.push((p, p + 1, -1.0));
                    }
                    if j > 0 {
                        trips.push((p, p - nx, -1.0));
                    }
                    if j + 1 < nx {
                        trips.push((p, p + nx, -1.0));
                    }
                    if k > 0 {
                        trips.push((p, p - nx * nx, -kz));
                    }
                    if k + 1 < nx {
                        trips.push((p, p + nx * nx, -kz));
                    }
                }
            }
        }
        let aniso = CsrMatrix::from_triplets(nn, nn, &trips).expect("aniso");
        let b = det_vec(nn, 777);
        let mg_opts = GpuMultigridOptions {
            smoother: GpuSmoother::Chebyshev4 { degree: 2, l1_scaling: true },
            ..Default::default()
        };
        let mut sol = vec![0.0; nn];
        let st = solve_pcg(
            &aniso,
            &b,
            &mut sol,
            &GpuPreconditioner::Multigrid(mg_opts),
            &SolverOptions::new(1e-8, 200),
            Device::Cpu,
        )
        .expect("aniso solve");
        assert!(st.converged, "anisotropic 3D Poisson failed: {:?}", st.reason);
        assert!(st.iterations <= 15, "anisotropic 3D Poisson iterations = {}", st.iterations);
    }

    #[test]
    fn multigrid_mixed_f32_refinement_and_spmv_hook() {
        let a = gallery::poisson_3d::<f64>(16, 16, 16);
        let n = a.nrows();
        let b = det_vec(n, 2026);
        let mg = GpuMultigrid::new(&a, &GpuMultigridOptions::default(), Device::Cpu).expect("mg");
        assert!(mg.info().device_bytes_f32 > 0 && mg.info().device_bytes_f32 < mg.info().device_bytes_f64);
        assert!(mg.info().operator_complexity < 2.2);

        let mut x = vec![0.0; n];
        let st = mg.solve_mixed_f32(&a, &b, &mut x, &SolverOptions::new(1e-10, 200));
        assert!(st.converged, "mixed f32 multigrid failed: {:?}", st.reason);
        assert!(st.relative_residual <= 1e-10);
        assert!(st.iterations <= 30, "expected <= 30 total f32 inner PCG iterations, got {}", st.iterations);

        // Verify GpuSpmvHook upload / spmv / release dispatch lifecycle
        static REGISTRY: Mutex<Vec<Option<CsrMatrix<f64>>>> = Mutex::new(Vec::new());
        static SPMV_CALLS: AtomicUsize = AtomicUsize::new(0);
        static RELEASE_CALLS: AtomicUsize = AtomicUsize::new(0);

        fn mock_upload(m: &CsrMatrix<f64>, _prec: Precision) -> Result<u64, GpuError> {
            let mut reg = REGISTRY.lock().unwrap();
            reg.push(Some(m.clone()));
            Ok((reg.len() - 1) as u64)
        }
        fn mock_spmv(handle: u64, x: &[f64], y: &mut [f64]) -> Result<(), GpuError> {
            SPMV_CALLS.fetch_add(1, Ordering::Relaxed);
            let reg = REGISTRY.lock().unwrap();
            let m = reg[handle as usize].as_ref().ok_or_else(|| GpuError::Device("released".into()))?;
            m.spmv(x, y);
            Ok(())
        }
        fn mock_release(handle: u64) {
            RELEASE_CALLS.fetch_add(1, Ordering::Relaxed);
            let mut reg = REGISTRY.lock().unwrap();
            if let Some(slot) = reg.get_mut(handle as usize) {
                *slot = None;
            }
        }

        let hook = GpuSpmvHook {
            name: "mock-gpu-spmv",
            upload_csr: mock_upload,
            upload_ell: None,
            spmv_f64: mock_spmv,
            release: mock_release,
        };

        let before_spmv = SPMV_CALLS.load(Ordering::Relaxed);
        let before_rel = RELEASE_CALLS.load(Ordering::Relaxed);
        {
            let mg_hook = GpuMultigrid::with_spmv_hook(&a, &GpuMultigridOptions::default(), Some(hook))
                .expect("mg with hook");
            assert_eq!(mg_hook.info().backend, "mock-gpu-spmv");
            let mut xh = vec![0.0; n];
            let op = Level0Operator { mg: &mg_hook };
            let sh = cg(&op, &b, &mut xh, &mg_hook, &SolverOptions::new(1e-8, 200));
            assert!(sh.converged);
            assert!(SPMV_CALLS.load(Ordering::Relaxed) > before_spmv);
        }
        assert!(RELEASE_CALLS.load(Ordering::Relaxed) > before_rel);
    }
}

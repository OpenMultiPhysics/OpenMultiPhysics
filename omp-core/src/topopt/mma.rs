//! Generalized multi-constraint MMA / GCMMA optimization, unstructured 2D/3D density and
//! Helmholtz PDE filters, smoothed Heaviside & 3-field robust projections, additive and casting
//! manufacturing filters, and multi-physics material interpolation laws.
//!
//! # References
//!
//! * K. Svanberg, "The method of moving asymptotes—a new method for structural optimization",
//!   *Int. J. Numer. Meth. Eng.* 24(2):359–373, 1987.
//! * K. Svanberg, "A class of globally convergent optimization methods based on conservative
//!   convex separable approximations", *SIAM J. Optim.* 12(2):555–573, 2002.
//! * B. Bourdin, "Filters in topology optimization", *Int. J. Numer. Meth. Eng.* 50(9):2143–2158, 2001.
//! * B. S. Lazarov, O. Sigmund, "Filters in topology optimization based on Helmholtz-type
//!   differential equations", *Int. J. Numer. Meth. Eng.* 86(6):765–781, 2011.
//! * F. Wang, B. S. Lazarov, O. Sigmund, "On projection methods, convergence and robust
//!   formulations in topology optimization", *Struct. Multidisc. Optim.* 43(6):767–784, 2011.
//! * M. Langelaar, "Topology optimization of 3D self-supporting structures for additive
//!   manufacturing", *Addit. Manuf.* 12:60–70, 2016.
//! * M. Langelaar, "An additive manufacturing filter for topology optimization of print-ready
//!   designs", *Struct. Multidisc. Optim.* 55(3):871–883, 2017.
//! * A. R. Gersborg, C. S. Andreasen, "An explicit parameterization for casting constraints in
//!   gradient driven topology optimization", *Struct. Multidisc. Optim.* 44(6):875–881, 2011.
//! * M. Stolpe, K. Svanberg, "An alternative interpolation scheme for minimum compliance topology
//!   optimization", *Struct. Multidisc. Optim.* 22(2):116–124, 2001.
//! * M. Bruggi, "On an alternative approach to stress constraints relaxation in topology
//!   optimization", *Struct. Multidisc. Optim.* 36(2):125–141, 2008.
//! * T. Borrvall, J. Petersson, "Topology optimization of fluids in Stokes flow",
//!   *Int. J. Numer. Meth. Fluids* 41(1):77–107, 2003.
//! * J. S. Jensen, O. Sigmund, "Topology optimization for nano-photonics",
//!   *Laser Photonics Rev.* 5(2):308–321, 2011.
//! * W. Zuo, K. Saitou, "Multi-material topology optimization using ordered SIMP interpolation",
//!   *Struct. Multidisc. Optim.* 55(2):477–491, 2017.

use crate::fe::{ElemShape, Mesh, tet_volume};
use crate::pde::amg::{Amg, AmgOptions};
use crate::pde::direct::Reduction;
use crate::pde::krylov::{SolverOptions, cg};
use crate::pde::precond::Jacobi;
use crate::pde::sparse::{C64, CsrMatrix};
use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Llt, SymbolicLlt};
use faer::sparse::{SparseColMat, Triplet};
use faer::{Mat, MatMut, Side};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fmt;

// ============================================================================
// 1. Generalized Multi-Constraint MMA & GCMMA (Svanberg 1987, 2002)
// ============================================================================

/// Configuration for the generalized multi-constraint MMA / GCMMA optimizer.
#[derive(Clone, Debug)]
pub struct MmaConfig {
    /// Number of design variables $n$.
    pub n: usize,
    /// Number of inequality constraints $m$ ($g_i(x) \le 0$, $m \ge 0$).
    pub m: usize,
    /// Lower box bounds $x_{\min, j}$ (length `n`).
    pub x_min: Vec<f64>,
    /// Upper box bounds $x_{\max, j}$ (length `n`).
    pub x_max: Vec<f64>,
    /// Initial moving asymptote distance factor (default `0.5`).
    pub s_init: f64,
    /// Asymptote expansion factor for monotone steps (default `1.2`).
    pub s_incr: f64,
    /// Asymptote tightening factor for oscillating steps (default `0.7`).
    pub s_decr: f64,
    /// Relative move limit as a fraction of $x_{\max, j} - x_{\min, j}$ (default `0.2`).
    pub move_limit: f64,
    /// Interior asymptote clearance fraction `albefa` (default `0.1`).
    pub albefa: f64,
    /// Minimum asymptote distance factor relative to variable span (default `0.01`).
    pub asym_min_factor: f64,
    /// Maximum asymptote distance factor relative to variable span (default `10.0`).
    pub asym_max_factor: f64,
    /// Linear penalty on auxiliary epigraph slack $z \ge 0$ (default `1.0`).
    pub a0: f64,
    /// Auxiliary variable coefficients $a_i$ in $\tilde{f}_i(x) - a_i z - y_i \le 0$ (length `m`, default `0.0`).
    pub a: Vec<f64>,
    /// Linear penalty weights $c_i$ on feasibility slacks $y_i \ge 0$ (length `m`, default `1000.0`).
    pub c: Vec<f64>,
    /// Quadratic penalty weights $d_i > 0$ on feasibility slacks $y_i \ge 0$ (length `m`, default `1.0`).
    pub d: Vec<f64>,
    /// Enable GCMMA conservative non-monotone damping parameter updates (Svanberg 2002).
    pub conservative: bool,
    /// Maximum inner iterations in [`MmaSolver::step_gcmma`] (default `15`).
    pub max_inner_iter: usize,
}

impl MmaConfig {
    /// Standard unit-box `[0, 1]^n` configuration with Svanberg defaults
    /// ($s_{\text{init}} = 0.5, s_{\text{incr}} = 1.2, s_{\text{decr}} = 0.7, a_0 = 1, a_i = 0, c_i = 1000, d_i = 1$).
    pub fn new(n: usize, m: usize) -> Self {
        Self {
            n,
            m,
            x_min: vec![0.0; n],
            x_max: vec![1.0; n],
            s_init: 0.5,
            s_incr: 1.2,
            s_decr: 0.7,
            move_limit: 0.2,
            albefa: 0.1,
            asym_min_factor: 0.01,
            asym_max_factor: 10.0,
            a0: 1.0,
            a: vec![0.0; m],
            c: vec![1000.0; m],
            d: vec![1.0; m],
            conservative: false,
            max_inner_iter: 15,
        }
    }

    /// Creates a configuration with custom element-wise box bounds `[x_min, x_max]`.
    pub fn with_bounds(x_min: Vec<f64>, x_max: Vec<f64>, m: usize) -> Result<Self, String> {
        if x_min.len() != x_max.len() {
            return Err(format!(
                "MmaConfig bounds length mismatch: x_min={}, x_max={}",
                x_min.len(),
                x_max.len()
            ));
        }
        let n = x_min.len();
        let mut cfg = Self::new(n, m);
        cfg.x_min = x_min;
        cfg.x_max = x_max;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates parameter ranges and vector lengths.
    pub fn validate(&self) -> Result<(), String> {
        if self.n == 0 {
            return Err("MmaConfig requires at least 1 design variable (n > 0)".into());
        }
        if self.x_min.len() != self.n || self.x_max.len() != self.n {
            return Err("MmaConfig x_min / x_max lengths must equal n".into());
        }
        for j in 0..self.n {
            if !self.x_min[j].is_finite() || !self.x_max[j].is_finite() || self.x_min[j] > self.x_max[j] {
                return Err(format!("invalid MmaConfig bounds at index {j}"));
            }
        }
        if !(self.s_init > 0.0 && self.s_incr >= 1.0 && self.s_decr > 0.0 && self.s_decr <= 1.0) {
            return Err("invalid asymptote scaling parameters (s_init, s_incr, s_decr)".into());
        }
        if !(self.move_limit > 0.0 && self.albefa > 0.0 && self.albefa < 0.5) {
            return Err("move_limit must be > 0 and albefa must lie in (0, 0.5)".into());
        }
        if !(self.asym_min_factor > 0.0 && self.asym_max_factor >= self.asym_min_factor) {
            return Err("invalid asymptote clamp factors".into());
        }
        if !(self.a0 > 0.0 && self.a0.is_finite()) {
            return Err("a0 must be finite and > 0".into());
        }
        if self.a.len() != self.m || self.c.len() != self.m || self.d.len() != self.m {
            return Err("MmaConfig a / c / d lengths must equal m".into());
        }
        for i in 0..self.m {
            if !(self.a[i] >= 0.0 && self.a[i].is_finite())
                || !(self.c[i] >= 0.0 && self.c[i].is_finite())
                || !(self.d[i] > 0.0 && self.d[i].is_finite())
            {
                return Err(format!("invalid MmaConfig slack penalty at constraint {i}"));
            }
        }
        Ok(())
    }
}

/// Cached convex separable subproblem for GCMMA inner conservative checks.
#[derive(Clone, Debug)]
struct SubproblemModel {
    x_base: Vec<f64>,
    f0_base: f64,
    g_base: Vec<f64>,
    alpha: Vec<f64>,
    beta: Vec<f64>,
    p0: Vec<f64>,
    q0: Vec<f64>,
    r0: f64,
    pi: Vec<f64>, // variable-major n x m: pi[j * m + i]
    qi: Vec<f64>, // variable-major n x m: qi[j * m + i]
    ri: Vec<f64>,
}

/// Pre-allocated scratch workspace for the MMA dual interior-point / Newton solver.
#[derive(Clone, Debug, Default)]
struct DualScratch {
    xc: Vec<f64>,
    free: Vec<bool>,
    pj_v: Vec<f64>,
    qj_v: Vec<f64>,
    lam: Vec<f64>,
    grad: Vec<f64>,
    hess: Vec<f64>,
    vij: Vec<f64>,
    hb: Vec<f64>,
    gb: Vec<f64>,
    cand: Vec<f64>,
    grad_c: Vec<f64>,
    hess_c: Vec<f64>,
    free_idx: Vec<usize>,
    hf: Vec<f64>,
    gf: Vec<f64>,
    dlam: Vec<f64>,
    df: Vec<f64>,
    scale: Vec<f64>,
}

impl DualScratch {
    fn new(n: usize, m: usize) -> Self {
        Self {
            xc: vec![0.0; n],
            free: vec![false; n],
            pj_v: vec![0.0; n],
            qj_v: vec![0.0; n],
            lam: vec![0.0; m],
            grad: vec![0.0; m],
            hess: vec![0.0; m * m],
            vij: vec![0.0; m],
            hb: vec![0.0; m * m],
            gb: vec![0.0; m],
            cand: vec![0.0; m],
            grad_c: vec![0.0; m],
            hess_c: vec![0.0; m * m],
            free_idx: Vec::with_capacity(m),
            hf: Vec::with_capacity(m * m),
            gf: Vec::with_capacity(m),
            dlam: vec![0.0; m],
            df: Vec::with_capacity(m),
            scale: Vec::with_capacity(m),
        }
    }
}

/// Generalized multi-constraint Method of Moving Asymptotes (MMA) and Globally Convergent MMA
/// (GCMMA) optimizer (Svanberg 1987, 2002).
#[derive(Clone, Debug)]
pub struct MmaSolver {
    cfg: MmaConfig,
    iter: usize,
    x_prev1: Vec<f64>,
    x_prev2: Vec<f64>,
    low: Vec<f64>,
    upp: Vec<f64>,
    fixed: Vec<bool>,
    rho0: f64,
    rho: Vec<f64>,
    rho0_min: f64,
    rho_min: Vec<f64>,
    last_lam: Vec<f64>,
    last_y: Vec<f64>,
    last_z: f64,
    pending_x0: Option<(Vec<f64>, f64, Vec<f64>, Vec<f64>, Vec<f64>)>,
    last_model: Option<SubproblemModel>,
    scratch: DualScratch,
}

impl MmaSolver {
    /// Creates a new MMA / GCMMA solver from validated [`MmaConfig`].
    pub fn new(cfg: MmaConfig) -> Result<Self, String> {
        cfg.validate()?;
        let n = cfg.n;
        let m = cfg.m;
        let fixed: Vec<bool> = (0..n).map(|j| (cfg.x_max[j] - cfg.x_min[j]) <= 1e-14).collect();
        let x0: Vec<f64> = (0..n).map(|j| 0.5 * (cfg.x_min[j] + cfg.x_max[j])).collect();
        Ok(Self {
            cfg,
            iter: 0,
            x_prev1: x0.clone(),
            x_prev2: x0,
            low: vec![0.0; n],
            upp: vec![1.0; n],
            fixed,
            rho0: 1e-5,
            rho: vec![1e-5; m],
            rho0_min: 1e-6,
            rho_min: vec![1e-6; m],
            last_lam: vec![0.0; m],
            last_y: vec![0.0; m],
            last_z: 0.0,
            pending_x0: None,
            last_model: None,
            scratch: DualScratch::new(n, m),
        })
    }

    pub fn config(&self) -> &MmaConfig {
        &self.cfg
    }

    pub fn iteration(&self) -> usize {
        self.iter
    }

    /// Resets asymptote memory (recommended when continuation parameters jump sharply).
    pub fn reset_asymptotes(&mut self) {
        self.iter = 0;
    }

    /// Current lower and upper moving asymptotes `(L, U)`.
    pub fn asymptotes(&self) -> (&[f64], &[f64]) {
        (&self.low, &self.upp)
    }

    /// Current GCMMA conservativeness damping factors `(rho_0, rho)`.
    pub fn conservativeness(&self) -> (f64, &[f64]) {
        (self.rho0, &self.rho)
    }

    /// Dual Lagrange multipliers from the most recent subproblem solve.
    pub fn last_dual(&self) -> &[f64] {
        &self.last_lam
    }

    /// Feasibility slacks `(y, z)` from the most recent subproblem solve.
    pub fn last_slacks(&self) -> (&[f64], f64) {
        (&self.last_y, self.last_z)
    }

    fn validate_inputs<G: AsRef<[f64]>>(
        &self,
        x: &[f64],
        f0: f64,
        df0_dx: &[f64],
        g: &[f64],
        dg_dx: &[G],
    ) -> Result<(), String> {
        let n = self.cfg.n;
        let m = self.cfg.m;
        if x.len() != n || df0_dx.len() != n {
            return Err(format!("expected x and df0_dx length {n}, got {} and {}", x.len(), df0_dx.len()));
        }
        if g.len() != m || dg_dx.len() != m {
            return Err(format!("expected g and dg_dx length {m}, got {} and {}", g.len(), dg_dx.len()));
        }
        if !f0.is_finite() || x.iter().any(|v| !v.is_finite()) || df0_dx.iter().any(|v| !v.is_finite()) {
            return Err("non-finite design vector, objective, or objective gradient".into());
        }
        for i in 0..m {
            if !g[i].is_finite() {
                return Err(format!("non-finite constraint value g[{i}]"));
            }
            let row = dg_dx[i].as_ref();
            if row.len() != n {
                return Err(format!("constraint gradient dg_dx[{i}] length {} != {n}", row.len()));
            }
            if row.iter().any(|v| !v.is_finite()) {
                return Err(format!("non-finite gradient entry in dg_dx[{i}]"));
            }
        }
        Ok(())
    }

    fn update_asymptotes(&mut self, x: &[f64]) {
        let n = self.cfg.n;
        for j in 0..n {
            if self.fixed[j] {
                let xf = self.cfg.x_min[j];
                self.low[j] = xf - 1.0;
                self.upp[j] = xf + 1.0;
                continue;
            }
            let span = self.cfg.x_max[j] - self.cfg.x_min[j];
            if self.iter < 2 {
                self.low[j] = x[j] - self.cfg.s_init * span;
                self.upp[j] = x[j] + self.cfg.s_init * span;
            } else {
                let d1 = x[j] - self.x_prev1[j];
                let d2 = self.x_prev1[j] - self.x_prev2[j];
                let sgn = d1 * d2;
                let fac = if sgn < 0.0 {
                    self.cfg.s_decr
                } else if sgn > 0.0 {
                    self.cfg.s_incr
                } else {
                    1.0
                };
                let dl = ((self.x_prev1[j] - self.low[j]) * fac)
                    .clamp(self.cfg.asym_min_factor * span, self.cfg.asym_max_factor * span);
                let du = ((self.upp[j] - self.x_prev1[j]) * fac)
                    .clamp(self.cfg.asym_min_factor * span, self.cfg.asym_max_factor * span);
                self.low[j] = x[j] - dl;
                self.upp[j] = x[j] + du;
            }
        }
    }

    fn init_or_decay_rho<G: AsRef<[f64]>>(&mut self, df0_dx: &[f64], dg_dx: &[G]) {
        let n = self.cfg.n;
        let m = self.cfg.m;
        let nf = (n.max(1)) as f64;
        let s0 = (df0_dx.iter().map(|v| v.abs()).sum::<f64>() / nf).max(1e-8);
        if self.iter == 0 {
            self.rho0 = 0.05 * s0;
            self.rho0_min = 1e-6 * s0;
            for i in 0..m {
                let si = (dg_dx[i].as_ref().iter().map(|v| v.abs()).sum::<f64>() / nf).max(1e-8);
                self.rho[i] = 0.05 * si;
                self.rho_min[i] = 1e-6 * si;
            }
        } else {
            self.rho0 = (0.1 * self.rho0).max(self.rho0_min);
            for i in 0..m {
                self.rho[i] = (0.1 * self.rho[i]).max(self.rho_min[i]);
            }
        }
    }

    fn build_subproblem<G: AsRef<[f64]>>(
        &self,
        x: &[f64],
        f0: f64,
        df0_dx: &[f64],
        g: &[f64],
        dg_dx: &[G],
        rho0: f64,
        rho: &[f64],
    ) -> SubproblemModel {
        let n = self.cfg.n;
        let m = self.cfg.m;
        let mut alpha = vec![0.0; n];
        let mut beta = vec![0.0; n];
        let mut p0 = vec![0.0; n];
        let mut q0 = vec![0.0; n];
        let mut pi = vec![0.0; m * n];
        let mut qi = vec![0.0; m * n];
        let mut r0 = f0;
        let mut ri = g.to_vec();

        for j in 0..n {
            if self.fixed[j] {
                let xf = self.cfg.x_min[j];
                alpha[j] = xf;
                beta[j] = xf;
                continue;
            }
            let span = self.cfg.x_max[j] - self.cfg.x_min[j];
            let xj = x[j].clamp(self.cfg.x_min[j], self.cfg.x_max[j]);
            let u = (self.upp[j] - xj).max(1e-12 * span);
            let l = (xj - self.low[j]).max(1e-12 * span);
            let mut aj = self.cfg.x_min[j]
                .max(self.low[j] + self.cfg.albefa * l)
                .max(xj - self.cfg.move_limit * span);
            let mut bj = self.cfg.x_max[j]
                .min(self.upp[j] - self.cfg.albefa * u)
                .min(xj + self.cfg.move_limit * span);
            if bj < aj {
                let mid = 0.5 * (aj + bj);
                aj = mid;
                bj = mid;
            }
            alpha[j] = aj;
            beta[j] = bj;

            let u2 = u * u;
            let l2 = l * l;
            let df = df0_dx[j];
            let dfp = df.max(0.0);
            let dfm = (-df).max(0.0);
            let reg0 = rho0 / span;
            p0[j] = u2 * (1.001 * dfp + 0.001 * dfm + reg0);
            q0[j] = l2 * (0.001 * dfp + 1.001 * dfm + reg0);
            r0 -= p0[j] / u + q0[j] / l;

            let base = j * m;
            for i in 0..m {
                let dgi = dg_dx[i].as_ref()[j];
                let dgp = dgi.max(0.0);
                let dgm = (-dgi).max(0.0);
                let regi = rho[i] / span;
                let pij = u2 * (1.001 * dgp + 0.001 * dgm + regi);
                let qij = l2 * (0.001 * dgp + 1.001 * dgm + regi);
                pi[base + i] = pij;
                qi[base + i] = qij;
                ri[i] -= pij / u + qij / l;
            }
        }

        SubproblemModel {
            x_base: x.to_vec(),
            f0_base: f0,
            g_base: g.to_vec(),
            alpha,
            beta,
            p0,
            q0,
            r0,
            pi,
            qi,
            ri,
        }
    }

    fn eval_model_at(model: &SubproblemModel, low: &[f64], upp: &[f64], x_cand: &[f64]) -> (f64, Vec<f64>) {
        let n = model.x_base.len();
        let m = model.ri.len();
        let mut f0_app = model.r0;
        let mut g_app = model.ri.clone();
        for j in 0..n {
            let inv_u = 1.0 / (upp[j] - x_cand[j]).max(1e-15);
            let inv_l = 1.0 / (x_cand[j] - low[j]).max(1e-15);
            f0_app += model.p0[j] * inv_u + model.q0[j] * inv_l;
            let base = j * m;
            for i in 0..m {
                g_app[i] += model.pi[base + i] * inv_u + model.qi[base + i] * inv_l;
            }
        }
        (f0_app, g_app)
    }

    fn primal_from_dual_buf(
        cfg: &MmaConfig,
        fixed: &[bool],
        low: &[f64],
        upp: &[f64],
        model: &SubproblemModel,
        lam: &[f64],
        xc: &mut [f64],
        free: &mut [bool],
        pj_v: &mut [f64],
        qj_v: &mut [f64],
    ) {
        let n = cfg.n;
        let m = cfg.m;
        for j in 0..n {
            if fixed[j] {
                xc[j] = model.alpha[j];
                free[j] = false;
                pj_v[j] = 0.0;
                qj_v[j] = 0.0;
                continue;
            }
            let mut pj = model.p0[j];
            let mut qj = model.q0[j];
            let base = j * m;
            for i in 0..m {
                pj += lam[i] * model.pi[base + i];
                qj += lam[i] * model.qi[base + i];
            }
            pj = pj.max(0.0);
            qj = qj.max(0.0);
            pj_v[j] = pj;
            qj_v[j] = qj;
            let sp = pj.sqrt();
            let sq = qj.sqrt();
            let den = sp + sq;
            let xhat = if den <= 1e-30 {
                0.5 * (model.alpha[j] + model.beta[j])
            } else {
                (sp * low[j] + sq * upp[j]) / den
            };
            if xhat <= model.alpha[j] {
                xc[j] = model.alpha[j];
                free[j] = false;
            } else if xhat >= model.beta[j] {
                xc[j] = model.beta[j];
                free[j] = false;
            } else {
                xc[j] = xhat;
                free[j] = true;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_dual_buf(
        cfg: &MmaConfig,
        fixed: &[bool],
        low: &[f64],
        upp: &[f64],
        model: &SubproblemModel,
        lam: &[f64],
        need_hessian: bool,
        xc: &mut [f64],
        free: &mut [bool],
        pj_v: &mut [f64],
        qj_v: &mut [f64],
        grad: &mut [f64],
        hess: &mut [f64],
        vij: &mut [f64],
    ) -> f64 {
        let n = cfg.n;
        let m = cfg.m;
        Self::primal_from_dual_buf(cfg, fixed, low, upp, model, lam, xc, free, pj_v, qj_v);

        let mut phi = model.r0;
        for i in 0..m {
            phi += lam[i] * model.ri[i];
            grad[i] = model.ri[i];
        }
        if need_hessian {
            hess.fill(0.0);
        }
        for j in 0..n {
            if fixed[j] {
                continue;
            }
            let uj = (upp[j] - xc[j]).max(1e-15);
            let lj = (xc[j] - low[j]).max(1e-15);
            let inv_u = 1.0 / uj;
            let inv_l = 1.0 / lj;
            phi += pj_v[j] * inv_u + qj_v[j] * inv_l;
            let base = j * m;
            for i in 0..m {
                grad[i] += model.pi[base + i] * inv_u + model.qi[base + i] * inv_l;
            }
            if need_hessian && free[j] {
                let inv_u2 = inv_u * inv_u;
                let inv_l2 = inv_l * inv_l;
                let wj = 2.0 * (pj_v[j] * inv_u2 * inv_u + qj_v[j] * inv_l2 * inv_l);
                if wj > 1e-30 {
                    let inv_w = 1.0 / wj;
                    for i in 0..m {
                        vij[i] = model.pi[base + i] * inv_u2 - model.qi[base + i] * inv_l2;
                    }
                    for i in 0..m {
                        let vi = vij[i] * inv_w;
                        for k in 0..=i {
                            let val = vi * vij[k];
                            hess[i * m + k] += val;
                            if i != k {
                                hess[k * m + i] += val;
                            }
                        }
                    }
                }
            }
        }
        for i in 0..m {
            if lam[i] > cfg.c[i] {
                let diff = lam[i] - cfg.c[i];
                let y_i = diff / cfg.d[i];
                phi -= 0.5 * diff * y_i;
                grad[i] -= y_i;
                if need_hessian {
                    hess[i * m + i] += 1.0 / cfg.d[i];
                }
            }
        }
        phi
    }

    fn solve_dual_subproblem(&mut self, model: &SubproblemModel) -> Result<Vec<f64>, String> {
        let cfg = &self.cfg;
        let fixed = &self.fixed;
        let low = &self.low;
        let upp = &self.upp;
        let sc = &mut self.scratch;
        let m = cfg.m;

        if m == 0 {
            Self::primal_from_dual_buf(
                cfg,
                fixed,
                low,
                upp,
                model,
                &[],
                &mut sc.xc,
                &mut sc.free,
                &mut sc.pj_v,
                &mut sc.qj_v,
            );
            self.last_z = 0.0;
            return Ok(sc.xc.clone());
        }

        let has_a = cfg.a.iter().any(|&ai| ai > 0.0);
        let a_sum: f64 = cfg.a.iter().sum();

        // Exact safeguarded Newton-bisection for m == 1 (when a_0 = 1, a_1 = 0)
        if m == 1 && !has_a {
            let mut g0 = [0.0];
            let mut h0 = [0.0];
            let mut v0 = [0.0];
            Self::eval_dual_buf(
                cfg,
                fixed,
                low,
                upp,
                model,
                &[0.0],
                false,
                &mut sc.xc,
                &mut sc.free,
                &mut sc.pj_v,
                &mut sc.qj_v,
                &mut g0,
                &mut h0,
                &mut v0,
            );
            if g0[0] <= 0.0 {
                self.last_lam.fill(0.0);
                self.last_y.fill(0.0);
                self.last_z = 0.0;
                return Ok(sc.xc.clone());
            }
            let mut lo = 0.0_f64;
            let mut hi = 1.0_f64;
            for _ in 0..100 {
                let mut gh = [0.0];
                Self::eval_dual_buf(
                    cfg,
                    fixed,
                    low,
                    upp,
                    model,
                    &[hi],
                    false,
                    &mut sc.xc,
                    &mut sc.free,
                    &mut sc.pj_v,
                    &mut sc.qj_v,
                    &mut gh,
                    &mut h0,
                    &mut v0,
                );
                if gh[0] <= 0.0 || hi > 1e24 {
                    break;
                }
                lo = hi;
                hi *= 4.0;
            }
            let mut lam = 0.5 * (lo + hi);
            let scale_g0 = g0[0].abs().max(1.0);
            for _ in 0..80 {
                let mut gl = [0.0];
                let mut hl = [0.0];
                Self::eval_dual_buf(
                    cfg,
                    fixed,
                    low,
                    upp,
                    model,
                    &[lam],
                    true,
                    &mut sc.xc,
                    &mut sc.free,
                    &mut sc.pj_v,
                    &mut sc.qj_v,
                    &mut gl,
                    &mut hl,
                    &mut v0,
                );
                if gl[0].abs() <= 1e-12 * scale_g0 || (hi - lo) <= 1e-13 * lam.max(1.0) {
                    break;
                }
                if gl[0] > 0.0 {
                    lo = lam;
                } else {
                    hi = lam;
                }
                let cand = if hl[0] > 1e-18 {
                    lam + gl[0] / hl[0]
                } else {
                    0.5 * (lo + hi)
                };
                lam = if cand > lo && cand < hi { cand } else { 0.5 * (lo + hi) };
            }
            let mut gl = [0.0];
            Self::eval_dual_buf(
                cfg,
                fixed,
                low,
                upp,
                model,
                &[lam],
                false,
                &mut sc.xc,
                &mut sc.free,
                &mut sc.pj_v,
                &mut sc.qj_v,
                &mut gl,
                &mut h0,
                &mut v0,
            );
            self.last_lam[0] = lam;
            self.last_y[0] = ((lam - cfg.c[0]).max(0.0)) / cfg.d[0];
            self.last_z = 0.0;
            return Ok(sc.xc.clone());
        }

        // General m >= 1 (including m >= 2 or nonzero a_i): Dual log-barrier interior-point +
        // active-set projected damped Newton polish using faer dense Cholesky / LU.
        sc.lam.fill(0.0);
        Self::eval_dual_buf(
            cfg,
            fixed,
            low,
            upp,
            model,
            &sc.lam,
            false,
            &mut sc.xc,
            &mut sc.free,
            &mut sc.pj_v,
            &mut sc.qj_v,
            &mut sc.grad,
            &mut sc.hess,
            &mut sc.vij,
        );
        if sc.grad.iter().all(|&gi| gi <= 0.0) {
            self.last_lam.fill(0.0);
            self.last_y.fill(0.0);
            self.last_z = 0.0;
            return Ok(sc.xc.clone());
        }

        let lam_init = if has_a {
            1.0_f64.min(0.5 * cfg.a0 / a_sum.max(1e-12))
        } else {
            1.0
        };
        if self.last_lam.len() == m
            && self.last_lam.iter().all(|v| v.is_finite())
            && self.last_lam.iter().any(|&v| v > 0.0)
        {
            for i in 0..m {
                sc.lam[i] = self.last_lam[i].max(1e-6);
            }
            if has_a {
                let a_dot: f64 = cfg.a.iter().zip(&sc.lam).map(|(ai, li)| ai * li).sum();
                if a_dot >= 0.9 * cfg.a0 {
                    let s = (0.8 * cfg.a0) / a_dot;
                    for i in 0..m {
                        sc.lam[i] = (sc.lam[i] * s).max(1e-6);
                    }
                    let a_dot_new: f64 = cfg.a.iter().zip(&sc.lam).map(|(ai, li)| ai * li).sum();
                    if a_dot_new >= 0.95 * cfg.a0 {
                        sc.lam.fill(lam_init);
                    }
                }
            }
        } else {
            sc.lam.fill(lam_init);
        }

        let scale_g = sc.grad.iter().map(|v| v.abs()).fold(1e-12_f64, f64::max);
        let mut mu = 0.5 * scale_g;
        let mut mu_solved = mu;

        for _outer in 0..16 {
            mu_solved = mu;
            for _inner in 0..30 {
                let phi = Self::eval_dual_buf(
                    cfg,
                    fixed,
                    low,
                    upp,
                    model,
                    &sc.lam,
                    true,
                    &mut sc.xc,
                    &mut sc.free,
                    &mut sc.pj_v,
                    &mut sc.qj_v,
                    &mut sc.grad,
                    &mut sc.hess,
                    &mut sc.vij,
                );
                let a_dot: f64 = cfg.a.iter().zip(&sc.lam).map(|(ai, li)| ai * li).sum();
                let a_slack = (cfg.a0 - a_dot).max(1e-30);
                for i in 0..m {
                    sc.gb[i] = sc.grad[i] + mu / sc.lam[i]
                        - if has_a { mu * cfg.a[i] / a_slack } else { 0.0 };
                }
                let res = sc.gb.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                if res <= 1e-11 * scale_g.max(mu) {
                    break;
                }

                sc.hb.copy_from_slice(&sc.hess);
                for i in 0..m {
                    sc.hb[i * m + i] += mu / (sc.lam[i] * sc.lam[i]) + 1e-14;
                }
                if has_a {
                    let coef = mu / (a_slack * a_slack);
                    for i in 0..m {
                        for k in 0..m {
                            sc.hb[i * m + k] += coef * cfg.a[i] * cfg.a[k];
                        }
                    }
                }

                solve_equilibrated_spd_into(m, &sc.hb, &sc.gb, &mut sc.scale, &mut sc.dlam)?;
                let mut step_max = 1.0_f64;
                for i in 0..m {
                    if sc.dlam[i] < 0.0 {
                        step_max = step_max.min(-0.99 * sc.lam[i] / sc.dlam[i]);
                    }
                }
                if has_a {
                    let a_d: f64 = cfg.a.iter().zip(&sc.dlam).map(|(ai, di)| ai * di).sum();
                    if a_d > 0.0 {
                        step_max = step_max.min(0.99 * a_slack / a_d);
                    }
                }

                let mut phi_b = phi + mu * sc.lam.iter().map(|li| li.ln()).sum::<f64>();
                if has_a {
                    phi_b += mu * a_slack.ln();
                }
                let slope: f64 = sc.gb.iter().zip(&sc.dlam).map(|(g, d)| g * d).sum();
                let mut step = step_max;
                let mut accepted = false;
                for _ls in 0..32 {
                    for i in 0..m {
                        sc.cand[i] = sc.lam[i] + step * sc.dlam[i];
                    }
                    let cand_slack =
                        cfg.a0 - cfg.a.iter().zip(&sc.cand).map(|(ai, li)| ai * li).sum::<f64>();
                    if sc.cand.iter().all(|&li| li > 0.0) && (!has_a || cand_slack > 0.0) {
                        let phi_c = Self::eval_dual_buf(
                            cfg,
                            fixed,
                            low,
                            upp,
                            model,
                            &sc.cand,
                            false,
                            &mut sc.xc,
                            &mut sc.free,
                            &mut sc.pj_v,
                            &mut sc.qj_v,
                            &mut sc.grad_c,
                            &mut sc.hess_c,
                            &mut sc.vij,
                        );
                        let mut phi_bc = phi_c + mu * sc.cand.iter().map(|li| li.ln()).sum::<f64>();
                        if has_a {
                            phi_bc += mu * cand_slack.ln();
                        }
                        if phi_bc >= phi_b + 1e-4 * step * slope.max(0.0) {
                            sc.lam.copy_from_slice(&sc.cand);
                            accepted = true;
                            break;
                        }
                    }
                    step *= 0.5;
                }
                if !accepted {
                    break;
                }
            }
            mu *= 0.1;
            if mu < 1e-12 * scale_g {
                break;
            }
        }

        // Active-set projected damped Newton polish (mu = 0) when a_i == 0
        if !has_a {
            let eps_act = 1e-10;
            for _polish in 0..16 {
                let phi = Self::eval_dual_buf(
                    cfg,
                    fixed,
                    low,
                    upp,
                    model,
                    &sc.lam,
                    true,
                    &mut sc.xc,
                    &mut sc.free,
                    &mut sc.pj_v,
                    &mut sc.qj_v,
                    &mut sc.grad,
                    &mut sc.hess,
                    &mut sc.vij,
                );
                for i in 0..m {
                    if sc.lam[i] <= eps_act && sc.grad[i] < 0.0 {
                        sc.lam[i] = 0.0;
                    }
                }
                let kkt_err = (0..m)
                    .map(|i| if sc.lam[i] == 0.0 { sc.grad[i].max(0.0) } else { sc.grad[i].abs() })
                    .fold(0.0_f64, f64::max);
                if kkt_err <= 1e-10 * scale_g {
                    break;
                }
                sc.free_idx.clear();
                for i in 0..m {
                    if sc.lam[i] > eps_act || sc.grad[i] > 0.0 {
                        sc.free_idx.push(i);
                    }
                }
                if sc.free_idx.is_empty() {
                    break;
                }
                let nf = sc.free_idx.len();
                sc.hf.resize(nf * nf, 0.0);
                sc.gf.resize(nf, 0.0);
                for (r, &ir) in sc.free_idx.iter().enumerate() {
                    sc.gf[r] = sc.grad[ir];
                    for (c, &ic) in sc.free_idx.iter().enumerate() {
                        sc.hf[r * nf + c] = sc.hess[ir * m + ic] + if r == c { 1e-12 } else { 0.0 };
                    }
                }
                solve_equilibrated_spd_into(nf, &sc.hf, &sc.gf, &mut sc.scale, &mut sc.df)?;
                sc.dlam.fill(0.0);
                for (r, &ir) in sc.free_idx.iter().enumerate() {
                    sc.dlam[ir] = sc.df[r];
                }
                let mut step = 1.0_f64;
                let mut accepted = false;
                for _ls in 0..25 {
                    for i in 0..m {
                        sc.cand[i] = (sc.lam[i] + step * sc.dlam[i]).max(0.0);
                    }
                    let phi_c = Self::eval_dual_buf(
                        cfg,
                        fixed,
                        low,
                        upp,
                        model,
                        &sc.cand,
                        false,
                        &mut sc.xc,
                        &mut sc.free,
                        &mut sc.pj_v,
                        &mut sc.qj_v,
                        &mut sc.grad_c,
                        &mut sc.hess_c,
                        &mut sc.vij,
                    );
                    let diff: f64 = sc
                        .grad
                        .iter()
                        .zip(&sc.cand)
                        .zip(&sc.lam)
                        .map(|((&gi, &ci), &li)| gi * (ci - li))
                        .sum();
                    if phi_c >= phi + 1e-4 * diff.max(0.0) && phi_c > phi - 1e-15 * phi.abs().max(1.0)
                    {
                        sc.lam.copy_from_slice(&sc.cand);
                        accepted = true;
                        break;
                    }
                    step *= 0.5;
                }
                if !accepted {
                    break;
                }
            }
        }

        Self::primal_from_dual_buf(
            cfg,
            fixed,
            low,
            upp,
            model,
            &sc.lam,
            &mut sc.xc,
            &mut sc.free,
            &mut sc.pj_v,
            &mut sc.qj_v,
        );
        let a_dot: f64 = cfg.a.iter().zip(&sc.lam).map(|(ai, li)| ai * li).sum();
        self.last_z = if has_a {
            (mu_solved / (cfg.a0 - a_dot).max(1e-30)).max(0.0)
        } else {
            0.0
        };
        for i in 0..m {
            self.last_y[i] = ((sc.lam[i] - cfg.c[i]).max(0.0)) / cfg.d[i];
            self.last_lam[i] = sc.lam[i];
        }
        Ok(sc.xc.clone())
    }

    /// Performs one standard MMA outer step (or one outer proposal with current `rho_0, rho_i` if
    /// `conservative` is true). Handles `m = 0`, `m = 1`, and `m >= 2`.
    pub fn step(
        &mut self,
        x: &[f64],
        f0: f64,
        df0_dx: &[f64],
        g: &[f64],
        dg_dx: &[Vec<f64>],
    ) -> Result<Vec<f64>, String> {
        self.step_impl(x, f0, df0_dx, g, dg_dx)
    }

    /// Zero-copy slice variant of [`Self::step`] accepting `&[&[f64]]` constraint gradients.
    pub fn step_slices(
        &mut self,
        x: &[f64],
        f0: f64,
        df0_dx: &[f64],
        g: &[f64],
        dg_dx: &[&[f64]],
    ) -> Result<Vec<f64>, String> {
        self.step_impl(x, f0, df0_dx, g, dg_dx)
    }

    fn step_impl<G: AsRef<[f64]>>(
        &mut self,
        x: &[f64],
        f0: f64,
        df0_dx: &[f64],
        g: &[f64],
        dg_dx: &[G],
    ) -> Result<Vec<f64>, String> {
        self.validate_inputs(x, f0, df0_dx, g, dg_dx)?;
        self.update_asymptotes(x);
        let n = self.cfg.n;
        let m = self.cfg.m;
        let nf = n.max(1) as f64;
        let (rho0, rho_vec) = if self.cfg.conservative {
            self.init_or_decay_rho(df0_dx, dg_dx);
            (self.rho0, self.rho.clone())
        } else {
            let s0 = (df0_dx.iter().map(|v| v.abs()).sum::<f64>() / nf).max(1e-12);
            let r0 = 1e-5 * s0;
            let ri: Vec<f64> = (0..m)
                .map(|i| 1e-5 * (dg_dx[i].as_ref().iter().map(|v| v.abs()).sum::<f64>() / nf).max(1e-12))
                .collect();
            (r0, ri)
        };
        let model = self.build_subproblem(x, f0, df0_dx, g, dg_dx, rho0, &rho_vec);
        let x_new = self.solve_dual_subproblem(&model)?;
        self.last_model = Some(model);
        self.x_prev2 = std::mem::replace(&mut self.x_prev1, x.to_vec());
        self.iter += 1;
        Ok(x_new)
    }

    /// Executes a full GCMMA outer step with Svanberg (2002) conservative inner-loop damping
    /// (`rho_0, rho_i` updates whenever actual `f0_new` or `g_new` exceeds the convex model).
    pub fn step_gcmma<F>(
        &mut self,
        x: &[f64],
        f0: f64,
        df0_dx: &[f64],
        g: &[f64],
        dg_dx: &[Vec<f64>],
        eval_values: F,
    ) -> Result<Vec<f64>, String>
    where
        F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), String>,
    {
        self.step_gcmma_impl(x, f0, df0_dx, g, dg_dx, eval_values)
    }

    fn step_gcmma_impl<G, F>(
        &mut self,
        x: &[f64],
        f0: f64,
        df0_dx: &[f64],
        g: &[f64],
        dg_dx: &[G],
        mut eval_values: F,
    ) -> Result<Vec<f64>, String>
    where
        G: AsRef<[f64]>,
        F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), String>,
    {
        self.validate_inputs(x, f0, df0_dx, g, dg_dx)?;
        self.update_asymptotes(x);
        self.init_or_decay_rho(df0_dx, dg_dx);

        let m = self.cfg.m;
        let max_inner = self.cfg.max_inner_iter.max(1);
        let mut x_new = x.to_vec();

        for _inner in 0..max_inner {
            let model = self.build_subproblem(x, f0, df0_dx, g, dg_dx, self.rho0, &self.rho);
            x_new = self.solve_dual_subproblem(&model)?;
            let (f0_new, g_new) = eval_values(&x_new)?;
            if g_new.len() != m {
                return Err(format!("eval_values returned {} constraints, expected {m}", g_new.len()));
            }
            if !f0_new.is_finite() || g_new.iter().any(|v| !v.is_finite()) {
                return Err("eval_values returned non-finite objective or constraint".into());
            }
            if !self.check_and_update_from_model(&model, &x_new, f0_new, &g_new) {
                self.last_model = Some(model);
                break;
            }
            self.last_model = Some(model);
        }

        self.x_prev2 = std::mem::replace(&mut self.x_prev1, x.to_vec());
        self.iter += 1;
        Ok(x_new)
    }

    /// Begins a manual GCMMA outer iteration without advancing `iter` or asymptote history.
    /// Pair with [`Self::check_and_update_conservative`] and [`Self::accept_step`].
    pub fn propose_step(
        &mut self,
        x: &[f64],
        f0: f64,
        df0_dx: &[f64],
        g: &[f64],
        dg_dx: &[Vec<f64>],
    ) -> Result<Vec<f64>, String> {
        self.validate_inputs(x, f0, df0_dx, g, dg_dx)?;
        self.update_asymptotes(x);
        self.init_or_decay_rho(df0_dx, dg_dx);
        let m = self.cfg.m;
        let mut dg_flat = Vec::with_capacity(m * self.cfg.n);
        for row in dg_dx {
            dg_flat.extend_from_slice(row);
        }
        let model = self.build_subproblem(x, f0, df0_dx, g, dg_dx, self.rho0, &self.rho);
        let x_new = self.solve_dual_subproblem(&model)?;
        self.last_model = Some(model);
        self.pending_x0 = Some((x.to_vec(), f0, df0_dx.to_vec(), g.to_vec(), dg_flat));
        Ok(x_new)
    }

    /// Checks whether the convex model at `x_cand` conservatively dominates `(f0_new, g_new)`.
    /// Returns `Ok(true)` if conservative (ready to call [`Self::accept_step`]); otherwise updates
    /// `(rho_0, rho_i)` and returns `Ok(false)`.
    pub fn check_and_update_conservative(
        &mut self,
        x_cand: &[f64],
        f0_new: f64,
        g_new: &[f64],
    ) -> Result<bool, String> {
        if g_new.len() != self.cfg.m {
            return Err(format!("g_new length {} != m {}", g_new.len(), self.cfg.m));
        }
        let model = self
            .last_model
            .clone()
            .ok_or_else(|| "check_and_update_conservative called without an active subproblem".to_string())?;
        let needs_update = self.check_and_update_from_model(&model, x_cand, f0_new, g_new);
        Ok(!needs_update)
    }

    /// Re-solves the pending outer iteration subproblem after [`Self::check_and_update_conservative`]
    /// returned `Ok(false)` and raised `(rho_0, rho_i)`.
    pub fn retry_inner_step(&mut self) -> Result<Vec<f64>, String> {
        let (x, f0, df0, g, dg_flat) = self
            .pending_x0
            .as_ref()
            .ok_or_else(|| "retry_inner_step called without pending propose_step".to_string())?;
        let n = self.cfg.n;
        let m = self.cfg.m;
        let dg_rows: Vec<&[f64]> = (0..m).map(|i| &dg_flat[i * n..(i + 1) * n]).collect();
        let model = self.build_subproblem(x, *f0, df0, g, &dg_rows, self.rho0, &self.rho);
        let x_new = self.solve_dual_subproblem(&model)?;
        self.last_model = Some(model);
        Ok(x_new)
    }

    /// Finalizes a manual GCMMA outer iteration started with [`Self::propose_step`].
    pub fn accept_step(&mut self) -> Result<(), String> {
        let (x, _, _, _, _) = self
            .pending_x0
            .take()
            .ok_or_else(|| "accept_step called without pending propose_step".to_string())?;
        self.x_prev2 = std::mem::replace(&mut self.x_prev1, x);
        self.iter += 1;
        Ok(())
    }

    /// Returns `true` if model was non-conservative and `(rho0, rho)` were increased.
    fn check_and_update_from_model(
        &mut self,
        model: &SubproblemModel,
        x_new: &[f64],
        f0_new: f64,
        g_new: &[f64],
    ) -> bool {
        let (f0_app, g_app) = Self::eval_model_at(model, &self.low, &self.upp, x_new);
        let eps0 = 1e-7 * f0_new.abs().max((f0_app - model.f0_base).abs()).max(1e-30);
        let mut non_cons = f0_app < f0_new - eps0;
        for i in 0..self.cfg.m {
            let epsi = 1e-7 * g_new[i].abs().max((g_app[i] - model.g_base[i]).abs()).max(1e-30);
            if g_app[i] < g_new[i] - epsi {
                non_cons = true;
            }
        }
        if !non_cons {
            return false;
        }

        let mut w_sum = 0.0_f64;
        for j in 0..self.cfg.n {
            if self.fixed[j] {
                continue;
            }
            let span = self.cfg.x_max[j] - self.cfg.x_min[j];
            let dx = x_new[j] - model.x_base[j];
            let den = ((self.upp[j] - x_new[j]) * (x_new[j] - self.low[j])).max(1e-24 * span * span);
            w_sum += ((self.upp[j] - self.low[j]) / span) * (dx * dx) / den;
        }
        if w_sum <= 1e-20 {
            return false;
        }

        if f0_new > f0_app {
            let delta0 = (f0_new - f0_app) / w_sum;
            self.rho0 = (self.rho0 + (0.1 * self.rho0).max(1.1 * delta0)).min(10.0 * self.rho0);
        }
        for i in 0..self.cfg.m {
            if g_new[i] > g_app[i] {
                let deltai = (g_new[i] - g_app[i]) / w_sum;
                self.rho[i] = (self.rho[i] + (0.1 * self.rho[i]).max(1.1 * deltai)).min(10.0 * self.rho[i]);
            }
        }
        true
    }
}

/// Solves symmetric positive-definite `A x = b` via diagonal Jacobi equilibration + `faer` dense
/// Cholesky (`Llt`), falling back to `partial_piv_lu` if ill-conditioned, writing into `out`.
fn solve_equilibrated_spd_into(
    m: usize,
    a: &[f64],
    b: &[f64],
    scale: &mut Vec<f64>,
    out: &mut Vec<f64>,
) -> Result<(), String> {
    if m == 0 {
        out.clear();
        return Ok(());
    }
    scale.resize(m, 0.0);
    for i in 0..m {
        scale[i] = 1.0 / a[i * m + i].abs().max(1e-30).sqrt();
    }
    let a_mat = Mat::<f64>::from_fn(m, m, |i, j| a[i * m + j] * scale[i] * scale[j]);
    let b_mat = Mat::<f64>::from_fn(m, 1, |i, _| b[i] * scale[i]);
    let sol = if let Ok(llt) = a_mat.llt(Side::Lower) {
        Solve::solve(&llt, &b_mat)
    } else {
        let lu = a_mat.partial_piv_lu();
        Solve::solve(&lu, &b_mat)
    };
    out.resize(m, 0.0);
    for i in 0..m {
        let val = sol[(i, 0)] * scale[i];
        if !val.is_finite() {
            return Err("non-finite solution in MMA dual linear solve".into());
        }
        out[i] = val;
    }
    Ok(())
}

// ============================================================================
// 2. Unstructured 2D/3D Mesh Geometry Helpers & Density Filters
// ============================================================================

/// Computes element centroids [m] and positive element measures (areas in 2D [m^2], volumes in 3D
/// [m^3]) for linear and quadratic `fe::Mesh` elements (`Tri3`/`Tri6`, `Quad4`/`Quad8`,
/// `Tet4`/`Tet10`, `Hex8`/`Hex20`).
pub fn mesh_centroids_and_volumes(mesh: &Mesh) -> Result<(Vec<[f64; 3]>, Vec<f64>), String> {
    let lin = mesh.shape.linear();
    let nc = lin.n_corners();
    if mesh.elems.is_empty() {
        return Err("mesh contains no elements".into());
    }
    match lin {
        ElemShape::Tri3 | ElemShape::Quad4 | ElemShape::Tet4 | ElemShape::Hex8 => {}
        other => return Err(format!("unsupported element shape for topology filter: {other:?}")),
    }

    let mut centroids = Vec::with_capacity(mesh.elems.len());
    let mut vols = Vec::with_capacity(mesh.elems.len());
    let mut pts = [[0.0_f64; 3]; 8];

    for (ei, elem) in mesh.elems.iter().enumerate() {
        if elem.len() < nc {
            return Err(format!("element {ei} has {} nodes < {nc} corners", elem.len()));
        }
        let mut c = [0.0_f64; 3];
        for a in 0..nc {
            let nid = elem[a] as usize;
            if nid >= mesh.nodes.len() {
                return Err(format!("element {ei} node index {nid} out of range"));
            }
            pts[a] = mesh.nodes[nid];
            c[0] += pts[a][0];
            c[1] += pts[a][1];
            c[2] += pts[a][2];
        }
        let inv_nc = 1.0 / nc as f64;
        centroids.push([c[0] * inv_nc, c[1] * inv_nc, c[2] * inv_nc]);

        let vol = match lin {
            ElemShape::Tri3 => {
                let e1 = sub3(pts[1], pts[0]);
                let e2 = sub3(pts[2], pts[0]);
                0.5 * norm3(cross3(e1, e2))
            }
            ElemShape::Quad4 => {
                let d1 = sub3(pts[2], pts[0]);
                let d2 = sub3(pts[3], pts[1]);
                0.5 * norm3(cross3(d1, d2))
            }
            ElemShape::Tet4 => tet_volume(pts[0], pts[1], pts[2], pts[3]).abs(),
            ElemShape::Hex8 => {
                let (_, v, _) = hex8_quadrature(&pts, 0.0, 0.0)?;
                v
            }
            _ => unreachable!(),
        };
        if !(vol > 0.0 && vol.is_finite()) {
            return Err(format!("degenerate element {ei} with measure {vol}"));
        }
        vols.push(vol);
    }

    Ok((centroids, vols))
}

/// Spatial cell hash for $O(N)$ fixed-radius neighbor queries in 2D and 3D.
struct SpatialCellHash {
    cell: f64,
    is_planar_z: bool,
    sorted: Vec<([i64; 3], usize)>,
    buckets: HashMap<[i64; 3], (usize, usize)>,
}

impl SpatialCellHash {
    fn new(centroids: &[[f64; 3]], radius: f64) -> Self {
        let z0 = centroids[0][2];
        let is_planar_z = centroids.iter().all(|c| (c[2] - z0).abs() <= 1e-12 * radius);
        let cell = radius.max(1e-12);
        let cell_key = |c: [f64; 3]| -> [i64; 3] {
            [
                (c[0] / cell).floor() as i64,
                (c[1] / cell).floor() as i64,
                if is_planar_z { 0 } else { (c[2] / cell).floor() as i64 },
            ]
        };
        let mut sorted: Vec<([i64; 3], usize)> = centroids
            .iter()
            .enumerate()
            .map(|(i, &c)| (cell_key(c), i))
            .collect();
        let use_par = centroids.len() > 2000 && rayon::current_thread_index().is_none();
        if use_par {
            sorted.par_sort_unstable_by_key(|entry| entry.0);
        } else {
            sorted.sort_unstable_by_key(|entry| entry.0);
        }
        let mut buckets: HashMap<[i64; 3], (usize, usize)> = HashMap::new();
        let mut start = 0usize;
        while start < sorted.len() {
            let key = sorted[start].0;
            let mut end = start + 1;
            while end < sorted.len() && sorted[end].0 == key {
                end += 1;
            }
            buckets.insert(key, (start, end));
            start = end;
        }
        Self { cell, is_planar_z, sorted, buckets }
    }

    #[inline]
    fn key_of(&self, c: [f64; 3]) -> [i64; 3] {
        [
            (c[0] / self.cell).floor() as i64,
            (c[1] / self.cell).floor() as i64,
            if self.is_planar_z { 0 } else { (c[2] / self.cell).floor() as i64 },
        ]
    }

    #[inline]
    fn visit_neighbors(&self, c: [f64; 3], mut f: impl FnMut(usize)) {
        let ki = self.key_of(c);
        let (dz0, dz1) = if self.is_planar_z { (0, 0) } else { (-1, 1) };
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in dz0..=dz1 {
                    if let Some(&(bs, be)) = self.buckets.get(&[ki[0] + dx, ki[1] + dy, ki[2] + dz]) {
                        for &(_, j) in &self.sorted[bs..be] {
                            f(j);
                        }
                    }
                }
            }
        }
    }
}

/// Sparse linear radial cone density filter (Bourdin 2001) built in $O(N)$ using a spatial grid hash.
///
/// Computes $\tilde{x}_i = \frac{\sum_j w_{ij} v_j x_j}{\sum_j w_{ij} v_j}$ with
/// $w_{ij} = \max(0, r_{\min} - \|\mathbf{c}_i - \mathbf{c}_j\|_2)$.
#[derive(Clone, Debug)]
pub struct ConeFilter {
    n_elems: usize,
    r_min: f64,
    row_ptr: Vec<usize>,
    cols: Vec<usize>,
    weights: Vec<f64>,
}

impl ConeFilter {
    /// Builds a volume-weighted cone filter over arbitrary 2D/3D element centroids [m] and
    /// positive element measures (`elem_volumes`, area in 2D or volume in 3D).
    pub fn new(centroids: &[[f64; 3]], elem_volumes: &[f64], r_min: f64) -> Result<Self, String> {
        let n = centroids.len();
        if n == 0 {
            return Err("ConeFilter requires at least 1 element".into());
        }
        if elem_volumes.len() != n {
            return Err(format!("centroids length {n} != elem_volumes length {}", elem_volumes.len()));
        }
        if !r_min.is_finite() || r_min <= 0.0 {
            return Err(format!("r_min must be positive and finite, got {r_min}"));
        }
        for (i, &v) in elem_volumes.iter().enumerate() {
            if !(v > 0.0 && v.is_finite()) {
                return Err(format!("elem_volumes[{i}] must be positive and finite, got {v}"));
            }
        }

        // Check whether z-coordinates are flat to narrow the 3x3x3 cell probe to 3x3 in 2D.
        let hash = SpatialCellHash::new(centroids, r_min);
        let use_par = n > 2000 && rayon::current_thread_index().is_none();
        let r2 = r_min * r_min;
        let mut row_ptr = Vec::with_capacity(n + 1);
        row_ptr.push(0);

        let (cols, weights) = if use_par {
            let rows: Vec<(Vec<usize>, Vec<f64>)> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let ci = centroids[i];
                    let mut r_cols = Vec::with_capacity(16);
                    let mut r_weights = Vec::with_capacity(16);
                    let mut w_sum = 0.0_f64;

                    hash.visit_neighbors(ci, |j| {
                        let cj = centroids[j];
                        let d2 = (ci[0] - cj[0]).powi(2)
                            + (ci[1] - cj[1]).powi(2)
                            + (ci[2] - cj[2]).powi(2);
                        if d2 < r2 {
                            let w = (r_min - d2.sqrt()) * elem_volumes[j];
                            if w > 0.0 {
                                r_cols.push(j);
                                r_weights.push(w);
                                w_sum += w;
                            }
                        }
                    });
                    if w_sum > 0.0 {
                        let inv_s = 1.0 / w_sum;
                        for w in &mut r_weights {
                            *w *= inv_s;
                        }
                    } else {
                        r_cols.push(i);
                        r_weights.push(1.0);
                    }
                    (r_cols, r_weights)
                })
                .collect();

            let total_nnz: usize = rows.iter().map(|(c, _)| c.len()).sum();
            let mut cols = Vec::with_capacity(total_nnz);
            let mut weights = Vec::with_capacity(total_nnz);
            for (rc, rw) in rows {
                cols.extend_from_slice(&rc);
                weights.extend_from_slice(&rw);
                row_ptr.push(cols.len());
            }
            (cols, weights)
        } else {
            let mut cols = Vec::with_capacity(n * 8);
            let mut weights = Vec::with_capacity(n * 8);

            for i in 0..n {
                let ci = centroids[i];
                let row_start = cols.len();
                let mut w_sum = 0.0_f64;

                hash.visit_neighbors(ci, |j| {
                    let cj = centroids[j];
                    let d2 = (ci[0] - cj[0]).powi(2)
                        + (ci[1] - cj[1]).powi(2)
                        + (ci[2] - cj[2]).powi(2);
                    if d2 < r2 {
                        let w = (r_min - d2.sqrt()) * elem_volumes[j];
                        if w > 0.0 {
                            cols.push(j);
                            weights.push(w);
                            w_sum += w;
                        }
                    }
                });

                if w_sum > 0.0 {
                    let inv_s = 1.0 / w_sum;
                    for w in &mut weights[row_start..] {
                        *w *= inv_s;
                    }
                } else {
                    cols.push(i);
                    weights.push(1.0);
                }
                row_ptr.push(cols.len());
            }
            (cols, weights)
        };

        Ok(Self {
            n_elems: n,
            r_min,
            row_ptr,
            cols,
            weights,
        })
    }

    /// Builds a cone filter directly from an unstructured 2D/3D `fe::Mesh`.
    pub fn from_mesh(mesh: &Mesh, r_min: f64) -> Result<Self, String> {
        let (centroids, vols) = mesh_centroids_and_volumes(mesh)?;
        Self::new(&centroids, &vols, r_min)
    }

    pub fn n_elems(&self) -> usize {
        self.n_elems
    }

    pub fn nnz(&self) -> usize {
        self.weights.len()
    }

    pub fn r_min(&self) -> f64 {
        self.r_min
    }

    /// Applies the forward density filter $\tilde{\mathbf{x}} = \mathbf{W}\mathbf{x}$.
    pub fn forward(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.n_elems, "ConeFilter::forward input length mismatch");
        if self.n_elems > 2000 && rayon::current_thread_index().is_none() {
            (0..self.n_elems)
                .into_par_iter()
                .map(|i| {
                    let mut s = 0.0;
                    for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                        s += self.weights[p] * x[self.cols[p]];
                    }
                    s
                })
                .collect()
        } else {
            let mut out = vec![0.0; self.n_elems];
            for i in 0..self.n_elems {
                let mut s = 0.0;
                for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                    s += self.weights[p] * x[self.cols[p]];
                }
                out[i] = s;
            }
            out
        }
    }

    /// Applies the exact transpose adjoint pullback $\partial J / \partial \mathbf{x} = \mathbf{W}^T (\partial J / \partial \tilde{\mathbf{x}})$.
    pub fn backward(&self, df_dxtilde: &[f64]) -> Vec<f64> {
        assert_eq!(df_dxtilde.len(), self.n_elems, "ConeFilter::backward input length mismatch");
        let mut out = vec![0.0; self.n_elems];
        for i in 0..self.n_elems {
            let vi = df_dxtilde[i];
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                out[self.cols[p]] += self.weights[p] * vi;
            }
        }
        out
    }
}

/// Unstructured 2D (`Tri3`, `Quad4`) and 3D (`Tet4`, `Hex8`) Helmholtz PDE density filter
/// (Lazarov & Sigmund 2011):
/// $$(r^2 \mathbf{K}_{\text{lap}} + \mathbf{M})\tilde{\boldsymbol{\phi}} = \mathbf{T}_{e2n}\boldsymbol{\rho},
/// \qquad \tilde{\boldsymbol{\rho}} = \mathbf{T}_{n2e}\tilde{\boldsymbol{\phi}},
/// \qquad r = \frac{r_{\min}}{2\sqrt{3}}.$$
///
/// Factors the symmetric positive-definite Helmholtz matrix once with `faer` sparse Cholesky
/// (`Llt`) and reuses the factorization for both forward filtering and exact transpose adjoint
/// pullbacks $\mathbf{T}_{e2n}^T (r^2 \mathbf{K}_{\text{lap}} + \mathbf{M})^{-1} \mathbf{T}_{n2e}^T$.
/// Default active corner-node threshold above which [`UnstructuredHelmholtzFilter`] switches
/// from `faer` sparse Cholesky to SA-AMG preconditioned CG (`crate::pde::amg`).
pub const DEFAULT_HELMHOLTZ_CHOLESKY_MAX_NODES: usize = 25_000;

/// Reusable symbolic Cholesky factorization for [`UnstructuredHelmholtzFilter`] across filter
/// radii on a fixed mesh topology (verified against the assembled CSC pattern before reuse).
#[derive(Clone)]
pub struct HelmholtzSymbolicCache {
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    sym: Option<SymbolicLlt<usize>>,
}

impl fmt::Debug for HelmholtzSymbolicCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HelmholtzSymbolicCache")
            .field("n", &self.col_ptr.len().saturating_sub(1))
            .field("nnz", &self.row_idx.len())
            .field("has_cholesky", &self.sym.is_some())
            .finish()
    }
}

enum HelmholtzLinearSolver {
    Cholesky(Llt<usize, f64>),
    AmgCg {
        csr: CsrMatrix<f64>,
        amg: Amg<f64>,
        opts: SolverOptions,
    },
    JacobiCg {
        csr: CsrMatrix<f64>,
        pre: Jacobi<f64>,
        opts: SolverOptions,
    },
}

pub struct UnstructuredHelmholtzFilter {
    n_elems: usize,
    n_active_nodes: usize,
    n_corners: usize,
    r_min: f64,
    r_pde: f64,
    elem_active_nodes: Vec<[usize; 8]>,
    t_e2n: Vec<f64>,
    t_n2e: Vec<f64>,
    sym_cache: HelmholtzSymbolicCache,
    solver: HelmholtzLinearSolver,
}

impl fmt::Debug for UnstructuredHelmholtzFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let backend = match &self.solver {
            HelmholtzLinearSolver::Cholesky(_) => "cholesky",
            HelmholtzLinearSolver::AmgCg { .. } => "amg+cg",
            HelmholtzLinearSolver::JacobiCg { .. } => "jacobi+cg",
        };
        f.debug_struct("UnstructuredHelmholtzFilter")
            .field("n_elems", &self.n_elems)
            .field("n_active_nodes", &self.n_active_nodes)
            .field("n_corners", &self.n_corners)
            .field("r_min", &self.r_min)
            .field("r_pde", &self.r_pde)
            .field("backend", &backend)
            .finish()
    }
}

fn compact_active_corner_nodes(mesh: &Mesh) -> Result<(ElemShape, usize, Vec<[usize; 8]>, Vec<usize>), String> {
    if mesh.elems.is_empty() {
        return Err("mesh must be non-empty".into());
    }
    let lin = mesh.shape.linear();
    match lin {
        ElemShape::Tri3 | ElemShape::Quad4 | ElemShape::Tet4 | ElemShape::Hex8 => {}
        other => return Err(format!("unsupported element shape: {other:?}")),
    }
    let nc = lin.n_corners();
    let ne = mesh.elems.len();
    let mut node_map = vec![usize::MAX; mesh.nodes.len()];
    let mut n_active = 0usize;
    let mut elem_active_nodes = Vec::with_capacity(ne);
    for (ei, elem) in mesh.elems.iter().enumerate() {
        if elem.len() < nc {
            return Err(format!("element {ei} has {} nodes < {nc} corners", elem.len()));
        }
        let mut arr = [0usize; 8];
        for a in 0..nc {
            let raw = elem[a] as usize;
            if raw >= mesh.nodes.len() {
                return Err(format!("element {ei} node index {raw} out of bounds"));
            }
            let mut mapped = node_map[raw];
            if mapped == usize::MAX {
                mapped = n_active;
                node_map[raw] = mapped;
                n_active += 1;
            }
            arr[a] = mapped;
        }
        elem_active_nodes.push(arr);
    }
    Ok((lin, n_active, elem_active_nodes, node_map))
}

impl UnstructuredHelmholtzFilter {
    /// Assembles and factors (Cholesky below `25_000` active nodes, SA-AMG-PCG above) the scalar
    /// Helmholtz PDE operator on `mesh` with physical filter radius `r_min` [m]. Quadratic elements
    /// (`Tri6`, `Quad8`, `Tet10`, `Hex20`) use their corner nodes (`Tri3`, `Quad4`, `Tet4`, `Hex8`).
    pub fn new(mesh: &Mesh, r_min: f64) -> Result<Self, String> {
        Self::with_cached_symbolic(mesh, r_min, None)
    }

    /// Assembles the Helmholtz PDE filter with an explicit active-node threshold `cholesky_max_nodes`
    /// above which SA-AMG-PCG (`crate::pde::amg`) replaces `faer` sparse Cholesky.
    pub fn new_with_cholesky_limit(
        mesh: &Mesh,
        r_min: f64,
        cholesky_max_nodes: usize,
    ) -> Result<Self, String> {
        Self::with_cached_symbolic_and_limit(mesh, r_min, None, cholesky_max_nodes)
    }

    /// Assembles and factors the Helmholtz PDE filter, optionally reusing a precomputed
    /// [`HelmholtzSymbolicCache`] from another filter on the exact same mesh topology (falls back
    /// cleanly to fresh symbolic analysis if the CSC sparsity pattern differs).
    pub fn with_cached_symbolic(
        mesh: &Mesh,
        r_min: f64,
        cached_sym: Option<&HelmholtzSymbolicCache>,
    ) -> Result<Self, String> {
        Self::with_cached_symbolic_and_limit(
            mesh,
            r_min,
            cached_sym,
            DEFAULT_HELMHOLTZ_CHOLESKY_MAX_NODES,
        )
    }

    /// Assembles the Helmholtz PDE filter with optional symbolic cache reuse and explicit
    /// Cholesky-to-AMG-PCG node cutoff.
    pub fn with_cached_symbolic_and_limit(
        mesh: &Mesh,
        r_min: f64,
        cached_sym: Option<&HelmholtzSymbolicCache>,
        cholesky_max_nodes: usize,
    ) -> Result<Self, String> {
        if !r_min.is_finite() || r_min < 0.0 {
            return Err(format!("r_min must be finite and >= 0, got {r_min}"));
        }
        let (lin, n_active, elem_active_nodes, _) = compact_active_corner_nodes(mesh)
            .map_err(|e| format!("UnstructuredHelmholtzFilter: {e}"))?;
        let nc = lin.n_corners();
        let ne = mesh.elems.len();

        let r_pde = r_min / (2.0 * 3.0_f64.sqrt());
        let r2 = r_pde * r_pde;
        let use_amg = n_active > cholesky_max_nodes;
        let mut f_trips = if use_amg { Vec::new() } else { Vec::with_capacity(ne * nc * nc) };
        let mut u_trips = if use_amg { Vec::with_capacity(ne * nc * nc) } else { Vec::new() };
        let mut t_e2n = vec![0.0; ne * 8];
        let mut t_n2e = vec![0.0; ne * 8];
        let mut pts = [[0.0_f64; 3]; 8];

        for (ei, elem) in mesh.elems.iter().enumerate() {
            for a in 0..nc {
                pts[a] = mesh.nodes[elem[a] as usize];
            }
            let ns = &elem_active_nodes[ei];
            let mut a_loc = [0.0_f64; 64];
            let mut w_loc = [0.0_f64; 8];

            let vol = match lin {
                ElemShape::Tri3 => tri3_helmholtz(&pts, r2, 1.0, &mut a_loc, &mut w_loc)?,
                ElemShape::Quad4 => quad4_helmholtz(&pts, r2, 1.0, &mut a_loc, &mut w_loc)?,
                ElemShape::Tet4 => tet4_helmholtz(&pts, r2, 1.0, &mut a_loc, &mut w_loc)?,
                ElemShape::Hex8 => {
                    let (w_arr, v, k_arr) = hex8_quadrature(&pts, r2, 1.0)?;
                    w_loc = w_arr;
                    a_loc = k_arr;
                    v
                }
                _ => unreachable!(),
            };

            let inv_vol = 1.0 / vol;
            for a in 0..nc {
                t_e2n[ei * 8 + a] = w_loc[a];
                t_n2e[ei * 8 + a] = w_loc[a] * inv_vol;
                for b in 0..nc {
                    let val = a_loc[a * nc + b];
                    if val != 0.0 {
                        if use_amg {
                            u_trips.push((ns[a], ns[b], val));
                        } else {
                            f_trips.push(Triplet::new(ns[a], ns[b], val));
                        }
                    }
                }
            }
        }

        let (sym_cache, solver) = if !use_amg {
            let mat = SparseColMat::<usize, f64>::try_new_from_triplets(n_active, n_active, &f_trips)
                .map_err(|e| format!("Helmholtz sparse matrix assembly failed: {e:?}"))?;
            let sym_ref = mat.symbolic();
            let sym_cache = match cached_sym {
                Some(c)
                    if c.sym.is_some()
                        && c.col_ptr.as_slice() == sym_ref.col_ptr()
                        && c.row_idx.as_slice() == sym_ref.row_idx() =>
                {
                    c.clone()
                }
                _ => {
                    let sym = SymbolicLlt::try_new(sym_ref, Side::Lower)
                        .map_err(|e| format!("Helmholtz symbolic Cholesky failed: {e:?}"))?;
                    HelmholtzSymbolicCache {
                        col_ptr: sym_ref.col_ptr().to_vec(),
                        row_idx: sym_ref.row_idx().to_vec(),
                        sym: Some(sym),
                    }
                }
            };
            let llt = Llt::try_new_with_symbolic(
                sym_cache.sym.as_ref().unwrap().clone(),
                mat.as_ref(),
                Side::Lower,
            )
            .map_err(|e| format!("Helmholtz numeric Cholesky failed: {e:?}"))?;
            (sym_cache, HelmholtzLinearSolver::Cholesky(llt))
        } else {
            let csr = CsrMatrix::<f64>::from_triplets(n_active, n_active, &u_trips)?;
            let opts = SolverOptions {
                rtol: 1e-11,
                atol: 1e-14,
                max_iter: 5000,
                restart: 50,
                history: false,
            };
            let solver = match Amg::new(&csr, &AmgOptions::default()) {
                Ok(amg) => HelmholtzLinearSolver::AmgCg { csr, amg, opts },
                Err(_) => {
                    let pre = Jacobi::new(&csr)?;
                    HelmholtzLinearSolver::JacobiCg { csr, pre, opts }
                }
            };
            let sym_cache = HelmholtzSymbolicCache {
                col_ptr: Vec::new(),
                row_idx: Vec::new(),
                sym: None,
            };
            (sym_cache, solver)
        };

        Ok(Self {
            n_elems: ne,
            n_active_nodes: n_active,
            n_corners: nc,
            r_min,
            r_pde,
            elem_active_nodes,
            t_e2n,
            t_n2e,
            sym_cache,
            solver,
        })
    }

    /// Cached symbolic Cholesky ordering for reuse across radii on the same mesh.
    pub fn symbolic_cache(&self) -> &HelmholtzSymbolicCache {
        &self.sym_cache
    }

    /// Returns `"cholesky"`, `"amg+cg"`, or `"jacobi+cg"` indicating the active linear solver.
    pub fn solver_backend(&self) -> &'static str {
        match &self.solver {
            HelmholtzLinearSolver::Cholesky(_) => "cholesky",
            HelmholtzLinearSolver::AmgCg { .. } => "amg+cg",
            HelmholtzLinearSolver::JacobiCg { .. } => "jacobi+cg",
        }
    }

    pub fn n_elems(&self) -> usize {
        self.n_elems
    }

    pub fn n_nodes(&self) -> usize {
        self.n_active_nodes
    }

    pub fn r_min(&self) -> f64 {
        self.r_min
    }

    pub fn r_pde(&self) -> f64 {
        self.r_pde
    }

    /// Forward Helmholtz PDE filter $\tilde{\boldsymbol{\rho}} = \mathbf{T}_{n2e} \mathbf{A}^{-1} \mathbf{T}_{e2n} \boldsymbol{\rho}$.
    pub fn forward(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.n_elems, "UnstructuredHelmholtzFilter::forward length mismatch");
        self.apply_sandwich(x, &self.t_e2n, &self.t_n2e)
    }

    /// Exact transpose adjoint pullback $\mathbf{T}_{e2n}^T \mathbf{A}^{-1} \mathbf{T}_{n2e}^T (\partial J / \partial \tilde{\boldsymbol{\rho}})$.
    pub fn backward(&self, df_dxtilde: &[f64]) -> Vec<f64> {
        assert_eq!(
            df_dxtilde.len(),
            self.n_elems,
            "UnstructuredHelmholtzFilter::backward length mismatch"
        );
        self.apply_sandwich(df_dxtilde, &self.t_n2e, &self.t_e2n)
    }

    fn apply_sandwich(&self, x: &[f64], scatter_w: &[f64], gather_w: &[f64]) -> Vec<f64> {
        let mut rhs = vec![0.0; self.n_active_nodes];
        for e in 0..self.n_elems {
            let xe = x[e];
            let ns = &self.elem_active_nodes[e];
            let base = e * 8;
            for a in 0..self.n_corners {
                rhs[ns[a]] += scatter_w[base + a] * xe;
            }
        }
        let sol = match &self.solver {
            HelmholtzLinearSolver::Cholesky(llt) => {
                llt.solve_in_place(MatMut::from_column_major_slice_mut(
                    &mut rhs,
                    self.n_active_nodes,
                    1,
                ));
                rhs
            }
            HelmholtzLinearSolver::AmgCg { csr, amg, opts } => {
                let mut sol = vec![0.0; self.n_active_nodes];
                let _stats = cg(csr, &rhs, &mut sol, amg, opts);
                sol
            }
            HelmholtzLinearSolver::JacobiCg { csr, pre, opts } => {
                let mut sol = vec![0.0; self.n_active_nodes];
                let _stats = cg(csr, &rhs, &mut sol, pre, opts);
                sol
            }
        };
        let mut out = vec![0.0; self.n_elems];
        for e in 0..self.n_elems {
            let ns = &self.elem_active_nodes[e];
            let base = e * 8;
            let mut s = 0.0;
            for a in 0..self.n_corners {
                s += gather_w[base + a] * sol[ns[a]];
            }
            out[e] = s;
        }
        out
    }
}

/// Unified unstructured density filter interface wrapping cone and Helmholtz PDE filters.
#[derive(Debug)]
pub enum DensityFilter {
    Identity { n_elems: usize },
    Cone(ConeFilter),
    Helmholtz(UnstructuredHelmholtzFilter),
}

impl DensityFilter {
    pub fn cone_from_mesh(mesh: &Mesh, r_min: f64) -> Result<Self, String> {
        Ok(Self::Cone(ConeFilter::from_mesh(mesh, r_min)?))
    }

    pub fn helmholtz_from_mesh(mesh: &Mesh, r_min: f64) -> Result<Self, String> {
        Ok(Self::Helmholtz(UnstructuredHelmholtzFilter::new(mesh, r_min)?))
    }

    pub fn n_elems(&self) -> usize {
        match self {
            Self::Identity { n_elems } => *n_elems,
            Self::Cone(f) => f.n_elems(),
            Self::Helmholtz(f) => f.n_elems(),
        }
    }

    pub fn forward(&self, x: &[f64]) -> Vec<f64> {
        match self {
            Self::Identity { n_elems } => {
                assert_eq!(x.len(), *n_elems, "DensityFilter::forward length mismatch");
                x.to_vec()
            }
            Self::Cone(f) => f.forward(x),
            Self::Helmholtz(f) => f.forward(x),
        }
    }

    pub fn backward(&self, df_dxtilde: &[f64]) -> Vec<f64> {
        match self {
            Self::Identity { n_elems } => {
                assert_eq!(df_dxtilde.len(), *n_elems, "DensityFilter::backward length mismatch");
                df_dxtilde.to_vec()
            }
            Self::Cone(f) => f.backward(df_dxtilde),
            Self::Helmholtz(f) => f.backward(df_dxtilde),
        }
    }
}

// ---- Element geometry & Helmholtz local assembly kernels ----

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn invert_3x3(m: [[f64; 3]; 3]) -> Option<(f64, [[f64; 3]; 3])> {
    let [a, b, c] = m[0];
    let [d, e, f] = m[1];
    let [g, h, i] = m[2];
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if !det.is_finite() || det.abs() <= 1e-30 {
        return None;
    }
    let inv_d = 1.0 / det;
    let inv = [
        [(e * i - f * h) * inv_d, (c * h - b * i) * inv_d, (b * f - c * e) * inv_d],
        [(f * g - d * i) * inv_d, (a * i - c * g) * inv_d, (c * d - a * f) * inv_d],
        [(d * h - e * g) * inv_d, (b * g - a * h) * inv_d, (a * e - b * d) * inv_d],
    ];
    Some((det, inv))
}

fn local_2d_frame(v1: [f64; 3], v2: [f64; 3]) -> Option<([f64; 3], [f64; 3])> {
    let n = cross3(v1, v2);
    let n_len = norm3(n);
    let l1 = norm3(v1);
    if !(n_len > 1e-30 && l1 > 1e-30) {
        return None;
    }
    let t1 = [v1[0] / l1, v1[1] / l1, v1[2] / l1];
    let nh = [n[0] / n_len, n[1] / n_len, n[2] / n_len];
    let t2 = cross3(nh, t1);
    Some((t1, t2))
}

fn tri3_helmholtz(pts: &[[f64; 3]; 8], r2: f64, m_coeff: f64, a_loc: &mut [f64; 64], w_loc: &mut [f64; 8]) -> Result<f64, String> {
    let e1 = sub3(pts[1], pts[0]);
    let e2 = sub3(pts[2], pts[0]);
    let (t1, t2) = local_2d_frame(e1, e2).ok_or_else(|| "degenerate Tri3 element".to_string())?;
    let u1 = dot3(e1, t1);
    let v1 = dot3(e1, t2);
    let u2 = dot3(e2, t1);
    let v2 = dot3(e2, t2);
    let two_a = (u1 * v2 - u2 * v1).abs();
    if !(two_a > 0.0) {
        return Err("degenerate Tri3 element area".into());
    }
    let signed_2a = u1 * v2 - u2 * v1;
    let inv_2a = 1.0 / signed_2a;
    let grads = [
        [(v1 - v2) * inv_2a, (u2 - u1) * inv_2a],
        [v2 * inv_2a, -u2 * inv_2a],
        [-v1 * inv_2a, u1 * inv_2a],
    ];
    let area = 0.5 * two_a;
    for a in 0..3 {
        w_loc[a] = area / 3.0;
        for b in 0..3 {
            let k_ab = area * (grads[a][0] * grads[b][0] + grads[a][1] * grads[b][1]);
            let m_ab = (area / 12.0) * if a == b { 2.0 } else { 1.0 };
            a_loc[a * 3 + b] = r2 * k_ab + m_coeff * m_ab;
        }
    }
    Ok(area)
}

fn quad4_helmholtz(pts: &[[f64; 3]; 8], r2: f64, m_coeff: f64, a_loc: &mut [f64; 64], w_loc: &mut [f64; 8]) -> Result<f64, String> {
    let d1 = sub3(pts[2], pts[0]);
    let d2 = sub3(pts[3], pts[1]);
    let e01 = sub3(pts[1], pts[0]);
    let (t1, t2) = local_2d_frame(e01, d2)
        .or_else(|| local_2d_frame(d1, d2))
        .ok_or_else(|| "degenerate Quad4 element".to_string())?;
    let mut uv = [[0.0_f64; 2]; 4];
    for a in 0..4 {
        let dp = sub3(pts[a], pts[0]);
        uv[a] = [dot3(dp, t1), dot3(dp, t2)];
    }
    let gp = [-1.0 / 3.0_f64.sqrt(), 1.0 / 3.0_f64.sqrt()];
    let corners = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let mut total_area = 0.0;
    for &xi in &gp {
        for &eta in &gp {
            let mut n = [0.0_f64; 4];
            let mut dn_xi = [[0.0_f64; 2]; 4];
            let mut j = [[0.0_f64; 2]; 2];
            for (a, c) in corners.iter().enumerate() {
                n[a] = 0.25 * (1.0 + c[0] * xi) * (1.0 + c[1] * eta);
                dn_xi[a] = [0.25 * c[0] * (1.0 + c[1] * eta), 0.25 * c[1] * (1.0 + c[0] * xi)];
                for r in 0..2 {
                    for s in 0..2 {
                        j[r][s] += uv[a][r] * dn_xi[a][s];
                    }
                }
            }
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            let da = det.abs();
            if !(da > 1e-30 && da.is_finite()) {
                return Err("degenerate Quad4 Jacobian".into());
            }
            let inv_d = 1.0 / det;
            let ji = [[j[1][1] * inv_d, -j[0][1] * inv_d], [-j[1][0] * inv_d, j[0][0] * inv_d]];
            let mut grads = [[0.0_f64; 2]; 4];
            for a in 0..4 {
                grads[a] = [
                    ji[0][0] * dn_xi[a][0] + ji[1][0] * dn_xi[a][1],
                    ji[0][1] * dn_xi[a][0] + ji[1][1] * dn_xi[a][1],
                ];
            }
            total_area += da;
            for a in 0..4 {
                w_loc[a] += n[a] * da;
                for b in 0..4 {
                    let k_ab = grads[a][0] * grads[b][0] + grads[a][1] * grads[b][1];
                    a_loc[a * 4 + b] += (r2 * k_ab + m_coeff * n[a] * n[b]) * da;
                }
            }
        }
    }
    Ok(total_area)
}

fn tet4_helmholtz(pts: &[[f64; 3]; 8], r2: f64, m_coeff: f64, a_loc: &mut [f64; 64], w_loc: &mut [f64; 8]) -> Result<f64, String> {
    let e1 = sub3(pts[1], pts[0]);
    let e2 = sub3(pts[2], pts[0]);
    let e3 = sub3(pts[3], pts[0]);
    let j = [
        [e1[0], e2[0], e3[0]],
        [e1[1], e2[1], e3[1]],
        [e1[2], e2[2], e3[2]],
    ];
    let (det, ji) = invert_3x3(j).ok_or_else(|| "degenerate Tet4 element".to_string())?;
    let vol = det.abs() / 6.0;
    let g1 = ji[0];
    let g2 = ji[1];
    let g3 = ji[2];
    let g0 = [-(g1[0] + g2[0] + g3[0]), -(g1[1] + g2[1] + g3[1]), -(g1[2] + g2[2] + g3[2])];
    let grads = [g0, g1, g2, g3];
    for a in 0..4 {
        w_loc[a] = 0.25 * vol;
        for b in 0..4 {
            let k_ab = vol * dot3(grads[a], grads[b]);
            let m_ab = (vol / 20.0) * if a == b { 2.0 } else { 1.0 };
            a_loc[a * 4 + b] = r2 * k_ab + m_coeff * m_ab;
        }
    }
    Ok(vol)
}

fn hex8_quadrature(pts: &[[f64; 3]; 8], r2: f64, m_coeff: f64) -> Result<([f64; 8], f64, [f64; 64]), String> {
    const CORNERS: [[f64; 3]; 8] = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let gp = [-1.0 / 3.0_f64.sqrt(), 1.0 / 3.0_f64.sqrt()];
    let mut w_loc = [0.0_f64; 8];
    let mut a_loc = [0.0_f64; 64];
    let mut vol = 0.0_f64;

    for &xi in &gp {
        for &eta in &gp {
            for &zeta in &gp {
                let mut n = [0.0_f64; 8];
                let mut dn_xi = [[0.0_f64; 3]; 8];
                let mut j = [[0.0_f64; 3]; 3];
                for (a, c) in CORNERS.iter().enumerate() {
                    let sx = 1.0 + c[0] * xi;
                    let sy = 1.0 + c[1] * eta;
                    let sz = 1.0 + c[2] * zeta;
                    n[a] = 0.125 * sx * sy * sz;
                    dn_xi[a] = [
                        0.125 * c[0] * sy * sz,
                        0.125 * c[1] * sx * sz,
                        0.125 * c[2] * sx * sy,
                    ];
                    for r in 0..3 {
                        for s in 0..3 {
                            j[r][s] += pts[a][r] * dn_xi[a][s];
                        }
                    }
                }
                let (det, ji) = invert_3x3(j).ok_or_else(|| "degenerate Hex8 Jacobian".to_string())?;
                let dv = det.abs();
                vol += dv;
                let mut grads = [[0.0_f64; 3]; 8];
                for a in 0..8 {
                    for i in 0..3 {
                        grads[a][i] = ji[0][i] * dn_xi[a][0] + ji[1][i] * dn_xi[a][1] + ji[2][i] * dn_xi[a][2];
                    }
                }
                for a in 0..8 {
                    w_loc[a] += n[a] * dv;
                    for b in 0..8 {
                        let k_ab = dot3(grads[a], grads[b]);
                        a_loc[a * 8 + b] += (r2 * k_ab + m_coeff * n[a] * n[b]) * dv;
                    }
                }
            }
        }
    }
    Ok((w_loc, vol, a_loc))
}

// ============================================================================
// 3. Smoothed Heaviside Projection, Beta Continuation & 3-Field Robust Triplet
// ============================================================================

/// Smoothed $\tanh$ Heaviside projection (Wang, Lazarov & Sigmund 2011):
/// $$\bar{\rho}_e = \frac{\tanh(\beta\eta) + \tanh(\beta(\tilde{\rho}_e - \eta))}{\tanh(\beta\eta) + \tanh(\beta(1-\eta))}.$$
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeavisideProjection {
    pub beta: f64,
    pub eta: f64,
    t0: f64,
    inv_den: f64,
}

impl HeavisideProjection {
    fn from_raw(beta: f64, eta: f64) -> Self {
        let (t0, inv_den) = if beta <= 1e-8 {
            (0.0, 0.0)
        } else {
            let t0 = (beta * eta).tanh();
            let den = t0 + (beta * (1.0 - eta)).tanh();
            let inv_den = if den > 1e-30 { 1.0 / den } else { 0.0 };
            (t0, inv_den)
        };
        Self { beta, eta, t0, inv_den }
    }

    pub fn new(beta: f64, eta: f64) -> Result<Self, String> {
        if !(beta >= 0.0 && beta.is_finite()) {
            return Err(format!("Heaviside beta must be finite and >= 0, got {beta}"));
        }
        if !(0.0..=1.0).contains(&eta) {
            return Err(format!("Heaviside threshold eta must lie in [0, 1], got {eta}"));
        }
        Ok(Self::from_raw(beta, eta))
    }

    /// Evaluates $(\bar{\rho}, d\bar{\rho}/d\tilde{\rho})$ at scalar filtered density `x_tilde`.
    #[inline]
    pub fn eval_scalar(&self, x_tilde: f64) -> (f64, f64) {
        if self.inv_den == 0.0 {
            return (x_tilde, 1.0);
        }
        let u = self.beta * (x_tilde - self.eta);
        let rho_bar = (self.t0 + u.tanh()) * self.inv_den;
        let c = u.cosh();
        let sech2 = if c.is_finite() { 1.0 / (c * c) } else { 0.0 };
        let deriv = (self.beta * sech2) * self.inv_den;
        (rho_bar, deriv)
    }

    pub fn forward(&self, x_tilde: &[f64]) -> Vec<f64> {
        x_tilde.iter().map(|&v| self.eval_scalar(v).0).collect()
    }

    pub fn forward_with_grad(&self, x_tilde: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut vals = Vec::with_capacity(x_tilde.len());
        let mut grads = Vec::with_capacity(x_tilde.len());
        for &v in x_tilde {
            let (r, dr) = self.eval_scalar(v);
            vals.push(r);
            grads.push(dr);
        }
        (vals, grads)
    }

    /// Chain-rule pullback $\partial J / \partial \tilde{\rho}_e = (\partial J / \partial \bar{\rho}_e)(d\bar{\rho}_e / d\tilde{\rho}_e)$.
    pub fn backward(&self, x_tilde: &[f64], df_drho_bar: &[f64]) -> Vec<f64> {
        assert_eq!(x_tilde.len(), df_drho_bar.len(), "HeavisideProjection::backward length mismatch");
        x_tilde
            .iter()
            .zip(df_drho_bar)
            .map(|(&xt, &g)| g * self.eval_scalar(xt).1)
            .collect()
    }
}

/// Geometric $\beta$-continuation schedule ($\beta: 1 \to 2 \to 4 \to 8 \to 16 \to 32$ every $K$
/// iterations).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BetaSchedule {
    pub beta_init: f64,
    pub beta_max: f64,
    pub factor: f64,
    pub step_iters: usize,
    pub start_iter: usize,
}

impl Default for BetaSchedule {
    fn default() -> Self {
        Self {
            beta_init: 1.0,
            beta_max: 32.0,
            factor: 2.0,
            step_iters: 40,
            start_iter: 0,
        }
    }
}

impl BetaSchedule {
    pub fn beta_at(&self, iter: usize) -> f64 {
        if iter < self.start_iter || self.step_iters == 0 {
            return self.beta_init.min(self.beta_max);
        }
        let steps = (iter - self.start_iter) / self.step_iters;
        (self.beta_init * self.factor.powi(steps as i32)).min(self.beta_max)
    }

    pub fn is_update_iter(&self, iter: usize) -> bool {
        if iter <= self.start_iter || self.step_iters == 0 {
            return false;
        }
        (iter - self.start_iter).is_multiple_of(self.step_iters) && self.beta_at(iter) > self.beta_at(iter - 1)
    }
}

/// Three-field eroded / intermediate / dilated robust projection triplet
/// (Wang, Lazarov & Sigmund 2011; default thresholds $\eta_e = 0.75, \eta_i = 0.50, \eta_d = 0.25$).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RobustTriplet {
    pub eta_eroded: f64,
    pub eta_inter: f64,
    pub eta_dilated: f64,
}

impl Default for RobustTriplet {
    fn default() -> Self {
        Self {
            eta_eroded: 0.75,
            eta_inter: 0.50,
            eta_dilated: 0.25,
        }
    }
}

impl RobustTriplet {
    pub fn new(eta_eroded: f64, eta_inter: f64, eta_dilated: f64) -> Result<Self, String> {
        if !(0.0..=1.0).contains(&eta_eroded)
            || !(0.0..=1.0).contains(&eta_inter)
            || !(0.0..=1.0).contains(&eta_dilated)
        {
            return Err("RobustTriplet thresholds must lie in [0, 1]".into());
        }
        if eta_eroded < eta_inter || eta_inter < eta_dilated {
            return Err("RobustTriplet requires eta_eroded >= eta_inter >= eta_dilated".into());
        }
        Ok(Self {
            eta_eroded,
            eta_inter,
            eta_dilated,
        })
    }

    pub fn projections(&self, beta: f64) -> [HeavisideProjection; 3] {
        [
            HeavisideProjection::from_raw(beta, self.eta_eroded),
            HeavisideProjection::from_raw(beta, self.eta_inter),
            HeavisideProjection::from_raw(beta, self.eta_dilated),
        ]
    }

    /// Evaluates `(eroded, intermediate, dilated)` projected density vectors at sharpness `beta`.
    pub fn forward(&self, beta: f64, x_tilde: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let [pe, pi, pd] = self.projections(beta);
        (pe.forward(x_tilde), pi.forward(x_tilde), pd.forward(x_tilde))
    }

    /// Accumulates chain-rule sensitivities from all three fields back into `df / dx_tilde`.
    pub fn backward(
        &self,
        beta: f64,
        x_tilde: &[f64],
        df_eroded: &[f64],
        df_inter: &[f64],
        df_dilated: &[f64],
    ) -> Vec<f64> {
        let n = x_tilde.len();
        assert_eq!(df_eroded.len(), n);
        assert_eq!(df_inter.len(), n);
        assert_eq!(df_dilated.len(), n);
        let [pe, pi, pd] = self.projections(beta);
        (0..n)
            .map(|k| {
                let xt = x_tilde[k];
                df_eroded[k] * pe.eval_scalar(xt).1
                    + df_inter[k] * pi.eval_scalar(xt).1
                    + df_dilated[k] * pd.eval_scalar(xt).1
            })
            .collect()
    }
}

// ============================================================================
// 4. Manufacturing Filters (Langelaar AM Overhang & Draw-Direction Filters)
// ============================================================================

/// Cardinal build or mold-pull axis for structured 2D/3D manufacturing filters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildDirection {
    PosX,
    NegX,
    PosY,
    NegY,
    PosZ,
    NegZ,
}

#[derive(Clone, Copy, Debug)]
struct StructuredGridLayout {
    nx: usize,
    ny: usize,
    nz: usize,
    dim: usize,
    dir: BuildDirection,
}

impl StructuredGridLayout {
    fn new_2d(nx: usize, ny: usize, dir: BuildDirection) -> Result<Self, String> {
        if nx == 0 || ny == 0 {
            return Err("2D grid dimensions must be > 0".into());
        }
        if matches!(dir, BuildDirection::PosZ | BuildDirection::NegZ) {
            return Err("PosZ / NegZ build directions require a 3D grid".into());
        }
        Ok(Self { nx, ny, nz: 1, dim: 2, dir })
    }

    fn new_3d(nx: usize, ny: usize, nz: usize, dir: BuildDirection) -> Result<Self, String> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err("3D grid dimensions must be > 0".into());
        }
        Ok(Self { nx, ny, nz, dim: 3, dir })
    }

    fn n_elems(&self) -> usize {
        if self.dim == 2 { self.nx * self.ny } else { self.nx * self.ny * self.nz }
    }

    /// Returns `(n_layers, nu, nv)` where `layer` advances along `dir`.
    fn layer_dims(&self) -> (usize, usize, usize) {
        if self.dim == 2 {
            match self.dir {
                BuildDirection::PosY | BuildDirection::NegY => (self.ny, self.nx, 1),
                BuildDirection::PosX | BuildDirection::NegX => (self.nx, self.ny, 1),
                _ => unreachable!(),
            }
        } else {
            match self.dir {
                BuildDirection::PosZ | BuildDirection::NegZ => (self.nz, self.nx, self.ny),
                BuildDirection::PosY | BuildDirection::NegY => (self.ny, self.nx, self.nz),
                BuildDirection::PosX | BuildDirection::NegX => (self.nx, self.ny, self.nz),
            }
        }
    }

    /// Maps `(layer, u, v)` to element linear index matching `TopOptProblem::elem_idx_2d/3d`.
    #[inline]
    fn elem_at(&self, layer: usize, u: usize, v: usize) -> usize {
        if self.dim == 2 {
            let (ix, iy) = match self.dir {
                BuildDirection::PosY => (u, layer),
                BuildDirection::NegY => (u, self.ny - 1 - layer),
                BuildDirection::PosX => (layer, u),
                BuildDirection::NegX => (self.nx - 1 - layer, u),
                _ => unreachable!(),
            };
            ix * self.ny + iy
        } else {
            let (ix, iy, iz) = match self.dir {
                BuildDirection::PosZ => (u, v, layer),
                BuildDirection::NegZ => (u, v, self.nz - 1 - layer),
                BuildDirection::PosY => (u, layer, v),
                BuildDirection::NegY => (u, self.ny - 1 - layer, v),
                BuildDirection::PosX => (layer, u, v),
                BuildDirection::NegX => (self.nx - 1 - layer, u, v),
            };
            (ix * self.ny + iy) * self.nz + iz
        }
    }
}

#[inline]
fn smooth_min(a: f64, b: f64, eps: f64) -> (f64, f64, f64) {
    let d = a - b;
    let rad = (d * d + eps).sqrt();
    let val = 0.5 * (a + b - rad + eps.sqrt());
    let da = 0.5 * (1.0 - d / rad);
    let db = 0.5 * (1.0 + d / rad);
    (val, da, db)
}

#[inline]
fn smooth_max(a: f64, b: f64, eps: f64) -> (f64, f64, f64) {
    let d = a - b;
    let rad = (d * d + eps).sqrt();
    let val = 0.5 * (a + b + rad - eps.sqrt());
    let da = 0.5 * (1.0 + d / rad);
    let db = 0.5 * (1.0 - d / rad);
    (val, da, db)
}

/// Cached forward-pass Jacobian data for [`LangelaarAmFilter::backward_with_state`].
#[derive(Clone, Debug)]
pub struct LangelaarState {
    n_elems: usize,
    da_rho: Vec<f64>,
    db_smax: Vec<f64>,
    dsmax_dxi: Vec<[f64; 5]>,
}

/// Langelaar (2016, 2017) smooth additive manufacturing $45^\circ$ overhang filter on structured 2D
/// `(nx, ny)` and 3D `(nx, ny, nz)` grids along any cardinal build axis.
///
/// Uses the shifted $P$-norm smooth maximum ($P = 40, \xi_0 = 0.5, Q = P + \ln n_s / \ln \xi_0$)
/// over the lower-layer support stencil (3 neighbors in 2D, 5 in 3D) combined with the smooth
/// minimum $s_{\min}(\rho_e, s_{\max})$ ($\varepsilon = 10^{-4}$), and computes exact reverse-mode
/// layer-by-layer sensitivities.
#[derive(Clone, Copy, Debug)]
pub struct LangelaarAmFilter {
    grid: StructuredGridLayout,
    pub p: f64,
    pub eps: f64,
    pub xi_0: f64,
    q_exp: f64,
}

impl LangelaarAmFilter {
    #[inline]
    fn compute_q_exp(dim: usize, p: f64, xi_0: f64) -> f64 {
        let ns: f64 = if dim == 2 { 3.0 } else { 5.0 };
        p + ns.ln() / xi_0.ln()
    }

    /// Creates a 2D Langelaar AM filter (3-neighbor support stencil; default `P = 40, eps = 1e-4, xi_0 = 0.5`).
    pub fn new_2d(nx: usize, ny: usize, dir: BuildDirection) -> Result<Self, String> {
        let grid = StructuredGridLayout::new_2d(nx, ny, dir)?;
        let (p, eps, xi_0) = (40.0, 1e-4, 0.5);
        let q_exp = Self::compute_q_exp(grid.dim, p, xi_0);
        Ok(Self { grid, p, eps, xi_0, q_exp })
    }

    /// Creates a 3D Langelaar AM filter (5-neighbor cross stencil; default `P = 40, eps = 1e-4, xi_0 = 0.5`).
    pub fn new_3d(nx: usize, ny: usize, nz: usize, dir: BuildDirection) -> Result<Self, String> {
        let grid = StructuredGridLayout::new_3d(nx, ny, nz, dir)?;
        let (p, eps, xi_0) = (40.0, 1e-4, 0.5);
        let q_exp = Self::compute_q_exp(grid.dim, p, xi_0);
        Ok(Self { grid, p, eps, xi_0, q_exp })
    }

    /// Sets custom smoothing parameters `(p, eps, xi_0)`.
    pub fn with_params(mut self, p: f64, eps: f64, xi_0: f64) -> Result<Self, String> {
        if !(p.is_finite()
            && eps.is_finite()
            && xi_0.is_finite()
            && p > 1.0
            && eps > 0.0
            && xi_0 > 0.0
            && xi_0 < 1.0)
        {
            return Err("LangelaarAmFilter requires finite p > 1, eps > 0, and 0 < xi_0 < 1".into());
        }
        let q = Self::compute_q_exp(self.grid.dim, p, xi_0);
        if !(q > 0.0 && q.is_finite()) {
            return Err(format!(
                "LangelaarAmFilter requires q_exp = p + ln(n_s)/ln(xi_0) > 0 (got {q})"
            ));
        }
        self.p = p;
        self.eps = eps;
        self.xi_0 = xi_0;
        self.q_exp = q;
        Ok(self)
    }

    pub fn n_elems(&self) -> usize {
        self.grid.n_elems()
    }

    #[inline]
    fn eval_smax_val(&self, nbrs: &[f64; 5], ns: usize) -> f64 {
        let q = self.q_exp;
        let mut shifted = [0.0_f64; 5];
        let mut m = 0.0_f64;
        for k in 0..ns {
            let v = nbrs[k].max(0.0) + self.xi_0;
            shifted[k] = v;
            m = m.max(v);
        }
        let mut sum = 0.0_f64;
        for k in 0..ns {
            sum += (shifted[k] / m).powf(self.p);
        }
        m.powf(self.p / q) * sum.powf(1.0 / q) - self.xi_0
    }

    /// Evaluates shifted $P$-norm smooth maximum and returns `(s_max, d_smax / d_nbr[..ns])`.
    fn eval_smax(&self, nbrs: &[f64; 5], ns: usize) -> (f64, [f64; 5]) {
        let q = self.q_exp;
        let mut shifted = [0.0_f64; 5];
        let mut m = 0.0_f64;
        for k in 0..ns {
            let v = nbrs[k].max(0.0) + self.xi_0;
            shifted[k] = v;
            m = m.max(v);
        }
        let mut sum = 0.0_f64;
        let mut ratios = [0.0_f64; 5];
        for k in 0..ns {
            let r = shifted[k] / m;
            ratios[k] = r;
            sum += r.powf(self.p);
        }
        let smax = m.powf(self.p / q) * sum.powf(1.0 / q) - self.xi_0;
        let pref = (self.p / q) * m.powf(self.p / q - 1.0) * sum.powf(1.0 / q - 1.0);
        let mut grads = [0.0_f64; 5];
        for k in 0..ns {
            grads[k] = pref * ratios[k].powf(self.p - 1.0);
        }
        (smax, grads)
    }

    /// Forward layer-by-layer printable density projection $\boldsymbol{\xi}(\boldsymbol{\rho})$.
    pub fn forward(&self, rho: &[f64]) -> Vec<f64> {
        let n = self.n_elems();
        assert_eq!(rho.len(), n, "LangelaarAmFilter::forward length mismatch");
        let (nl, nu, nv) = self.grid.layer_dims();
        let ns = if self.grid.dim == 2 { 3 } else { 5 };
        const OFFSETS_2D: [(isize, isize); 5] = [(-1, 0), (0, 0), (1, 0), (0, 0), (0, 0)];
        const OFFSETS_3D: [(isize, isize); 5] = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)];
        let offsets = if self.grid.dim == 2 { &OFFSETS_2D } else { &OFFSETS_3D };

        let mut xi = vec![0.0; n];
        for u in 0..nu {
            for v in 0..nv {
                let e = self.grid.elem_at(0, u, v);
                xi[e] = rho[e];
            }
        }
        for l in 1..nl {
            for u in 0..nu {
                for v in 0..nv {
                    let mut nbrs = [0.0_f64; 5];
                    for k in 0..ns {
                        let uu = u as isize + offsets[k].0;
                        let vv = v as isize + offsets[k].1;
                        if uu >= 0 && uu < nu as isize && vv >= 0 && vv < nv as isize {
                            nbrs[k] = xi[self.grid.elem_at(l - 1, uu as usize, vv as usize)];
                        }
                    }
                    let smax = self.eval_smax_val(&nbrs, ns);
                    let e = self.grid.elem_at(l, u, v);
                    let (val, _, _) = smooth_min(rho[e], smax, self.eps);
                    xi[e] = val;
                }
            }
        }
        xi
    }

    /// Forward printable density projection returning both $\boldsymbol{\xi}$ and cached local
    /// derivatives for [`Self::backward_with_state`].
    pub fn forward_with_state(&self, rho: &[f64]) -> (Vec<f64>, LangelaarState) {
        let n = self.n_elems();
        assert_eq!(rho.len(), n, "LangelaarAmFilter::forward_with_state length mismatch");
        let (nl, nu, nv) = self.grid.layer_dims();
        let ns = if self.grid.dim == 2 { 3 } else { 5 };
        const OFFSETS_2D: [(isize, isize); 5] = [(-1, 0), (0, 0), (1, 0), (0, 0), (0, 0)];
        const OFFSETS_3D: [(isize, isize); 5] = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)];
        let offsets = if self.grid.dim == 2 { &OFFSETS_2D } else { &OFFSETS_3D };

        let mut xi = vec![0.0; n];
        let mut da_rho = vec![0.0; n];
        let mut db_smax = vec![0.0; n];
        let mut dsmax_dxi = vec![[0.0_f64; 5]; n];

        for u in 0..nu {
            for v in 0..nv {
                let e = self.grid.elem_at(0, u, v);
                xi[e] = rho[e];
            }
        }
        for l in 1..nl {
            for u in 0..nu {
                for v in 0..nv {
                    let mut nbrs = [0.0_f64; 5];
                    for k in 0..ns {
                        let uu = u as isize + offsets[k].0;
                        let vv = v as isize + offsets[k].1;
                        if uu >= 0 && uu < nu as isize && vv >= 0 && vv < nv as isize {
                            nbrs[k] = xi[self.grid.elem_at(l - 1, uu as usize, vv as usize)];
                        }
                    }
                    let (smax, grads) = self.eval_smax(&nbrs, ns);
                    let e = self.grid.elem_at(l, u, v);
                    let (val, da, db) = smooth_min(rho[e], smax, self.eps);
                    xi[e] = val;
                    da_rho[e] = da;
                    db_smax[e] = db;
                    dsmax_dxi[e] = grads;
                }
            }
        }

        (
            xi,
            LangelaarState {
                n_elems: n,
                da_rho,
                db_smax,
                dsmax_dxi,
            },
        )
    }

    /// Reverse-mode layer-by-layer adjoint sweep reusing [`LangelaarState`] from
    /// [`Self::forward_with_state`].
    pub fn backward_with_state(&self, state: &LangelaarState, df_dxi: &[f64]) -> Vec<f64> {
        let n = self.n_elems();
        assert_eq!(state.n_elems, n, "LangelaarAmFilter::backward_with_state state mismatch");
        assert_eq!(df_dxi.len(), n, "LangelaarAmFilter::backward_with_state df_dxi length mismatch");
        let (nl, nu, nv) = self.grid.layer_dims();
        let ns = if self.grid.dim == 2 { 3 } else { 5 };
        const OFFSETS_2D: [(isize, isize); 5] = [(-1, 0), (0, 0), (1, 0), (0, 0), (0, 0)];
        const OFFSETS_3D: [(isize, isize); 5] = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)];
        let offsets = if self.grid.dim == 2 { &OFFSETS_2D } else { &OFFSETS_3D };

        let mut lam = df_dxi.to_vec();
        let mut df_drho = vec![0.0; n];
        for l in (1..nl).rev() {
            for u in 0..nu {
                for v in 0..nv {
                    let e = self.grid.elem_at(l, u, v);
                    let le = lam[e];
                    df_drho[e] = le * state.da_rho[e];
                    let dm = le * state.db_smax[e];
                    let grads = &state.dsmax_dxi[e];
                    for k in 0..ns {
                        let uu = u as isize + offsets[k].0;
                        let vv = v as isize + offsets[k].1;
                        if uu >= 0 && uu < nu as isize && vv >= 0 && vv < nv as isize {
                            let ne_idx = self.grid.elem_at(l - 1, uu as usize, vv as usize);
                            lam[ne_idx] += dm * grads[k];
                        }
                    }
                }
            }
        }
        for u in 0..nu {
            for v in 0..nv {
                let e = self.grid.elem_at(0, u, v);
                df_drho[e] = lam[e];
            }
        }
        df_drho
    }

    /// Exact reverse-mode layer-by-layer adjoint sweep $\partial J / \partial \boldsymbol{\rho} = (\partial \boldsymbol{\xi}/\partial \boldsymbol{\rho})^T (\partial J / \partial \boldsymbol{\xi})$.
    pub fn backward(&self, rho: &[f64], df_dxi: &[f64]) -> Vec<f64> {
        let n = self.n_elems();
        assert_eq!(rho.len(), n, "LangelaarAmFilter::backward rho length mismatch");
        assert_eq!(df_dxi.len(), n, "LangelaarAmFilter::backward df_dxi length mismatch");
        let (_, state) = self.forward_with_state(rho);
        self.backward_with_state(&state, df_dxi)
    }
}

/// Draw-direction mode for extrusion or single/split-mold casting projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawMode {
    /// Uniform profile along the pull axis (column arithmetic mean).
    Extrusion,
    /// Single-sided mold / milling draw along `dir` (fills undercuts toward mold base `layer = 0`).
    CastingSingle,
    /// Two-piece split mold parting at `parting_layer` (`0..=n_layers`). Layers `< parting_layer`
    /// pull opposite `dir`; layers `>= parting_layer` pull along `dir`.
    CastingSplit { parting_layer: usize },
}

/// Extrusion and single-sided / split-mold casting draw-direction filter with exact adjoint.
#[derive(Clone, Copy, Debug)]
pub struct DrawDirectionFilter {
    grid: StructuredGridLayout,
    pub mode: DrawMode,
    pub eps: f64,
}

impl DrawDirectionFilter {
    pub fn new_2d(nx: usize, ny: usize, dir: BuildDirection, mode: DrawMode) -> Result<Self, String> {
        let grid = StructuredGridLayout::new_2d(nx, ny, dir)?;
        Self::validate_mode(grid.layer_dims().0, mode)?;
        Ok(Self { grid, mode, eps: 1e-8 })
    }

    pub fn new_3d(nx: usize, ny: usize, nz: usize, dir: BuildDirection, mode: DrawMode) -> Result<Self, String> {
        let grid = StructuredGridLayout::new_3d(nx, ny, nz, dir)?;
        Self::validate_mode(grid.layer_dims().0, mode)?;
        Ok(Self { grid, mode, eps: 1e-8 })
    }

    pub fn with_eps(mut self, eps: f64) -> Result<Self, String> {
        if !(eps > 0.0 && eps.is_finite()) {
            return Err("DrawDirectionFilter eps must be positive and finite".into());
        }
        self.eps = eps;
        Ok(self)
    }

    fn validate_mode(n_layers: usize, mode: DrawMode) -> Result<(), String> {
        if let DrawMode::CastingSplit { parting_layer } = mode
            && parting_layer > n_layers
        {
            return Err(format!("parting_layer {parting_layer} exceeds column length {n_layers}"));
        }
        Ok(())
    }

    pub fn n_elems(&self) -> usize {
        self.grid.n_elems()
    }

    pub fn forward(&self, rho: &[f64]) -> Vec<f64> {
        let n = self.n_elems();
        assert_eq!(rho.len(), n, "DrawDirectionFilter::forward length mismatch");
        let (nl, nu, nv) = self.grid.layer_dims();
        let mut xi = vec![0.0; n];

        for u in 0..nu {
            for v in 0..nv {
                match self.mode {
                    DrawMode::Extrusion => {
                        let mean: f64 = (0..nl).map(|l| rho[self.grid.elem_at(l, u, v)]).sum::<f64>() / nl as f64;
                        for l in 0..nl {
                            xi[self.grid.elem_at(l, u, v)] = mean;
                        }
                    }
                    DrawMode::CastingSingle => {
                        Self::cast_forward_sweep(&self.grid, u, v, 0, nl, true, self.eps, rho, &mut xi);
                    }
                    DrawMode::CastingSplit { parting_layer } => {
                        if parting_layer > 0 {
                            Self::cast_forward_sweep(&self.grid, u, v, 0, parting_layer, false, self.eps, rho, &mut xi);
                        }
                        if parting_layer < nl {
                            Self::cast_forward_sweep(&self.grid, u, v, parting_layer, nl, true, self.eps, rho, &mut xi);
                        }
                    }
                }
            }
        }
        xi
    }

    pub fn backward(&self, rho: &[f64], df_dxi: &[f64]) -> Vec<f64> {
        let n = self.n_elems();
        assert_eq!(rho.len(), n, "DrawDirectionFilter::backward rho length mismatch");
        assert_eq!(df_dxi.len(), n, "DrawDirectionFilter::backward df_dxi length mismatch");
        let (nl, nu, nv) = self.grid.layer_dims();
        let xi = self.forward(rho);
        let mut out = vec![0.0; n];

        for u in 0..nu {
            for v in 0..nv {
                match self.mode {
                    DrawMode::Extrusion => {
                        let mean_g: f64 =
                            (0..nl).map(|l| df_dxi[self.grid.elem_at(l, u, v)]).sum::<f64>() / nl as f64;
                        for l in 0..nl {
                            out[self.grid.elem_at(l, u, v)] = mean_g;
                        }
                    }
                    DrawMode::CastingSingle => {
                        Self::cast_backward_sweep(
                            &self.grid,
                            u,
                            v,
                            0,
                            nl,
                            true,
                            self.eps,
                            rho,
                            &xi,
                            df_dxi,
                            &mut out,
                        );
                    }
                    DrawMode::CastingSplit { parting_layer } => {
                        if parting_layer > 0 {
                            Self::cast_backward_sweep(
                                &self.grid,
                                u,
                                v,
                                0,
                                parting_layer,
                                false,
                                self.eps,
                                rho,
                                &xi,
                                df_dxi,
                                &mut out,
                            );
                        }
                        if parting_layer < nl {
                            Self::cast_backward_sweep(
                                &self.grid,
                                u,
                                v,
                                parting_layer,
                                nl,
                                true,
                                self.eps,
                                rho,
                                &xi,
                                df_dxi,
                                &mut out,
                            );
                        }
                    }
                }
            }
        }
        out
    }

    fn cast_forward_sweep(
        grid: &StructuredGridLayout,
        u: usize,
        v: usize,
        lo: usize,
        hi: usize,
        pull_pos: bool,
        eps: f64,
        rho: &[f64],
        xi: &mut [f64],
    ) {
        if lo >= hi {
            return;
        }
        if pull_pos {
            let e_top = grid.elem_at(hi - 1, u, v);
            xi[e_top] = rho[e_top];
            for l in (lo..hi - 1).rev() {
                let e = grid.elem_at(l, u, v);
                let e_next = grid.elem_at(l + 1, u, v);
                xi[e] = smooth_max(rho[e], xi[e_next], eps).0;
            }
        } else {
            let e_bot = grid.elem_at(lo, u, v);
            xi[e_bot] = rho[e_bot];
            for l in (lo + 1)..hi {
                let e = grid.elem_at(l, u, v);
                let e_prev = grid.elem_at(l - 1, u, v);
                xi[e] = smooth_max(rho[e], xi[e_prev], eps).0;
            }
        }
    }

    fn cast_backward_sweep(
        grid: &StructuredGridLayout,
        u: usize,
        v: usize,
        lo: usize,
        hi: usize,
        pull_pos: bool,
        eps: f64,
        rho: &[f64],
        xi: &[f64],
        df_dxi: &[f64],
        out: &mut [f64],
    ) {
        if lo >= hi {
            return;
        }
        let len = hi - lo;
        let mut lam = vec![0.0_f64; len];
        for k in 0..len {
            lam[k] = df_dxi[grid.elem_at(lo + k, u, v)];
        }
        if pull_pos {
            for k in 0..(len - 1) {
                let e = grid.elem_at(lo + k, u, v);
                let e_next = grid.elem_at(lo + k + 1, u, v);
                let (_, da, db) = smooth_max(rho[e], xi[e_next], eps);
                out[e] = lam[k] * da;
                lam[k + 1] += lam[k] * db;
            }
            out[grid.elem_at(hi - 1, u, v)] = lam[len - 1];
        } else {
            for k in (1..len).rev() {
                let e = grid.elem_at(lo + k, u, v);
                let e_prev = grid.elem_at(lo + k - 1, u, v);
                let (_, da, db) = smooth_max(rho[e], xi[e_prev], eps);
                out[e] = lam[k] * da;
                lam[k - 1] += lam[k] * db;
            }
            out[grid.elem_at(lo, u, v)] = lam[0];
        }
    }
}

// ============================================================================
// 4B. Local Volume Cap (Max Thickness / Infill), Voxel Projection & Virtual Void
// ============================================================================

/// Local neighborhood volume-fraction $P$-norm cap (Wu et al. 2018; Guest 2009) limiting maximum
/// solid member thickness and promoting bone-like porous infill in 2D and 3D:
/// $$\bar{v}_i = \frac{\sum_{j \in N_i} V_j \bar{\rho}_j}{\sum_{j \in N_i} V_j}, \qquad
///   g_{\text{lvc}}(\bar{\boldsymbol{\rho}}) = \left(\sum_{i \in D} w_i \bar{v}_i^{\,p}\right)^{1/p} - \bar{v}_{\max} \le 0,$$
/// where $N_i = \{j \in D : \|\mathbf{c}_j - \mathbf{c}_i\|_2 \le R_{\max}\}$ and $w_i = V_i / \sum_{k \in D} V_k$.
#[derive(Clone, Debug)]
pub struct LocalVolumeCapFilter {
    n_elems: usize,
    r_max: f64,
    max_vol_frac: f64,
    p_norm: f64,
    row_ptr: Vec<usize>,
    cols: Vec<usize>,
    weights: Vec<f64>,
    agg_weights: Vec<f64>,
    active_mask: Option<Vec<bool>>,
}

impl LocalVolumeCapFilter {
    /// Builds a local volume-fraction $P$-norm cap over arbitrary 2D/3D element centroids [m] and
    /// positive element measures `elem_volumes` (areas in 2D, volumes in 3D).
    pub fn new(
        centroids: &[[f64; 3]],
        elem_volumes: &[f64],
        r_max: f64,
        max_vol_frac: f64,
        p_norm: f64,
    ) -> Result<Self, String> {
        Self::new_with_mask(centroids, elem_volumes, None, r_max, max_vol_frac, p_norm)
    }

    /// Builds a local volume-fraction cap restricted to domain elements (`active_mask[e] == true`).
    pub fn new_with_mask(
        centroids: &[[f64; 3]],
        elem_volumes: &[f64],
        active_mask: Option<&[bool]>,
        r_max: f64,
        max_vol_frac: f64,
        p_norm: f64,
    ) -> Result<Self, String> {
        let n = centroids.len();
        if n == 0 {
            return Err("LocalVolumeCapFilter requires at least 1 element".into());
        }
        if elem_volumes.len() != n {
            return Err(format!(
                "centroids length {n} != elem_volumes length {}",
                elem_volumes.len()
            ));
        }
        if let Some(m) = active_mask
            && m.len() != n
        {
            return Err(format!("active_mask length {} != n_elems {n}", m.len()));
        }
        if !r_max.is_finite() || r_max <= 0.0 {
            return Err(format!("r_max must be finite and > 0, got {r_max}"));
        }
        if !max_vol_frac.is_finite() || !(0.0..=1.0).contains(&max_vol_frac) {
            return Err(format!("max_vol_frac must lie in [0, 1], got {max_vol_frac}"));
        }
        if !p_norm.is_finite() || p_norm < 1.0 {
            return Err(format!("p_norm must be finite and >= 1, got {p_norm}"));
        }
        for (i, &v) in elem_volumes.iter().enumerate() {
            if !(v > 0.0 && v.is_finite()) {
                return Err(format!("elem_volumes[{i}] must be positive and finite, got {v}"));
            }
        }

        let is_act = |e: usize| -> bool { active_mask.is_none_or(|m| m[e]) };
        let mut tot_vol = 0.0_f64;
        for i in 0..n {
            if is_act(i) {
                tot_vol += elem_volumes[i];
            }
        }
        if !(tot_vol > 0.0) {
            return Err("LocalVolumeCapFilter domain mask has zero active elements".into());
        }
        let agg_weights: Vec<f64> = (0..n)
            .map(|i| if is_act(i) { elem_volumes[i] / tot_vol } else { 0.0 })
            .collect();

        let hash = SpatialCellHash::new(centroids, r_max);
        let r2 = r_max * r_max;
        let use_par = n > 2000 && rayon::current_thread_index().is_none();
        let mut row_ptr = Vec::with_capacity(n + 1);
        row_ptr.push(0);

        let build_row = |i: usize| -> (Vec<usize>, Vec<f64>) {
            if !is_act(i) {
                return (Vec::new(), Vec::new());
            }
            let ci = centroids[i];
            let mut r_cols = Vec::with_capacity(24);
            let mut r_w = Vec::with_capacity(24);
            let mut w_sum = 0.0_f64;
            hash.visit_neighbors(ci, |j| {
                if !is_act(j) {
                    return;
                }
                let cj = centroids[j];
                let d2 = (ci[0] - cj[0]).powi(2)
                    + (ci[1] - cj[1]).powi(2)
                    + (ci[2] - cj[2]).powi(2);
                if d2 <= r2 {
                    let vj = elem_volumes[j];
                    r_cols.push(j);
                    r_w.push(vj);
                    w_sum += vj;
                }
            });
            if w_sum > 0.0 {
                let inv = 1.0 / w_sum;
                for w in &mut r_w {
                    *w *= inv;
                }
            } else {
                r_cols.push(i);
                r_w.push(1.0);
            }
            (r_cols, r_w)
        };

        let (cols, weights) = if use_par {
            let rows: Vec<(Vec<usize>, Vec<f64>)> = (0..n).into_par_iter().map(build_row).collect();
            let nnz: usize = rows.iter().map(|(c, _)| c.len()).sum();
            let mut cols = Vec::with_capacity(nnz);
            let mut weights = Vec::with_capacity(nnz);
            for (rc, rw) in rows {
                cols.extend_from_slice(&rc);
                weights.extend_from_slice(&rw);
                row_ptr.push(cols.len());
            }
            (cols, weights)
        } else {
            let mut cols = Vec::with_capacity(n * 12);
            let mut weights = Vec::with_capacity(n * 12);
            for i in 0..n {
                let (rc, rw) = build_row(i);
                cols.extend_from_slice(&rc);
                weights.extend_from_slice(&rw);
                row_ptr.push(cols.len());
            }
            (cols, weights)
        };

        Ok(Self {
            n_elems: n,
            r_max,
            max_vol_frac,
            p_norm,
            row_ptr,
            cols,
            weights,
            agg_weights,
            active_mask: active_mask.map(|m| m.to_vec()),
        })
    }

    /// Builds directly from an unstructured 2D/3D `fe::Mesh`.
    pub fn from_mesh(
        mesh: &Mesh,
        r_max: f64,
        max_vol_frac: f64,
        p_norm: f64,
    ) -> Result<Self, String> {
        let (centroids, vols) = mesh_centroids_and_volumes(mesh)?;
        Self::new(&centroids, &vols, r_max, max_vol_frac, p_norm)
    }

    /// Builds on a structured 2D `(nx, ny)` grid matching `ix * ny + iy` ordering.
    pub fn from_grid_2d(
        nx: usize,
        ny: usize,
        hx: f64,
        hy: f64,
        r_max: f64,
        max_vol_frac: f64,
        p_norm: f64,
    ) -> Result<Self, String> {
        if nx == 0 || ny == 0 || !(hx > 0.0 && hy > 0.0) {
            return Err("LocalVolumeCapFilter::from_grid_2d requires positive grid dims and spacing".into());
        }
        let mut cents = Vec::with_capacity(nx * ny);
        for ix in 0..nx {
            for iy in 0..ny {
                cents.push([(ix as f64 + 0.5) * hx, (iy as f64 + 0.5) * hy, 0.0]);
            }
        }
        let vols = vec![hx * hy; nx * ny];
        Self::new(&cents, &vols, r_max, max_vol_frac, p_norm)
    }

    /// Builds on a structured 3D `(nx, ny, nz)` grid matching `(ix * ny + iy) * nz + iz` ordering.
    pub fn from_grid_3d(
        nx: usize,
        ny: usize,
        nz: usize,
        hx: f64,
        hy: f64,
        hz: f64,
        r_max: f64,
        max_vol_frac: f64,
        p_norm: f64,
    ) -> Result<Self, String> {
        Self::from_grid_3d_with_mask(nx, ny, nz, hx, hy, hz, None, r_max, max_vol_frac, p_norm)
    }

    /// Builds on a structured 3D `(nx, ny, nz)` grid with an optional active-element mask.
    #[allow(clippy::too_many_arguments)]
    pub fn from_grid_3d_with_mask(
        nx: usize,
        ny: usize,
        nz: usize,
        hx: f64,
        hy: f64,
        hz: f64,
        active_mask: Option<&[bool]>,
        r_max: f64,
        max_vol_frac: f64,
        p_norm: f64,
    ) -> Result<Self, String> {
        if nx == 0 || ny == 0 || nz == 0 || !(hx > 0.0 && hy > 0.0 && hz > 0.0) {
            return Err("LocalVolumeCapFilter::from_grid_3d requires positive grid dims and spacing".into());
        }
        let ne = nx * ny * nz;
        let mut cents = Vec::with_capacity(ne);
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    cents.push([
                        (ix as f64 + 0.5) * hx,
                        (iy as f64 + 0.5) * hy,
                        (iz as f64 + 0.5) * hz,
                    ]);
                }
            }
        }
        let vols = vec![hx * hy * hz; ne];
        Self::new_with_mask(&cents, &vols, active_mask, r_max, max_vol_frac, p_norm)
    }

    pub fn n_elems(&self) -> usize {
        self.n_elems
    }

    pub fn r_max(&self) -> f64 {
        self.r_max
    }

    pub fn max_vol_frac(&self) -> f64 {
        self.max_vol_frac
    }

    pub fn p_norm(&self) -> f64 {
        self.p_norm
    }

    /// Evaluates neighborhood-averaged local volume fractions $\bar{v}_i$ for each element.
    pub fn local_volumes(&self, rho_phys: &[f64]) -> Vec<f64> {
        assert_eq!(rho_phys.len(), self.n_elems, "LocalVolumeCapFilter length mismatch");
        if self.n_elems > 2000 && rayon::current_thread_index().is_none() {
            (0..self.n_elems)
                .into_par_iter()
                .map(|i| {
                    let mut s = 0.0;
                    for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                        s += self.weights[p] * rho_phys[self.cols[p]].max(0.0);
                    }
                    s
                })
                .collect()
        } else {
            let mut out = vec![0.0; self.n_elems];
            for i in 0..self.n_elems {
                let mut s = 0.0;
                for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                    s += self.weights[p] * rho_phys[self.cols[p]].max(0.0);
                }
                out[i] = s;
            }
            out
        }
    }

    /// Evaluates aggregated $P$-norm local volume fraction $v_p$ and exact gradient $\partial v_p / \partial \bar{\boldsymbol{\rho}}$.
    pub fn eval_pnorm(&self, rho_phys: &[f64]) -> Result<(f64, Vec<f64>), String> {
        if rho_phys.len() != self.n_elems {
            return Err(format!(
                "LocalVolumeCapFilter expected len {}, got {}",
                self.n_elems,
                rho_phys.len()
            ));
        }
        let v_bar = self.local_volumes(rho_phys);
        let m = v_bar.iter().copied().fold(0.0_f64, f64::max);
        if m <= 0.0 {
            return Ok((0.0, vec![0.0; self.n_elems]));
        }
        let p = self.p_norm;
        let mut sum_p = 0.0_f64;
        for (i, &vi) in v_bar.iter().enumerate() {
            let wi = self.agg_weights[i];
            if wi > 0.0 && vi > 0.0 {
                sum_p += wi * (vi / m).powf(p);
            }
        }
        if sum_p <= 0.0 {
            return Ok((0.0, vec![0.0; self.n_elems]));
        }
        let v_pnorm = m * sum_p.powf(1.0 / p);
        let fac = sum_p.powf(1.0 / p - 1.0);
        let mut dv_dvbar = vec![0.0; self.n_elems];
        for (i, &vi) in v_bar.iter().enumerate() {
            let wi = self.agg_weights[i];
            if wi > 0.0 && vi > 0.0 {
                dv_dvbar[i] = wi * (vi / m).powf(p - 1.0) * fac;
            }
        }
        let mut grad = vec![0.0; self.n_elems];
        for i in 0..self.n_elems {
            let gi = dv_dvbar[i];
            if gi == 0.0 {
                continue;
            }
            for idx in self.row_ptr[i]..self.row_ptr[i + 1] {
                grad[self.cols[idx]] += self.weights[idx] * gi;
            }
        }
        if let Some(mask) = &self.active_mask {
            for (g, &act) in grad.iter_mut().zip(mask) {
                if !act {
                    *g = 0.0;
                }
            }
        }
        Ok((v_pnorm, grad))
    }

    /// Evaluates inequality constraint $(g = v_p - \bar{v}_{\max} \le 0,\, \partial g / \partial \bar{\boldsymbol{\rho}})$.
    pub fn eval(&self, rho_phys: &[f64]) -> Result<(f64, Vec<f64>), String> {
        let (vp, grad) = self.eval_pnorm(rho_phys)?;
        Ok((vp - self.max_vol_frac, grad))
    }
}

/// Differentiable unstructured 3D mesh (`Tet4` / `Tet10` / `Hex8` / `Hex20`) $\leftrightarrow$
/// structured 3D Cartesian voxel grid projection operators $(\mathbf{P}, \mathbf{Q})$ with exact
/// CSR transpose adjoints $\mathbf{P}^T, \mathbf{Q}^T$, allowing [`LangelaarAmFilter::new_3d`] and
/// [`DrawDirectionFilter::new_3d`] to compose cleanly with unstructured 3D tetrahedral meshes.
#[derive(Clone, Debug)]
pub struct VoxelProjectionFilter {
    n_elems: usize,
    nx: usize,
    ny: usize,
    nz: usize,
    origin: [f64; 3],
    spacing: [f64; 3],
    covered: Vec<bool>,
    p_row_ptr: Vec<usize>,
    p_cols: Vec<usize>,
    p_weights: Vec<f64>,
    q_row_ptr: Vec<usize>,
    q_cols: Vec<usize>,
    q_weights: Vec<f64>,
}

#[inline]
fn point_in_tet(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> bool {
    let e1 = sub3(b, a);
    let e2 = sub3(c, a);
    let e3 = sub3(d, a);
    let m = [
        [e1[0], e2[0], e3[0]],
        [e1[1], e2[1], e3[1]],
        [e1[2], e2[2], e3[2]],
    ];
    let Some((_, inv)) = invert_3x3(m) else {
        return false;
    };
    let r = sub3(p, a);
    let l1 = inv[0][0] * r[0] + inv[0][1] * r[1] + inv[0][2] * r[2];
    let l2 = inv[1][0] * r[0] + inv[1][1] * r[1] + inv[1][2] * r[2];
    let l3 = inv[2][0] * r[0] + inv[2][1] * r[1] + inv[2][2] * r[2];
    let l0 = 1.0 - l1 - l2 - l3;
    l0.min(l1).min(l2).min(l3) >= -1e-9
}

impl VoxelProjectionFilter {
    /// Builds $\mathbf{P}: \mathbb{R}^{N_e} \to \mathbb{R}^{N_v}$ and $\mathbf{Q}: \mathbb{R}^{N_v} \to \mathbb{R}^{N_e}$
    /// over a structured `(nx, ny, nz)` grid spanning `[bbox_min, bbox_max]`, auto-derived from `mesh`.
    pub fn from_mesh(mesh: &Mesh, nx: usize, ny: usize, nz: usize) -> Result<Self, String> {
        if mesh.nodes.is_empty() || mesh.elems.is_empty() {
            return Err("VoxelProjectionFilter requires non-empty mesh".into());
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &mesh.nodes {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        for k in 0..3 {
            let span = (hi[k] - lo[k]).max(1e-9);
            let pad = 1e-6 * span;
            lo[k] -= pad;
            hi[k] += pad;
        }
        Self::new_3d(mesh, lo, hi, nx, ny, nz)
    }

    /// Builds $\mathbf{P}$ and $\mathbf{Q}$ on an explicit 3D bounding box `[bbox_min, bbox_max]`.
    pub fn new_3d(
        mesh: &Mesh,
        bbox_min: [f64; 3],
        bbox_max: [f64; 3],
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> Result<Self, String> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err("VoxelProjectionFilter requires nx, ny, nz > 0".into());
        }
        let lin = mesh.shape.linear();
        if !matches!(lin, ElemShape::Tet4 | ElemShape::Hex8) {
            return Err(format!(
                "VoxelProjectionFilter supports 3D Tet4/Tet10/Hex8/Hex20 meshes, got {:?}",
                mesh.shape
            ));
        }
        let (centroids, vols) = mesh_centroids_and_volumes(mesh)?;
        let ne = mesh.elems.len();
        let nv = nx * ny * nz;
        let hx = (bbox_max[0] - bbox_min[0]) / nx as f64;
        let hy = (bbox_max[1] - bbox_min[1]) / ny as f64;
        let hz = (bbox_max[2] - bbox_min[2]) / nz as f64;
        if !(hx > 0.0 && hy > 0.0 && hz > 0.0 && hx.is_finite() && hy.is_finite() && hz.is_finite()) {
            return Err("VoxelProjectionFilter requires positive finite bounding box extents".into());
        }
        let nc = lin.n_corners();

        let mut vox_entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nv];
        let mut pts = [[0.0_f64; 3]; 8];
        const HEX_TETS: [[usize; 4]; 5] = [
            [0, 1, 3, 4],
            [1, 2, 3, 6],
            [1, 4, 5, 6],
            [3, 4, 6, 7],
            [1, 3, 4, 6],
        ];

        for e in 0..ne {
            let elem = &mesh.elems[e];
            let mut emin = [f64::INFINITY; 3];
            let mut emax = [f64::NEG_INFINITY; 3];
            for a in 0..nc {
                let p = mesh.nodes[elem[a] as usize];
                pts[a] = p;
                for k in 0..3 {
                    emin[k] = emin[k].min(p[k]);
                    emax[k] = emax[k].max(p[k]);
                }
            }
            let ce = centroids[e];
            let ve = vols[e];

            let ix0 = (((emin[0] - bbox_min[0]) / hx).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let ix1 = (((emax[0] - bbox_min[0]) / hx).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let iy0 = (((emin[1] - bbox_min[1]) / hy).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let iy1 = (((emax[1] - bbox_min[1]) / hy).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let iz0 = (((emin[2] - bbox_min[2]) / hz).floor() as isize).clamp(0, nz as isize - 1) as usize;
            let iz1 = (((emax[2] - bbox_min[2]) / hz).floor() as isize).clamp(0, nz as isize - 1) as usize;

            let mut hit_ce = false;
            let c_ix = (((ce[0] - bbox_min[0]) / hx).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let c_iy = (((ce[1] - bbox_min[1]) / hy).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let c_iz = (((ce[2] - bbox_min[2]) / hz).floor() as isize).clamp(0, nz as isize - 1) as usize;
            let v_ce = (c_ix * ny + c_iy) * nz + c_iz;

            for ix in ix0..=ix1 {
                let gx = bbox_min[0] + (ix as f64 + 0.5) * hx;
                for iy in iy0..=iy1 {
                    let gy = bbox_min[1] + (iy as f64 + 0.5) * hy;
                    for iz in iz0..=iz1 {
                        let gz = bbox_min[2] + (iz as f64 + 0.5) * hz;
                        let g = [gx, gy, gz];
                        let inside = match lin {
                            ElemShape::Tet4 => point_in_tet(g, pts[0], pts[1], pts[2], pts[3]),
                            ElemShape::Hex8 => HEX_TETS.iter().any(|t| {
                                point_in_tet(g, pts[t[0]], pts[t[1]], pts[t[2]], pts[t[3]])
                            }),
                            _ => false,
                        };
                        if inside {
                            let v = (ix * ny + iy) * nz + iz;
                            vox_entries[v].push((e, ve));
                            if v == v_ce {
                                hit_ce = true;
                            }
                        }
                    }
                }
            }
            // Sub-voxel elements whose interiors miss every voxel center still belong to the
            // voxel containing their centroid without leaking into adjacent void cells.
            if !hit_ce && ve > 0.0 {
                vox_entries[v_ce].push((e, ve));
            }
        }

        let mut p_row_ptr = Vec::with_capacity(nv + 1);
        p_row_ptr.push(0);
        let mut p_cols = Vec::new();
        let mut p_weights = Vec::new();
        let mut covered = vec![false; nv];
        let mut covered_list = Vec::new();
        for (v, entries) in vox_entries.into_iter().enumerate() {
            let sum: f64 = entries.iter().map(|&(_, w)| w).sum();
            if sum > 0.0 {
                covered[v] = true;
                covered_list.push(v);
                let inv = 1.0 / sum;
                for (e, w) in entries {
                    p_cols.push(e);
                    p_weights.push(w * inv);
                }
            }
            p_row_ptr.push(p_cols.len());
        }
        if covered_list.is_empty() {
            return Err("VoxelProjectionFilter: mesh has no overlap with target 3D grid".into());
        }

        let vox_center = |v: usize| -> [f64; 3] {
            let iz = v % nz;
            let tmp = v / nz;
            let iy = tmp % ny;
            let ix = tmp / ny;
            [
                bbox_min[0] + (ix as f64 + 0.5) * hx,
                bbox_min[1] + (iy as f64 + 0.5) * hy,
                bbox_min[2] + (iz as f64 + 0.5) * hz,
            ]
        };

        let mut q_row_ptr = Vec::with_capacity(ne + 1);
        q_row_ptr.push(0);
        let mut q_cols = Vec::with_capacity(ne * 8);
        let mut q_weights = Vec::with_capacity(ne * 8);

        for &ce in &centroids {
            let ux = ((ce[0] - bbox_min[0]) / hx - 0.5).clamp(0.0, (nx - 1) as f64);
            let uy = ((ce[1] - bbox_min[1]) / hy - 0.5).clamp(0.0, (ny - 1) as f64);
            let uz = ((ce[2] - bbox_min[2]) / hz - 0.5).clamp(0.0, (nz - 1) as f64);

            let i0 = (ux.floor() as usize).min(nx.saturating_sub(2));
            let i1 = (i0 + 1).min(nx - 1);
            let tx = if i1 == i0 { 0.0 } else { ux - i0 as f64 };
            let j0 = (uy.floor() as usize).min(ny.saturating_sub(2));
            let j1 = (j0 + 1).min(ny - 1);
            let ty = if j1 == j0 { 0.0 } else { uy - j0 as f64 };
            let k0 = (uz.floor() as usize).min(nz.saturating_sub(2));
            let k1 = (k0 + 1).min(nz - 1);
            let tz = if k1 == k0 { 0.0 } else { uz - k0 as f64 };

            let wx = if i1 == i0 { [(i0, 1.0), (i0, 0.0)] } else { [(i0, 1.0 - tx), (i1, tx)] };
            let wy = if j1 == j0 { [(j0, 1.0), (j0, 0.0)] } else { [(j0, 1.0 - ty), (j1, ty)] };
            let wz = if k1 == k0 { [(k0, 1.0), (k0, 0.0)] } else { [(k0, 1.0 - tz), (k1, tz)] };
            let nx_c = if i1 == i0 { 1 } else { 2 };
            let ny_c = if j1 == j0 { 1 } else { 2 };
            let nz_c = if k1 == k0 { 1 } else { 2 };

            let row_start = q_cols.len();
            let mut q_sum = 0.0_f64;
            for &(ii, ax) in &wx[..nx_c] {
                for &(jj, ay) in &wy[..ny_c] {
                    for &(kk, az) in &wz[..nz_c] {
                        let v = (ii * ny + jj) * nz + kk;
                        if covered[v] {
                            let w = ax * ay * az;
                            if w > 0.0 {
                                q_cols.push(v);
                                q_weights.push(w);
                                q_sum += w;
                            }
                        }
                    }
                }
            }
            if q_sum > 0.0 {
                let inv = 1.0 / q_sum;
                for w in &mut q_weights[row_start..] {
                    *w *= inv;
                }
            } else {
                let mut best_v = covered_list[0];
                let mut best_d2 = f64::INFINITY;
                for &v in &covered_list {
                    let vc = vox_center(v);
                    let d2 = (vc[0] - ce[0]).powi(2) + (vc[1] - ce[1]).powi(2) + (vc[2] - ce[2]).powi(2);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_v = v;
                    }
                }
                q_cols.push(best_v);
                q_weights.push(1.0);
            }
            q_row_ptr.push(q_cols.len());
        }

        Ok(Self {
            n_elems: ne,
            nx,
            ny,
            nz,
            origin: bbox_min,
            spacing: [hx, hy, hz],
            covered,
            p_row_ptr,
            p_cols,
            p_weights,
            q_row_ptr,
            q_cols,
            q_weights,
        })
    }

    pub fn n_elems(&self) -> usize {
        self.n_elems
    }

    pub fn n_voxels(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    pub fn grid_dims(&self) -> (usize, usize, usize) {
        (self.nx, self.ny, self.nz)
    }

    pub fn origin(&self) -> [f64; 3] {
        self.origin
    }

    pub fn spacing(&self) -> [f64; 3] {
        self.spacing
    }

    pub fn covered_mask(&self) -> &[bool] {
        &self.covered
    }

    /// Forward mesh-to-grid projection $\mathbf{x}_{\text{grid}} = \mathbf{P}\mathbf{x}_{\text{mesh}}$.
    pub fn to_grid(&self, elem_vals: &[f64]) -> Vec<f64> {
        assert_eq!(elem_vals.len(), self.n_elems, "VoxelProjectionFilter::to_grid length mismatch");
        let nv = self.n_voxels();
        let mut out = vec![0.0; nv];
        for v in 0..nv {
            let mut s = 0.0;
            for p in self.p_row_ptr[v]..self.p_row_ptr[v + 1] {
                s += self.p_weights[p] * elem_vals[self.p_cols[p]];
            }
            out[v] = s;
        }
        out
    }

    /// Exact transpose pullback $\mathbf{P}^T (\partial J / \partial \mathbf{x}_{\text{grid}})$.
    pub fn to_grid_adjoint(&self, df_dgrid: &[f64]) -> Vec<f64> {
        let nv = self.n_voxels();
        assert_eq!(df_dgrid.len(), nv, "VoxelProjectionFilter::to_grid_adjoint length mismatch");
        let mut out = vec![0.0; self.n_elems];
        for v in 0..nv {
            let dv = df_dgrid[v];
            if dv == 0.0 {
                continue;
            }
            for p in self.p_row_ptr[v]..self.p_row_ptr[v + 1] {
                out[self.p_cols[p]] += self.p_weights[p] * dv;
            }
        }
        out
    }

    /// Forward grid-to-mesh projection $\mathbf{x}_{\text{mesh}} = \mathbf{Q}\mathbf{x}_{\text{grid}}$.
    pub fn to_mesh(&self, grid_vals: &[f64]) -> Vec<f64> {
        let nv = self.n_voxels();
        assert_eq!(grid_vals.len(), nv, "VoxelProjectionFilter::to_mesh length mismatch");
        let mut out = vec![0.0; self.n_elems];
        for e in 0..self.n_elems {
            let mut s = 0.0;
            for p in self.q_row_ptr[e]..self.q_row_ptr[e + 1] {
                s += self.q_weights[p] * grid_vals[self.q_cols[p]];
            }
            out[e] = s;
        }
        out
    }

    /// Exact transpose pullback $\mathbf{Q}^T (\partial J / \partial \mathbf{x}_{\text{mesh}})$.
    pub fn to_mesh_adjoint(&self, df_delem: &[f64]) -> Vec<f64> {
        assert_eq!(df_delem.len(), self.n_elems, "VoxelProjectionFilter::to_mesh_adjoint length mismatch");
        let mut out = vec![0.0; self.n_voxels()];
        for e in 0..self.n_elems {
            let de = df_delem[e];
            if de == 0.0 {
                continue;
            }
            for p in self.q_row_ptr[e]..self.q_row_ptr[e + 1] {
                out[self.q_cols[p]] += self.q_weights[p] * de;
            }
        }
        out
    }

    /// Composes $\boldsymbol{\xi}_{\text{mesh}} = \mathbf{Q}\big(\mathcal{L}_{\text{AM}}(\mathbf{P}\boldsymbol{\rho}_{\text{mesh}})\big)$
    /// with a 3D [`LangelaarAmFilter`], returning the printable unstructured mesh densities.
    pub fn forward_langelaar(&self, am: &LangelaarAmFilter, rho_elem: &[f64]) -> Vec<f64> {
        assert_eq!(am.n_elems(), self.n_voxels(), "LangelaarAmFilter grid size mismatch");
        let g_in = self.to_grid(rho_elem);
        let g_out = am.forward(&g_in);
        self.to_mesh(&g_out)
    }

    /// Exact reverse-mode chain rule pullback through $\mathbf{Q} \circ \mathcal{L}_{\text{AM}} \circ \mathbf{P}$.
    pub fn backward_langelaar(
        &self,
        am: &LangelaarAmFilter,
        rho_elem: &[f64],
        df_dxi_elem: &[f64],
    ) -> Vec<f64> {
        assert_eq!(am.n_elems(), self.n_voxels(), "LangelaarAmFilter grid size mismatch");
        let g_in = self.to_grid(rho_elem);
        let df_dg_out = self.to_mesh_adjoint(df_dxi_elem);
        let df_dg_in = am.backward(&g_in, &df_dg_out);
        self.to_grid_adjoint(&df_dg_in)
    }

    /// Composes $\boldsymbol{\xi}_{\text{mesh}} = \mathbf{Q}\big(\mathcal{D}_{\text{draw}}(\mathbf{P}\boldsymbol{\rho}_{\text{mesh}})\big)$
    /// with a 3D [`DrawDirectionFilter`].
    pub fn forward_draw(&self, draw: &DrawDirectionFilter, rho_elem: &[f64]) -> Vec<f64> {
        assert_eq!(draw.n_elems(), self.n_voxels(), "DrawDirectionFilter grid size mismatch");
        let g_in = self.to_grid(rho_elem);
        let g_out = draw.forward(&g_in);
        self.to_mesh(&g_out)
    }

    /// Exact reverse-mode chain rule pullback through $\mathbf{Q} \circ \mathcal{D}_{\text{draw}} \circ \mathbf{P}$.
    pub fn backward_draw(
        &self,
        draw: &DrawDirectionFilter,
        rho_elem: &[f64],
        df_dxi_elem: &[f64],
    ) -> Vec<f64> {
        assert_eq!(draw.n_elems(), self.n_voxels(), "DrawDirectionFilter grid size mismatch");
        let g_in = self.to_grid(rho_elem);
        let df_dg_out = self.to_mesh_adjoint(df_dxi_elem);
        let df_dg_in = draw.backward(&g_in, &df_dg_out);
        self.to_grid_adjoint(&df_dg_in)
    }
}

/// Output of [`VirtualPoissonVoidConstraint::eval`].
#[derive(Clone, Debug)]
pub struct VirtualVoidEval {
    /// Aggregated $P$-norm virtual temperature over open (non-drain) nodes.
    pub t_agg: f64,
    /// Peak nodal virtual temperature.
    pub t_max: f64,
    /// Virtual thermal compliance $\mathbf{f}_v^T \mathbf{T}$.
    pub virtual_compliance: f64,
    /// Nodal virtual temperatures indexed by active mesh corner order (`n_nodes`).
    pub t_nodal: Vec<f64>,
    /// Exact discrete adjoint derivative $d T_{\text{agg}} / d \bar{\rho}_e$ (`n_elems`).
    pub d_t_agg_d_rho: Vec<f64>,
}

/// Virtual Poisson enclosed-void / trapped-powder connectivity constraint (Liu et al. 2015;
/// Li et al. 2016):
/// $$-\nabla \cdot \big(k_v(\bar{\rho}) \nabla T\big) = q_v(\bar{\rho}) \text{ in } \Omega,
///   \qquad T = 0 \text{ on } \Gamma_{\text{drain}},$$
/// where void ($\bar{\rho} = 0$) acts as a high-conductivity virtual heat source and solid
/// ($\bar{\rho} = 1$) acts as a zero-source insulator, causing $T$ to spike by orders of magnitude
/// inside enclosed internal pockets while open voids drain cleanly to $\Gamma_{\text{drain}}$.
#[derive(Clone, Debug)]
pub struct VirtualPoissonVoidConstraint {
    n_elems: usize,
    n_active_nodes: usize,
    n_corners: usize,
    elem_active_nodes: Vec<[usize; 8]>,
    k_lap_elem: Vec<Vec<f64>>,
    m_load_elem: Vec<Vec<f64>>,
    red: Reduction,
    pub k_void: f64,
    pub k_solid: f64,
    pub p_k: f64,
    pub q0: f64,
    pub p_q: f64,
    pub p_norm: f64,
    pub cholesky_max_nodes: usize,
}

fn extract_exterior_boundary_raw_nodes(mesh: &Mesh, lin: ElemShape) -> Vec<usize> {
    let mut face_count: HashMap<Vec<u32>, usize> = HashMap::new();
    let faces = lin.faces();
    for el in &mesh.elems {
        for &f in faces {
            let mut key: Vec<u32> = f.iter().map(|&k| el[k]).collect();
            key.sort_unstable();
            *face_count.entry(key).or_insert(0) += 1;
        }
    }
    let mut is_bdy = vec![false; mesh.nodes.len()];
    for (key, cnt) in face_count {
        if cnt == 1 {
            for nid in key {
                is_bdy[nid as usize] = true;
            }
        }
    }
    is_bdy
        .into_iter()
        .enumerate()
        .filter_map(|(i, b)| b.then_some(i))
        .collect()
}

impl VirtualPoissonVoidConstraint {
    /// Builds the virtual Poisson void-connectivity constraint on any 2D/3D `fe::Mesh` (`Tri3`,
    /// `Tri6`, `Quad4`, `Quad8`, `Tet4`, `Tet10`, `Hex8`, `Hex20`). If `drain_nodes` is `None` or
    /// empty, all exterior boundary nodes are treated as open powder-drain Dirichlet faces ($T = 0$).
    pub fn from_mesh(mesh: &Mesh, drain_nodes: Option<&[usize]>) -> Result<Self, String> {
        let (lin, n_active, elem_active_nodes, node_map) = compact_active_corner_nodes(mesh)
            .map_err(|e| format!("VirtualPoissonVoidConstraint: {e}"))?;
        let nc = lin.n_corners();
        let ne = mesh.elems.len();

        let mut is_drain = vec![false; n_active];
        let raw_drain: Vec<usize> = match drain_nodes {
            Some(ids) if !ids.is_empty() => ids.to_vec(),
            _ => extract_exterior_boundary_raw_nodes(mesh, lin),
        };
        for raw in raw_drain {
            if raw < node_map.len() {
                let mapped = node_map[raw];
                if mapped != usize::MAX {
                    is_drain[mapped] = true;
                }
            }
        }
        if !is_drain.iter().any(|&d| d) {
            return Err("VirtualPoissonVoidConstraint requires at least one drain boundary node".into());
        }
        let red = Reduction::new(&is_drain);

        let mut k_lap_elem = Vec::with_capacity(ne);
        let mut m_load_elem = Vec::with_capacity(ne);
        let mut pts = [[0.0_f64; 3]; 8];
        for elem in &mesh.elems {
            for a in 0..nc {
                pts[a] = mesh.nodes[elem[a] as usize];
            }
            let mut a_loc = [0.0_f64; 64];
            let mut w_loc = [0.0_f64; 8];
            match lin {
                ElemShape::Tri3 => {
                    tri3_helmholtz(&pts, 1.0, 0.0, &mut a_loc, &mut w_loc)?;
                }
                ElemShape::Quad4 => {
                    quad4_helmholtz(&pts, 1.0, 0.0, &mut a_loc, &mut w_loc)?;
                }
                ElemShape::Tet4 => {
                    tet4_helmholtz(&pts, 1.0, 0.0, &mut a_loc, &mut w_loc)?;
                }
                ElemShape::Hex8 => {
                    let (w_arr, _, k_arr) = hex8_quadrature(&pts, 1.0, 0.0)?;
                    w_loc = w_arr;
                    a_loc = k_arr;
                }
                _ => unreachable!(),
            };
            k_lap_elem.push(a_loc[..nc * nc].to_vec());
            m_load_elem.push(w_loc[..nc].to_vec());
        }

        Ok(Self {
            n_elems: ne,
            n_active_nodes: n_active,
            n_corners: nc,
            elem_active_nodes,
            k_lap_elem,
            m_load_elem,
            red,
            k_void: 1.0,
            k_solid: 1e-4,
            p_k: 3.0,
            q0: 1.0,
            p_q: 1.0,
            p_norm: 8.0,
            cholesky_max_nodes: DEFAULT_HELMHOLTZ_CHOLESKY_MAX_NODES,
        })
    }

    /// Builds on a structured 2D `(nx, ny)` grid (`ix * ny + iy` element ordering).
    pub fn from_grid_2d(
        nx: usize,
        ny: usize,
        hx: f64,
        hy: f64,
        drain_nodes: Option<&[usize]>,
    ) -> Result<Self, String> {
        if nx == 0 || ny == 0 || !(hx > 0.0 && hy > 0.0) {
            return Err("VirtualPoissonVoidConstraint::from_grid_2d requires positive grid dims and spacing".into());
        }
        let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
        for ix in 0..=nx {
            for iy in 0..=ny {
                nodes.push([ix as f64 * hx, iy as f64 * hy, 0.0]);
            }
        }
        let nid = |ix: usize, iy: usize| (ix * (ny + 1) + iy) as u32;
        let mut elems = Vec::with_capacity(nx * ny);
        for ix in 0..nx {
            for iy in 0..ny {
                elems.push(vec![nid(ix, iy), nid(ix + 1, iy), nid(ix + 1, iy + 1), nid(ix, iy + 1)]);
            }
        }
        let mesh = Mesh { nodes, elems, shape: ElemShape::Quad4, ..Default::default() };
        Self::from_mesh(&mesh, drain_nodes)
    }

    /// Builds on a structured 3D `(nx, ny, nz)` grid (`(ix * ny + iy) * nz + iz` element ordering).
    pub fn from_grid_3d(
        nx: usize,
        ny: usize,
        nz: usize,
        hx: f64,
        hy: f64,
        hz: f64,
        drain_nodes: Option<&[usize]>,
    ) -> Result<Self, String> {
        if nx == 0 || ny == 0 || nz == 0 || !(hx > 0.0 && hy > 0.0 && hz > 0.0) {
            return Err("VirtualPoissonVoidConstraint::from_grid_3d requires positive grid dims and spacing".into());
        }
        let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
        for ix in 0..=nx {
            for iy in 0..=ny {
                for iz in 0..=nz {
                    nodes.push([ix as f64 * hx, iy as f64 * hy, iz as f64 * hz]);
                }
            }
        }
        let nid = |ix: usize, iy: usize, iz: usize| ((ix * (ny + 1) + iy) * (nz + 1) + iz) as u32;
        let mut elems = Vec::with_capacity(nx * ny * nz);
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    elems.push(vec![
                        nid(ix, iy, iz),
                        nid(ix + 1, iy, iz),
                        nid(ix + 1, iy + 1, iz),
                        nid(ix, iy + 1, iz),
                        nid(ix, iy, iz + 1),
                        nid(ix + 1, iy, iz + 1),
                        nid(ix + 1, iy + 1, iz + 1),
                        nid(ix, iy + 1, iz + 1),
                    ]);
                }
            }
        }
        let mesh = Mesh { nodes, elems, shape: ElemShape::Hex8, ..Default::default() };
        Self::from_mesh(&mesh, drain_nodes)
    }

    /// Configures material contrast, interpolation exponents, and $P$-norm sharpness.
    pub fn with_params(
        mut self,
        k_void: f64,
        k_solid: f64,
        p_k: f64,
        q0: f64,
        p_q: f64,
        p_norm: f64,
    ) -> Result<Self, String> {
        if !(k_void > 0.0 && k_solid > 0.0 && k_void >= k_solid && p_k >= 1.0 && q0 >= 0.0 && p_q >= 1.0 && p_norm >= 1.0) {
            return Err("VirtualPoissonVoidConstraint invalid material/aggregation parameters".into());
        }
        self.k_void = k_void;
        self.k_solid = k_solid;
        self.p_k = p_k;
        self.q0 = q0;
        self.p_q = p_q;
        self.p_norm = p_norm;
        Ok(self)
    }

    pub fn n_elems(&self) -> usize {
        self.n_elems
    }

    pub fn n_nodes(&self) -> usize {
        self.n_active_nodes
    }

    /// Evaluates $T_{\text{agg}}$ on an all-void domain ($\bar{\boldsymbol{\rho}} = \mathbf{0}$)
    /// as a physical baseline scale for setting `t_limit` (e.g. `5.0 * baseline`).
    pub fn eval_open_void_baseline(&self) -> Result<f64, String> {
        let zeros = vec![0.0; self.n_elems];
        Ok(self.eval(&zeros, false)?.t_agg)
    }

    /// Evaluates virtual temperature field, aggregated $P$-norm peak, and exact discrete adjoint.
    pub fn eval(&self, rho_phys: &[f64], need_grad: bool) -> Result<VirtualVoidEval, String> {
        if rho_phys.len() != self.n_elems {
            return Err(format!(
                "VirtualPoissonVoidConstraint expected len {}, got {}",
                self.n_elems,
                rho_phys.len()
            ));
        }
        let n_free = self.red.n_free();
        if n_free == 0 {
            return Ok(VirtualVoidEval {
                t_agg: 0.0,
                t_max: 0.0,
                virtual_compliance: 0.0,
                t_nodal: vec![0.0; self.n_active_nodes],
                d_t_agg_d_rho: if need_grad { vec![0.0; self.n_elems] } else { Vec::new() },
            });
        }

        let nc = self.n_corners;
        let mut kv = Vec::with_capacity(self.n_elems);
        let mut dkv = Vec::with_capacity(self.n_elems);
        let mut qv = Vec::with_capacity(self.n_elems);
        let mut dqv = Vec::with_capacity(self.n_elems);
        for &r in rho_phys {
            let s = (1.0 - r.clamp(0.0, 1.0)).clamp(0.0, 1.0);
            let (sk, dsk) = pow_val_deriv(s, self.p_k);
            let (sq, dsq) = pow_val_deriv(s, self.p_q);
            kv.push(self.k_solid + sk * (self.k_void - self.k_solid));
            dkv.push(-dsk * (self.k_void - self.k_solid));
            qv.push(self.q0 * sq);
            dqv.push(-self.q0 * dsq);
        }

        let mut f_global = vec![0.0_f64; self.n_active_nodes];
        let use_amg = n_free > self.cholesky_max_nodes;
        let mut f_trips = if use_amg { Vec::new() } else { Vec::with_capacity(self.n_elems * nc * nc) };
        let mut u_trips = if use_amg { Vec::with_capacity(self.n_elems * nc * nc) } else { Vec::new() };

        for e in 0..self.n_elems {
            let ns = &self.elem_active_nodes[e];
            let ke = kv[e];
            let qe = qv[e];
            let k_loc = &self.k_lap_elem[e];
            let m_loc = &self.m_load_elem[e];
            for a in 0..nc {
                f_global[ns[a]] += qe * m_loc[a];
                let ra = self.red.map[ns[a]];
                if ra == u32::MAX {
                    continue;
                }
                for b in 0..nc {
                    let rb = self.red.map[ns[b]];
                    if rb == u32::MAX {
                        continue;
                    }
                    let val = ke * k_loc[a * nc + b];
                    if val != 0.0 {
                        if use_amg {
                            u_trips.push((ra as usize, rb as usize, val));
                        } else {
                            f_trips.push(Triplet::new(ra as usize, rb as usize, val));
                        }
                    }
                }
            }
        }
        let f_free = self.red.gather(&f_global);

        enum VoidSolver {
            Chol(Llt<usize, f64>),
            AmgCg(CsrMatrix<f64>, Amg<f64>, SolverOptions),
            JacCg(CsrMatrix<f64>, Jacobi<f64>, SolverOptions),
        }
        impl VoidSolver {
            fn solve(&self, rhs: &[f64]) -> Vec<f64> {
                match self {
                    Self::Chol(llt) => {
                        let bm = Mat::<f64>::from_fn(rhs.len(), 1, |i, _| rhs[i]);
                        let sol = llt.solve(&bm);
                        (0..rhs.len()).map(|i| sol[(i, 0)]).collect()
                    }
                    Self::AmgCg(csr, amg, opts) => {
                        let mut x = vec![0.0; rhs.len()];
                        let _ = cg(csr, rhs, &mut x, amg, opts);
                        x
                    }
                    Self::JacCg(csr, jac, opts) => {
                        let mut x = vec![0.0; rhs.len()];
                        let _ = cg(csr, rhs, &mut x, jac, opts);
                        x
                    }
                }
            }
        }

        let solver = if !use_amg {
            let mat = SparseColMat::<usize, f64>::try_new_from_triplets(n_free, n_free, &f_trips)
                .map_err(|e| format!("VirtualPoissonVoid matrix assembly failed: {e:?}"))?;
            let sym = SymbolicLlt::try_new(mat.symbolic(), Side::Lower)
                .map_err(|e| format!("VirtualPoissonVoid symbolic Llt failed: {e:?}"))?;
            let llt = Llt::try_new_with_symbolic(sym, mat.as_ref(), Side::Lower)
                .map_err(|e| format!("VirtualPoissonVoid numeric Llt failed: {e:?}"))?;
            VoidSolver::Chol(llt)
        } else {
            let csr = CsrMatrix::<f64>::from_triplets(n_free, n_free, &u_trips)?;
            let opts = SolverOptions {
                rtol: 1e-11,
                atol: 1e-14,
                max_iter: 5000,
                restart: 50,
                history: false,
            };
            match Amg::new(&csr, &AmgOptions::default()) {
                Ok(amg) => VoidSolver::AmgCg(csr, amg, opts),
                Err(_) => {
                    let jac = Jacobi::new(&csr)?;
                    VoidSolver::JacCg(csr, jac, opts)
                }
            }
        };

        let t_free = solver.solve(&f_free);
        let mut t_nodal = vec![0.0_f64; self.n_active_nodes];
        self.red.scatter(&t_free, &mut t_nodal);
        let virtual_compliance: f64 = f_free.iter().zip(&t_free).map(|(f, t)| f * t).sum();
        let t_max = t_free.iter().copied().fold(0.0_f64, f64::max);

        let p = self.p_norm;
        let inv_nf = 1.0 / n_free as f64;
        let mut sum_p = 0.0_f64;
        if t_max > 0.0 {
            for &ti in &t_free {
                let tp = ti.max(0.0);
                if tp > 0.0 {
                    sum_p += inv_nf * (tp / t_max).powf(p);
                }
            }
        }
        let t_agg = if t_max > 0.0 && sum_p > 0.0 {
            t_max * sum_p.powf(1.0 / p)
        } else {
            0.0
        };

        if !need_grad {
            return Ok(VirtualVoidEval {
                t_agg,
                t_max,
                virtual_compliance,
                t_nodal,
                d_t_agg_d_rho: Vec::new(),
            });
        }

        let mut d_t_agg_d_rho = vec![0.0; self.n_elems];
        if t_agg > 0.0 && sum_p > 0.0 {
            let fac = sum_p.powf(1.0 / p - 1.0);
            let rhs_adj: Vec<f64> = t_free
                .iter()
                .map(|&ti| {
                    let tp = ti.max(0.0);
                    if tp > 0.0 {
                        inv_nf * (tp / t_max).powf(p - 1.0) * fac
                    } else {
                        0.0
                    }
                })
                .collect();
            let lam_free = solver.solve(&rhs_adj);
            let mut lam_nodal = vec![0.0_f64; self.n_active_nodes];
            self.red.scatter(&lam_free, &mut lam_nodal);

            d_t_agg_d_rho = (0..self.n_elems)
                .into_par_iter()
                .map(|e| {
                    let ns = &self.elem_active_nodes[e];
                    let k_loc = &self.k_lap_elem[e];
                    let m_loc = &self.m_load_elem[e];
                    let mut lm = 0.0_f64;
                    let mut lkt = 0.0_f64;
                    for a in 0..nc {
                        let la = lam_nodal[ns[a]];
                        lm += la * m_loc[a];
                        let mut kt_a = 0.0;
                        for b in 0..nc {
                            kt_a += k_loc[a * nc + b] * t_nodal[ns[b]];
                        }
                        lkt += la * kt_a;
                    }
                    dqv[e] * lm - dkv[e] * lkt
                })
                .collect();
        }

        Ok(VirtualVoidEval {
            t_agg,
            t_max,
            virtual_compliance,
            t_nodal,
            d_t_agg_d_rho,
        })
    }

    /// Evaluates inequality constraint $(g = T_{\text{agg}} - T_{\text{limit}} \le 0,\, \partial g / \partial \bar{\boldsymbol{\rho}})$.
    pub fn eval_constraint(&self, rho_phys: &[f64], t_limit: f64) -> Result<(f64, Vec<f64>), String> {
        let ev = self.eval(rho_phys, true)?;
        Ok((ev.t_agg - t_limit, ev.d_t_agg_d_rho))
    }
}

// ============================================================================
// 5. Multi-Physics Material Interpolation Laws
// ============================================================================

/// Multi-physics material interpolation law mapping physical density $\bar{\rho} \in [0, 1]$ to
/// property value and exact derivative $(v, \partial v / \partial \bar{\rho})$.
#[derive(Clone, Debug, PartialEq)]
pub enum MaterialLaw {
    /// Modified SIMP elasticity / thermal conductivity:
    /// $E(\bar{\rho}) = E_{\min} + \bar{\rho}^p (E_0 - E_{\min})$.
    Simp { e0: f64, e_min: f64, p: f64 },
    /// RAMP interpolation (Stolpe & Svanberg 2001), keeping $E / \rho$ bounded as $\bar{\rho} \to 0$:
    /// $E(\bar{\rho}) = E_{\min} + \frac{\bar{\rho}}{1 + q(1 - \bar{\rho})}(E_0 - E_{\min})$.
    Ramp { e0: f64, e_min: f64, q: f64 },
    /// Smoothly regularized $qp$-stress relaxation factor (Bruggi 2008):
    /// $\frac{(\bar{\rho}+\delta)^{q_s}-\delta^{q_s}}{(1+\delta)^{q_s}-\delta^{q_s}}$ with
    /// $\delta = 10^{-4}$ for $0 < q_s < 1$, keeping $\eta(0)=0$, $\eta(1)=1$, and bounded
    /// derivative at $\bar{\rho} = 0$.
    StressQp { q_s: f64 },
    /// Darcy–Brinkman fluid impermeability (Borrvall & Petersson 2003), $\bar{\rho}=1$ fluid, $\bar{\rho}=0$ solid:
    /// $\alpha(\bar{\rho}) = \alpha_{\min} + (\alpha_{\max} - \alpha_{\min})\frac{q(1-\bar{\rho})}{q+\bar{\rho}}$.
    DarcyBrinkman { alpha_min: f64, alpha_max: f64, q: f64 },
    /// Nonlinear magnetic reluctivity interpolation:
    /// $\nu(\bar{\rho}, B) = \nu_0 + \bar{\rho}^p (\nu_{\text{iron}}(B) - \nu_0)$.
    NonlinearReluctivity { nu0: f64, p: f64 },
    /// Complex relative permittivity / acoustic bulk interpolation ($e^{+j\omega t}$ phasor convention,
    /// Jensen & Sigmund 2011):
    /// $\varepsilon(\bar{\rho}) = \varepsilon_{\text{void}} + \bar{\rho}(\varepsilon_{\text{solid}} - \varepsilon_{\text{void}}) - j \, 4 \, \text{loss\_imag}\, \bar{\rho}(1 - \bar{\rho})$.
    ComplexDielectric { eps_void: f64, eps_solid: f64, loss_imag: f64 },
    /// Ordered SIMP multi-material interpolation (Zuo & Saitou 2017) across ascending phase moduli
    /// spaced uniformly on $[0, 1]$.
    MultiMaterialSimp { moduli: Vec<f64>, p: f64 },
}

#[inline]
fn pow_val_deriv(x: f64, p: f64) -> (f64, f64) {
    if p == 0.0 {
        return (1.0, 0.0);
    }
    if (p - 1.0).abs() < 1e-15 {
        return (x, 1.0);
    }
    if x <= 0.0 {
        return (0.0, 0.0);
    }
    (x.powf(p), p * x.powf(p - 1.0))
}

impl MaterialLaw {
    /// Evaluates the real scalar interpolation `(value, dvalue_drho)` at `rho_bar` in `[0, 1]`.
    /// For `NonlinearReluctivity`, assumes unit normalized iron contrast (`nu_iron = 1.0`; use
    /// [`Self::eval_reluctivity`] when passing physical $\nu_{\text{iron}}(B)$). For
    /// `ComplexDielectric`, returns the real part (use [`Self::eval_complex`] for the complex value).
    pub fn eval(&self, rho_bar: f64) -> (f64, f64) {
        let x = rho_bar.clamp(0.0, 1.0);
        match self {
            MaterialLaw::Simp { e0, e_min, p } => {
                let (xp, dxp) = pow_val_deriv(x, *p);
                let span = e0 - e_min;
                (e_min + xp * span, dxp * span)
            }
            MaterialLaw::Ramp { e0, e_min, q } => {
                let den = 1.0 + q * (1.0 - x);
                let span = e0 - e_min;
                let val = e_min + (x / den) * span;
                let dval = ((1.0 + q) / (den * den)) * span;
                (val, dval)
            }
            MaterialLaw::StressQp { q_s } => {
                const DELTA: f64 = 1e-4;
                if *q_s > 0.0 && *q_s < 1.0 {
                    let d_q = DELTA.powf(*q_s);
                    let denom = (1.0 + DELTA).powf(*q_s) - d_q;
                    let val = ((x + DELTA).powf(*q_s) - d_q) / denom;
                    let dval = *q_s * (x + DELTA).powf(*q_s - 1.0) / denom;
                    (val, dval)
                } else {
                    pow_val_deriv(x, *q_s)
                }
            }
            MaterialLaw::DarcyBrinkman { alpha_min, alpha_max, q } => {
                let den = (q + x).max(1e-30);
                let span = alpha_max - alpha_min;
                let val = alpha_min + span * (q * (1.0 - x)) / den;
                let dval = -span * (q * (q + 1.0)) / (den * den);
                (val, dval)
            }
            MaterialLaw::NonlinearReluctivity { nu0, p } => {
                let (xp, dxp) = pow_val_deriv(x, *p);
                let span = 1.0 - nu0;
                (nu0 + xp * span, dxp * span)
            }
            MaterialLaw::ComplexDielectric { eps_void, eps_solid, .. } => {
                let span = eps_solid - eps_void;
                (eps_void + x * span, span)
            }
            MaterialLaw::MultiMaterialSimp { moduli, p } => {
                let m = moduli.len();
                if m == 0 {
                    return (0.0, 0.0);
                }
                if m == 1 {
                    return (moduli[0], 0.0);
                }
                let h = 1.0 / (m - 1) as f64;
                let k = ((x / h).floor() as usize).min(m - 2);
                let r_k = k as f64 * h;
                let s = ((x - r_k) / h).clamp(0.0, 1.0);
                let (sp, dsp) = pow_val_deriv(s, *p);
                let span = moduli[k + 1] - moduli[k];
                (moduli[k] + sp * span, (dsp / h) * span)
            }
        }
    }

    /// Evaluates nonlinear magnetic reluctivity `(nu, dnu_drho)` given local iron reluctivity
    /// `nu_iron(B)` [m/H].
    pub fn eval_reluctivity(&self, rho_bar: f64, nu_iron: f64) -> (f64, f64) {
        let x = rho_bar.clamp(0.0, 1.0);
        match self {
            MaterialLaw::NonlinearReluctivity { nu0, p } => {
                let (xp, dxp) = pow_val_deriv(x, *p);
                let span = nu_iron - nu0;
                (nu0 + xp * span, dxp * span)
            }
            _ => self.eval(x),
        }
    }

    /// Evaluates complex dielectric / acoustic property `(val, dval_drho)` under the $e^{+j\omega t}$
    /// phasor convention.
    pub fn eval_complex(&self, rho_bar: f64) -> (C64, C64) {
        let x = rho_bar.clamp(0.0, 1.0);
        match self {
            MaterialLaw::ComplexDielectric { eps_void, eps_solid, loss_imag } => {
                let re_span = eps_solid - eps_void;
                let re = eps_void + x * re_span;
                let im = -4.0 * loss_imag * x * (1.0 - x);
                let d_im = -4.0 * loss_imag * (1.0 - 2.0 * x);
                (C64::new(re, im), C64::new(re_span, d_im))
            }
            _ => {
                let (v, dv) = self.eval(x);
                (C64::new(v, 0.0), C64::new(dv, 0.0))
            }
        }
    }

    /// Evaluates real `(values, derivatives)` across an element density field.
    pub fn eval_slice(&self, rho_bar: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut vals = Vec::with_capacity(rho_bar.len());
        let mut derivs = Vec::with_capacity(rho_bar.len());
        for &r in rho_bar {
            let (v, dv) = self.eval(r);
            vals.push(v);
            derivs.push(dv);
        }
        (vals, derivs)
    }
}

// ============================================================================
// 6. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_vec(seed: u64, n: usize, lo: f64, hi: f64) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 11) as f64) / ((1u64 << 53) as f64);
                lo + (hi - lo) * u
            })
            .collect()
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn mma_svanberg_cantilever_m1() {
        let mut cfg = MmaConfig::with_bounds(vec![0.01; 5], vec![10.0; 5], 1).unwrap();
        cfg.move_limit = 0.5;
        let mut mma = MmaSolver::new(cfg).unwrap();
        let mut x = vec![5.0; 5];
        let w = [61.0, 37.0, 19.0, 7.0, 1.0];
        let c1 = 0.0624;

        for _ in 0..80 {
            let f0 = c1 * x.iter().sum::<f64>();
            let df0 = vec![c1; 5];
            let g1 = (0..5).map(|j| w[j] / x[j].powi(3)).sum::<f64>() - 1.0;
            let dg1: Vec<f64> = (0..5).map(|j| -3.0 * w[j] / x[j].powi(4)).collect();
            x = mma.step(&x, f0, &df0, &[g1], &[dg1]).unwrap();
        }
        let f0 = c1 * x.iter().sum::<f64>();
        assert!((f0 - 1.340).abs() < 5e-4, "expected f0 ~ 1.340, got {f0}");
    }

    #[test]
    fn mma_multi_constraint_m2_active_kkt() {
        // 1) Quadratic box with 2 strictly active constraints starting from strongly violated state
        let mut cfg = MmaConfig::with_bounds(vec![0.0, 0.0], vec![5.0, 5.0], 2).unwrap();
        cfg.move_limit = 0.2;
        let mut mma = MmaSolver::new(cfg).unwrap();
        let mut x: Vec<f64> = vec![4.5, 4.0];
        for _ in 0..80 {
            let f0 = 0.5 * ((x[0] - 3.0).powi(2) + (x[1] - 3.0).powi(2));
            let df0 = vec![x[0] - 3.0, x[1] - 3.0];
            let g = [2.0 * x[0] + x[1] - 3.0, x[0] + 2.0 * x[1] - 3.0];
            let dg = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
            x = mma.step(&x, f0, &df0, &g, &dg).unwrap();
        }
        assert!((x[0] - 1.0).abs() < 1e-6 && (x[1] - 1.0).abs() < 1e-6, "got {x:?}");

        // 2) Nonlinear circle + parabola with 2 active constraints using GCMMA
        let mut cfg2 = MmaConfig::with_bounds(vec![0.1, 0.1], vec![3.0, 3.0], 2).unwrap();
        cfg2.conservative = true;
        cfg2.move_limit = 0.4;
        let mut gcmma = MmaSolver::new(cfg2).unwrap();
        let mut x2 = vec![2.5, 2.5];
        let eval_nl = |xc: &[f64]| -> Result<(f64, Vec<f64>), String> {
            let f0 = (xc[0] - 2.0).powi(2) + (xc[1] - 0.2).powi(2);
            let g = vec![xc[0] * xc[0] + xc[1] * xc[1] - 1.0, xc[0] * xc[0] - xc[1]];
            Ok((f0, g))
        };
        for _ in 0..80 {
            let (f0, g) = eval_nl(&x2).unwrap();
            let df0 = vec![2.0 * (x2[0] - 2.0), 2.0 * (x2[1] - 0.2)];
            let dg = vec![vec![2.0 * x2[0], 2.0 * x2[1]], vec![2.0 * x2[0], -1.0]];
            x2 = gcmma.step_gcmma(&x2, f0, &df0, &g, &dg, eval_nl).unwrap();
        }
        let phi_inv = (5.0_f64.sqrt() - 1.0) * 0.5;
        let x0_exact = phi_inv.sqrt();
        assert!((x2[0] - x0_exact).abs() < 1e-7 && (x2[1] - phi_inv).abs() < 1e-7, "got {x2:?}");
    }

    #[test]
    fn mma_strongly_violated_infeasible_subproblem_and_m0() {
        // Small move limit from [5,5] with constraints x0+x1 <= 1, x0^2+x1^2 <= 1 -> slacks y_i > 0
        let mut cfg = MmaConfig::with_bounds(vec![0.0, 0.0], vec![5.0, 5.0], 2).unwrap();
        cfg.move_limit = 0.05;
        let mut mma = MmaSolver::new(cfg).unwrap();
        let mut x: Vec<f64> = vec![5.0, 5.0];
        for it in 0..70 {
            let f0 = (x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2);
            let df0 = vec![2.0 * (x[0] - 2.0), 2.0 * (x[1] - 2.0)];
            let g = [x[0] + x[1] - 1.0, x[0] * x[0] + x[1] * x[1] - 1.0];
            let dg = vec![vec![1.0, 1.0], vec![2.0 * x[0], 2.0 * x[1]]];
            x = mma.step(&x, f0, &df0, &g, &dg).unwrap();
            if it == 0 {
                assert!(mma.last_slacks().0.iter().any(|&yi| yi > 0.0));
            }
        }
        assert!((x[0] - 0.5).abs() < 1e-5 && (x[1] - 0.5).abs() < 1e-5, "got {x:?}");

        // m = 0 unconstrained with GCMMA + fixed variable test
        let mut cfg0 = MmaConfig::with_bounds(vec![0.0, 0.0, 0.4], vec![1.0, 1.0, 0.4], 0).unwrap();
        cfg0.conservative = true;
        cfg0.move_limit = 0.5;
        let mut m0 = MmaSolver::new(cfg0).unwrap();
        let mut xu = vec![0.8, 0.1, 0.4];
        let target = [0.25, 0.75, 0.4];
        let eval0 = |xc: &[f64]| -> Result<(f64, Vec<f64>), String> {
            let f0 = (0..3).map(|j| (xc[j] - target[j]).powi(2)).sum();
            Ok((f0, vec![]))
        };
        for _ in 0..50 {
            let (f0, g) = eval0(&xu).unwrap();
            let df0: Vec<f64> = (0..3).map(|j| 2.0 * (xu[j] - target[j])).collect();
            xu = m0.step_gcmma(&xu, f0, &df0, &g, &[], eval0).unwrap();
        }
        assert!((xu[0] - 0.25).abs() < 1e-4 && (xu[1] - 0.75).abs() < 1e-4 && (xu[2] - 0.4).abs() < 1e-14);
    }

    #[test]
    fn cone_filter_adjoint_and_fd() {
        let n = 120;
        let coords = lcg_vec(17, n * 3, 0.0, 2.0);
        let centroids: Vec<[f64; 3]> = coords.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let vols = lcg_vec(29, n, 0.5, 2.5);
        let filter = ConeFilter::new(&centroids, &vols, 0.65).unwrap();

        let ones = vec![0.63; n];
        let f_ones = filter.forward(&ones);
        assert!(f_ones.iter().all(|&v| (v - 0.63).abs() < 1e-13));

        let v = lcg_vec(3, n, -1.0, 1.0);
        let w = lcg_vec(5, n, -1.0, 1.0);
        let fv = filter.forward(&v);
        let ftw = filter.backward(&w);
        assert!((dot(&fv, &w) - dot(&v, &ftw)).abs() < 1e-12);

        let x = lcg_vec(11, n, 0.1, 0.9);
        // ConeFilter is strictly linear (zero FD truncation error); h = 1e-4 avoids f64
        // subtraction cancellation while keeping x +/- h*v strictly inside (0, 1).
        let h = 1e-4;
        let xp: Vec<f64> = x.iter().zip(&v).map(|(a, b)| a + h * b).collect();
        let xm: Vec<f64> = x.iter().zip(&v).map(|(a, b)| a - h * b).collect();
        let fd = (dot(&w, &filter.forward(&xp)) - dot(&w, &filter.forward(&xm))) / (2.0 * h);
        let adj = dot(&v, &ftw);
        assert!((fd - adj).abs() / fd.abs().max(1.0) < 1e-9);
    }

    fn make_2d_mesh(quads: bool) -> Mesh {
        let (nx, ny) = (4usize, 3usize);
        let mut nodes = Vec::new();
        for i in 0..=nx {
            for j in 0..=ny {
                let mut x = 2.0 * i as f64 / nx as f64;
                let mut y = 1.5 * j as f64 / ny as f64;
                if i > 0 && i < nx && j > 0 && j < ny {
                    x += 0.07 * ((i + j) as f64).sin();
                    y -= 0.06 * ((2 * i + j) as f64).cos();
                }
                // Embed in a tilted 3D plane z = 0.2*x - 0.1*y to exercise general tangent frame
                nodes.push([x, y, 0.2 * x - 0.1 * y]);
            }
        }
        let nid = |i: usize, j: usize| (i * (ny + 1) + j) as u32;
        let mut elems = Vec::new();
        for i in 0..nx {
            for j in 0..ny {
                let (n00, n10, n11, n01) = (nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1));
                if quads {
                    elems.push(vec![n00, n10, n11, n01]);
                } else {
                    elems.push(vec![n00, n10, n11]);
                    elems.push(vec![n00, n11, n01]);
                }
            }
        }
        Mesh {
            nodes,
            elems,
            shape: if quads { ElemShape::Quad4 } else { ElemShape::Tri3 },
            ..Default::default()
        }
    }

    fn make_3d_mesh(hexes: bool) -> Mesh {
        let (nx, ny, nz) = (2usize, 2usize, 2usize);
        let mut nodes = Vec::new();
        for ix in 0..=nx {
            for iy in 0..=ny {
                for iz in 0..=nz {
                    let mut p = [ix as f64, iy as f64, iz as f64];
                    if ix == 1 && iy == 1 && iz == 1 {
                        p[0] += 0.12;
                        p[1] -= 0.09;
                        p[2] += 0.11;
                    }
                    nodes.push(p);
                }
            }
        }
        let nid = |ix: usize, iy: usize, iz: usize| ((ix * (ny + 1) + iy) * (nz + 1) + iz) as u32;
        let mut elems = Vec::new();
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let h = [
                        nid(ix, iy, iz),
                        nid(ix + 1, iy, iz),
                        nid(ix + 1, iy + 1, iz),
                        nid(ix, iy + 1, iz),
                        nid(ix, iy, iz + 1),
                        nid(ix + 1, iy, iz + 1),
                        nid(ix + 1, iy + 1, iz + 1),
                        nid(ix, iy + 1, iz + 1),
                    ];
                    if hexes {
                        elems.push(h.to_vec());
                    } else {
                        elems.push(vec![h[0], h[1], h[3], h[4]]);
                        elems.push(vec![h[1], h[2], h[3], h[6]]);
                        elems.push(vec![h[1], h[4], h[5], h[6]]);
                        elems.push(vec![h[3], h[4], h[6], h[7]]);
                        elems.push(vec![h[1], h[3], h[4], h[6]]);
                    }
                }
            }
        }
        Mesh {
            nodes,
            elems,
            shape: if hexes { ElemShape::Hex8 } else { ElemShape::Tet4 },
            ..Default::default()
        }
    }

    #[test]
    fn helmholtz_filter_unstructured_all_shapes_adjoint() {
        for (mesh, r_min, seed) in [
            (make_2d_mesh(false), 0.7, 101u64),
            (make_2d_mesh(true), 0.7, 103u64),
            (make_3d_mesh(false), 1.2, 107u64),
            (make_3d_mesh(true), 1.2, 109u64),
        ] {
            let hf = UnstructuredHelmholtzFilter::new(&mesh, r_min).unwrap();
            let ne = hf.n_elems();
            let cfield = vec![0.47; ne];
            let cout = hf.forward(&cfield);
            assert!(cout.iter().all(|&v| (v - 0.47).abs() < 1e-13));

            let v = lcg_vec(seed, ne, -1.0, 1.0);
            let w = lcg_vec(seed + 1, ne, -1.0, 1.0);
            let fv = hf.forward(&v);
            let ftw = hf.backward(&w);
            let err = (dot(&fv, &w) - dot(&v, &ftw)).abs() / dot(&fv, &w).abs().max(1.0);
            assert!(err < 1e-13, "Helmholtz dot-product identity failed: err={err}");

            let x = lcg_vec(seed + 2, ne, 0.05, 0.95);
            let h = 1e-6;
            let xp: Vec<f64> = x.iter().zip(&v).map(|(a, b)| a + h * b).collect();
            let xm: Vec<f64> = x.iter().zip(&v).map(|(a, b)| a - h * b).collect();
            let fd = (dot(&w, &hf.forward(&xp)) - dot(&w, &hf.forward(&xm))) / (2.0 * h);
            let adj = dot(&v, &ftw);
            assert!((fd - adj).abs() / fd.abs().max(1.0) < 1e-9);
        }
    }

    #[test]
    fn heaviside_and_robust_triplet_adjoints() {
        let sched = BetaSchedule::default();
        assert_eq!(sched.beta_at(0), 1.0);
        assert_eq!(sched.beta_at(40), 2.0);
        assert_eq!(sched.beta_at(80), 4.0);
        assert_eq!(sched.beta_at(200), 32.0);

        let n = 40;
        let xt = lcg_vec(55, n, 0.05, 0.95);
        let v = lcg_vec(57, n, -1.0, 1.0);
        let w = lcg_vec(59, n, -1.0, 1.0);
        let proj = HeavisideProjection::new(8.0, 0.5).unwrap();
        let g = proj.backward(&xt, &w);
        let h = 1e-6;
        let xp: Vec<f64> = xt.iter().zip(&v).map(|(a, b)| a + h * b).collect();
        let xm: Vec<f64> = xt.iter().zip(&v).map(|(a, b)| a - h * b).collect();
        let fd = (dot(&w, &proj.forward(&xp)) - dot(&w, &proj.forward(&xm))) / (2.0 * h);
        assert!((fd - dot(&g, &v)).abs() / fd.abs().max(1.0) < 1e-9);

        let triplet = RobustTriplet::default();
        let we = lcg_vec(61, n, -1.0, 1.0);
        let wi = lcg_vec(63, n, -1.0, 1.0);
        let wd = lcg_vec(65, n, -1.0, 1.0);
        let gt = triplet.backward(8.0, &xt, &we, &wi, &wd);
        let (ep, ip, dp) = triplet.forward(8.0, &xp);
        let (em, im, dm) = triplet.forward(8.0, &xm);
        let jp = dot(&we, &ep) + dot(&wi, &ip) + dot(&wd, &dp);
        let jm = dot(&we, &em) + dot(&wi, &im) + dot(&wd, &dm);
        let fdt = (jp - jm) / (2.0 * h);
        assert!((fdt - dot(&gt, &v)).abs() / fdt.abs().max(1.0) < 1e-9);
    }

    #[test]
    fn langelaar_am_filter_2d_3d_adjoints() {
        // 2D overhang suppression check: unsupported floating solid at iy=2 gets suppressed
        let am2 = LangelaarAmFilter::new_2d(5, 4, BuildDirection::PosY).unwrap();
        let mut rho_over = vec![0.0; am2.n_elems()];
        rho_over[2 * 4 + 2] = 1.0; // floating element at ix=2, iy=2 with iy=1 void
        let xi_over = am2.forward(&rho_over);
        assert!(xi_over[2 * 4 + 2] < 0.02, "floating overhang was not suppressed: {}", xi_over[2 * 4 + 2]);

        // Adjoint dot-product and centered FD across 2D & 3D directions
        let am3 = LangelaarAmFilter::new_3d(4, 3, 4, BuildDirection::NegY).unwrap();
        for (am, seed) in [(&am2, 71u64), (&am3, 73u64)] {
            let len = am.n_elems();
            let rho = lcg_vec(seed, len, 0.0, 1.0);
            let v = lcg_vec(seed + 10, len, -1.0, 1.0);
            let w = lcg_vec(seed + 20, len, -1.0, 1.0);
            let bwd = am.backward(&rho, &w);
            let h = 1e-6;
            let rp: Vec<f64> = rho.iter().zip(&v).map(|(a, b)| a + h * b).collect();
            let rm: Vec<f64> = rho.iter().zip(&v).map(|(a, b)| a - h * b).collect();
            let fd = (dot(&w, &am.forward(&rp)) - dot(&w, &am.forward(&rm))) / (2.0 * h);
            let adj = dot(&bwd, &v);
            assert!((fd - adj).abs() / fd.abs().max(1.0) < 1e-7, "Langelaar FD mismatch: fd={fd}, adj={adj}");
        }
    }

    #[test]
    fn draw_direction_filter_adjoints() {
        let ext = DrawDirectionFilter::new_2d(4, 5, BuildDirection::PosY, DrawMode::Extrusion).unwrap();
        let cast_s = DrawDirectionFilter::new_2d(4, 5, BuildDirection::PosY, DrawMode::CastingSingle).unwrap();
        let cast_sp =
            DrawDirectionFilter::new_3d(3, 3, 6, BuildDirection::PosZ, DrawMode::CastingSplit { parting_layer: 3 })
                .unwrap();

        // Check undercut filling in single-sided casting: solid at iy=3 fills iy=0..=3, keeps iy=4=0
        let mut spike = vec![0.0; cast_s.n_elems()];
        spike[1 * 5 + 3] = 1.0;
        let xi_spike = cast_s.forward(&spike);
        assert!(xi_spike[1 * 5] > 0.99 && xi_spike[1 * 5 + 4] < 1e-6);

        for (n, f_ref, seed) in [
            (ext.n_elems(), &ext, 81u64),
            (cast_s.n_elems(), &cast_s, 83u64),
            (cast_sp.n_elems(), &cast_sp, 85u64),
        ] {
            let rho = lcg_vec(seed, n, 0.0, 1.0);
            let v = lcg_vec(seed + 10, n, -1.0, 1.0);
            let w = lcg_vec(seed + 20, n, -1.0, 1.0);
            let g = f_ref.backward(&rho, &w);
            let h = 1e-6;
            let rp: Vec<f64> = rho.iter().zip(&v).map(|(a, b)| a + h * b).collect();
            let rm: Vec<f64> = rho.iter().zip(&v).map(|(a, b)| a - h * b).collect();
            let fd = (dot(&w, &f_ref.forward(&rp)) - dot(&w, &f_ref.forward(&rm))) / (2.0 * h);
            let adj = dot(&g, &v);
            assert!((fd - adj).abs() / fd.abs().max(1.0) < 1e-7, "DrawDirection FD mismatch: fd={fd}, adj={adj}");
        }
    }

    #[test]
    fn material_laws_centered_fd() {
        let h = 1e-6;
        let x = 0.37;
        let laws = [
            MaterialLaw::Simp { e0: 200e9, e_min: 1e3, p: 3.0 },
            MaterialLaw::Ramp { e0: 200e9, e_min: 1e3, q: 8.0 },
            MaterialLaw::StressQp { q_s: 0.5 },
            MaterialLaw::DarcyBrinkman { alpha_min: 1e-4, alpha_max: 1e6, q: 0.1 },
            MaterialLaw::MultiMaterialSimp { moduli: vec![1e3, 70e9, 210e9], p: 3.0 },
        ];
        for law in &laws {
            let (_, dv) = law.eval(x);
            let fd = (law.eval(x + h).0 - law.eval(x - h).0) / (2.0 * h);
            assert!((dv - fd).abs() / dv.abs().max(1.0) < 1e-8);
        }

        let rel = MaterialLaw::NonlinearReluctivity { nu0: 1.0 / (4e-7 * std::f64::consts::PI), p: 3.0 };
        let nu_iron = 500.0;
        let (_, dnu) = rel.eval_reluctivity(x, nu_iron);
        let fd_nu = (rel.eval_reluctivity(x + h, nu_iron).0 - rel.eval_reluctivity(x - h, nu_iron).0) / (2.0 * h);
        assert!((dnu - fd_nu).abs() / dnu.abs().max(1.0) < 1e-8);

        let diel = MaterialLaw::ComplexDielectric { eps_void: 1.0, eps_solid: 12.0, loss_imag: 0.5 };
        let (_, dc) = diel.eval_complex(x);
        let fd_c = (diel.eval_complex(x + h).0 - diel.eval_complex(x - h).0) / (2.0 * h);
        assert!((dc - fd_c).norm() / dc.norm().max(1.0) < 1e-8);

        let qp = MaterialLaw::StressQp { q_s: 0.5 };
        let (v0, dv0) = qp.eval(0.0);
        assert_eq!(v0, 0.0);
        assert!(dv0.is_finite() && dv0 > 0.0 && dv0 < 200.0);
        let (v1, _) = qp.eval(1.0);
        assert!((v1 - 1.0).abs() < 1e-14);
    }

    #[test]
    fn mma_minmax_small_scale_gcmma_langelaar_state_and_parallel_cone() {
        // 1) Min-max slack z (a_i > 0) and tiny-scale (1e-6) IP convergence + GCMMA check
        let scale = 1e-6;
        let mut cfg = MmaConfig::with_bounds(vec![0.0, 0.0], vec![1.0, 1.0], 3).unwrap();
        cfg.a0 = 1.0;
        cfg.a = vec![1.0, 1.0, 0.0];
        cfg.conservative = true;
        cfg.move_limit = 0.3;
        let mut gcmma = MmaSolver::new(cfg).unwrap();
        let mut x = vec![0.6, 0.6];
        let eval_mm = |xc: &[f64]| -> Result<(f64, Vec<f64>), String> {
            let g0 = scale * xc[0];
            let g1 = scale * 2.0 * xc[1];
            let g2 = scale * (1.0 - xc[0] - xc[1]);
            Ok((0.0, vec![g0, g1, g2]))
        };
        for _ in 0..40 {
            let (f0, g) = eval_mm(&x).unwrap();
            let df0 = vec![0.0, 0.0];
            let dg = vec![
                vec![scale, 0.0],
                vec![0.0, 2.0 * scale],
                vec![-scale, -scale],
            ];
            x = gcmma.step_gcmma(&x, f0, &df0, &g, &dg, eval_mm).unwrap();
        }
        assert!((x[0] - 2.0 / 3.0).abs() < 1e-4 && (x[1] - 1.0 / 3.0).abs() < 1e-4, "got {x:?}");
        let (_, z) = gcmma.last_slacks();
        let expected_z = scale * (2.0 / 3.0);
        assert!(
            (z - expected_z).abs() / expected_z < 5e-2,
            "expected last_z ~ {expected_z:.3e}, got {z:.3e}"
        );

        // 2) LangelaarAmFilter validation of q_exp > 0 and forward_with_state / backward_with_state
        let bad = LangelaarAmFilter::new_3d(4, 3, 4, BuildDirection::PosZ)
            .unwrap()
            .with_params(2.0, 1e-4, 0.7);
        assert!(bad.is_err(), "expected q_exp <= 0 to be rejected");

        let am = LangelaarAmFilter::new_3d(4, 3, 4, BuildDirection::PosZ).unwrap();
        let rho = lcg_vec(91, am.n_elems(), 0.0, 1.0);
        let w = lcg_vec(93, am.n_elems(), -1.0, 1.0);
        let (xi, st) = am.forward_with_state(&rho);
        assert_eq!(xi, am.forward(&rho));
        assert_eq!(am.backward_with_state(&st, &w), am.backward(&rho, &w));

        // 3) Parallel ConeFilter path (n > 2000)
        let n_big = 2100;
        let coords = lcg_vec(17, n_big * 3, 0.0, 4.0);
        let centroids: Vec<[f64; 3]> = coords.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let vols = lcg_vec(29, n_big, 0.5, 1.5);
        let cf = ConeFilter::new(&centroids, &vols, 0.4).unwrap();
        let ones = vec![0.71; n_big];
        let fout = cf.forward(&ones);
        assert!(fout.iter().all(|&v| (v - 0.71).abs() < 1e-13));
        let v = lcg_vec(31, n_big, -1.0, 1.0);
        let w_big = lcg_vec(37, n_big, -1.0, 1.0);
        let fv = cf.forward(&v);
        let ftw = cf.backward(&w_big);
        assert!((dot(&fv, &w_big) - dot(&v, &ftw)).abs() < 1e-11);
    }

    #[test]
    fn helmholtz_amg_cg_fallback_preserves_constants_and_symmetry() {
        let mesh = make_3d_mesh(false);
        let hf_chol = UnstructuredHelmholtzFilter::new(&mesh, 1.2).unwrap();
        assert_eq!(hf_chol.solver_backend(), "cholesky");
        let hf_amg = UnstructuredHelmholtzFilter::new_with_cholesky_limit(&mesh, 1.2, 4).unwrap();
        assert_eq!(hf_amg.solver_backend(), "amg+cg");

        let ne = hf_amg.n_elems();
        let ones = vec![0.63; ne];
        let f_ones = hf_amg.forward(&ones);
        assert!(f_ones.iter().all(|&v| (v - 0.63).abs() < 1e-9), "constant mismatch: {f_ones:?}");

        let u = lcg_vec(211, ne, -1.0, 1.0);
        let v = lcg_vec(223, ne, -1.0, 1.0);
        let hu_amg = hf_amg.forward(&u);
        let hu_chol = hf_chol.forward(&u);
        for (a, b) in hu_amg.iter().zip(&hu_chol) {
            assert!((a - b).abs() < 1e-9, "amg vs cholesky diff: {a} vs {b}");
        }
        let htv = hf_amg.backward(&v);
        assert!((dot(&hu_amg, &v) - dot(&u, &htv)).abs() < 1e-9);
    }

    #[test]
    fn local_volume_cap_2d_3d_constant_and_fd_gradient() {
        let cap_2d = LocalVolumeCapFilter::from_grid_2d(4, 3, 1.0, 1.0, 1.6, 0.5, 12.0).unwrap();
        let rho_const = vec![0.42; cap_2d.n_elems()];
        let lv = cap_2d.local_volumes(&rho_const);
        assert!(lv.iter().all(|&v| (v - 0.42).abs() < 1e-13));

        let mesh3 = make_3d_mesh(false);
        let cap_3d = LocalVolumeCapFilter::from_mesh(&mesh3, 1.1, 0.6, 10.0).unwrap();
        let rho = lcg_vec(307, cap_3d.n_elems(), 0.15, 0.85);
        let (_, grad) = cap_3d.eval(&rho).unwrap();
        let eps = 1e-6;
        for idx in [0, cap_3d.n_elems() / 3, cap_3d.n_elems() - 1] {
            let mut rp = rho.clone();
            let mut rm = rho.clone();
            rp[idx] += eps;
            rm[idx] -= eps;
            let gp = cap_3d.eval(&rp).unwrap().0;
            let gm = cap_3d.eval(&rm).unwrap().0;
            let fd = (gp - gm) / (2.0 * eps);
            let rel = (grad[idx] - fd).abs() / fd.abs().max(1e-8);
            assert!(rel < 1e-5, "idx {idx}: grad={}, fd={fd}, rel={rel}", grad[idx]);
        }
    }

    #[test]
    fn voxel_projection_tet4_transpose_identity_and_langelaar_fd() {
        let mut nodes = Vec::new();
        for ix in 0..=3 {
            for iy in 0..=3 {
                for iz in 0..=3 {
                    nodes.push([ix as f64, iy as f64, iz as f64]);
                }
            }
        }
        let nid = |ix: usize, iy: usize, iz: usize| ((ix * 4 + iy) * 4 + iz) as u32;
        let mut elems = Vec::new();
        for ix in 0..3 {
            for iy in 0..3 {
                for iz in 0..3 {
                    if ix == 1 && iy == 1 && iz == 1 {
                        continue; // leave an empty void inside bbox
                    }
                    let h = [
                        nid(ix, iy, iz),
                        nid(ix + 1, iy, iz),
                        nid(ix + 1, iy + 1, iz),
                        nid(ix, iy + 1, iz),
                        nid(ix, iy, iz + 1),
                        nid(ix + 1, iy, iz + 1),
                        nid(ix + 1, iy + 1, iz + 1),
                        nid(ix, iy + 1, iz + 1),
                    ];
                    elems.push(vec![h[0], h[1], h[3], h[4]]);
                    elems.push(vec![h[1], h[2], h[3], h[6]]);
                    elems.push(vec![h[1], h[4], h[5], h[6]]);
                    elems.push(vec![h[3], h[4], h[6], h[7]]);
                    elems.push(vec![h[1], h[3], h[4], h[6]]);
                }
            }
        }
        let mesh = Mesh { nodes, elems, shape: ElemShape::Tet4, ..Default::default() };
        let proj = VoxelProjectionFilter::from_mesh(&mesh, 3, 3, 3).unwrap();
        let x = lcg_vec(401, proj.n_elems(), 0.0, 1.0);
        let y = lcg_vec(409, proj.n_voxels(), -1.0, 1.0);
        let px = proj.to_grid(&x);
        let pty = proj.to_grid_adjoint(&y);
        assert!((dot(&px, &y) - dot(&x, &pty)).abs() < 1e-12);

        let qy = proj.to_mesh(&y);
        let qtx = proj.to_mesh_adjoint(&x);
        assert!((dot(&qy, &x) - dot(&y, &qtx)).abs() < 1e-12);

        let ones = vec![1.0; proj.n_elems()];
        let round_trip = proj.to_mesh(&proj.to_grid(&ones));
        assert!(round_trip.iter().all(|&v| (v - 1.0).abs() < 1e-12));
        // Uncovered hole voxel at (1,1,1) should stay zero under to_grid
        assert!(!proj.covered_mask()[(1 * 3 + 1) * 3 + 1]);
        assert_eq!(proj.to_grid(&ones)[(1 * 3 + 1) * 3 + 1], 0.0);

        let am = LangelaarAmFilter::new_3d(3, 3, 3, BuildDirection::PosZ).unwrap();
        let rho = lcg_vec(419, proj.n_elems(), 0.1, 0.9);
        let w = lcg_vec(421, proj.n_elems(), -1.0, 1.0);
        let grad = proj.backward_langelaar(&am, &rho, &w);
        let eps = 1e-6;
        for idx in [0, proj.n_elems() / 2, proj.n_elems() - 1] {
            let mut rp = rho.clone();
            let mut rm = rho.clone();
            rp[idx] += eps;
            rm[idx] -= eps;
            let fp = dot(&proj.forward_langelaar(&am, &rp), &w);
            let fm = dot(&proj.forward_langelaar(&am, &rm), &w);
            let fd = (fp - fm) / (2.0 * eps);
            assert!((grad[idx] - fd).abs() < 1e-6, "idx {idx}: grad={}, fd={fd}", grad[idx]);
        }
    }

    #[test]
    fn virtual_poisson_void_enclosed_vs_drained_and_fd() {
        let (nx, ny, nz) = (5usize, 5usize, 5usize);
        let vp = VirtualPoissonVoidConstraint::from_grid_3d(nx, ny, nz, 1.0, 1.0, 1.0, None).unwrap();
        let idx = |ix: usize, iy: usize, iz: usize| (ix * ny + iy) * nz + iz;

        let mut rho_enclosed = vec![0.0; nx * ny * nz];
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    if ix == 0 || ix == nx - 1 || iy == 0 || iy == ny - 1 || iz == 0 || iz == nz - 1 {
                        rho_enclosed[idx(ix, iy, iz)] = 1.0;
                    }
                }
            }
        }
        let mut rho_drained = rho_enclosed.clone();
        // Carve open powder drain tunnel from center to iz = 0 face
        rho_drained[idx(2, 2, 0)] = 0.0;

        let ev_enc = vp.eval(&rho_enclosed, false).unwrap();
        let ev_drn = vp.eval(&rho_drained, false).unwrap();
        assert!(
            ev_enc.t_agg > 10.0 * ev_drn.t_agg,
            "expected enclosed void T_agg ({}) >> drained ({})",
            ev_enc.t_agg,
            ev_drn.t_agg
        );

        let rho = lcg_vec(503, vp.n_elems(), 0.05, 0.95);
        let ev = vp.eval(&rho, true).unwrap();
        let eps = 1e-6;
        for ei in [0, idx(2, 2, 2), vp.n_elems() - 1] {
            let mut rp = rho.clone();
            let mut rm = rho.clone();
            rp[ei] += eps;
            rm[ei] -= eps;
            let tp = vp.eval(&rp, false).unwrap().t_agg;
            let tm = vp.eval(&rm, false).unwrap().t_agg;
            let fd = (tp - tm) / (2.0 * eps);
            let rel = (ev.d_t_agg_d_rho[ei] - fd).abs() / fd.abs().max(1e-6);
            assert!(rel < 1e-5, "ei {ei}: adj={}, fd={fd}, rel={rel}", ev.d_t_agg_d_rho[ei]);
        }

        // Also check Tet4 mesh path
        let tet_mesh = make_3d_mesh(false);
        let vp_tet = VirtualPoissonVoidConstraint::from_mesh(&tet_mesh, None).unwrap();
        let rho_tet = lcg_vec(521, vp_tet.n_elems(), 0.1, 0.9);
        let ev_tet = vp_tet.eval(&rho_tet, true).unwrap();
        for ei in [0, vp_tet.n_elems() / 2, vp_tet.n_elems() - 1] {
            let mut rp = rho_tet.clone();
            let mut rm = rho_tet.clone();
            rp[ei] += eps;
            rm[ei] -= eps;
            let tp = vp_tet.eval(&rp, false).unwrap().t_agg;
            let tm = vp_tet.eval(&rm, false).unwrap().t_agg;
            let fd = (tp - tm) / (2.0 * eps);
            let rel = (ev_tet.d_t_agg_d_rho[ei] - fd).abs() / fd.abs().max(1e-6);
            assert!(rel < 1e-5, "tet ei {ei}: adj={}, fd={fd}, rel={rel}", ev_tet.d_t_agg_d_rho[ei]);
        }
    }
}

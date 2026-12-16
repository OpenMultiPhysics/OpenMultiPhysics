//! One-call sparse linear solve with a selectable method and preconditioner, for modules that expose the choice as
//! an option (e.g. a `linear_solver` attribute): [`LinearSolverConfig::parse`] reads specs such as `"direct"`,
//! `"cg+amg"`, `"cg+rsamg"`, `"gmres(30)+ilu(1)"`, `"bicgstab+ilu0"`, `"minres+jacobi"`, `"cocg+ssor(1.2)"`, `"amg"` or
//! `"rsamg"`. An optional `@cpu`, `@gpu` or `@auto` suffix (e.g. `"cg+jacobi@gpu"`) lets Jacobi / unpreconditioned CG and
//! BiCGStab run on the GPU ([`super::gpu`]), with a silent CPU fallback.

use std::time::Instant;

use super::accel::CpuMatrixBackend;
use super::amg::{Amg, AmgOptions, Coarsening};
use super::gpu::{self, Device, GpuKrylov};
use super::krylov::{
    IdentityPrecond, Preconditioner, SolveStats, SolverOptions, StopReason, bicgstab, cg, cocg, gmres, minres,
};
use super::precond::{Ilu, Jacobi, Ssor};
use super::rsamg::RsOptions;
use super::sparse::{CsrMatrix, Scalar, norm2};

/// Outer method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Sparse direct LU (`faer`, or native Apple Accelerate / Intel oneMKL for `f64`).
    Direct,
    /// Conjugate gradients (Hermitian positive definite).
    Cg,
    /// Conjugate orthogonal CG (complex symmetric).
    Cocg,
    /// Restarted GMRES(m) (`SolverOptions::restart`).
    Gmres,
    /// BiCGStab.
    BiCgStab,
    /// MINRES (Hermitian indefinite, HPD preconditioner).
    Minres,
    /// Stationary AMG cycles (the preconditioner setting is ignored).
    Amg,
}

/// Preconditioner of the Krylov methods.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PrecondKind {
    None,
    Jacobi,
    /// SSOR with relaxation `ω ∈ (0, 2)`.
    Ssor {
        omega: f64,
    },
    /// ILU(k).
    Ilu {
        level: usize,
    },
    /// One smoothed-aggregation AMG cycle (`LinearSolverConfig::amg`).
    Amg,
    /// One classical Ruge–Stüben AMG cycle (`LinearSolverConfig::amg` with Ruge–Stüben coarsening; its
    /// `RsOptions` are used when set there, the defaults otherwise).
    RsAmg,
}

/// Method, preconditioner and parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearSolverConfig {
    pub method: Method,
    pub precond: PrecondKind,
    pub opts: SolverOptions,
    pub amg: AmgOptions,
    /// Optional backend override for [`Method::Direct`] (`None` = auto threshold / `OMP_PDE_BACKEND`).
    pub direct_backend: Option<CpuMatrixBackend>,
    /// Where Jacobi / unpreconditioned CG and BiCGStab may run; other methods ignore it.
    pub device: Device,
}

impl Default for LinearSolverConfig {
    /// CG + SA-AMG, `rtol = 1e-8`: the method of choice for symmetric positive definite (diffusion-type) systems.
    fn default() -> Self {
        Self {
            method: Method::Cg,
            precond: PrecondKind::Amg,
            opts: SolverOptions::default(),
            amg: AmgOptions::default(),
            direct_backend: None,
            device: Device::Cpu,
        }
    }
}

impl LinearSolverConfig {
    /// Direct sparse LU.
    pub fn direct() -> Self {
        Self { method: Method::Direct, precond: PrecondKind::None, device: Device::Cpu, ..Default::default() }
    }

    /// Parses `method[(arg)][+precond[(arg)]]`, case-insensitive, `_` or space accepted instead of `+`.
    /// Methods: `direct`/`lu` (optional backend: `direct(faer)`, `direct(accelerate)`, `direct(mkl)`),
    /// `cg`/`pcg`, `cocg`, `gmres` (optional restart `gmres(m)`), `bicgstab`, `minres`, `amg`, `rsamg` (stationary
    /// Ruge–Stüben AMG cycles).
    /// Preconditioners: `none`, `jacobi`, `ssor(ω)`, `sgs` (= ssor(1)), `ilu0`, `ilu(k)` / `iluk`, `amg` (smoothed
    /// aggregation), `rsamg` / `rs` (classical Ruge–Stüben).
    /// Without a preconditioner a Krylov method gets `jacobi`.
    pub fn parse(spec: &str) -> Result<Self, String> {
        let s = spec.trim().to_ascii_lowercase().replace([' ', '_'], "+");
        let (s, device) = if let Some((body, d)) = s.rsplit_once('@') {
            (body.to_string(), Device::parse(d).ok_or_else(|| format!("unknown device '{d}' (cpu, gpu, auto)"))?)
        } else {
            (s.clone(), Device::Cpu)
        };
        let mut parts = s.split('+').filter(|p| !p.is_empty());
        let mpart = parts.next().ok_or_else(|| "empty linear solver spec".to_string())?;
        let ppart = parts.next();
        if parts.next().is_some() {
            return Err(format!("linear solver spec '{spec}': expected method[+preconditioner]"));
        }
        let (mname, marg) = split_arg_str(mpart)?;
        let mut cfg = Self::default();
        cfg.method = match mname.as_str() {
            "direct" | "lu" => Method::Direct,
            "cg" | "pcg" => Method::Cg,
            "cocg" => Method::Cocg,
            "gmres" => Method::Gmres,
            "bicgstab" | "bicgs" => Method::BiCgStab,
            "minres" => Method::Minres,
            "amg" => Method::Amg,
            "rsamg" => {
                cfg.amg = AmgOptions::ruge_stuben(RsOptions::default());
                Method::Amg
            }
            other => return Err(format!("unknown linear solver '{other}'")),
        };
        if let Some(arg) = marg {
            match cfg.method {
                Method::Gmres => {
                    let m: f64 = arg.parse().map_err(|_| format!("bad argument in '{mpart}'"))?;
                    cfg.opts.restart = m.max(1.0) as usize;
                }
                Method::Direct => {
                    cfg.direct_backend = match arg.as_str() {
                        "auto" => None,
                        "faer" => Some(CpuMatrixBackend::Faer),
                        "accelerate" | "amx" | "sme" => Some(CpuMatrixBackend::Accelerate),
                        "mkl" | "pardiso" => Some(CpuMatrixBackend::Mkl),
                        other => return Err(format!("unknown direct solver backend '{other}'")),
                    };
                }
                _ => return Err(format!("'{mname}' takes no argument")),
            }
        }
        cfg.precond = match ppart {
            None => match cfg.method {
                Method::Direct | Method::Amg => PrecondKind::None,
                _ => PrecondKind::Jacobi,
            },
            Some(p) => {
                let (pname, parg) = split_arg(p)?;
                match pname.as_str() {
                    "none" | "identity" => PrecondKind::None,
                    "jacobi" | "diag" => PrecondKind::Jacobi,
                    "ssor" => PrecondKind::Ssor { omega: parg.unwrap_or(1.0) },
                    "sgs" => PrecondKind::Ssor { omega: 1.0 },
                    "ilu" => PrecondKind::Ilu { level: parg.unwrap_or(0.0).max(0.0) as usize },
                    "ilu0" => PrecondKind::Ilu { level: 0 },
                    "ilu1" => PrecondKind::Ilu { level: 1 },
                    "ilu2" => PrecondKind::Ilu { level: 2 },
                    "ilu3" => PrecondKind::Ilu { level: 3 },
                    "amg" | "saamg" => PrecondKind::Amg,
                    "rsamg" | "rs" => PrecondKind::RsAmg,
                    other => return Err(format!("unknown preconditioner '{other}'")),
                }
            }
        };
        if let PrecondKind::Ssor { omega } = cfg.precond
            && !(omega > 0.0 && omega < 2.0)
        {
            return Err(format!("SSOR relaxation {omega} outside (0, 2)"));
        }
        cfg.device = device;
        Ok(cfg)
    }

    /// Same configuration with another relative tolerance / iteration limit.
    pub fn with_tolerance(mut self, rtol: f64, max_iter: usize) -> Self {
        self.opts.rtol = rtol;
        self.opts.max_iter = max_iter;
        self
    }
}

fn split_arg_str(p: &str) -> Result<(String, Option<String>), String> {
    if let Some(open) = p.find('(') {
        let close = p.rfind(')').ok_or_else(|| format!("missing ')' in '{p}'"))?;
        if close <= open {
            return Err(format!("bad argument in '{p}'"));
        }
        let arg = p[open + 1..close].trim().to_string();
        Ok((p[..open].to_string(), Some(arg)))
    } else {
        Ok((p.to_string(), None))
    }
}

fn split_arg(p: &str) -> Result<(String, Option<f64>), String> {
    let (name, arg) = split_arg_str(p)?;
    match arg {
        Some(a) => {
            let v: f64 = a.parse().map_err(|_| format!("bad argument in '{p}'"))?;
            Ok((name, Some(v)))
        }
        None => Ok((name, None)),
    }
}

/// Builds a preconditioner for `a`.
pub fn build_preconditioner<T: Scalar>(
    a: &CsrMatrix<T>,
    kind: PrecondKind,
    amg: &AmgOptions,
) -> Result<Box<dyn Preconditioner<T>>, String> {
    Ok(match kind {
        PrecondKind::None => Box::new(IdentityPrecond),
        PrecondKind::Jacobi => Box::new(Jacobi::new(a)?),
        PrecondKind::Ssor { omega } => Box::new(Ssor::new(a, omega)?),
        PrecondKind::Ilu { level } => Box::new(Ilu::new(a, level)?),
        PrecondKind::Amg => Box::new(Amg::new(a, amg)?),
        PrecondKind::RsAmg => {
            let o = match amg.coarsening {
                Coarsening::RugeStuben(_) => amg.clone(),
                Coarsening::Aggregation => AmgOptions::ruge_stuben(RsOptions::default()),
            };
            Box::new(Amg::new(a, &o)?)
        }
    })
}

/// Solves `A x = b` (initial guess in `x`) with the configured method. The returned statistics include the
/// preconditioner setup in `solve_time`. Non-convergence is reported in the statistics, not as an error; errors are
/// setup failures (singular direct factorization, zero diagonal, ...).
pub fn solve<T: Scalar>(
    a: &CsrMatrix<T>,
    b: &[T],
    x: &mut [T],
    cfg: &LinearSolverConfig,
) -> Result<SolveStats, String> {
    let t0 = Instant::now();
    if a.nrows() != a.ncols() || b.len() != a.nrows() || x.len() != a.ncols() {
        return Err(format!("linear solve: sizes A {}x{}, b {}, x {}", a.nrows(), a.ncols(), b.len(), x.len()));
    }
    let mut stats = match cfg.method {
        Method::Direct => {
            let method_label = if a.nrows() == 0 {
                "direct(faer lu)"
            } else {
                let lu = T::direct_lu_with_backend(a, cfg.direct_backend)?;
                x.copy_from_slice(b);
                T::direct_lu_solve(&lu, x);
                if x.iter().any(|v| !v.is_finite()) {
                    return Err("direct_solve: the matrix is singular (non-finite solution)".into());
                }
                T::direct_lu_label(&lu)
            };
            let mut r = vec![T::zero(); b.len()];
            a.residual(b, x, &mut r);
            let rn = norm2(&r);
            let bn = norm2(b);
            SolveStats {
                method: method_label.into(),
                converged: true,
                reason: StopReason::Converged,
                iterations: 0,
                residual_norm: rn,
                rhs_norm: bn,
                relative_residual: rn / if bn > 0.0 { bn } else { 1.0 },
                history: Vec::new(),
                solve_time: 0.0,
            }
        }
        Method::Amg => Amg::new(a, &cfg.amg)?.solve(b, x, &cfg.opts),
        m => {
            // GPU path (Jacobi / unpreconditioned CG and BiCGStab); None: no adapter, below the size threshold,
            // unsupported scalar or breakdown, so the CPU solve below runs (from the improved iterate)
            let gpu_stats = if cfg.device != Device::Cpu {
                let kind = match m {
                    Method::Cg => Some(GpuKrylov::Cg),
                    Method::BiCgStab => Some(GpuKrylov::BiCgStab),
                    _ => None,
                };
                let jacobi = match cfg.precond {
                    PrecondKind::None => Some(false),
                    PrecondKind::Jacobi => Some(true),
                    _ => None,
                };
                match (kind, jacobi) {
                    (Some(k), Some(j)) => gpu::try_solve(a, b, x, k, j, &cfg.opts, cfg.device),
                    _ => None,
                }
            } else {
                None
            };
            if let Some(st) = gpu_stats {
                st
            } else {
                let p = build_preconditioner(a, cfg.precond, &cfg.amg)?;
                let p: &dyn Preconditioner<T> = p.as_ref();
                match m {
                    Method::Cg => cg(a, b, x, p, &cfg.opts),
                    Method::Cocg => cocg(a, b, x, p, &cfg.opts),
                    Method::Gmres => gmres(a, b, x, p, &cfg.opts),
                    Method::BiCgStab => bicgstab(a, b, x, p, &cfg.opts),
                    Method::Minres => minres(a, b, x, p, &cfg.opts),
                    Method::Direct | Method::Amg => unreachable!(),
                }
            }
        }
    };
    stats.solve_time = t0.elapsed().as_secs_f64();
    Ok(stats)
}

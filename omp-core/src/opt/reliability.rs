//! Structural reliability analysis: FORM, SORM, line / importance / directional / subset sampling.
//!
//! # Problem
//!
//! Inputs `X` (physical space) have marginals `F_i` and a correlation matrix. The limit state
//! `G(x)` is positive when the structure is safe and `G(x) <= 0` is failure; the failure
//! probability is `P_f = P(G(X) <= 0)` and the generalized reliability index `beta = -Phi^{-1}(P_f)`.
//!
//! # Transformation (Nataf)
//!
//! [`StdNormalMap`] maps independent standard normals `U` to `X` through the Gaussian copula of
//! [`GaussianCopula`]: `Z = L U` (`R = L L^T`, the latent normal-score correlation), `X_i = F_i^{-1}(Phi(Z_i))`.
//! With `nataf = true` the physical Pearson correlations `rho_ij` are converted to `R_ij` by solving the
//! Nataf (1962) integral equation `rho_ij = E[(X_i - mu_i)(X_j - mu_j)] / (sigma_i sigma_j)`
//! (closed forms for Normal / Uniform pairs, Gauss-Hermite quadrature otherwise). In standard-normal space
//! `G_u(u) = G(x(u))`. Tail accuracy is limited by `Phi(u)` in double precision (`|u| <~ 7.5`).
//!
//! # FORM (first-order reliability)
//!
//! The design point `u*` is the point of `G_u = 0` closest to the origin, `beta = sign(G_u(0)) |u*|`,
//! `alpha = -grad G_u / |grad G_u|` (unit vector towards failure, `alpha_i^2` = importance factors),
//! `P_f ~ Phi(-beta)`. It is found with the Hasofer-Lind-Rackwitz-Fiessler iteration
//! `u_{k+1} = [(grad G . u_k - G) / |grad G|^2] grad G`, optionally with the improved line search of
//! Zhang & Der Kiureghian (1995): step `lambda = 2^{-j}` accepted when the merit function
//! `m(u) = 0.5 |u - (grad G . u / |grad G|^2) grad G|^2 + c |G|`, `c = 2|u|/|grad G| + 10` (in `G / G_scale`
//! units) decreases sufficiently. Gradients are central differences in `u` space, or an analytic
//! (AD) gradient in `x` space chained through the Jacobian of the transformation.
//!
//! # SORM (second-order reliability)
//!
//! With the Hessian `H` of `G_u` at `u*` and an orthonormal tangent basis `t_a` of the plane normal to
//! `alpha`, the principal curvatures `kappa_i` of the limit-state surface are the eigenvalues of
//! `K_ab = t_a^T H t_b / |grad G_u|` (a positive `kappa` makes the safe domain larger: `G = beta - u_n + kappa u_1^2 / 2`).
//! * Breitung (1984): `P_f = Phi(-beta) prod (1 + beta kappa_i)^{-1/2}`.
//! * Hohenbichler-Rackwitz (1988): `beta` replaced by `psi(beta) = phi(beta) / Phi(-beta)` in the product.
//! * Tvedt (1990) three-term: `A_1 + A_2 + A_3` with `A_1 =` Breitung, `A_2 = [beta Phi(-beta) - phi(beta)]
//!   (P_0 - P_1)`, `A_3 = (beta + 1) [beta Phi(-beta) - phi(beta)] (P_0 - Re P_2)`,
//!   `P_0 = prod (1 + beta kappa)^{-1/2}`, `P_1 = prod (1 + (beta + 1) kappa)^{-1/2}`,
//!   `P_2 = prod (1 + (beta + i) kappa)^{-1/2}`.
//!
//! The Hessian is taken from values (central differences) or, when an analytic gradient is available,
//! from differences of gradients.
//!
//! # Sampling methods
//!
//! * [`ispud`]: line sampling along `alpha` (Harbitz 1986): `v ~ N(0, I_{n-1})` in the tangent plane, the root
//!   `s(v)` of `G_u(v + s alpha) = 0` nearest the design point, `P_f = E[Phi(-s(v))]`. Exact (zero variance)
//!   for a linear limit state.
//! * [`importance_sampling`]: `h = N(u*, sigma^2 I)`, `P_f = E_h[1(G <= 0) phi_n(u) / h(u)]`.
//! * [`directional_sampling`]: uniform directions `a` on the sphere, first root `r(a)` of `G_u(r a) = 0`,
//!   `P_f = E[1 - F_{chi^2_n}(r^2)]`.
//! * [`subset_simulation`]: `P_f = prod P(F_i | F_{i-1})` with adaptive thresholds at conditional level `p_0`,
//!   modified Metropolis-Hastings chains, Au & Beck coefficient of variation.
//! * [`crude_mc`]: indicator Monte Carlo with Clopper-Pearson interval.

use crate::model::Project;
use crate::opt::copula::{GaussianCopula, ln_gamma, norm_cdf, norm_inv_cdf, norm_pdf};
use crate::opt::engine::uncertain_overrides;
use crate::opt::kpi::eval_constraint_margin;
use crate::opt::mc::reliability_stats;
use crate::opt::schema::{CmpOp, CorrelationSpec, McSetup, ReliabilityMethod, ReliabilitySettings, UncertainVar};
use crate::run::{EvalMode, EvalOptions, EvalRequest, STOPPED, run_eval_batch_map_with_options};
use faer::{Mat, Side};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use serde::Serialize;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

// ---------------------------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------------------------

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn std_normal_vec(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    (0..n).map(|_| rng.sample::<f64, _>(StandardNormal)).collect()
}

/// Sample mean and unbiased sample standard deviation.
fn mean_std(v: &[f64]) -> (f64, f64) {
    let n = v.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let m = v.iter().sum::<f64>() / n as f64;
    if n < 2 {
        return (m, 0.0);
    }
    let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n as f64 - 1.0);
    (m, var.max(0.0).sqrt())
}

/// Regularized upper incomplete gamma function `Q(a, x) = Gamma(a, x) / Gamma(a)` (series for
/// `x < a + 1`, Lentz continued fraction otherwise). `Q(n/2, r^2/2)` is the `chi^2_n` survival function at `r^2`.
pub fn gamma_q(a: f64, x: f64) -> f64 {
    if !(a > 0.0) || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 1.0;
    }
    if x.is_infinite() {
        return 0.0;
    }
    let ln_pref = -x + a * x.ln() - ln_gamma(a);
    if x < a + 1.0 {
        let mut ap = a;
        let mut del = 1.0 / a;
        let mut sum = del;
        for _ in 0..1000 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-16 {
                break;
            }
        }
        (1.0 - sum * ln_pref.exp()).clamp(0.0, 1.0)
    } else {
        let tiny = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..1000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-16 {
                break;
            }
        }
        (ln_pref.exp() * h).clamp(0.0, 1.0)
    }
}

// ---------------------------------------------------------------------------------------------
// transformation to standard-normal space
// ---------------------------------------------------------------------------------------------

/// Isoprobabilistic map between independent standard normals `u` and physical inputs `x`
/// (Nataf / Gaussian copula, see the module docs).
#[derive(Clone, Debug)]
pub struct StdNormalMap {
    cop: GaussianCopula,
    warning: Option<String>,
}

impl StdNormalMap {
    /// Builds the map. `nataf = true`: `corr` holds physical Pearson correlations (Nataf integral
    /// equation); `false`: normal-score correlations (see [`GaussianCopula::new`]).
    pub fn new(vars: &[UncertainVar], corr: &CorrelationSpec, nataf: bool) -> Result<Self, String> {
        let (cop, warning) =
            if nataf { GaussianCopula::new_nataf(vars, corr)? } else { GaussianCopula::new(vars, corr)? };
        Ok(Self { cop, warning })
    }

    /// Warning about clamped / repaired correlations, if any.
    pub fn warning(&self) -> Option<&str> {
        self.warning.as_deref()
    }

    pub fn dim(&self) -> usize {
        self.cop.dim()
    }

    /// Latent normal-score correlation matrix `R` actually used (after the Nataf adjustment).
    pub fn latent_correlation(&self) -> &Mat<f64> {
        &self.cop.corr_matrix
    }

    /// `x(u)`: physical inputs for independent standard normals `u`.
    pub fn u_to_x(&self, u: &[f64]) -> Vec<f64> {
        let p: Vec<f64> = u.iter().map(|&z| norm_cdf(z.clamp(-37.0, 37.0)).clamp(1e-300, 1.0 - 1e-16)).collect();
        self.cop.to_physical_from_unit(&p)
    }

    /// `u(x) = L^{-1} Phi^{-1}(F(x))`.
    pub fn x_to_u(&self, x: &[f64]) -> Vec<f64> {
        self.cop.to_std_normal_from_physical(x)
    }

    /// Jacobian `J[i][j] = dx_i / du_j` by central differences of the (cheap, analytic) map.
    pub fn jacobian(&self, u: &[f64]) -> Vec<Vec<f64>> {
        let n = u.len();
        let h = 1e-5;
        let mut jac = vec![vec![0.0; n]; n];
        for j in 0..n {
            let mut up = u.to_vec();
            let mut um = u.to_vec();
            up[j] += h;
            um[j] -= h;
            let xp = self.u_to_x(&up);
            let xm = self.u_to_x(&um);
            for i in 0..n {
                jac[i][j] = (xp[i] - xm[i]) / (2.0 * h);
            }
        }
        jac
    }
}

// ---------------------------------------------------------------------------------------------
// limit state
// ---------------------------------------------------------------------------------------------

type BatchFn<'a> = dyn Fn(&[Vec<f64>]) -> Result<Vec<f64>, String> + 'a;
type GradFn<'a> = dyn Fn(&[f64]) -> Result<Vec<f64>, String> + 'a;

/// Limit-state function `G(x)` in physical space (failure for `G <= 0`), evaluated in batches so
/// that finite-difference stencils and sample sets run in parallel when `G` is a model run.
/// Counts its evaluations and can abort at a wall-clock deadline.
pub struct LimitState<'a> {
    batch: Box<BatchFn<'a>>,
    grad: Option<Box<GradFn<'a>>>,
    n_evals: Cell<usize>,
    deadline: Option<Instant>,
    aborted: Cell<bool>,
}

impl<'a> LimitState<'a> {
    /// Serial evaluation of a pure function.
    pub fn from_fn(f: impl Fn(&[f64]) -> f64 + 'a) -> Self {
        Self::from_batch(move |xs: &[Vec<f64>]| Ok(xs.iter().map(|x| f(x.as_slice())).collect()))
    }

    /// Parallel (bounded rayon pool) evaluation of a pure function.
    pub fn from_fn_par(f: impl Fn(&[f64]) -> f64 + Sync + Send + 'a) -> Self {
        Self::from_batch(move |xs: &[Vec<f64>]| {
            use rayon::prelude::*;
            Ok(crate::opt::opt_par_install(|| xs.par_iter().map(|x| f(x.as_slice())).collect::<Vec<f64>>()))
        })
    }

    /// Batch evaluation closure (one value per row of `xs`, an error aborts the analysis).
    pub fn from_batch(f: impl Fn(&[Vec<f64>]) -> Result<Vec<f64>, String> + 'a) -> Self {
        Self { batch: Box::new(f), grad: None, n_evals: Cell::new(0), deadline: None, aborted: Cell::new(false) }
    }

    /// Adds an analytic (for example AD) gradient `dG/dx` in physical space.
    pub fn with_gradient(mut self, g: impl Fn(&[f64]) -> Result<Vec<f64>, String> + 'a) -> Self {
        self.grad = Some(Box::new(g));
        self
    }

    /// Aborts with an error once `deadline` has passed.
    pub fn with_deadline(mut self, deadline: Instant) -> Self {
        self.deadline = Some(deadline);
        self
    }

    pub fn has_gradient(&self) -> bool {
        self.grad.is_some()
    }

    /// Number of limit-state evaluations so far.
    pub fn n_evals(&self) -> usize {
        self.n_evals.get()
    }

    fn is_aborted(&self) -> bool {
        self.aborted.get()
    }

    pub fn eval_batch(&self, xs: &[Vec<f64>]) -> Result<Vec<f64>, String> {
        if xs.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(dl) = self.deadline
            && Instant::now() >= dl
        {
            self.aborted.set(true);
            return Err("max_wall_s reached".into());
        }
        self.n_evals.set(self.n_evals.get() + xs.len());
        match (self.batch)(xs) {
            Ok(v) => {
                if v.len() != xs.len() {
                    return Err("limit-state batch returned the wrong number of values".into());
                }
                if let Some(bad) = v.iter().position(|g| !g.is_finite()) {
                    return Err(format!("limit state evaluated non-finite at x = {:?}", xs[bad]));
                }
                Ok(v)
            }
            Err(e) => {
                if e == STOPPED {
                    self.aborted.set(true);
                }
                Err(e)
            }
        }
    }

    pub fn eval(&self, x: &[f64]) -> Result<f64, String> {
        Ok(self.eval_batch(&[x.to_vec()])?[0])
    }

    fn grad_x(&self, x: &[f64]) -> Option<Result<Vec<f64>, String>> {
        self.grad.as_ref().map(|g| g(x))
    }

    /// `G_u(u)` for a batch of standard-normal points.
    fn eval_u_batch(&self, map: &StdNormalMap, us: &[Vec<f64>]) -> Result<Vec<f64>, String> {
        let xs: Vec<Vec<f64>> = us.iter().map(|u| map.u_to_x(u)).collect();
        self.eval_batch(&xs)
    }
}

/// Value and gradient of `G_u` at `u`.
fn value_and_grad(ls: &LimitState, map: &StdNormalMap, u: &[f64], h: f64) -> Result<(f64, Vec<f64>), String> {
    let n = u.len();
    if ls.has_gradient() {
        let x = map.u_to_x(u);
        let g = ls.eval(&x)?;
        let gx = ls.grad_x(&x).ok_or("no gradient")??;
        if gx.len() != n || gx.iter().any(|v| !v.is_finite()) {
            return Err("analytic gradient has the wrong length or is not finite".into());
        }
        let jac = map.jacobian(u);
        let gu: Vec<f64> = (0..n).map(|j| (0..n).map(|i| gx[i] * jac[i][j]).sum()).collect();
        return Ok((g, gu));
    }
    let mut pts: Vec<Vec<f64>> = Vec::with_capacity(2 * n + 1);
    pts.push(u.to_vec());
    for j in 0..n {
        let mut up = u.to_vec();
        up[j] += h;
        pts.push(up);
        let mut um = u.to_vec();
        um[j] -= h;
        pts.push(um);
    }
    let vals = ls.eval_u_batch(map, &pts)?;
    let grad: Vec<f64> = (0..n).map(|j| (vals[1 + 2 * j] - vals[2 + 2 * j]) / (2.0 * h)).collect();
    Ok((vals[0], grad))
}

// ---------------------------------------------------------------------------------------------
// FORM
// ---------------------------------------------------------------------------------------------

/// Settings of the design-point search.
#[derive(Clone, Debug)]
pub struct FormSettings {
    pub max_iter: usize,
    /// Relative tolerance of `|G| / G_scale` at the design point.
    pub tol_g: f64,
    /// Tolerance of the distance of `u` from the line `u = (u . alpha) alpha`, relative to `max(1, |u|)`.
    pub tol_u: f64,
    /// Central-difference step in `u` space.
    pub fd_step: f64,
    /// Improved HL-RF line search (Zhang & Der Kiureghian 1995) instead of plain HL-RF.
    pub improved: bool,
    /// Maximum step halvings of the line search.
    pub line_search_max: usize,
    /// Armijo constant of the line search.
    pub armijo: f64,
    /// Optional starting point in physical space (default: the mean-like origin `u = 0`).
    pub start: Option<Vec<f64>>,
}

impl Default for FormSettings {
    fn default() -> Self {
        Self {
            max_iter: 50,
            tol_g: 1e-7,
            tol_u: 1e-6,
            fd_step: 1e-3,
            improved: true,
            line_search_max: 10,
            armijo: 1e-4,
            start: None,
        }
    }
}

/// Result of the design-point search.
#[derive(Clone, Debug, Serialize)]
pub struct FormResult {
    /// Signed reliability index (negative when the origin of `u` space is already in the failure domain).
    pub beta: f64,
    /// `Phi(-beta)`.
    pub pf: f64,
    pub u_star: Vec<f64>,
    pub x_star: Vec<f64>,
    /// Unit vector from the origin towards the failure domain, `-grad G_u / |grad G_u|`.
    pub alpha: Vec<f64>,
    /// Importance factors `alpha_i^2` (sum to one).
    pub importance: Vec<f64>,
    /// `G` at the design point (about zero when converged).
    pub g_star: f64,
    /// `grad G_u` at the design point.
    pub grad_u: Vec<f64>,
    /// `G` at the origin of `u` space.
    pub g_origin: f64,
    pub iterations: usize,
    pub converged: bool,
    /// `|u|` after every iteration.
    pub beta_history: Vec<f64>,
    pub n_evals: usize,
    pub warnings: Vec<String>,
}

/// Searches the design point with (improved) HL-RF. See the module docs for the algorithm.
pub fn form(ls: &LimitState, map: &StdNormalMap, set: &FormSettings) -> Result<FormResult, String> {
    let n = map.dim();
    let evals0 = ls.n_evals();
    let h = set.fd_step;
    let mut u: Vec<f64> = match &set.start {
        Some(x) => {
            if x.len() != n {
                return Err(format!("FORM start point has {} entries, expected {n}", x.len()));
            }
            map.x_to_u(x)
        }
        None => vec![0.0; n],
    };
    let starts_at_origin = u.iter().all(|&v| v == 0.0);
    let (mut g, mut grad) = value_and_grad(ls, map, &u, h)?;
    let g_origin = if starts_at_origin { g } else { ls.eval(&map.u_to_x(&vec![0.0; n]))? };
    let scale = g_origin.abs().max(norm(&grad)).max(1e-300);
    let mut warnings: Vec<String> = Vec::new();
    if let Some(w) = map.warning() {
        warnings.push(w.to_string());
    }
    if g_origin <= 0.0 {
        warnings.push(
            "the origin of standard-normal space (mean-like point) is in the failure domain; beta is negative".into(),
        );
    }

    let mut history: Vec<f64> = Vec::new();
    let mut converged = false;
    let mut it = 0usize;
    loop {
        let gn2 = dot(&grad, &grad);
        if gn2 <= 1e-300 || !gn2.is_finite() {
            return Err("limit-state gradient vanished at the iterate: the design point search cannot continue (flat limit state?)".into());
        }
        let gn = gn2.sqrt();
        let dotu = dot(&grad, &u);
        let un = norm(&u);
        history.push(un);
        let perp: Vec<f64> = u.iter().zip(grad.iter()).map(|(ui, gi)| ui - dotu / gn2 * gi).collect();
        if g.abs() <= set.tol_g * scale && norm(&perp) <= set.tol_u * un.max(1.0) {
            converged = true;
            break;
        }
        if it >= set.max_iter {
            break;
        }
        // HL-RF target point and direction
        let coef = (dotu - g) / gn2;
        let d: Vec<f64> = grad.iter().zip(u.iter()).map(|(gi, ui)| coef * gi - ui).collect();
        let (u_new, g_new, grad_new) = if set.improved {
            let c = 2.0 * un * scale / gn + 10.0;
            let s_inv = 1.0 / scale;
            let merit = |uu: &[f64], gg: f64, gr: &[f64]| -> f64 {
                let gr2 = dot(gr, gr).max(1e-300);
                let k = dot(gr, uu) / gr2;
                let perp2: f64 = uu.iter().zip(gr.iter()).map(|(a, b)| (a - k * b) * (a - k * b)).sum();
                0.5 * perp2 + c * gg.abs() * s_inv
            };
            let m0 = merit(&u, g, &grad);
            let dd = dot(&d, &d);
            let mut lam = 1.0;
            let mut accepted: Option<(Vec<f64>, f64, Vec<f64>)> = None;
            let mut best: Option<(f64, Vec<f64>, f64, Vec<f64>)> = None;
            for _ in 0..=set.line_search_max {
                let ut: Vec<f64> = u.iter().zip(d.iter()).map(|(a, b)| a + lam * b).collect();
                match value_and_grad(ls, map, &ut, h) {
                    Ok((gt, grt)) if dot(&grt, &grt) > 1e-300 => {
                        let mt = merit(&ut, gt, &grt);
                        if mt <= m0 - set.armijo * lam * dd {
                            accepted = Some((ut, gt, grt));
                            break;
                        }
                        if best.as_ref().is_none_or(|b| mt < b.0) {
                            best = Some((mt, ut, gt, grt));
                        }
                    }
                    Ok(_) => {}
                    Err(e) => {
                        if ls.is_aborted() {
                            return Err(e);
                        }
                    }
                }
                lam *= 0.5;
            }
            match accepted.or_else(|| best.map(|b| (b.1, b.2, b.3))) {
                Some(t) => t,
                None => return Err("improved HL-RF line search found no valid limit-state evaluation".into()),
            }
        } else {
            let ut: Vec<f64> = u.iter().zip(d.iter()).map(|(a, b)| a + b).collect();
            let (gt, grt) = value_and_grad(ls, map, &ut, h)?;
            (ut, gt, grt)
        };
        let step: Vec<f64> = u_new.iter().zip(u.iter()).map(|(a, b)| a - b).collect();
        let stalled = norm(&step) <= 1e-14 * (1.0 + un);
        u = u_new;
        g = g_new;
        grad = grad_new;
        it += 1;
        if stalled {
            // evaluate convergence once more with the (unchanged) iterate
            history.push(norm(&u));
            let gn2b = dot(&grad, &grad);
            let dotu2 = dot(&grad, &u);
            let perp2: f64 =
                u.iter().zip(grad.iter()).map(|(ui, gi)| (ui - dotu2 / gn2b * gi).powi(2)).sum::<f64>().sqrt();
            converged = g.abs() <= 10.0 * set.tol_g * scale && perp2 <= 10.0 * set.tol_u * norm(&u).max(1.0);
            break;
        }
    }

    let gnorm = norm(&grad);
    let beta_abs = norm(&u);
    let beta = if g_origin > 0.0 { beta_abs } else { -beta_abs };
    let alpha: Vec<f64> = grad.iter().map(|&gi| -gi / gnorm).collect();
    let importance: Vec<f64> = alpha.iter().map(|a| a * a).collect();
    if !converged {
        warnings.push(format!(
            "FORM did not converge in {it} iterations (|G|/scale = {:.2e}); consider a smaller/larger fd_step or more iterations",
            g.abs() / scale
        ));
    }
    Ok(FormResult {
        beta,
        pf: norm_cdf(-beta),
        x_star: map.u_to_x(&u),
        u_star: u,
        alpha,
        importance,
        g_star: g,
        grad_u: grad,
        g_origin,
        iterations: it,
        converged,
        beta_history: history,
        n_evals: ls.n_evals() - evals0,
        warnings,
    })
}

// ---------------------------------------------------------------------------------------------
// SORM
// ---------------------------------------------------------------------------------------------

/// Settings of the second-order analysis.
#[derive(Clone, Debug)]
pub struct SormSettings {
    /// Central-difference step of the Hessian in `u` space.
    pub fd_step: f64,
}

impl Default for SormSettings {
    fn default() -> Self {
        Self { fd_step: 2e-2 }
    }
}

/// Second-order failure-probability approximations at the FORM design point.
#[derive(Clone, Debug, Serialize)]
pub struct SormResult {
    /// Principal curvatures of the limit-state surface at `u*` (see the module docs for the sign).
    pub curvatures: Vec<f64>,
    pub pf_breitung: f64,
    pub pf_hohenbichler_rackwitz: f64,
    pub pf_tvedt: f64,
    pub beta_breitung: f64,
    pub beta_hohenbichler_rackwitz: f64,
    pub beta_tvedt: f64,
    /// Hessian of `G_u` at `u*`.
    pub hessian_u: Vec<Vec<f64>>,
    pub n_evals: usize,
    pub warnings: Vec<String>,
}

/// Orthonormal basis of the hyperplane normal to the unit vector `alpha` (`n - 1` vectors).
pub fn tangent_basis(alpha: &[f64]) -> Vec<Vec<f64>> {
    let n = alpha.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| alpha[a].abs().total_cmp(&alpha[b].abs()));
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(n.saturating_sub(1));
    for &k in &order {
        if basis.len() + 1 >= n {
            break;
        }
        let mut v = vec![0.0; n];
        v[k] = 1.0;
        for _ in 0..2 {
            let a = dot(&v, alpha);
            for i in 0..n {
                v[i] -= a * alpha[i];
            }
            for t in &basis {
                let c = dot(&v, t);
                for i in 0..n {
                    v[i] -= c * t[i];
                }
            }
        }
        let nv = norm(&v);
        if nv > 1e-8 {
            for x in v.iter_mut() {
                *x /= nv;
            }
            basis.push(v);
        }
    }
    basis
}

/// `prod_j (1 + (b + i*im) kappa_j)^{-1/2}` as a complex number `(re, im)`.
fn prod_inv_sqrt(beta: f64, im: f64, kappas: &[f64]) -> Option<(f64, f64)> {
    let mut log_mod = 0.0;
    let mut arg = 0.0;
    for &k in kappas {
        let re = 1.0 + beta * k;
        let imag = im * k;
        if re <= 0.0 {
            return None;
        }
        log_mod += 0.5 * (re * re + imag * imag).ln();
        arg += imag.atan2(re);
    }
    let m = (-0.5 * log_mod).exp();
    let a = -0.5 * arg;
    Some((m * a.cos(), m * a.sin()))
}

/// Hessian of `G_u` at `u` from values (central differences) or, when `ls` has an analytic gradient,
/// from central differences of the gradient.
fn hessian_u(ls: &LimitState, map: &StdNormalMap, u: &[f64], g0: f64, h: f64) -> Result<Vec<Vec<f64>>, String> {
    let n = u.len();
    let mut hess = vec![vec![0.0; n]; n];
    if ls.has_gradient() {
        let hg = h.min(1e-3);
        for j in 0..n {
            let mut up = u.to_vec();
            up[j] += hg;
            let mut um = u.to_vec();
            um[j] -= hg;
            let (_, gp) = value_and_grad(ls, map, &up, hg)?;
            let (_, gm) = value_and_grad(ls, map, &um, hg)?;
            for i in 0..n {
                hess[i][j] = (gp[i] - gm[i]) / (2.0 * hg);
            }
        }
    } else {
        let mut pts: Vec<Vec<f64>> = Vec::new();
        for i in 0..n {
            let mut up = u.to_vec();
            up[i] += h;
            pts.push(up);
            let mut um = u.to_vec();
            um[i] -= h;
            pts.push(um);
        }
        let n_diag = pts.len();
        for i in 0..n {
            for j in (i + 1)..n {
                for (si, sj) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                    let mut p = u.to_vec();
                    p[i] += si * h;
                    p[j] += sj * h;
                    pts.push(p);
                }
            }
        }
        let vals = ls.eval_u_batch(map, &pts)?;
        for i in 0..n {
            hess[i][i] = (vals[2 * i] - 2.0 * g0 + vals[2 * i + 1]) / (h * h);
        }
        let mut k = n_diag;
        for i in 0..n {
            for j in (i + 1)..n {
                let v = (vals[k] - vals[k + 1] - vals[k + 2] + vals[k + 3]) / (4.0 * h * h);
                hess[i][j] = v;
                hess[j][i] = v;
                k += 4;
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            let s = 0.5 * (hess[i][j] + hess[j][i]);
            hess[i][j] = s;
            hess[j][i] = s;
        }
    }
    Ok(hess)
}

/// Curvatures of the limit-state surface at the design point from the Hessian of `G_u`.
pub fn curvatures_from_hessian(hess: &[Vec<f64>], alpha: &[f64], grad_norm: f64) -> Result<Vec<f64>, String> {
    let n = alpha.len();
    let tan = tangent_basis(alpha);
    let m = tan.len();
    if m == 0 {
        return Ok(Vec::new());
    }
    let ht: Vec<Vec<f64>> =
        tan.iter().map(|t| (0..n).map(|i| (0..n).map(|j| hess[i][j] * t[j]).sum()).collect()).collect();
    let k = Mat::<f64>::from_fn(m, m, |a, b| 0.5 * (dot(&tan[a], &ht[b]) + dot(&tan[b], &ht[a])) / grad_norm);
    let evd =
        k.self_adjoint_eigen(Side::Lower).map_err(|_| "curvature matrix eigendecomposition failed".to_string())?;
    let ev = evd.S().column_vector();
    let mut kappas: Vec<f64> = (0..m).map(|i| ev[i]).collect();
    kappas.sort_by(|a, b| a.total_cmp(b));
    Ok(kappas)
}

/// Breitung, Hohenbichler-Rackwitz and Tvedt failure probabilities from `beta` and curvatures.
fn sorm_formulas(beta: f64, kappas: &[f64], warnings: &mut Vec<String>) -> (f64, f64, f64) {
    let phi_b = norm_pdf(beta);
    let q = norm_cdf(-beta);
    let p0 = prod_inv_sqrt(beta, 0.0, kappas).map(|c| c.0);
    let breitung = match p0 {
        Some(p) => q * p,
        None => {
            warnings.push("Breitung: 1 + beta*kappa <= 0 for a curvature; the asymptotic formula is invalid".into());
            f64::NAN
        }
    };
    let psi = if q > 0.0 { phi_b / q } else { beta };
    let hr = match prod_inv_sqrt(psi, 0.0, kappas) {
        Some(c) => q * c.0,
        None => {
            warnings.push("Hohenbichler-Rackwitz: 1 + psi*kappa <= 0 for a curvature".into());
            f64::NAN
        }
    };
    let tvedt = match (p0, prod_inv_sqrt(beta + 1.0, 0.0, kappas), prod_inv_sqrt(beta, 1.0, kappas)) {
        (Some(p0), Some(p1), Some(p2)) => {
            let c = beta * q - phi_b;
            q * p0 + c * (p0 - p1.0) + (beta + 1.0) * c * (p0 - p2.0)
        }
        _ => {
            warnings.push("Tvedt: 1 + (beta + 1)*kappa <= 0 for a curvature; the three-term formula is invalid".into());
            f64::NAN
        }
    };
    (breitung, hr, tvedt)
}

fn beta_of(pf: f64) -> f64 {
    if pf.is_finite() && pf > 0.0 && pf < 1.0 { -norm_inv_cdf(pf) } else { f64::NAN }
}

/// SORM at the FORM design point `form`.
pub fn sorm(ls: &LimitState, map: &StdNormalMap, form: &FormResult, set: &SormSettings) -> Result<SormResult, String> {
    if form.beta <= 0.0 {
        return Err("SORM requires beta > 0 (origin of standard-normal space in the safe domain)".into());
    }
    let evals0 = ls.n_evals();
    let hess = hessian_u(ls, map, &form.u_star, form.g_star, set.fd_step)?;
    let gnorm = norm(&form.grad_u);
    let kappas = curvatures_from_hessian(&hess, &form.alpha, gnorm)?;
    let mut warnings = Vec::new();
    let (br, hr, tv) = sorm_formulas(form.beta, &kappas, &mut warnings);
    Ok(SormResult {
        curvatures: kappas,
        pf_breitung: br,
        pf_hohenbichler_rackwitz: hr,
        pf_tvedt: tv,
        beta_breitung: beta_of(br),
        beta_hohenbichler_rackwitz: beta_of(hr),
        beta_tvedt: beta_of(tv),
        hessian_u: hess,
        n_evals: ls.n_evals() - evals0,
        warnings,
    })
}

// ---------------------------------------------------------------------------------------------
// sampling methods
// ---------------------------------------------------------------------------------------------

/// Settings shared by the sampling methods.
#[derive(Clone, Debug)]
pub struct SamplingSettings {
    /// Samples (lines, directions, importance samples, samples per subset level).
    pub n_samples: usize,
    pub seed: u64,
    /// Standard deviation of the importance density (importance sampling).
    pub sigma: f64,
    /// Conditional probability per level (subset simulation).
    pub p0: f64,
    pub max_levels: usize,
    /// Largest radius / distance searched along a line or ray.
    pub r_max: f64,
    /// Marching step of the bracket search along a line or ray.
    pub march_step: f64,
    /// Evaluation batch size (crude Monte Carlo, importance sampling).
    pub batch: usize,
}

impl Default for SamplingSettings {
    fn default() -> Self {
        Self {
            n_samples: 1000,
            seed: 42,
            sigma: 1.0,
            p0: 0.1,
            max_levels: 15,
            r_max: 10.0,
            march_step: 0.5,
            batch: 2048,
        }
    }
}

/// Result of a sampling-based failure-probability estimate.
#[derive(Clone, Debug, Serialize)]
pub struct SamplingResult {
    pub method: String,
    pub pf: f64,
    /// Estimated coefficient of variation of `pf` (0 when `pf = 0`).
    pub cov: f64,
    pub std_error: f64,
    pub ci95: [f64; 2],
    /// `-Phi^{-1}(pf)`.
    pub beta: f64,
    pub n_samples: usize,
    pub n_evals: usize,
    /// Samples with `G <= 0` (indicator methods) or lines / rays with a root (line and directional sampling).
    pub n_hits: usize,
    /// Intermediate thresholds of subset simulation.
    pub levels: Vec<f64>,
    pub notes: Vec<String>,
}

fn finish_sampling(
    method: &str,
    pf: f64,
    std_error: f64,
    n_samples: usize,
    n_evals: usize,
    n_hits: usize,
    levels: Vec<f64>,
    notes: Vec<String>,
) -> SamplingResult {
    let cov = if pf > 0.0 { std_error / pf } else { 0.0 };
    SamplingResult {
        method: method.to_string(),
        pf,
        cov,
        std_error,
        ci95: [(pf - 1.96 * std_error).max(0.0), (pf + 1.96 * std_error).min(1.0)],
        beta: if pf > 0.0 && pf < 1.0 { -norm_inv_cdf(pf) } else { f64::NAN },
        n_samples,
        n_evals,
        n_hits,
        levels,
        notes,
    }
}

/// Crude Monte Carlo with the exact Clopper-Pearson 95 % interval.
pub fn crude_mc(ls: &LimitState, map: &StdNormalMap, set: &SamplingSettings) -> Result<SamplingResult, String> {
    let n = map.dim();
    let evals0 = ls.n_evals();
    let total = set.n_samples.max(1);
    let mut rng = ChaCha8Rng::seed_from_u64(set.seed);
    let mut fails = 0usize;
    let mut done = 0usize;
    while done < total {
        let b = set.batch.max(1).min(total - done);
        let us: Vec<Vec<f64>> = (0..b).map(|_| std_normal_vec(&mut rng, n)).collect();
        let g = ls.eval_u_batch(map, &us)?;
        fails += g.iter().filter(|&&v| v <= 0.0).count();
        done += b;
    }
    let (pf, ci, beta) = reliability_stats(fails, total);
    let se = (pf * (1.0 - pf) / total as f64).sqrt();
    let mut r =
        finish_sampling("crude Monte Carlo", pf, se, total, ls.n_evals() - evals0, fails, Vec::new(), Vec::new());
    r.ci95 = ci;
    if fails > 0 {
        r.beta = beta;
    }
    if fails < 10 {
        r.notes.push(format!("only {fails} failures in {total} samples: the estimate is unreliable"));
    }
    Ok(r)
}

/// Importance sampling with the Gaussian density `N(u*, sigma^2 I)` centered at the design point.
pub fn importance_sampling(
    ls: &LimitState,
    map: &StdNormalMap,
    u_star: &[f64],
    set: &SamplingSettings,
) -> Result<SamplingResult, String> {
    let n = map.dim();
    if u_star.len() != n {
        return Err("design point has the wrong dimension".into());
    }
    let evals0 = ls.n_evals();
    let total = set.n_samples.max(2);
    let sigma = set.sigma.max(0.05);
    let mut rng = ChaCha8Rng::seed_from_u64(set.seed);
    let mut weights: Vec<f64> = Vec::with_capacity(total);
    let mut hits = 0usize;
    let mut done = 0usize;
    while done < total {
        let b = set.batch.max(1).min(total - done);
        let us: Vec<Vec<f64>> = (0..b)
            .map(|_| {
                let z = std_normal_vec(&mut rng, n);
                z.iter().zip(u_star.iter()).map(|(zi, si)| si + sigma * zi).collect()
            })
            .collect();
        let g = ls.eval_u_batch(map, &us)?;
        for (u, gv) in us.iter().zip(g.iter()) {
            if *gv <= 0.0 {
                hits += 1;
                let d2: f64 = u.iter().zip(u_star.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
                // phi_n(u) / h(u), h = N(u*, sigma^2 I)
                let lw = n as f64 * sigma.ln() - 0.5 * dot(u, u) + 0.5 * d2 / (sigma * sigma);
                weights.push(lw.exp());
            } else {
                weights.push(0.0);
            }
        }
        done += b;
    }
    let (pf, sd) = mean_std(&weights);
    let se = sd / (total as f64).sqrt();
    let mut notes = Vec::new();
    if hits == 0 {
        notes.push("no sample reached the failure domain; check the design point / sigma".into());
    }
    Ok(finish_sampling(
        "importance sampling at the design point",
        pf,
        se,
        total,
        ls.n_evals() - evals0,
        hits,
        Vec::new(),
        notes,
    ))
}

/// Per-line state of the lock-step root search.
struct LineState {
    a: f64,
    fa: f64,
    b: f64,
    fb: f64,
    side: i8,
    done: bool,
    root: Option<f64>,
}

/// Finds for every line `u(s) = origin_i + s dir_i` a root of `G_u` by bracket marching from `s0`
/// (towards failure when `G(s0) > 0`, towards safety otherwise) followed by Illinois regula falsi,
/// evaluating all active lines as one batch per step. `None` when no sign change within `|s - s0| <= range`.
fn line_roots(
    ls: &LimitState,
    map: &StdNormalMap,
    origins: &[Vec<f64>],
    dirs: &[Vec<f64>],
    s0: f64,
    step: f64,
    range: f64,
    g_scale: f64,
) -> Result<Vec<Option<f64>>, String> {
    let m = origins.len();
    let point =
        |i: usize, s: f64| -> Vec<f64> { origins[i].iter().zip(dirs[i].iter()).map(|(o, d)| o + s * d).collect() };
    let tol_f = 1e-9 * g_scale;
    let f0 = ls.eval_u_batch(map, &(0..m).map(|i| point(i, s0)).collect::<Vec<_>>())?;
    let mut st: Vec<LineState> = Vec::with_capacity(m);
    let mut march_dir: Vec<f64> = vec![1.0; m];
    let mut s_cur: Vec<f64> = vec![s0; m];
    let mut f_cur: Vec<f64> = f0.clone();
    for i in 0..m {
        let f = f0[i];
        let mut state = LineState { a: s0, fa: f, b: s0, fb: f, side: 0, done: false, root: None };
        if f.abs() <= tol_f {
            state.done = true;
            state.root = Some(s0);
        }
        march_dir[i] = if f > 0.0 { 1.0 } else { -1.0 };
        st.push(state);
    }
    // marching stage
    let n_march = (range / step).ceil() as usize + 1;
    let mut bracketed: Vec<bool> = st.iter().map(|s| s.done).collect();
    let mut marching: Vec<usize> = (0..m).filter(|&i| !st[i].done).collect();
    for _ in 0..n_march {
        if marching.is_empty() {
            break;
        }
        let mut idx: Vec<usize> = Vec::new();
        let mut pts: Vec<Vec<f64>> = Vec::new();
        for &i in &marching {
            let s_next = s_cur[i] + march_dir[i] * step;
            if (s_next - s0).abs() > range + 1e-12 {
                continue;
            }
            idx.push(i);
            pts.push(point(i, s_next));
        }
        if idx.is_empty() {
            break;
        }
        let f = ls.eval_u_batch(map, &pts)?;
        let mut still: Vec<usize> = Vec::new();
        for (k, &i) in idx.iter().enumerate() {
            let s_next = s_cur[i] + march_dir[i] * step;
            let fv = f[k];
            let crossed = (f_cur[i] > 0.0) != (fv > 0.0) || fv.abs() <= tol_f;
            if crossed {
                // safe point has f > 0
                if f_cur[i] > 0.0 {
                    st[i].a = s_cur[i];
                    st[i].fa = f_cur[i];
                    st[i].b = s_next;
                    st[i].fb = fv;
                } else {
                    st[i].a = s_next;
                    st[i].fa = fv.max(1e-300);
                    st[i].b = s_cur[i];
                    st[i].fb = f_cur[i];
                }
                if fv.abs() <= tol_f {
                    st[i].done = true;
                    st[i].root = Some(s_next);
                }
                bracketed[i] = true;
            } else {
                s_cur[i] = s_next;
                f_cur[i] = fv;
                still.push(i);
            }
        }
        marching = still;
    }
    // Illinois refinement
    let mut active: Vec<usize> = (0..m).filter(|&i| bracketed[i] && !st[i].done).collect();
    for _ in 0..60 {
        if active.is_empty() {
            break;
        }
        let mut pts: Vec<Vec<f64>> = Vec::with_capacity(active.len());
        let mut cs: Vec<f64> = Vec::with_capacity(active.len());
        for &i in &active {
            let s = &st[i];
            let mut c = (s.a * s.fb - s.b * s.fa) / (s.fb - s.fa);
            let (lo, hi) = if s.a < s.b { (s.a, s.b) } else { (s.b, s.a) };
            if !c.is_finite() || c <= lo || c >= hi {
                c = 0.5 * (s.a + s.b);
            }
            cs.push(c);
            pts.push(point(i, c));
        }
        let f = ls.eval_u_batch(map, &pts)?;
        let mut next: Vec<usize> = Vec::new();
        for (k, &i) in active.iter().enumerate() {
            let c = cs[k];
            let fc = f[k];
            let s = &mut st[i];
            if fc.abs() <= tol_f {
                s.done = true;
                s.root = Some(c);
                continue;
            }
            if fc > 0.0 {
                s.a = c;
                s.fa = fc;
                if s.side == 1 {
                    s.fb *= 0.5;
                }
                s.side = 1;
            } else {
                s.b = c;
                s.fb = fc;
                if s.side == -1 {
                    s.fa *= 0.5;
                }
                s.side = -1;
            }
            if (s.b - s.a).abs() <= 1e-10 * (1.0 + s.a.abs()) {
                s.done = true;
                s.root = Some(c);
                continue;
            }
            next.push(i);
        }
        active = next;
    }
    for i in 0..m {
        if bracketed[i] && st[i].root.is_none() {
            st[i].root = Some(0.5 * (st[i].a + st[i].b));
        }
    }
    Ok(st.into_iter().map(|s| s.root).collect())
}

/// ISPUD (Harbitz 1986): line sampling along the design-point direction. See the module docs.
pub fn ispud(
    ls: &LimitState,
    map: &StdNormalMap,
    form: &FormResult,
    set: &SamplingSettings,
) -> Result<SamplingResult, String> {
    if form.beta <= 0.0 {
        return Err("ISPUD requires a design point with beta > 0".into());
    }
    let n = map.dim();
    let evals0 = ls.n_evals();
    let tan = tangent_basis(&form.alpha);
    let total = if tan.is_empty() { 1 } else { set.n_samples.max(2) };
    let mut rng = ChaCha8Rng::seed_from_u64(set.seed);
    let mut origins: Vec<Vec<f64>> = Vec::with_capacity(total);
    for _ in 0..total {
        let mut v = vec![0.0; n];
        for t in &tan {
            let z: f64 = rng.sample(StandardNormal);
            for i in 0..n {
                v[i] += z * t[i];
            }
        }
        origins.push(v);
    }
    let dirs: Vec<Vec<f64>> = vec![form.alpha.clone(); total];
    let g_scale = form.g_origin.abs().max(norm(&form.grad_u)).max(1e-300);
    let roots = line_roots(ls, map, &origins, &dirs, form.beta, set.march_step, set.r_max + form.beta, g_scale)?;
    let mut p: Vec<f64> = Vec::with_capacity(total);
    let mut found = 0usize;
    for r in &roots {
        match r {
            Some(s) => {
                p.push(norm_cdf(-s));
                found += 1;
            }
            None => p.push(0.0),
        }
    }
    let (pf, sd) = mean_std(&p);
    let se = sd / (total as f64).sqrt();
    let mut notes = Vec::new();
    if found < total {
        notes.push(format!(
            "{} of {total} lines had no limit-state crossing within the search range (contribution 0)",
            total - found
        ));
    }
    Ok(finish_sampling(
        "ISPUD (design-point line sampling)",
        pf,
        se,
        total,
        ls.n_evals() - evals0,
        found,
        Vec::new(),
        notes,
    ))
}

/// Directional simulation with uniformly distributed directions.
pub fn directional_sampling(
    ls: &LimitState,
    map: &StdNormalMap,
    set: &SamplingSettings,
) -> Result<SamplingResult, String> {
    let n = map.dim();
    let evals0 = ls.n_evals();
    let total = set.n_samples.max(2);
    let g0 = ls.eval(&map.u_to_x(&vec![0.0; n]))?;
    if g0 <= 0.0 {
        return Err("directional simulation requires the origin of standard-normal space in the safe domain".into());
    }
    let mut rng = ChaCha8Rng::seed_from_u64(set.seed);
    let mut dirs: Vec<Vec<f64>> = Vec::with_capacity(total);
    for _ in 0..total {
        let mut z = std_normal_vec(&mut rng, n);
        let nz = norm(&z).max(1e-300);
        for v in z.iter_mut() {
            *v /= nz;
        }
        dirs.push(z);
    }
    let origins: Vec<Vec<f64>> = vec![vec![0.0; n]; total];
    // scale for the tolerance: G at the origin
    let roots = line_roots(ls, map, &origins, &dirs, 0.0, set.march_step, set.r_max, g0.abs())?;
    let mut p: Vec<f64> = Vec::with_capacity(total);
    let mut found = 0usize;
    for r in &roots {
        match r {
            Some(rad) => {
                p.push(gamma_q(0.5 * n as f64, 0.5 * rad * rad));
                found += 1;
            }
            None => p.push(0.0),
        }
    }
    let (pf, sd) = mean_std(&p);
    let se = sd / (total as f64).sqrt();
    let mut notes = Vec::new();
    if found < total {
        notes.push(format!(
            "{} of {total} directions had no crossing within r <= {} (contribution 0)",
            total - found,
            set.r_max
        ));
    }
    Ok(finish_sampling("directional simulation", pf, se, total, ls.n_evals() - evals0, found, Vec::new(), notes))
}

/// Au & Beck (2001) correlation factor `gamma` of the indicator sequence of `n_c` chains of length `n_s`.
fn chain_correlation_factor(ind: &[f64], n_c: usize, n_s: usize, p: f64) -> f64 {
    let n = (n_c * n_s) as f64;
    let r0 = p * (1.0 - p);
    if r0 <= 1e-300 || n_s < 2 {
        return 0.0;
    }
    let mut gamma = 0.0;
    for k in 1..n_s {
        let mut s = 0.0;
        for j in 0..n_c {
            for l in 0..(n_s - k) {
                s += ind[j * n_s + l] * ind[j * n_s + l + k];
            }
        }
        let rk = s / (n - (k * n_c) as f64) - p * p;
        gamma += (1.0 - (k * n_c) as f64 / n) * rk / r0;
    }
    2.0 * gamma
}

/// Subset simulation (Au & Beck 2001) with component-wise modified Metropolis-Hastings (uniform proposal of width 2).
pub fn subset_simulation(
    ls: &LimitState,
    map: &StdNormalMap,
    set: &SamplingSettings,
) -> Result<SamplingResult, String> {
    let n = map.dim();
    let evals0 = ls.n_evals();
    let p0 = set.p0.clamp(0.02, 0.5);
    let n_c = ((p0 * set.n_samples.max(20) as f64).round() as usize).max(2);
    let n_s = (1.0 / p0).round() as usize;
    let total = n_c * n_s;
    let mut rng = ChaCha8Rng::seed_from_u64(set.seed);
    let mut u: Vec<Vec<f64>> = (0..total).map(|_| std_normal_vec(&mut rng, n)).collect();
    let mut g = ls.eval_u_batch(map, &u)?;
    let mut pf = 1.0;
    let mut d2 = 0.0;
    let mut levels: Vec<f64> = Vec::new();
    let mut notes = Vec::new();
    let mut converged = false;
    for level in 0..set.max_levels.max(1) {
        let mut order: Vec<usize> = (0..total).collect();
        order.sort_by(|&a, &b| g[a].total_cmp(&g[b]));
        let b = 0.5 * (g[order[n_c - 1]] + g[order[n_c]]);
        if b <= 0.0 {
            let ind: Vec<f64> = g.iter().map(|&v| if v <= 0.0 { 1.0 } else { 0.0 }).collect();
            let p = ind.iter().sum::<f64>() / total as f64;
            pf *= p;
            if p > 0.0 {
                let gam = if level == 0 { 0.0 } else { chain_correlation_factor(&ind, n_c, n_s, p) };
                d2 += (1.0 - p) / (p * total as f64) * (1.0 + gam);
            }
            levels.push(0.0);
            converged = true;
            break;
        }
        levels.push(b);
        let ind: Vec<f64> = g.iter().map(|&v| if v <= b { 1.0 } else { 0.0 }).collect();
        let gam = if level == 0 { 0.0 } else { chain_correlation_factor(&ind, n_c, n_s, p0) };
        d2 += (1.0 - p0) / (p0 * total as f64) * (1.0 + gam);
        pf *= p0;
        // chains from the n_c lowest samples
        let mut chains_u: Vec<Vec<Vec<f64>>> = Vec::with_capacity(n_c);
        let mut chains_g: Vec<Vec<f64>> = Vec::with_capacity(n_c);
        for &i in order.iter().take(n_c) {
            chains_u.push(vec![u[i].clone()]);
            chains_g.push(vec![g[i]]);
        }
        for _ in 1..n_s {
            let mut cand: Vec<Vec<f64>> = Vec::with_capacity(n_c);
            for c in 0..n_c {
                let cur = chains_u[c].last().unwrap();
                let mut next = cur.clone();
                for j in 0..n {
                    let xi = cur[j] + rng.random_range(-1.0..1.0);
                    let acc = (-0.5 * (xi * xi - cur[j] * cur[j])).exp();
                    if rng.random::<f64>() < acc {
                        next[j] = xi;
                    }
                }
                cand.push(next);
            }
            let gc = ls.eval_u_batch(map, &cand)?;
            for c in 0..n_c {
                if gc[c] <= b {
                    chains_u[c].push(cand[c].clone());
                    chains_g[c].push(gc[c]);
                } else {
                    let lu = chains_u[c].last().unwrap().clone();
                    let lg = *chains_g[c].last().unwrap();
                    chains_u[c].push(lu);
                    chains_g[c].push(lg);
                }
            }
        }
        u = chains_u.into_iter().flatten().collect();
        g = chains_g.into_iter().flatten().collect();
    }
    if !converged {
        notes.push(format!(
            "subset simulation did not reach G <= 0 in {} levels; pf is an upper bound of the explored levels",
            set.max_levels
        ));
    }
    let se = pf * d2.max(0.0).sqrt();
    let mut r = finish_sampling("subset simulation", pf, se, total, ls.n_evals() - evals0, 0, levels, notes);
    r.n_hits = r.levels.len();
    Ok(r)
}

// ---------------------------------------------------------------------------------------------
// driver
// ---------------------------------------------------------------------------------------------

/// Combined result of a reliability analysis.
#[derive(Clone, Debug, Serialize)]
pub struct ReliabilityResult {
    pub var_names: Vec<String>,
    pub constraint: String,
    pub method: String,
    pub form: Option<FormResult>,
    pub sorm: Option<SormResult>,
    pub sampling: Option<SamplingResult>,
    pub n_evals: usize,
    pub wall_time: f64,
    pub warnings: Vec<String>,
}

/// Runs the analysis selected by `settings.method` on a prepared limit state.
pub fn analyze(
    ls: &LimitState,
    vars: &[UncertainVar],
    corr: &CorrelationSpec,
    settings: &ReliabilitySettings,
) -> Result<ReliabilityResult, String> {
    let t0 = Instant::now();
    let map = StdNormalMap::new(vars, corr, settings.nataf)?;
    let mut warnings: Vec<String> = Vec::new();
    let fset = FormSettings {
        max_iter: settings.max_iter.max(1),
        fd_step: settings.fd_step.max(1e-8),
        improved: settings.improved_hlrf,
        ..Default::default()
    };
    let needs_dp = !matches!(
        settings.method,
        ReliabilityMethod::Directional | ReliabilityMethod::Subset | ReliabilityMethod::MonteCarlo
    );
    let form_res = match form(ls, &map, &fset) {
        Ok(r) => {
            warnings.extend(r.warnings.iter().cloned());
            Some(r)
        }
        Err(e) => {
            if needs_dp || ls.is_aborted() {
                return Err(e);
            }
            warnings.push(format!("FORM skipped: {e}"));
            None
        }
    };
    let sset = SamplingSettings { n_samples: settings.n_samples.max(2), seed: settings.seed, ..Default::default() };
    let mut sorm_res = None;
    let mut sampling = None;
    match settings.method {
        ReliabilityMethod::Form => {}
        ReliabilityMethod::Sorm => {
            if let Some(f) = &form_res {
                let r = sorm(ls, &map, f, &SormSettings { fd_step: settings.hessian_step.max(1e-6) })?;
                warnings.extend(r.warnings.iter().cloned());
                sorm_res = Some(r);
            }
        }
        ReliabilityMethod::Ispud => {
            sampling = Some(ispud(ls, &map, form_res.as_ref().ok_or("no design point")?, &sset)?)
        }
        ReliabilityMethod::ImportanceSampling => {
            sampling = Some(importance_sampling(ls, &map, &form_res.as_ref().ok_or("no design point")?.u_star, &sset)?)
        }
        ReliabilityMethod::Directional => sampling = Some(directional_sampling(ls, &map, &sset)?),
        ReliabilityMethod::Subset => sampling = Some(subset_simulation(ls, &map, &sset)?),
        ReliabilityMethod::MonteCarlo => sampling = Some(crude_mc(ls, &map, &sset)?),
    }
    if let Some(s) = &sampling {
        warnings.extend(s.notes.iter().cloned());
    }
    Ok(ReliabilityResult {
        var_names: vars.iter().map(|v| v.param.clone()).collect(),
        constraint: String::new(),
        method: format!("{:?}", settings.method),
        form: form_res,
        sorm: sorm_res,
        sampling,
        n_evals: ls.n_evals(),
        wall_time: t0.elapsed().as_secs_f64(),
        warnings,
    })
}

/// Reliability analysis of limit state `settings.constraint` of a Monte Carlo setup: every limit-state
/// evaluation is a model run (`EvalMode::KpiOnly`) with the uncertain parameters overridden, in parallel
/// batches. `G = -margin` (see [`ReliabilitySettings`]).
pub fn run_reliability_with_setup(
    project: &Project,
    setup: &McSetup,
    settings: &ReliabilitySettings,
    cancel: &AtomicBool,
) -> Result<ReliabilityResult, String> {
    if setup.vars.is_empty() {
        return Err("reliability analysis requires at least one uncertain variable".into());
    }
    let con = setup.constraints.get(settings.constraint).ok_or_else(|| {
        format!(
            "constraint index {} out of range ({} constraint(s) defined)",
            settings.constraint,
            setup.constraints.len()
        )
    })?;
    if con.op == CmpOp::Eq {
        return Err("an equality constraint is not a limit state; use '<=' or '>='".into());
    }
    let deadline = Instant::now() + std::time::Duration::from_secs_f64(settings.max_wall_s.clamp(1.0, 3600.0));
    let vars = &setup.vars;
    let eval_opts = EvalOptions {
        selected_channels: None,
        compute_cad_kpis: crate::opt::kpi::expressions_need_cad_kpis(&[con.expr.as_str()]),
    };
    let ls = LimitState::from_batch(|xs: &[Vec<f64>]| {
        if cancel.load(Ordering::Relaxed) {
            return Err(STOPPED.to_string());
        }
        let reqs: Vec<EvalRequest> = xs
            .iter()
            .enumerate()
            .map(|(k, x)| EvalRequest {
                id: k,
                overrides: uncertain_overrides(project, vars, x),
                mode: EvalMode::KpiOnly,
            })
            .collect();
        let out: Vec<Result<f64, String>> =
            run_eval_batch_map_with_options(project, &reqs, &eval_opts, cancel, None, |_, req, out| {
            if let Some(e) = &out.result.error {
                return Err(e.clone());
            }
            eval_constraint_margin(con, &out.result, &req.overrides).map(|m| -m)
        });
        out.into_iter().collect()
    })
    .with_deadline(deadline);
    let mut res = analyze(&ls, vars, &setup.correlations, settings)?;
    res.constraint = con.name.clone();
    Ok(res)
}

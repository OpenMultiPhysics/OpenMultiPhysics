//! Krylov subspace solvers for sparse linear systems `A x = b` (real or complex):
//!
//! * [`cg`]: preconditioned conjugate gradients for Hermitian positive definite `A` and preconditioner
//!   (Hestenes & Stiefel 1952; Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed. 2003, Alg. 9.1).
//! * [`cocg`]: conjugate orthogonal CG for complex *symmetric* `A = A^T` (van der Vorst & Melissen 1990), e.g. damped
//!   Helmholtz operators; identical to CG for real matrices.
//! * [`gmres`]: restarted GMRES(m) with right preconditioning, modified Gram–Schmidt Arnoldi and complex Givens
//!   rotations (Saad & Schultz 1986; Saad 2003, Alg. 9.5). Minimizes the true residual, for any nonsingular `A`.
//! * [`bicgstab`]: BiCGStab with right preconditioning (van der Vorst 1992; Saad 2003, Alg. 7.7), nonsymmetric `A`.
//! * [`minres`]: preconditioned MINRES for Hermitian (possibly indefinite) `A` with a Hermitian positive definite
//!   preconditioner (Paige & Saunders 1975; Elman, Silvester & Wathen 2014, Alg. 4.1).
//!
//! All solvers start from the initial guess in `x`, stop when `||b - A x||_2 <= max(rtol ||b||_2, atol)`, and verify
//! this with the *true* residual: when the recurrence estimate says converged but the true residual does not, the
//! method restarts from the current iterate (counts towards `max_iter`). [`SolveStats::history`] records the relative
//! residual estimate after every iteration (index 0: initial residual).

use std::time::Instant;

use super::sparse::{CsrMatrix, Scalar, axpy, dot, dotu, norm2, xpby};

/// Linear operator `y = A x` (a matrix or a matrix-free operator).
pub trait LinearOperator<T: Scalar>: Sync {
    /// Number of rows (= length of `y`).
    fn nrows(&self) -> usize;
    /// Number of columns (= length of `x`).
    fn ncols(&self) -> usize;
    /// `y = A x`.
    fn apply(&self, x: &[T], y: &mut [T]);
}

impl<T: Scalar> LinearOperator<T> for CsrMatrix<T> {
    fn nrows(&self) -> usize {
        CsrMatrix::nrows(self)
    }
    fn ncols(&self) -> usize {
        CsrMatrix::ncols(self)
    }
    fn apply(&self, x: &[T], y: &mut [T]) {
        self.spmv(x, y)
    }
}

/// Preconditioner `z = M^{-1} r`. Must be a fixed linear map for CG / MINRES / GMRES (all preconditioners in
/// [`super::precond`] and [`super::amg`] are).
pub trait Preconditioner<T: Scalar>: Sync {
    /// `z = M^{-1} r` (`z` need not be zeroed by the caller).
    fn apply(&self, r: &[T], z: &mut [T]);
    /// Short name for logs and statistics.
    fn name(&self) -> String {
        "custom".into()
    }
}

/// No preconditioning (`M = I`).
#[derive(Clone, Copy, Debug, Default)]
pub struct IdentityPrecond;

impl<T: Scalar> Preconditioner<T> for IdentityPrecond {
    fn apply(&self, r: &[T], z: &mut [T]) {
        z.copy_from_slice(r);
    }
    fn name(&self) -> String {
        "none".into()
    }
}

impl<T: Scalar, P: Preconditioner<T> + ?Sized> Preconditioner<T> for Box<P> {
    fn apply(&self, r: &[T], z: &mut [T]) {
        (**self).apply(r, z)
    }
    fn name(&self) -> String {
        (**self).name()
    }
}

impl<T: Scalar, P: Preconditioner<T> + ?Sized> Preconditioner<T> for &P {
    fn apply(&self, r: &[T], z: &mut [T]) {
        (**self).apply(r, z)
    }
    fn name(&self) -> String {
        (**self).name()
    }
}

/// Stopping and restart parameters shared by all iterative solvers.
#[derive(Clone, Debug, PartialEq)]
pub struct SolverOptions {
    /// Relative tolerance on `||b - A x||_2 / ||b||_2`.
    pub rtol: f64,
    /// Absolute tolerance on `||b - A x||_2` (in the units of `b`).
    pub atol: f64,
    /// Maximum number of iterations (matrix–vector products for GMRES; BiCGStab counts one per full step).
    pub max_iter: usize,
    /// Krylov subspace dimension `m` of GMRES(m) between restarts.
    pub restart: usize,
    /// Record the residual history.
    pub history: bool,
}

impl Default for SolverOptions {
    fn default() -> Self {
        Self { rtol: 1e-8, atol: 0.0, max_iter: 1000, restart: 50, history: true }
    }
}

impl SolverOptions {
    /// Default options with the given relative tolerance and iteration limit.
    pub fn new(rtol: f64, max_iter: usize) -> Self {
        Self { rtol, max_iter, ..Default::default() }
    }
}

/// Why an iterative solve stopped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// Tolerance reached (verified with the true residual).
    Converged,
    /// `max_iter` reached.
    MaxIterations,
    /// The method broke down (division by ~0, non-positive curvature, non-finite values), with a description.
    Breakdown(String),
}

/// Outcome of an iterative solve.
#[derive(Clone, Debug)]
pub struct SolveStats {
    /// Solver name ("cg", "gmres(50)", ...) and preconditioner.
    pub method: String,
    pub converged: bool,
    pub reason: StopReason,
    /// Iterations performed.
    pub iterations: usize,
    /// True residual `||b - A x||_2` of the returned `x`.
    pub residual_norm: f64,
    /// `||b||_2`.
    pub rhs_norm: f64,
    /// `residual_norm / rhs_norm` (or `residual_norm` when `b = 0`).
    pub relative_residual: f64,
    /// Relative residual estimate per iteration (index 0 = initial guess); empty when history is off.
    pub history: Vec<f64>,
    /// Wall time of the solve [s] (excludes preconditioner setup).
    pub solve_time: f64,
}

impl SolveStats {
    /// Mean residual reduction factor per iteration, `(r_k / r_0)^(1/k)`.
    pub fn convergence_factor(&self) -> f64 {
        match (self.history.first(), self.history.last()) {
            (Some(&r0), Some(&rk)) if self.iterations > 0 && r0 > 0.0 => (rk / r0).powf(1.0 / self.iterations as f64),
            _ => f64::NAN,
        }
    }
}

/// Bookkeeping shared by the solvers.
struct Monitor {
    target: f64,
    rtol: f64,
    atol: f64,
    bnorm: f64,
    hist: Vec<f64>,
    record: bool,
    iters: usize,
    max_iter: usize,
}

impl Monitor {
    fn new(opts: &SolverOptions, bnorm: f64) -> Self {
        let target = (opts.rtol * bnorm).max(opts.atol);
        Self {
            target,
            rtol: opts.rtol,
            atol: opts.atol,
            bnorm,
            hist: Vec::new(),
            record: opts.history,
            iters: 0,
            max_iter: opts.max_iter,
        }
    }
    /// Records the initial residual; with `b = 0` the relative tolerance refers to `||r_0||` instead of `||b||`.
    fn start(&mut self, r0: f64) {
        if self.bnorm == 0.0 {
            self.target = (self.rtol * r0).max(self.atol);
        }
        self.push(r0);
    }
    fn scale(&self) -> f64 {
        if self.bnorm > 0.0 { self.bnorm } else { 1.0 }
    }
    fn push(&mut self, rnorm: f64) {
        if self.record {
            let s = self.scale();
            self.hist.push(rnorm / s);
        }
    }
    fn done(&self, rnorm: f64) -> bool {
        rnorm <= self.target
    }
}

fn finish<T: Scalar, A: LinearOperator<T> + ?Sized>(
    a: &A,
    b: &[T],
    x: &[T],
    mon: Monitor,
    method: String,
    breakdown: Option<String>,
    t0: Instant,
) -> SolveStats {
    let mut r = vec![T::zero(); b.len()];
    true_residual(a, b, x, &mut r);
    let rn = norm2(&r);
    let converged = breakdown.is_none() && rn <= mon.target;
    let reason = match breakdown {
        Some(m) if !converged => StopReason::Breakdown(m),
        _ if converged => StopReason::Converged,
        _ => StopReason::MaxIterations,
    };
    let scale = mon.scale();
    SolveStats {
        method,
        converged,
        reason,
        iterations: mon.iters,
        residual_norm: rn,
        rhs_norm: mon.bnorm,
        relative_residual: rn / scale,
        history: mon.hist,
        solve_time: t0.elapsed().as_secs_f64(),
    }
}

fn true_residual<T: Scalar, A: LinearOperator<T> + ?Sized>(a: &A, b: &[T], x: &[T], r: &mut [T]) {
    a.apply(x, r);
    for (ri, bi) in r.iter_mut().zip(b) {
        *ri = *bi - *ri;
    }
}

fn check_dims<T: Scalar, A: LinearOperator<T> + ?Sized>(a: &A, b: &[T], x: &[T]) {
    assert_eq!(a.nrows(), a.ncols(), "Krylov solvers need a square operator");
    assert_eq!(b.len(), a.nrows(), "rhs length differs from the operator size");
    assert_eq!(x.len(), a.ncols(), "x length differs from the operator size");
}

/// Small-denominator test for breakdown detection.
#[inline]
fn tiny(v: f64, scale: f64) -> bool {
    !v.is_finite() || v.abs() <= 1e-300 || v.abs() <= f64::EPSILON * f64::EPSILON * scale
}

// =====================================================================================================================
// CG / COCG
// =====================================================================================================================

/// Preconditioned conjugate gradients. `A` and `M` Hermitian positive definite.
pub fn cg<T, A, P>(a: &A, b: &[T], x: &mut [T], m: &P, opts: &SolverOptions) -> SolveStats
where
    T: Scalar,
    A: LinearOperator<T> + ?Sized,
    P: Preconditioner<T> + ?Sized,
{
    cg_impl(a, b, x, m, opts, false)
}

/// Conjugate orthogonal conjugate gradients for complex symmetric `A = A^T` with a complex symmetric preconditioner
/// (unconjugated bilinear form). For real `A` this is CG.
pub fn cocg<T, A, P>(a: &A, b: &[T], x: &mut [T], m: &P, opts: &SolverOptions) -> SolveStats
where
    T: Scalar,
    A: LinearOperator<T> + ?Sized,
    P: Preconditioner<T> + ?Sized,
{
    cg_impl(a, b, x, m, opts, true)
}

fn cg_impl<T, A, P>(a: &A, b: &[T], x: &mut [T], m: &P, opts: &SolverOptions, bilinear: bool) -> SolveStats
where
    T: Scalar,
    A: LinearOperator<T> + ?Sized,
    P: Preconditioner<T> + ?Sized,
{
    let t0 = Instant::now();
    check_dims(a, b, x);
    let n = b.len();
    let name = format!("{}+{}", if bilinear { "cocg" } else { "cg" }, m.name());
    let ip = |u: &[T], v: &[T]| -> T { if bilinear { dotu(u, v) } else { dot(u, v) } };
    let mut mon = Monitor::new(opts, norm2(b));
    let mut r = vec![T::zero(); n];
    let mut z = vec![T::zero(); n];
    let mut p = vec![T::zero(); n];
    let mut q = vec![T::zero(); n];
    let mut breakdown: Option<String> = None;
    true_residual(a, b, x, &mut r);
    let mut rn = norm2(&r);
    mon.start(rn);
    'outer: while !mon.done(rn) && mon.iters < mon.max_iter {
        // (re)start from the true residual
        m.apply(&r, &mut z);
        p.copy_from_slice(&z);
        let mut rz = ip(&r, &z);
        let rz0 = rz.abs().max(1e-300);
        loop {
            if mon.iters >= mon.max_iter {
                break 'outer;
            }
            a.apply(&p, &mut q);
            let pq = ip(&p, &q);
            if tiny(pq.abs(), rz.abs()) || (!bilinear && pq.re() <= 0.0) {
                breakdown = Some(format!(
                    "p^H A p = {:.3e} (operator not {} or singular)",
                    pq.re(),
                    if bilinear { "complex symmetric" } else { "positive definite" }
                ));
                break 'outer;
            }
            let alpha = rz / pq;
            axpy(alpha, &p, x);
            axpy(-alpha, &q, &mut r);
            mon.iters += 1;
            rn = norm2(&r);
            mon.push(rn);
            if !rn.is_finite() {
                breakdown = Some("non-finite residual".into());
                break 'outer;
            }
            if mon.done(rn) {
                // verify with the true residual; restart if the recurrence drifted
                true_residual(a, b, x, &mut r);
                rn = norm2(&r);
                continue 'outer;
            }
            m.apply(&r, &mut z);
            let rz_new = ip(&r, &z);
            if tiny(rz.abs(), rz0) {
                breakdown = Some("r^H z = 0".into());
                break 'outer;
            }
            let beta = rz_new / rz;
            rz = rz_new;
            xpby(&z, beta, &mut p);
        }
    }
    finish(a, b, x, mon, name, breakdown, t0)
}

// =====================================================================================================================
// GMRES(m)
// =====================================================================================================================

/// Complex Givens rotation `[c s; -conj(s) c]` (c real) with `G [a; b] = [r; 0]`.
#[inline]
fn givens<T: Scalar>(a: T, b: T) -> (f64, T) {
    let aa = a.abs();
    let bb = b.abs();
    if bb == 0.0 {
        return (1.0, T::zero());
    }
    if aa == 0.0 {
        // s = conj(b)/|b| gives s b = |b|
        return (0.0, b.conj().scale(1.0 / bb));
    }
    let t = aa.hypot(bb);
    let c = aa / t;
    let s = a.scale(1.0 / aa) * b.conj().scale(1.0 / t);
    (c, s)
}

/// Restarted GMRES(m) with right preconditioning `A M^{-1} u = b, x = M^{-1} u`. Works for any nonsingular `A`
/// (real or complex, nonsymmetric, indefinite). `opts.restart` sets `m`; storage is `(m + 1) n`.
pub fn gmres<T, A, P>(a: &A, b: &[T], x: &mut [T], m: &P, opts: &SolverOptions) -> SolveStats
where
    T: Scalar,
    A: LinearOperator<T> + ?Sized,
    P: Preconditioner<T> + ?Sized,
{
    let t0 = Instant::now();
    check_dims(a, b, x);
    let n = b.len();
    let mdim = opts.restart.max(1).min(n.max(1));
    let name = format!("gmres({mdim})+{}", m.name());
    let mut mon = Monitor::new(opts, norm2(b));
    let mut breakdown: Option<String> = None;
    let mut r = vec![T::zero(); n];
    let mut w = vec![T::zero(); n];
    let mut zt = vec![T::zero(); n];
    let mut v: Vec<Vec<T>> = Vec::with_capacity(mdim + 1);
    // Hessenberg columns h[j] (length j + 2), rotations and rhs g
    let mut h: Vec<Vec<T>> = vec![vec![T::zero(); mdim + 1]; mdim];
    let mut cs = vec![0.0f64; mdim];
    let mut sn = vec![T::zero(); mdim];
    let mut g = vec![T::zero(); mdim + 1];

    true_residual(a, b, x, &mut r);
    let mut rn = norm2(&r);
    mon.start(rn);
    while !mon.done(rn) && mon.iters < mon.max_iter {
        let beta = rn;
        if v.is_empty() {
            v.push(vec![T::zero(); n]);
        }
        for (vi, ri) in v[0].iter_mut().zip(&r) {
            *vi = ri.scale(1.0 / beta);
        }
        g.iter_mut().for_each(|e| *e = T::zero());
        g[0] = T::from_f64(beta);
        let mut k_used = 0usize;
        let mut est = beta;
        for j in 0..mdim {
            if mon.iters >= mon.max_iter {
                break;
            }
            // w = A M^{-1} v_j
            m.apply(&v[j], &mut zt);
            a.apply(&zt, &mut w);
            // modified Gram–Schmidt (with one reorthogonalization pass when severe cancellation occurs)
            let wn0 = norm2(&w);
            for i in 0..=j {
                let hij = dot(&v[i], &w);
                h[j][i] = hij;
                axpy(-hij, &v[i], &mut w);
            }
            let mut wn = norm2(&w);
            if wn < 0.7 * wn0 {
                for i in 0..=j {
                    let c = dot(&v[i], &w);
                    h[j][i] += c;
                    axpy(-c, &v[i], &mut w);
                }
                wn = norm2(&w);
            }
            h[j][j + 1] = T::from_f64(wn);
            // apply previous rotations to column j
            for i in 0..j {
                let (hi, hi1) = (h[j][i], h[j][i + 1]);
                h[j][i] = hi.scale(cs[i]) + sn[i] * hi1;
                h[j][i + 1] = hi1.scale(cs[i]) - sn[i].conj() * hi;
            }
            let (c, s) = givens(h[j][j], h[j][j + 1]);
            cs[j] = c;
            sn[j] = s;
            h[j][j] = h[j][j].scale(c) + s * h[j][j + 1];
            h[j][j + 1] = T::zero();
            g[j + 1] = -(s.conj() * g[j]);
            g[j] = g[j].scale(c);
            mon.iters += 1;
            k_used = j + 1;
            est = g[j + 1].abs();
            mon.push(est);
            // happy breakdown: the Krylov space is invariant, the least-squares solution is exact
            let happy = wn <= 1e-14 * wn0 || wn == 0.0;
            if mon.done(est) || happy {
                break;
            }
            if v.len() < j + 2 {
                v.push(vec![T::zero(); n]);
            }
            let inv = 1.0 / wn;
            for (vi, wi) in v[j + 1].iter_mut().zip(&w) {
                *vi = wi.scale(inv);
            }
        }
        if k_used == 0 {
            break;
        }
        // back substitution H y = g (upper triangular k_used x k_used)
        let mut y = vec![T::zero(); k_used];
        for i in (0..k_used).rev() {
            let mut s = g[i];
            for (l, yl) in y.iter().enumerate().take(k_used).skip(i + 1) {
                s -= h[l][i] * *yl;
            }
            let d = h[i][i];
            if d.abs() == 0.0 || !d.is_finite() {
                breakdown = Some("singular Hessenberg matrix (A singular?)".into());
                break;
            }
            y[i] = s / d;
        }
        if breakdown.is_some() {
            break;
        }
        // x += M^{-1} (V y)
        w.iter_mut().for_each(|e| *e = T::zero());
        for (i, yi) in y.iter().enumerate() {
            axpy(*yi, &v[i], &mut w);
        }
        m.apply(&w, &mut zt);
        axpy(T::one(), &zt, x);
        true_residual(a, b, x, &mut r);
        rn = norm2(&r);
        if !rn.is_finite() {
            breakdown = Some("non-finite residual".into());
            break;
        }
        // stagnation guard: estimate converged but true residual far off with no progress possible
        if mon.done(est) && !mon.done(rn) && rn >= 0.999 * beta {
            breakdown = Some(format!("stagnation: true residual {rn:.3e} vs. estimate {est:.3e}"));
            break;
        }
    }
    finish(a, b, x, mon, name, breakdown, t0)
}

// =====================================================================================================================
// BiCGStab
// =====================================================================================================================

/// BiCGStab with right preconditioning, for nonsymmetric (real or complex) `A`. Each iteration costs two
/// operator and two preconditioner applications.
pub fn bicgstab<T, A, P>(a: &A, b: &[T], x: &mut [T], m: &P, opts: &SolverOptions) -> SolveStats
where
    T: Scalar,
    A: LinearOperator<T> + ?Sized,
    P: Preconditioner<T> + ?Sized,
{
    let t0 = Instant::now();
    check_dims(a, b, x);
    let n = b.len();
    let name = format!("bicgstab+{}", m.name());
    let mut mon = Monitor::new(opts, norm2(b));
    let mut breakdown: Option<String> = None;
    let mut r = vec![T::zero(); n];
    let mut rhat = vec![T::zero(); n];
    let mut p = vec![T::zero(); n];
    let mut v = vec![T::zero(); n];
    let mut s = vec![T::zero(); n];
    let mut t = vec![T::zero(); n];
    let mut ph = vec![T::zero(); n];
    let mut sh = vec![T::zero(); n];
    true_residual(a, b, x, &mut r);
    let mut rn = norm2(&r);
    mon.start(rn);
    'outer: while !mon.done(rn) && mon.iters < mon.max_iter {
        rhat.copy_from_slice(&r);
        let mut rho = T::one();
        let mut alpha = T::one();
        let mut omega = T::one();
        v.iter_mut().for_each(|e| *e = T::zero());
        p.iter_mut().for_each(|e| *e = T::zero());
        let r0n = rn;
        loop {
            if mon.iters >= mon.max_iter {
                break 'outer;
            }
            let rho_new = dot(&rhat, &r);
            if tiny(rho_new.abs(), r0n * r0n) {
                // restart with a fresh shadow residual
                if rn < r0n {
                    continue 'outer;
                }
                breakdown = Some("rho = <r0, r> = 0".into());
                break 'outer;
            }
            let beta = (rho_new / rho) * (alpha / omega);
            rho = rho_new;
            // p = r + beta (p - omega v)
            for i in 0..n {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }
            m.apply(&p, &mut ph);
            a.apply(&ph, &mut v);
            let rv = dot(&rhat, &v);
            if tiny(rv.abs(), rho.abs()) {
                breakdown = Some("<r0, A p> = 0".into());
                break 'outer;
            }
            alpha = rho / rv;
            for i in 0..n {
                s[i] = r[i] - alpha * v[i];
            }
            mon.iters += 1;
            let sn = norm2(&s);
            if mon.done(sn) {
                axpy(alpha, &ph, x);
                mon.push(sn);
                true_residual(a, b, x, &mut r);
                rn = norm2(&r);
                continue 'outer;
            }
            m.apply(&s, &mut sh);
            a.apply(&sh, &mut t);
            let tt = dot(&t, &t).re();
            if tt <= 0.0 || !tt.is_finite() {
                breakdown = Some("t = A M^-1 s vanished".into());
                break 'outer;
            }
            omega = dot(&t, &s).scale(1.0 / tt);
            axpy(alpha, &ph, x);
            axpy(omega, &sh, x);
            for i in 0..n {
                r[i] = s[i] - omega * t[i];
            }
            rn = norm2(&r);
            mon.push(rn);
            if !rn.is_finite() {
                breakdown = Some("non-finite residual".into());
                break 'outer;
            }
            if mon.done(rn) {
                true_residual(a, b, x, &mut r);
                rn = norm2(&r);
                continue 'outer;
            }
            if omega.abs() == 0.0 {
                breakdown = Some("omega = 0".into());
                break 'outer;
            }
        }
    }
    finish(a, b, x, mon, name, breakdown, t0)
}

// =====================================================================================================================
// MINRES
// =====================================================================================================================

/// Preconditioned MINRES for Hermitian (indefinite allowed) `A` with a Hermitian positive definite preconditioner.
/// The internal stopping test uses the `M^{-1}`-norm residual estimate scaled to the 2-norm of the initial residual;
/// the final convergence flag is checked with the true 2-norm residual.
pub fn minres<T, A, P>(a: &A, b: &[T], x: &mut [T], m: &P, opts: &SolverOptions) -> SolveStats
where
    T: Scalar,
    A: LinearOperator<T> + ?Sized,
    P: Preconditioner<T> + ?Sized,
{
    let t0 = Instant::now();
    check_dims(a, b, x);
    let n = b.len();
    let name = format!("minres+{}", m.name());
    let mut mon = Monitor::new(opts, norm2(b));
    let mut breakdown: Option<String> = None;
    let mut r1 = vec![T::zero(); n];
    let mut r2 = vec![T::zero(); n];
    let mut y = vec![T::zero(); n];
    let mut vv = vec![T::zero(); n];
    let mut w = vec![T::zero(); n];
    let mut w1 = vec![T::zero(); n];
    let mut w2 = vec![T::zero(); n];
    true_residual(a, b, x, &mut r1);
    let mut rn = norm2(&r1);
    mon.start(rn);
    'outer: while !mon.done(rn) && mon.iters < mon.max_iter {
        true_residual(a, b, x, &mut r1);
        m.apply(&r1, &mut y);
        let b1 = dot(&r1, &y).re();
        if b1 < 0.0 || !b1.is_finite() {
            breakdown = Some("preconditioner is not positive definite".into());
            break;
        }
        let beta1 = b1.sqrt();
        if beta1 == 0.0 {
            break;
        }
        // ratio between the 2-norm and the M^-1-norm of the initial residual maps the estimate to the 2-norm
        let norm_ratio = rn / beta1;
        r2.copy_from_slice(&r1);
        w.iter_mut().for_each(|e| *e = T::zero());
        w2.iter_mut().for_each(|e| *e = T::zero());
        let (mut oldb, mut beta, mut dbar, mut epsln, mut phibar) = (0.0f64, beta1, 0.0f64, 0.0f64, beta1);
        let (mut cs, mut sn) = (-1.0f64, 0.0f64);
        let mut first = true;
        loop {
            if mon.iters >= mon.max_iter {
                break 'outer;
            }
            let s = 1.0 / beta;
            for i in 0..n {
                vv[i] = y[i].scale(s);
            }
            a.apply(&vv, &mut y);
            if !first {
                axpy(T::from_f64(-beta / oldb), &r1, &mut y);
            }
            first = false;
            let alfa = dot(&vv, &y).re();
            axpy(T::from_f64(-alfa / beta), &r2, &mut y);
            std::mem::swap(&mut r1, &mut r2);
            r2.copy_from_slice(&y);
            m.apply(&r2, &mut y);
            oldb = beta;
            let bb = dot(&r2, &y).re();
            if bb < 0.0 || !bb.is_finite() {
                breakdown = Some("preconditioner is not positive definite".into());
                break 'outer;
            }
            beta = bb.sqrt();
            // previous rotation
            let oldeps = epsln;
            let delta = cs * dbar + sn * alfa;
            let gbar = sn * dbar - cs * alfa;
            epsln = sn * beta;
            dbar = -cs * beta;
            // new rotation
            let gamma = gbar.hypot(beta).max(f64::EPSILON);
            cs = gbar / gamma;
            sn = beta / gamma;
            let phi = cs * phibar;
            phibar *= sn;
            // update solution
            std::mem::swap(&mut w1, &mut w2);
            std::mem::swap(&mut w2, &mut w);
            let dg = 1.0 / gamma;
            for i in 0..n {
                w[i] = (vv[i] - w1[i].scale(oldeps) - w2[i].scale(delta)).scale(dg);
            }
            axpy(T::from_f64(phi), &w, x);
            mon.iters += 1;
            let est = phibar * norm_ratio;
            mon.push(est);
            if mon.done(est) || beta == 0.0 {
                true_residual(a, b, x, &mut r1);
                rn = norm2(&r1);
                continue 'outer;
            }
        }
    }
    finish(a, b, x, mon, name, breakdown, t0)
}

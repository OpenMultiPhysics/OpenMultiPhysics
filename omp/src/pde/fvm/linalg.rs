//! Face-addressed (LDU) sparse matrices of cell-centred finite-volume equations and their iterative
//! solvers: preconditioned conjugate gradients (symmetric, pressure) and BiCGStab (asymmetric,
//! transport), both with the diagonal-incomplete LU / Cholesky preconditioner (DILU / DIC).
//!
//! Row `P` of `A x = b` reads `diag[P] x_P + Σ_{f: owner=P} upper[f] x_N + Σ_{f: neighbour=P} lower[f] x_owner`.
//! The face order of the mesh (owner < neighbour, sorted by owner) makes the face loops of DILU a
//! valid forward / backward substitution (Meijerink & van der Vorst 1977).
//!
//! Residuals are normalised as in Jasak 1996 (PhD thesis, Imperial College): with x̄ the mean of x,
//! `|b − A x|₁ / (|A x − A x̄|₁ + |b − A x̄|₁)`, so a tolerance means the same on every mesh.
//!
//! References: Hestenes & Stiefel 1952 (CG); van der Vorst 1992, SIAM J. Sci. Stat. Comput. 13(2)
//! (BiCGStab); Meijerink & van der Vorst 1977 and Saad 2003 §10.3 (incomplete factorisations).
//!
//! The [`LinearSolver`] trait is the swap point for other solvers (direct `faer` LU in
//! `fvm::direct`, or the shared `pde::krylov` Krylov + AMG solvers).

/// Square matrix on the face addressing of a mesh.
#[derive(Clone, Debug)]
pub struct LduMatrix {
    pub diag: Vec<f64>,
    pub upper: Vec<f64>,
    pub lower: Vec<f64>,
}

impl LduMatrix {
    pub fn zeros(n: usize, nf: usize) -> Self {
        LduMatrix { diag: vec![0.0; n], upper: vec![0.0; nf], lower: vec![0.0; nf] }
    }
    pub fn n(&self) -> usize {
        self.diag.len()
    }
    pub fn clear(&mut self) {
        self.diag.iter_mut().for_each(|v| *v = 0.0);
        self.upper.iter_mut().for_each(|v| *v = 0.0);
        self.lower.iter_mut().for_each(|v| *v = 0.0);
    }
    /// y = A x
    pub fn amul(&self, l: &[usize], u: &[usize], x: &[f64], y: &mut [f64]) {
        for i in 0..self.diag.len() {
            y[i] = self.diag[i] * x[i];
        }
        for f in 0..self.upper.len() {
            y[l[f]] += self.upper[f] * x[u[f]];
            y[u[f]] += self.lower[f] * x[l[f]];
        }
    }
    /// Σ_N A_PN x_N (off-diagonal product) per row
    pub fn offdiag_mul(&self, l: &[usize], u: &[usize], x: &[f64], y: &mut [f64]) {
        y.iter_mut().for_each(|v| *v = 0.0);
        for f in 0..self.upper.len() {
            y[l[f]] += self.upper[f] * x[u[f]];
            y[u[f]] += self.lower[f] * x[l[f]];
        }
    }
    /// Σ_N A_PN per row
    pub fn offdiag_sum(&self, l: &[usize], u: &[usize]) -> Vec<f64> {
        let mut s = vec![0.0; self.diag.len()];
        for f in 0..self.upper.len() {
            s[l[f]] += self.upper[f];
            s[u[f]] += self.lower[f];
        }
        s
    }
    pub fn is_symmetric(&self) -> bool {
        self.upper.iter().zip(&self.lower).all(|(a, b)| (a - b).abs() <= 1e-12 * (a.abs() + b.abs() + 1e-300))
    }
    /// (row, col, value) triplets, duplicates allowed (summed by the consumer)
    pub fn triplets(&self, l: &[usize], u: &[usize]) -> Vec<(usize, usize, f64)> {
        let mut t = Vec::with_capacity(self.diag.len() + 2 * self.upper.len());
        for (i, &d) in self.diag.iter().enumerate() {
            t.push((i, i, d));
        }
        for f in 0..self.upper.len() {
            t.push((l[f], u[f], self.upper[f]));
            t.push((u[f], l[f], self.lower[f]));
        }
        t
    }
}

/// Stopping criteria of one linear solve.
#[derive(Clone, Copy, Debug)]
pub struct SolverControl {
    /// absolute tolerance on the normalised residual
    pub tol: f64,
    /// tolerance relative to the initial normalised residual (0: off)
    pub rel_tol: f64,
    pub max_iter: usize,
}

impl Default for SolverControl {
    fn default() -> Self {
        SolverControl { tol: 1e-8, rel_tol: 0.0, max_iter: 1000 }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SolveStats {
    pub initial_residual: f64,
    pub final_residual: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// A linear solver for LDU systems (swap point: Krylov here, direct LU in `fvm::direct`, AMG later).
pub trait LinearSolver {
    fn solve(&mut self, a: &LduMatrix, l: &[usize], u: &[usize], b: &[f64], x: &mut [f64], ctrl: &SolverControl) -> SolveStats;
}

fn sum_abs(v: &[f64]) -> f64 {
    v.iter().map(|x| x.abs()).sum()
}
fn dotp(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Normalisation factor of the residual (Jasak 1996) for the current x: the sum of the L1 norms of A x − A x̄
/// and b − A x̄ with x̄ the mean of x.
pub fn norm_factor(a: &LduMatrix, l: &[usize], u: &[usize], b: &[f64], x: &[f64], ax: &[f64]) -> f64 {
    let n = x.len().max(1);
    let xm = x.iter().sum::<f64>() / n as f64;
    let rowsum = {
        let mut s = a.offdiag_sum(l, u);
        for i in 0..s.len() {
            s[i] += a.diag[i];
        }
        s
    };
    let mut nf = 0.0;
    for i in 0..x.len() {
        let pa = rowsum[i] * xm;
        nf += (ax[i] - pa).abs() + (b[i] - pa).abs();
    }
    nf + 1e-20
}

/// Normalised residual of A x = b.
pub fn residual(a: &LduMatrix, l: &[usize], u: &[usize], b: &[f64], x: &[f64]) -> f64 {
    let mut ax = vec![0.0; x.len()];
    a.amul(l, u, x, &mut ax);
    let nf = norm_factor(a, l, u, b, x, &ax);
    let r: f64 = ax.iter().zip(b).map(|(y, bb)| (bb - y).abs()).sum();
    r / nf
}

/// Parts (Σ|b − A x|, normalisation) of the normalised residual, with the normalisation floored
/// by 1e-12 Σ|a_PP x_P| so that an exactly uniform field does not divide round-off by zero.
/// Summing both parts over the components of a vector equation gives one residual for it.
pub fn residual_parts(a: &LduMatrix, l: &[usize], u: &[usize], b: &[f64], x: &[f64]) -> (f64, f64) {
    let mut ax = vec![0.0; x.len()];
    a.amul(l, u, x, &mut ax);
    let nf = norm_factor(a, l, u, b, x, &ax);
    let floor: f64 = 1e-12 * a.diag.iter().zip(x).map(|(d, v)| (d * v).abs()).sum::<f64>();
    let r: f64 = ax.iter().zip(b).map(|(y, bb)| (bb - y).abs()).sum();
    (r, nf.max(floor))
}

/// Diagonal incomplete LU (DILU; equals DIC for symmetric matrices).
pub struct Dilu {
    rd: Vec<f64>,
}

impl Dilu {
    pub fn new(a: &LduMatrix, l: &[usize], u: &[usize]) -> Self {
        let mut rd = a.diag.clone();
        for f in 0..a.upper.len() {
            let dl = rd[l[f]];
            if dl.abs() > 1e-300 {
                rd[u[f]] -= a.upper[f] * a.lower[f] / dl;
            }
        }
        for v in rd.iter_mut() {
            *v = if v.abs() > 1e-300 { 1.0 / *v } else { 0.0 };
        }
        Dilu { rd }
    }
    pub fn apply(&self, a: &LduMatrix, l: &[usize], u: &[usize], r: &[f64], w: &mut [f64]) {
        for i in 0..r.len() {
            w[i] = self.rd[i] * r[i];
        }
        let nf = a.upper.len();
        for f in 0..nf {
            w[u[f]] -= self.rd[u[f]] * a.lower[f] * w[l[f]];
        }
        for f in (0..nf).rev() {
            w[l[f]] -= self.rd[l[f]] * a.upper[f] * w[u[f]];
        }
    }
}

/// Preconditioned conjugate gradients with DIC (symmetric positive (semi)definite systems).
#[derive(Default)]
pub struct Pcg;

impl LinearSolver for Pcg {
    fn solve(&mut self, a: &LduMatrix, l: &[usize], u: &[usize], b: &[f64], x: &mut [f64], ctrl: &SolverControl) -> SolveStats {
        let n = x.len();
        let mut ax = vec![0.0; n];
        a.amul(l, u, x, &mut ax);
        let nf = norm_factor(a, l, u, b, x, &ax);
        let mut r: Vec<f64> = b.iter().zip(&ax).map(|(bb, y)| bb - y).collect();
        let r0 = sum_abs(&r) / nf;
        let mut st = SolveStats { initial_residual: r0, final_residual: r0, iterations: 0, converged: false };
        let target = ctrl.tol.max(ctrl.rel_tol * r0);
        if r0 <= ctrl.tol {
            st.converged = true;
            return st;
        }
        let pre = Dilu::new(a, l, u);
        let mut z = vec![0.0; n];
        pre.apply(a, l, u, &r, &mut z);
        let mut p = z.clone();
        let mut rz = dotp(&r, &z);
        let mut q = vec![0.0; n];
        for it in 1..=ctrl.max_iter {
            a.amul(l, u, &p, &mut q);
            let pq = dotp(&p, &q);
            if pq.abs() < 1e-300 {
                break;
            }
            let alpha = rz / pq;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * q[i];
            }
            st.iterations = it;
            st.final_residual = sum_abs(&r) / nf;
            if st.final_residual <= target {
                st.converged = true;
                break;
            }
            pre.apply(a, l, u, &r, &mut z);
            let rz_new = dotp(&r, &z);
            let beta = rz_new / rz;
            rz = rz_new;
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
        }
        st
    }
}

/// BiCGStab with DILU right preconditioning (asymmetric systems).
#[derive(Default)]
pub struct PBiCgStab;

impl LinearSolver for PBiCgStab {
    fn solve(&mut self, a: &LduMatrix, l: &[usize], u: &[usize], b: &[f64], x: &mut [f64], ctrl: &SolverControl) -> SolveStats {
        let n = x.len();
        let mut ax = vec![0.0; n];
        a.amul(l, u, x, &mut ax);
        let nf = norm_factor(a, l, u, b, x, &ax);
        let mut r: Vec<f64> = b.iter().zip(&ax).map(|(bb, y)| bb - y).collect();
        let r0n = sum_abs(&r) / nf;
        let mut st = SolveStats { initial_residual: r0n, final_residual: r0n, iterations: 0, converged: false };
        let target = ctrl.tol.max(ctrl.rel_tol * r0n);
        if r0n <= ctrl.tol {
            st.converged = true;
            return st;
        }
        let pre = Dilu::new(a, l, u);
        let r0 = r.clone();
        let (mut rho, mut alpha, mut omega) = (1.0f64, 1.0f64, 1.0f64);
        let mut v = vec![0.0; n];
        let mut p = vec![0.0; n];
        let mut y = vec![0.0; n];
        let mut s = vec![0.0; n];
        let mut z = vec![0.0; n];
        let mut t = vec![0.0; n];
        for it in 1..=ctrl.max_iter {
            let rho_new = dotp(&r0, &r);
            if rho_new.abs() < 1e-300 {
                break;
            }
            let beta = (rho_new / rho) * (alpha / omega);
            rho = rho_new;
            for i in 0..n {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }
            pre.apply(a, l, u, &p, &mut y);
            a.amul(l, u, &y, &mut v);
            let r0v = dotp(&r0, &v);
            if r0v.abs() < 1e-300 {
                break;
            }
            alpha = rho / r0v;
            for i in 0..n {
                s[i] = r[i] - alpha * v[i];
            }
            st.iterations = it;
            let sres = sum_abs(&s) / nf;
            if sres <= target {
                for i in 0..n {
                    x[i] += alpha * y[i];
                }
                st.final_residual = sres;
                st.converged = true;
                break;
            }
            pre.apply(a, l, u, &s, &mut z);
            a.amul(l, u, &z, &mut t);
            let tt = dotp(&t, &t);
            omega = if tt > 1e-300 { dotp(&t, &s) / tt } else { 0.0 };
            for i in 0..n {
                x[i] += alpha * y[i] + omega * z[i];
                r[i] = s[i] - omega * t[i];
            }
            st.final_residual = sum_abs(&r) / nf;
            if st.final_residual <= target {
                st.converged = true;
                break;
            }
            if omega.abs() < 1e-300 {
                break;
            }
        }
        st
    }
}

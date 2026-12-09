//! Adapters from the face-addressed [`LduMatrix`] systems of the finite-volume solver to the shared
//! sparse solvers of `crate::pde`: a `faer` sparse Cholesky / LU direct solve
//! ([`crate::pde::direct::DirectSolver`]) and conjugate gradients (BiCGStab for asymmetric matrices)
//! preconditioned with smoothed-aggregation algebraic multigrid ([`crate::pde::amg::Amg`]).
//!
//! Both implement [`LinearSolver`], the swap point of [`super::solver::FlowSolver::p_solver`] and
//! `a_solver`. The stopping criterion is translated from the normalised L1 residual ([`super::linalg::norm_factor`]) of
//! [`SolverControl`] to the 2-norm of the Krylov solvers by the ratio of the two norms at the
//! initial guess; the returned statistics are always the normalised residuals of
//! [`super::linalg::residual_parts`], so that all solvers report comparable numbers.
//!
//! Cost: the pressure matrix changes with rA in every SIMPLE iteration and PISO corrector, so the
//! factorisation (direct) or the multigrid hierarchy (AMG) is rebuilt per solve. The direct solve
//! pays off on small meshes (≲ 2·10⁴ cells in 2D); AMG-CG on large meshes, where the DIC-PCG of
//! [`super::linalg::Pcg`] needs O(√N) more iterations per solve.

use super::linalg::{residual_parts, LduMatrix, LinearSolver, SolveStats, SolverControl};
use crate::pde::amg::{Amg, AmgOptions};
use crate::pde::krylov::{bicgstab, cg, SolverOptions};
use crate::pde::sparse::{norm2, CsrMatrix};

fn normalised(a: &LduMatrix, l: &[usize], u: &[usize], b: &[f64], x: &[f64]) -> (f64, f64) {
    let (r, nf) = residual_parts(a, l, u, b, x);
    (r / nf.max(1e-300), nf)
}

fn r2(a: &LduMatrix, l: &[usize], u: &[usize], b: &[f64], x: &[f64]) -> f64 {
    let mut ax = vec![0.0; x.len()];
    a.amul(l, u, x, &mut ax);
    let r: Vec<f64> = b.iter().zip(&ax).map(|(bb, y)| bb - y).collect();
    norm2(&r)
}

/// Sparse direct solve (`faer` Cholesky for symmetric matrices with an LU fallback).
#[derive(Default)]
pub struct DirectLu;

impl LinearSolver for DirectLu {
    fn solve(&mut self, a: &LduMatrix, l: &[usize], u: &[usize], b: &[f64], x: &mut [f64], ctrl: &SolverControl) -> SolveStats {
        let n = x.len();
        let (r0, _) = normalised(a, l, u, b, x);
        let mut st = SolveStats { initial_residual: r0, final_residual: r0, iterations: 0, converged: false };
        if r0 <= ctrl.tol {
            st.converged = true;
            return st;
        }
        let trips: Vec<(u32, u32, f64)> = a.triplets(l, u).into_iter().map(|(i, j, v)| (i as u32, j as u32, v)).collect();
        match crate::pde::direct::DirectSolver::factor(n, &trips, a.is_symmetric()) {
            Ok(f) => {
                let sol = f.solve(b);
                if sol.iter().all(|v| v.is_finite()) {
                    x.copy_from_slice(&sol);
                }
                st.iterations = 1;
                st.final_residual = normalised(a, l, u, b, x).0;
                st.converged = st.final_residual <= ctrl.tol.max(ctrl.rel_tol * r0) || st.final_residual < 1e-10;
            }
            Err(_) => {
                // singular (e.g. a pure-Neumann pressure matrix without a reference): leave x unchanged
                st.converged = false;
            }
        }
        st
    }
}

/// Conjugate gradients (BiCGStab for asymmetric matrices) with a smoothed-aggregation AMG
/// V-cycle as preconditioner.
#[derive(Default)]
pub struct AmgCg {
    pub opts: AmgOptions,
}

impl LinearSolver for AmgCg {
    fn solve(&mut self, a: &LduMatrix, l: &[usize], u: &[usize], b: &[f64], x: &mut [f64], ctrl: &SolverControl) -> SolveStats {
        let n = x.len();
        let (r0, _) = normalised(a, l, u, b, x);
        let mut st = SolveStats { initial_residual: r0, final_residual: r0, iterations: 0, converged: false };
        if r0 <= ctrl.tol || n == 0 {
            st.converged = true;
            return st;
        }
        let target = ctrl.tol.max(ctrl.rel_tol * r0);
        // 2-norm target with the same reduction factor as the normalised L1 target
        let r2_0 = r2(a, l, u, b, x);
        let atol = r2_0 * (target / r0);
        let csr = match CsrMatrix::from_triplets(n, n, &a.triplets(l, u)) {
            Ok(m) => m,
            Err(_) => return st,
        };
        let pre = match Amg::new(&csr, &self.opts) {
            Ok(p) => p,
            Err(_) => return st,
        };
        let opts = SolverOptions { rtol: 0.0, atol, max_iter: ctrl.max_iter.max(1), restart: 50, history: false };
        let ks = if a.is_symmetric() { cg(&csr, b, x, &pre, &opts) } else { bicgstab(&csr, b, x, &pre, &opts) };
        st.iterations = ks.iterations;
        st.final_residual = normalised(a, l, u, b, x).0;
        st.converged = ks.converged || st.final_residual <= target;
        st
    }
}

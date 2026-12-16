//! Radial basis function (RBF) interpolation of scattered 3D data with polynomial augmentation.
//!
//! The interpolant of data `f_i` at points `x_i` is
//! $$s(x) = \sum_i w_i\,\phi(\|x - x_i\|/\delta) + \sum_k c_k\,p_k(x),\qquad
//!   \sum_i w_i\,p_k(x_i) = 0,$$
//! where $p_k$ spans the polynomials of degree 0 or 1 (`[1, x, y, z]`) and $\phi$ is one of
//!
//! * Wendland C0 $(1-s)^2_+$, C2 $(1-s)^4_+(4s+1)$, C4 $(1-s)^6_+(35s^2+18s+3)/3$ — compact support
//!   $s = r/\delta < 1$, strictly positive definite in 3D,
//!   (H. Wendland, "Piecewise polynomial, positive definite and compactly supported radial functions of minimal
//!   degree", Adv. Comput. Math. 4 (1995) 389-396; Scattered Data Approximation, Cambridge University Press, 2005),
//! * Gaussian $\exp(-s^2)$ (global),
//! * polyharmonic $\phi = s$ (global, conditionally positive definite, needs linear augmentation).
//!
//! The saddle-point system is solved densely (LU with partial pivoting, parallel row updates), so
//! the number of centres should stay below about 5000. Polynomials of the augmentation are
//! reproduced exactly: a linear field is interpolated to round-off for any kernel when `Poly::Linear`
//! is used. Coordinates are normalised to the unit cube before assembly (conditioning); `radius`
//! is given in model units.

use super::{Bvh, V3};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    WendlandC0,
    WendlandC2,
    WendlandC4,
    Gaussian,
    Polyharmonic,
}

impl Kernel {
    pub fn parse(s: &str) -> Option<Kernel> {
        match s.to_ascii_lowercase().as_str() {
            "wendland_c0" | "c0" => Some(Kernel::WendlandC0),
            "wendland_c2" | "wendland" | "c2" => Some(Kernel::WendlandC2),
            "wendland_c4" | "c4" => Some(Kernel::WendlandC4),
            "gaussian" => Some(Kernel::Gaussian),
            "polyharmonic" | "linear" => Some(Kernel::Polyharmonic),
            _ => None,
        }
    }

    pub fn compact(self) -> bool {
        matches!(self, Kernel::WendlandC0 | Kernel::WendlandC2 | Kernel::WendlandC4)
    }

    /// Kernel value at the scaled distance `s = r / radius`.
    #[inline]
    pub fn eval(self, s: f64) -> f64 {
        match self {
            Kernel::WendlandC0 => {
                if s >= 1.0 {
                    0.0
                } else {
                    (1.0 - s) * (1.0 - s)
                }
            }
            Kernel::WendlandC2 => {
                if s >= 1.0 {
                    0.0
                } else {
                    let t = 1.0 - s;
                    t * t * t * t * (4.0 * s + 1.0)
                }
            }
            Kernel::WendlandC4 => {
                if s >= 1.0 {
                    0.0
                } else {
                    let t = 1.0 - s;
                    let t2 = t * t;
                    t2 * t2 * t2 * (35.0 * s * s + 18.0 * s + 3.0) / 3.0
                }
            }
            Kernel::Gaussian => (-s * s).exp(),
            Kernel::Polyharmonic => s,
        }
    }
}

/// Polynomial augmentation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Poly {
    None,
    Constant,
    Linear,
}

impl Poly {
    pub fn parse(s: &str) -> Option<Poly> {
        match s.to_ascii_lowercase().as_str() {
            "none" | "-1" => Some(Poly::None),
            "constant" | "0" => Some(Poly::Constant),
            "linear" | "1" => Some(Poly::Linear),
            _ => None,
        }
    }
    pub fn n_terms(self) -> usize {
        match self {
            Poly::None => 0,
            Poly::Constant => 1,
            Poly::Linear => 4,
        }
    }
}

#[inline]
fn poly_terms(q: V3, m: usize) -> [f64; 4] {
    let t = [1.0, q[0], q[1], q[2]];
    let mut o = [0.0; 4];
    o[..m].copy_from_slice(&t[..m]);
    o
}

/// Fitted RBF interpolant with one or more components.
#[derive(Clone, Debug)]
pub struct RbfInterpolator {
    pts: Vec<V3>,
    boxes: Vec<(V3, V3)>,
    bvh: Option<Bvh>,
    centre: V3,
    span: f64,
    kernel: Kernel,
    radius: f64,
    poly: Poly,
    n_comp: usize,
    /// weights, component-major: `weights[c * n + i]`
    weights: Vec<f64>,
    /// polynomial coefficients, component-major: `coeffs[c * m + k]`
    coeffs: Vec<f64>,
}

impl RbfInterpolator {
    /// Fits the interpolant. `values[c][i]` is component `c` at point `i`; `radius` is the support
    /// radius (Wendland) or length scale (Gaussian), ignored by the polyharmonic kernel.
    pub fn fit(
        points: &[V3],
        values: &[Vec<f64>],
        kernel: Kernel,
        radius: f64,
        poly: Poly,
    ) -> Result<RbfInterpolator, String> {
        let n = points.len();
        let n_comp = values.len();
        if n == 0 || n_comp == 0 {
            return Err("RBF: no data".into());
        }
        if values.iter().any(|v| v.len() != n) {
            return Err("RBF: every value column needs one entry per point".into());
        }
        if kernel == Kernel::Polyharmonic && poly != Poly::Linear {
            return Err("RBF: the polyharmonic kernel needs Poly::Linear".into());
        }
        if n > 12000 {
            return Err(format!(
                "RBF: {n} centres is too many for the dense solver (limit 12000); decimate the data or use consistent mapping"
            ));
        }
        let m = poly.n_terms();
        if m == 4 && n < 4 {
            return Err("RBF: linear augmentation needs at least 4 centres".into());
        }
        if kernel != Kernel::Polyharmonic && !(radius > 0.0 && radius.is_finite()) {
            return Err("RBF: radius must be positive".into());
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in points {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let centre = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
        let span = (0..3).map(|k| 0.5 * (hi[k] - lo[k])).fold(0.0f64, f64::max).max(1e-300);
        let q: Vec<V3> = points
            .iter()
            .map(|p| [(p[0] - centre[0]) / span, (p[1] - centre[1]) / span, (p[2] - centre[2]) / span])
            .collect();
        let rn = if kernel == Kernel::Polyharmonic { 1.0 } else { radius / span };

        let dim = n + m;
        let mut a = vec![0.0f64; dim * dim];
        a.par_chunks_mut(dim).enumerate().for_each(|(i, row)| {
            if i < n {
                for j in 0..n {
                    let d = ((q[i][0] - q[j][0]).powi(2) + (q[i][1] - q[j][1]).powi(2) + (q[i][2] - q[j][2]).powi(2))
                        .sqrt();
                    row[j] = kernel.eval(d / rn);
                }
                let pt = poly_terms(q[i], m);
                row[n..(m + n)].copy_from_slice(&pt[..m]);
            } else {
                let k = i - n;
                for j in 0..n {
                    row[j] = poly_terms(q[j], m)[k];
                }
            }
        });
        let mut b = vec![0.0f64; dim * n_comp];
        for i in 0..n {
            for c in 0..n_comp {
                b[i * n_comp + c] = values[c][i];
            }
        }
        lu_solve(&mut a, dim, &mut b, n_comp)?;
        let mut weights = vec![0.0; n_comp * n];
        let mut coeffs = vec![0.0; n_comp * m];
        for c in 0..n_comp {
            for i in 0..n {
                weights[c * n + i] = b[i * n_comp + c];
            }
            for k in 0..m {
                coeffs[c * m + k] = b[(n + k) * n_comp + c];
            }
        }
        let boxes: Vec<(V3, V3)> = q.iter().map(|p| (*p, *p)).collect();
        let bvh = if kernel.compact() && n > 64 { Some(Bvh::build(&boxes)) } else { None };
        Ok(RbfInterpolator { pts: q, boxes, bvh, centre, span, kernel, radius: rn, poly, n_comp, weights, coeffs })
    }

    pub fn n_comp(&self) -> usize {
        self.n_comp
    }
    pub fn n_points(&self) -> usize {
        self.pts.len()
    }
    pub fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// Value of every component at `x`.
    pub fn eval(&self, x: V3) -> Vec<f64> {
        let n = self.pts.len();
        let m = self.poly.n_terms();
        let q = [
            (x[0] - self.centre[0]) / self.span,
            (x[1] - self.centre[1]) / self.span,
            (x[2] - self.centre[2]) / self.span,
        ];
        let mut phi_sum: Vec<f64> = vec![0.0; self.n_comp];
        let mut add_point = |i: usize| {
            let p = self.pts[i];
            let d = ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2)).sqrt();
            let k = self.kernel.eval(d / self.radius);
            if k != 0.0 {
                for c in 0..self.n_comp {
                    phi_sum[c] += k * self.weights[c * n + i];
                }
            }
        };
        match &self.bvh {
            Some(b) => {
                let r = self.radius;
                let mut cand: Vec<u32> = Vec::new();
                b.query_box([q[0] - r, q[1] - r, q[2] - r], [q[0] + r, q[1] + r, q[2] + r], &self.boxes, &mut cand);
                for i in cand {
                    add_point(i as usize);
                }
            }
            None => {
                for i in 0..n {
                    add_point(i);
                }
            }
        }
        let pt = poly_terms(q, m);
        for c in 0..self.n_comp {
            for k in 0..m {
                phi_sum[c] += self.coeffs[c * m + k] * pt[k];
            }
        }
        phi_sum
    }

    /// First component at `x`.
    pub fn eval_scalar(&self, x: V3) -> f64 {
        self.eval(x)[0]
    }
}

/// Solves `A X = B` in place (dense, row-major `a` of size `n * n`, `b` of size `n * nrhs`) by LU
/// decomposition with partial pivoting; the solution overwrites `b`.
pub fn lu_solve(a: &mut [f64], n: usize, b: &mut [f64], nrhs: usize) -> Result<(), String> {
    if a.len() != n * n || b.len() != n * nrhs || nrhs == 0 {
        return Err("lu_solve: size mismatch".into());
    }
    for k in 0..n {
        let mut p = k;
        let mut best = a[k * n + k].abs();
        for i in k + 1..n {
            let v = a[i * n + k].abs();
            if v > best {
                best = v;
                p = i;
            }
        }
        if !(best > 1e-300) {
            return Err("lu_solve: singular matrix (duplicate or degenerate centres?)".into());
        }
        if p != k {
            for j in 0..n {
                a.swap(k * n + j, p * n + j);
            }
            for r in 0..nrhs {
                b.swap(k * nrhs + r, p * nrhs + r);
            }
        }
        let (a_head, a_tail) = a.split_at_mut((k + 1) * n);
        let (b_head, b_tail) = b.split_at_mut((k + 1) * nrhs);
        let prow: &[f64] = &a_head[k * n..(k + 1) * n];
        let brow: &[f64] = &b_head[k * nrhs..(k + 1) * nrhs];
        let piv = prow[k];
        let update = |(row, bro): (&mut [f64], &mut [f64])| {
            let l = row[k] / piv;
            if l != 0.0 {
                for j in k + 1..n {
                    row[j] -= l * prow[j];
                }
                for r in 0..nrhs {
                    bro[r] -= l * brow[r];
                }
            }
        };
        if n - k > 200 {
            a_tail.par_chunks_mut(n).zip(b_tail.par_chunks_mut(nrhs)).for_each(update);
        } else {
            a_tail.chunks_mut(n).zip(b_tail.chunks_mut(nrhs)).for_each(update);
        }
    }
    for i in (0..n).rev() {
        for r in 0..nrhs {
            let mut s = b[i * nrhs + r];
            for j in i + 1..n {
                s -= a[i * n + j] * b[j * nrhs + r];
            }
            b[i * nrhs + r] = s / a[i * n + i];
        }
    }
    Ok(())
}

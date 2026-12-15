//! Smoothing, surface-tension cohesion, and wall-adhesion kernels for 2D and 3D SPH.
//!
//! - Wendland C2 (Dehnen & Aly 2012, MNRAS 425, 1068–1082): compact support `R = 2h`.
//! - Cubic Spline M4 (Monaghan 1992, Annu. Rev. Astron. Astrophys. 30, 543–574): support `R = 2h`.
//! - Surface tension cohesion `C(r)` and wall adhesion `A(r)` (Akinci et al. 2013, ACM TOG 32(6)).

use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelKind {
    WendlandC2,
    CubicSpline,
}

#[derive(Clone, Copy, Debug)]
pub struct Kernel {
    pub kind: KernelKind,
    pub dim3: bool,
    pub h: f64,
    pub r_sup: f64,
    pub r_sup2: f64,
    alpha: f64,
    grad_c2_coeff: f64,
    inv_h: f64,
    inv_h2: f64,
    inv_r: f64,
    c_norm: f64,
    a_norm: f64,
}

impl Kernel {
    /// Construct a smoothing kernel with smoothing length `h` (`R = 2h`).
    pub fn new(kind: KernelKind, dim3: bool, h: f64) -> Self {
        let h = h.max(1e-12);
        let r_sup = 2.0 * h;
        let alpha = match (kind, dim3) {
            (KernelKind::WendlandC2, false) => 7.0 / (4.0 * PI * h * h),
            (KernelKind::WendlandC2, true) => 21.0 / (16.0 * PI * h * h * h),
            (KernelKind::CubicSpline, false) => 10.0 / (7.0 * PI * h * h),
            (KernelKind::CubicSpline, true) => 1.0 / (PI * h * h * h),
        };
        // Normalized volume integrals over unit ball for dimensionless cohesion C(r) and adhesion A(r):
        //   int_0^1 C_shape(u) S_d u^(d-1) du = 0.01832011 (2D), 0.02308276 (3D)
        //   int_{0.5}^1 A_shape(u) S_d u^(d-1) du = 1.45618925 (2D), 2.25362650 (3D)
        let (c_norm, a_norm) = if dim3 {
            let r3 = r_sup * r_sup * r_sup;
            (1.0 / (0.02308276 * r3), 1.0 / (2.25362650 * r3))
        } else {
            let r2 = r_sup * r_sup;
            (1.0 / (0.01832011 * r2), 1.0 / (1.45618925 * r2))
        };
        let inv_h = 1.0 / h;
        let inv_h2 = inv_h * inv_h;
        Self {
            kind,
            dim3,
            h,
            r_sup,
            r_sup2: r_sup * r_sup,
            alpha,
            grad_c2_coeff: -5.0 * alpha * inv_h2,
            inv_h,
            inv_h2,
            inv_r: 1.0 / r_sup,
            c_norm,
            a_norm,
        }
    }

    /// Evaluate `W(r)`.
    #[inline]
    pub fn w(&self, r: f64) -> f64 {
        if r >= self.r_sup {
            return 0.0;
        }
        match self.kind {
            KernelKind::WendlandC2 => {
                let u = r * self.inv_r;
                let t = 1.0 - u;
                let t2 = t * t;
                self.alpha * t2 * t2 * (1.0 + 4.0 * u)
            }
            KernelKind::CubicSpline => {
                let q = r * self.inv_h;
                if q < 1.0 {
                    self.alpha * (1.0 - 1.5 * q * q + 0.75 * q * q * q)
                } else {
                    let t = 2.0 - q;
                    self.alpha * 0.25 * t * t * t
                }
            }
        }
    }

    /// Evaluate scalar `(1 / r) dW/dr` so `grad_i W_ij = factor * (x_i - x_j)`.
    /// Returns finite limit at `r = 0` for Wendland C2 and safe limit for Cubic Spline.
    #[inline]
    pub fn grad_w_factor(&self, r: f64) -> f64 {
        if r >= self.r_sup {
            return 0.0;
        }
        match self.kind {
            KernelKind::WendlandC2 => {
                let u = r * self.inv_r;
                let t = 1.0 - u;
                let t3 = (t * t) * t;
                -5.0 * self.alpha * self.inv_h2 * t3
            }
            KernelKind::CubicSpline => {
                let q = r * self.inv_h;
                if q < 1.0 {
                    self.alpha * self.inv_h2 * (-3.0 + 2.25 * q)
                } else {
                    let t = 2.0 - q;
                    let t2 = t * t;
                    -0.75 * self.alpha * self.inv_h2 * t2 / q.max(1e-12)
                }
            }
        }
    }

    /// Simultaneously evaluate `(W(r), (1 / r) dW/dr)` sharing intermediate polynomial terms.
    #[inline]
    pub fn w_and_grad_factor(&self, r: f64) -> (f64, f64) {
        match self.kind {
            KernelKind::WendlandC2 => {
                // Branchless clamp at r = R: t = max(1 - r/R, 0) yields exact (0, 0) for r >= R.
                let u = (r * self.inv_r).min(1.0);
                let t = 1.0 - u;
                let t2 = t * t;
                let t3 = t2 * t;
                let w = self.alpha * (t2 * t2) * (1.0 + 4.0 * u);
                let gf = self.grad_c2_coeff * t3;
                (w, gf)
            }
            KernelKind::CubicSpline => {
                if r >= self.r_sup {
                    return (0.0, 0.0);
                }
                self.w_and_grad_factor_unchecked(r)
            }
        }
    }

    /// Fast `(W(r), (1 / r) dW/dr)` when caller already verified `0 <= r < r_sup`.
    #[inline]
    pub fn w_and_grad_factor_unchecked(&self, r: f64) -> (f64, f64) {
        match self.kind {
            KernelKind::WendlandC2 => {
                let u = r * self.inv_r;
                let t = 1.0 - u;
                let t2 = t * t;
                let t3 = t2 * t;
                let w = self.alpha * (t2 * t2) * (1.0 + 4.0 * u);
                let gf = self.grad_c2_coeff * t3;
                (w, gf)
            }
            KernelKind::CubicSpline => {
                let q = r * self.inv_h;
                if q < 1.0 {
                    let q2 = q * q;
                    let w = self.alpha * (1.0 - 1.5 * q2 + 0.75 * q2 * q);
                    let gf = self.alpha * self.inv_h2 * (-3.0 + 2.25 * q);
                    (w, gf)
                } else {
                    let t = 2.0 - q;
                    let t2 = t * t;
                    let w = self.alpha * 0.25 * t2 * t;
                    let gf = -0.75 * self.alpha * self.inv_h2 * t2 / q.max(1e-12);
                    (w, gf)
                }
            }
        }
    }

    /// Vector gradient `grad_i W(|x_i - x_j|)` given displacement `r_vec = x_i - x_j` and distance `r`.
    #[inline]
    pub fn grad_w(&self, r_vec: [f64; 3], r: f64) -> [f64; 3] {
        let f = self.grad_w_factor(r);
        [f * r_vec[0], f * r_vec[1], f * r_vec[2]]
    }

    /// Akinci et al. (2013) cohesion kernel `C(r)` normalized so `int C(r) dV = 1` over `R = 2h`.
    #[inline]
    pub fn cohesion(&self, r: f64) -> f64 {
        if r <= 0.0 || r >= self.r_sup {
            return 0.0;
        }
        let u = r * self.inv_r;
        let p = (1.0 - u) * u;
        let base = p * p * p;
        let shape = if u > 0.5 { base } else { 2.0 * base - 1.0 / 64.0 };
        self.c_norm * shape
    }

    /// Akinci et al. (2013) wall adhesion kernel `A(r)` normalized so `int A(r) dV = 1` over `(R/2, R)`.
    #[inline]
    pub fn adhesion(&self, r: f64) -> f64 {
        if r <= 0.5 * self.r_sup || r >= self.r_sup {
            return 0.0;
        }
        let u = r * self.inv_r;
        let inner = (-4.0 * u * u + 6.0 * u - 2.0).max(0.0);
        self.a_norm * inner.sqrt().sqrt()
    }

    /// Calibrated dimensionless curvature scaling relating Akinci (2013) pairwise normal difference
    /// to physical surface tension `sigma` [N/m] via Young-Laplace `dp = (d-1)*sigma/R`.
    #[inline]
    pub fn curvature_scale(&self) -> f64 {
        if self.dim3 { 5.13 } else { 3.58 }
    }

    /// Discrete Cartesian lattice self-density factor `sum_{k in Z^d} W(|k|*dx) * dx^d`.
    /// Accounts for the ~1% self-density bias of compact Wendland C2 on cold grids (Dehnen & Aly 2012)
    /// while preserving exact geometric particle mass `m = rho0 * dx^d`.
    pub fn lattice_self_factor(&self, dx: f64) -> f64 {
        let n = (self.r_sup / dx).ceil() as isize;
        let mut sum = 0.0;
        if self.dim3 {
            let dv = dx * dx * dx;
            for ix in -n..=n {
                for iy in -n..=n {
                    for iz in -n..=n {
                        let r = dx * ((ix * ix + iy * iy + iz * iz) as f64).sqrt();
                        if r < self.r_sup {
                            sum += self.w(r) * dv;
                        }
                    }
                }
            }
        } else {
            let da = dx * dx;
            for ix in -n..=n {
                for iy in -n..=n {
                    let r = dx * ((ix * ix + iy * iy) as f64).sqrt();
                    if r < self.r_sup {
                        sum += self.w(r) * da;
                    }
                }
            }
        }
        sum.max(0.5)
    }

    /// Discrete Cartesian lattice kernel-gradient quadrature factor
    /// `gamma_gradW = -(1 / d) * sum_{k in Z^d} dx^d * |k*dx|^2 * ((1/r) dW/dr)(|k|*dx)`.
    ///
    /// In the continuum limit `-(1/d) int r^2 (1/r) dW/dr dV = int W dV = 1`. On a finite
    /// Cartesian lattice (e.g., 2D Wendland C2 at `h / dx = 1.3`), `gamma_gradW = 0.973921`,
    /// which scales the discrete DFSPH pressure gradient operator relative to the physical
    /// pressure gradient `grad p`.
    pub fn lattice_grad_factor(&self, dx: f64) -> f64 {
        let n = (self.r_sup / dx).ceil() as isize;
        let mut sum = 0.0;
        if self.dim3 {
            let dv = dx * dx * dx;
            for ix in -n..=n {
                for iy in -n..=n {
                    for iz in -n..=n {
                        let k2 = (ix * ix + iy * iy + iz * iz) as f64;
                        if k2 == 0.0 {
                            continue;
                        }
                        let r2 = k2 * dx * dx;
                        let r = r2.sqrt();
                        if r < self.r_sup {
                            sum += r2 * self.grad_w_factor(r) * dv;
                        }
                    }
                }
            }
            (-sum / 3.0).clamp(0.5, 1.5)
        } else {
            let da = dx * dx;
            for ix in -n..=n {
                for iy in -n..=n {
                    let k2 = (ix * ix + iy * iy) as f64;
                    if k2 == 0.0 {
                        continue;
                    }
                    let r2 = k2 * dx * dx;
                    let r = r2.sqrt();
                    if r < self.r_sup {
                        sum += r2 * self.grad_w_factor(r) * da;
                    }
                }
            }
            (-sum / 2.0).clamp(0.5, 1.5)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernels_integrate_to_unity() {
        let h = 0.04;
        for &kind in &[KernelKind::WendlandC2, KernelKind::CubicSpline] {
            for &dim3 in &[false, true] {
                let k = Kernel::new(kind, dim3, h);
                let n = 4000;
                let dr = k.r_sup / n as f64;
                let mut integral = 0.0;
                let mut coh_int = 0.0;
                let mut adh_int = 0.0;
                for i in 0..n {
                    let r = (i as f64 + 0.5) * dr;
                    let shell = if dim3 { 4.0 * PI * r * r } else { 2.0 * PI * r };
                    integral += k.w(r) * shell * dr;
                    coh_int += k.cohesion(r) * shell * dr;
                    adh_int += k.adhesion(r) * shell * dr;
                }
                assert!((integral - 1.0).abs() < 1e-4, "{kind:?} dim3={dim3}: W int={integral}");
                assert!((coh_int - 1.0).abs() < 5e-4, "{kind:?} dim3={dim3}: C int={coh_int}");
                assert!((adh_int - 1.0).abs() < 2e-3, "{kind:?} dim3={dim3}: A int={adh_int}");
            }
        }
    }

    #[test]
    fn gradients_match_finite_difference_and_are_antisymmetric() {
        let h = 0.03;
        let eps = 1e-7;
        for &kind in &[KernelKind::WendlandC2, KernelKind::CubicSpline] {
            for &dim3 in &[false, true] {
                let k = Kernel::new(kind, dim3, h);
                for &r_val in &[0.3 * h, 0.9 * h, 1.4 * h] {
                    let v = if dim3 {
                        [0.6 * r_val, -0.5 * r_val, 0.6245 * r_val]
                    } else {
                        [0.8 * r_val, 0.6 * r_val, 0.0]
                    };
                    let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                    let g_ij = k.grad_w(v, r);
                    let g_ji = k.grad_w([-v[0], -v[1], -v[2]], r);
                    for a in 0..3 {
                        assert!((g_ij[a] + g_ji[a]).abs() < 1e-12);
                    }
                    let d = if dim3 { 3 } else { 2 };
                    for a in 0..d {
                        let mut vp = v;
                        let mut vm = v;
                        vp[a] += eps;
                        vm[a] -= eps;
                        let rp = (vp[0] * vp[0] + vp[1] * vp[1] + vp[2] * vp[2]).sqrt();
                        let rm = (vm[0] * vm[0] + vm[1] * vm[1] + vm[2] * vm[2]).sqrt();
                        let fd = (k.w(rp) - k.w(rm)) / (2.0 * eps);
                        let rel = (g_ij[a] - fd).abs() / g_ij[a].abs().max(1.0);
                        assert!(rel < 1e-6, "{kind:?} dim3={dim3} axis={a}: ana={} fd={fd}", g_ij[a]);
                    }
                    let (wf, gf) = k.w_and_grad_factor(r);
                    assert!((wf - k.w(r)).abs() <= 1e-12 * wf.abs().max(1.0));
                    assert!((gf - k.grad_w_factor(r)).abs() <= 1e-12 * gf.abs().max(1.0));
                }
                let (w0, gf0) = k.w_and_grad_factor(0.0);
                assert!((w0 - k.w(0.0)).abs() <= 1e-12 * w0.abs().max(1.0));
                assert!((gf0 - k.grad_w_factor(0.0)).abs() <= 1e-12 * gf0.abs().max(1.0));
                let (wo, gfo) = k.w_and_grad_factor(2.5 * h);
                assert_eq!((wo, gfo), (0.0, 0.0));
            }
        }
    }
}

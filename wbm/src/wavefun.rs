//! Wave function sets (Pluymers 2006, §3.2.2, appendix A.2.3 and §6.2.2).
//!
//! * Bounded convex subdomains use the Cartesian r/s(/t) sets of Desmet (Pluymers 2006, eq. 3.7,
//!   A.19) with wave numbers chosen from the subdomain bounding box (3.9–3.11, A.21–A.22),
//!   truncated with the frequency dependent rule of §4.2.2 and scaled following (3.14–3.15).
//! * The unbounded 2D subdomain outside a circular truncation curve uses the scaled
//!   Hankel functions of eq. (6.8).
//! * The unbounded 3D subdomain outside a spherical truncation surface uses the analogous
//!   outgoing spherical wave functions `h_n^(2)(kr)/h_n^(2)(kR) · P_n^m(cosθ) {cos,sin}(mφ)`
//!   (the natural 3D extension announced as future work in Pluymers 2006, §6.1).

use crate::geom::{Aabb, V3};
use crate::special::{Legendre, hankel2_with_deriv, schmidt_norm, sph_hankel2_with_deriv};
use num_complex::Complex64 as C64;
use std::f64::consts::PI;

const J: C64 = C64 { re: 0.0, im: 1.0 };

/// One Cartesian wave function `Π_{a≠e} cos(k_a x'_a) · exp(−j k_e (x'_e − s))`.
#[derive(Clone, Debug)]
pub struct CartFn {
    /// Axis carrying the exponential factor.
    pub e: usize,
    /// Wave number components; the components for the cosine axes are real.
    pub k: [C64; 3],
    /// Scaling shift `f·L_e` (Pluymers 2006, eq. 3.14–3.15).
    pub shift: f64,
}

#[derive(Clone, Debug)]
pub enum WaveSet {
    Cartesian {
        dim3: bool,
        origin: V3,
        funcs: Vec<CartFn>,
        kmax: f64,
    },
    Hankel2D {
        c: V3,
        r: f64,
        k: f64,
        nmax: usize,
        href: Vec<C64>,
    },
    SphHankel3D {
        c: V3,
        r: f64,
        k: f64,
        nmax: usize,
        href: Vec<C64>,
        norms: Vec<f64>,
    },
    /// Subset of another set (e.g. the baffle-symmetric functions of a semi-unbounded
    /// subdomain, Bergen 2010, eq. 5.1/5.3).
    Subset {
        inner: Box<WaveSet>,
        keep: Vec<usize>,
    },
    /// Placeholder for an FE region (its unknowns are nodal values, not wave functions).
    Fe {
        nodes: usize,
    },
}

impl WaveSet {
    /// Cartesian wave function set for a bounded subdomain with the given bounding box.
    /// `k_trunc` is the truncation wave number (Pluymers 2006: `N·k`, eq. 4.5–4.10): all wave
    /// functions with cosine wave number components up to `k_trunc` are retained.
    pub fn cartesian(bbox: &Aabb, dim3: bool, k: C64, k_trunc: f64, w_min: usize) -> WaveSet {
        let l = bbox.size();
        let lens = [l.x.max(1e-9), l.y.max(1e-9), if dim3 { l.z.max(1e-9) } else { 0.0 }];
        let kr = k.re.abs().max(1e-12);
        let wmax = |len: f64| -> usize { ((k_trunc * len / PI).ceil() as usize).max(w_min.max(1)) };
        let dims = if dim3 { 3 } else { 2 };
        let mut funcs = Vec::new();
        let mut kmax: f64 = kr;
        for e in 0..dims {
            // the other (cosine) axes
            let others: Vec<usize> = (0..dims).filter(|&a| a != e).collect();
            let ranges: Vec<usize> = others.iter().map(|&a| wmax(lens[a])).collect();
            let mut idx = vec![0usize; others.len()];
            loop {
                let mut kv = [C64::new(0.0, 0.0); 3];
                let mut ksq = C64::new(0.0, 0.0);
                for (i, &a) in others.iter().enumerate() {
                    let ka = idx[i] as f64 * PI / lens[a];
                    kv[a] = C64::new(ka, 0.0);
                    ksq += ka * ka;
                    kmax = kmax.max(ka);
                }
                let ke = (k * k - ksq).sqrt();
                kmax = kmax.max(ke.norm());
                let degenerate = ke.norm() < 1e-9 * kr.max(1.0);
                for sign in [1.0, -1.0] {
                    if sign < 0.0 && degenerate {
                        break;
                    }
                    let mut kk = kv;
                    kk[e] = ke * sign;
                    let shift = if kk[e].im > 0.0 { lens[e] } else { 0.0 };
                    funcs.push(CartFn { e, k: kk, shift });
                }
                // next multi-index
                let mut d = 0;
                loop {
                    if d == idx.len() {
                        break;
                    }
                    idx[d] += 1;
                    if idx[d] <= ranges[d] {
                        break;
                    }
                    idx[d] = 0;
                    d += 1;
                }
                if d == idx.len() {
                    break;
                }
            }
        }
        WaveSet::Cartesian { dim3, origin: bbox.min, funcs, kmax }
    }

    pub fn hankel2d(c: V3, r: f64, k: f64, nmax: usize) -> WaveSet {
        let (href, _) = hankel2_with_deriv(nmax, k * r);
        WaveSet::Hankel2D { c, r, k, nmax, href }
    }

    pub fn sph_hankel3d(c: V3, r: f64, k: f64, nmax: usize) -> WaveSet {
        let (href, _) = sph_hankel2_with_deriv(nmax, k * r);
        let mut norms = Vec::new();
        for n in 0..=nmax {
            for m in 0..=n {
                norms.push(schmidt_norm(n, m));
            }
        }
        WaveSet::SphHankel3D { c, r, k, nmax, href, norms }
    }

    pub fn len(&self) -> usize {
        match self {
            WaveSet::Cartesian { funcs, .. } => funcs.len(),
            WaveSet::Hankel2D { nmax, .. } => 2 * nmax + 1,
            WaveSet::SphHankel3D { nmax, .. } => (nmax + 1) * (nmax + 1),
            WaveSet::Subset { keep, .. } => keep.len(),
            WaveSet::Fe { .. } => 0,
        }
    }

    /// Restrict an unbounded set to the functions symmetric with respect to the baffle
    /// plane through its centre (`y = c_y` in 2D: cos(nθ) terms; `z = c_z` in 3D: n + m even).
    pub fn baffle_symmetric(self) -> WaveSet {
        let keep: Vec<usize> = match &self {
            WaveSet::Hankel2D { nmax, .. } => std::iter::once(0).chain((1..=*nmax).map(|n| 2 * n - 1)).collect(),
            WaveSet::SphHankel3D { nmax, .. } => {
                let mut keep = Vec::new();
                let mut idx = 0;
                for n in 0..=*nmax {
                    for m in 0..=n {
                        let cnt = if m == 0 { 1 } else { 2 };
                        if (n + m) % 2 == 0 {
                            keep.extend(idx..idx + cnt);
                        }
                        idx += cnt;
                    }
                }
                keep
            }
            _ => return self,
        };
        WaveSet::Subset { inner: Box::new(self), keep }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Largest spatial wave number along boundaries (drives quadrature density).
    pub fn max_wavenumber(&self) -> f64 {
        match self {
            WaveSet::Cartesian { kmax, .. } => *kmax,
            WaveSet::Hankel2D { r, k, nmax, .. } | WaveSet::SphHankel3D { r, k, nmax, .. } => k.max(*nmax as f64 / r),
            WaveSet::Subset { inner, .. } => inner.max_wavenumber(),
            WaveSet::Fe { .. } => 0.0,
        }
    }

    pub fn kind_name(&self) -> &'static str {
        match self {
            WaveSet::Cartesian { dim3: false, .. } => "2D Cartesian (r/s-set)",
            WaveSet::Cartesian { dim3: true, .. } => "3D Cartesian (r/s/t-set)",
            WaveSet::Hankel2D { .. } => "2D outgoing Hankel",
            WaveSet::SphHankel3D { .. } => "3D outgoing spherical",
            WaveSet::Subset { inner, .. } => match **inner {
                WaveSet::Hankel2D { .. } => "2D semi-unbounded Hankel",
                _ => "3D semi-unbounded spherical",
            },
            WaveSet::Fe { .. } => "finite elements (trilinear hexahedra)",
        }
    }

    /// Evaluate all wave functions (`phi`) and their gradients (`grad`) at `p`.
    pub fn eval(&self, p: V3, phi: &mut [C64], grad: &mut [[C64; 3]]) {
        match self {
            WaveSet::Fe { .. } => {}
            WaveSet::Subset { inner, keep } => {
                let n = inner.len();
                let mut ph = vec![C64::new(0.0, 0.0); n];
                let mut gr = vec![[C64::new(0.0, 0.0); 3]; n];
                inner.eval(p, &mut ph, &mut gr);
                for (i, &k) in keep.iter().enumerate() {
                    phi[i] = ph[k];
                    grad[i] = gr[k];
                }
            }
            WaveSet::Cartesian { dim3, origin, funcs, .. } => {
                let x = [p.x - origin.x, p.y - origin.y, if *dim3 { p.z - origin.z } else { 0.0 }];
                let dims = if *dim3 { 3 } else { 2 };
                for (i, f) in funcs.iter().enumerate() {
                    let mut cosv = [1.0f64; 3];
                    let mut sinv = [0.0f64; 3];
                    for a in 0..dims {
                        if a != f.e {
                            let arg = f.k[a].re * x[a];
                            cosv[a] = arg.cos();
                            sinv[a] = arg.sin();
                        }
                    }
                    let ex = (-J * f.k[f.e] * (x[f.e] - f.shift)).exp();
                    let cprod: f64 = (0..dims).filter(|&a| a != f.e).map(|a| cosv[a]).product();
                    let val = ex * cprod;
                    phi[i] = val;
                    let mut g = [C64::new(0.0, 0.0); 3];
                    for a in 0..dims {
                        if a == f.e {
                            g[a] = -J * f.k[a] * val;
                        } else {
                            let mut other = 1.0;
                            for b in 0..dims {
                                if b != a && b != f.e {
                                    other *= cosv[b];
                                }
                            }
                            g[a] = ex * (-f.k[a].re * sinv[a] * other);
                        }
                    }
                    grad[i] = g;
                }
            }
            WaveSet::Hankel2D { c, k, nmax, href, .. } => {
                let d = V3::xy(p.x - c.x, p.y - c.y);
                let r = d.norm();
                let th = d.y.atan2(d.x);
                let (h, hd) = hankel2_with_deriv(*nmax, k * r);
                let (rx, ry) = (d.x / r, d.y / r);
                let (tx, ty) = (-ry, rx);
                let mut idx = 0;
                for n in 0..=*nmax {
                    let mut a = h[n] / href[n];
                    let mut ad = hd[n] * *k / href[n];
                    if !a.is_finite() || !ad.is_finite() {
                        a = C64::new(0.0, 0.0);
                        ad = C64::new(0.0, 0.0);
                    }
                    let nf = n as f64;
                    let trig: &[(f64, f64)] = if n == 0 {
                        &[(1.0, 0.0)]
                    } else {
                        &[((nf * th).cos(), -nf * (nf * th).sin()), ((nf * th).sin(), nf * (nf * th).cos())]
                    };
                    for &(t, dt) in trig {
                        phi[idx] = a * t;
                        let gr = ad * t; // ∂/∂r
                        let gt = a * dt / r; // (1/r) ∂/∂θ
                        grad[idx] = [gr * rx + gt * tx, gr * ry + gt * ty, C64::new(0.0, 0.0)];
                        idx += 1;
                    }
                }
            }
            WaveSet::SphHankel3D { c, k, nmax, href, norms, .. } => {
                let d = p - *c;
                let r = d.norm();
                let rho = (d.x * d.x + d.y * d.y).sqrt();
                let (ct, st) = (d.z / r, rho / r);
                let ph = d.y.atan2(d.x);
                let (h, hd) = sph_hankel2_with_deriv(*nmax, k * r);
                let leg = Legendre::new(*nmax, ct, st);
                let rhat = d / r;
                let that = V3::new(ct * ph.cos(), ct * ph.sin(), -st);
                let phat = V3::new(-ph.sin(), ph.cos(), 0.0);
                let mut idx = 0;
                let mut ni = 0;
                for n in 0..=*nmax {
                    let mut a = h[n] / href[n];
                    let mut ad = hd[n] * *k / href[n];
                    if !a.is_finite() || !ad.is_finite() {
                        a = C64::new(0.0, 0.0);
                        ad = C64::new(0.0, 0.0);
                    }
                    for m in 0..=n {
                        let nrm = norms[ni];
                        ni += 1;
                        let pnm = leg.p(n, m) * nrm;
                        let dpnm = leg.dp_dtheta(n, m) * nrm;
                        let qnm = if m > 0 { leg.p_over_sin(n, m) * nrm } else { 0.0 };
                        let mf = m as f64;
                        let trig: &[(f64, f64)] = if m == 0 {
                            &[(1.0, 0.0)]
                        } else {
                            &[((mf * ph).cos(), -mf * (mf * ph).sin()), ((mf * ph).sin(), mf * (mf * ph).cos())]
                        };
                        for &(t, dt) in trig {
                            phi[idx] = a * (pnm * t);
                            let gr = ad * (pnm * t);
                            let gth = a * (dpnm * t / r);
                            let gph = a * (qnm * dt / r);
                            grad[idx] = [
                                gr * rhat.x + gth * that.x + gph * phat.x,
                                gr * rhat.y + gth * that.y + gph * phat.y,
                                gr * rhat.z + gth * that.z + gph * phat.z,
                            ];
                            idx += 1;
                        }
                    }
                }
            }
        }
    }

    /// Far-field pattern of each unbounded wave function: `Φ_w ≈ F_w(r̂) e^{−jkr}/√r` (2D)
    /// or `F_w(r̂) e^{−jkr}/r` (3D) for `r → ∞` (relative to the expansion centre).
    pub fn far_field(&self, dir: V3, out: &mut [C64]) -> bool {
        match self {
            WaveSet::Hankel2D { k, nmax, href, .. } => {
                let th = dir.y.atan2(dir.x);
                let base = (2.0 / (PI * k)).sqrt();
                let mut idx = 0;
                for n in 0..=*nmax {
                    let nf = n as f64;
                    let ph = C64::from_polar(base, nf * PI / 2.0 + PI / 4.0) / href[n];
                    if n == 0 {
                        out[idx] = ph;
                        idx += 1;
                    } else {
                        out[idx] = ph * (nf * th).cos();
                        out[idx + 1] = ph * (nf * th).sin();
                        idx += 2;
                    }
                }
                true
            }
            WaveSet::SphHankel3D { k, nmax, href, norms, .. } => {
                let d = dir.normalized();
                let rho = (d.x * d.x + d.y * d.y).sqrt();
                let leg = Legendre::new(*nmax, d.z, rho);
                let ph = d.y.atan2(d.x);
                let mut idx = 0;
                let mut ni = 0;
                for n in 0..=*nmax {
                    // h_n^(2)(kr) ≈ j^{n+1} e^{−jkr}/(kr)
                    let radial = J.powu(n as u32 + 1) / (*k * href[n]);
                    for m in 0..=n {
                        let pnm = leg.p(n, m) * norms[ni];
                        ni += 1;
                        let mf = m as f64;
                        out[idx] = radial * pnm * (mf * ph).cos();
                        idx += 1;
                        if m > 0 {
                            out[idx] = radial * pnm * (mf * ph).sin();
                            idx += 1;
                        }
                    }
                }
                true
            }
            WaveSet::Subset { inner, keep } => {
                let mut f = vec![C64::new(0.0, 0.0); inner.len()];
                inner.far_field(dir, &mut f);
                for (i, &k) in keep.iter().enumerate() {
                    out[i] = f[k];
                }
                true
            }
            WaveSet::Cartesian { .. } | WaveSet::Fe { .. } => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every wave function must satisfy the Helmholtz equation and its analytic gradient
    /// must match finite differences.
    fn check_set(ws: &WaveSet, p: V3, k: C64, dim3: bool) {
        let n = ws.len();
        let mut phi = vec![C64::new(0.0, 0.0); n];
        let mut grad = vec![[C64::new(0.0, 0.0); 3]; n];
        ws.eval(p, &mut phi, &mut grad);
        let h = 1e-4;
        let dims = if dim3 { 3 } else { 2 };
        let mut lap = vec![C64::new(0.0, 0.0); n];
        for a in 0..dims {
            let mut e = V3::ZERO;
            match a {
                0 => e.x = h,
                1 => e.y = h,
                _ => e.z = h,
            }
            let mut pp = vec![C64::new(0.0, 0.0); n];
            let mut pm = vec![C64::new(0.0, 0.0); n];
            let mut g2 = grad.clone();
            ws.eval(p + e, &mut pp, &mut g2);
            ws.eval(p - e, &mut pm, &mut g2);
            for i in 0..n {
                let fd = (pp[i] - pm[i]) / (2.0 * h);
                let scale = 1.0 + grad[i][a].norm() + phi[i].norm() * k.norm();
                assert!(
                    (fd - grad[i][a]).norm() < 1e-5 * scale,
                    "grad mismatch fn {i} axis {a}: fd={fd} an={}",
                    grad[i][a]
                );
                lap[i] += (pp[i] - 2.0 * phi[i] + pm[i]) / (h * h);
            }
        }
        for i in 0..n {
            let res = lap[i] + k * k * phi[i];
            let scale = 1.0 + phi[i].norm() * k.norm_sqr();
            assert!(res.norm() < 1e-3 * scale, "Helmholtz residual fn {i}: {res}");
        }
    }

    #[test]
    fn cartesian_sets_solve_helmholtz() {
        let bb = Aabb { min: V3::new(-0.2, 0.1, 0.3), max: V3::new(0.9, 0.7, 1.0) };
        let k = C64::new(7.0, -0.05);
        check_set(&WaveSet::cartesian(&bb, false, k, 1.5 * k.re, 1), V3::xy(0.3, 0.4), k, false);
        check_set(&WaveSet::cartesian(&bb, true, k, 1.0 * k.re, 1), V3::new(0.3, 0.4, 0.6), k, true);
    }

    #[test]
    fn unbounded_sets_solve_helmholtz() {
        let k = 5.0;
        let ws = WaveSet::hankel2d(V3::xy(0.1, -0.2), 0.8, k, 8);
        check_set(&ws, V3::xy(1.1, 0.4), C64::new(k, 0.0), false);
        let ws = WaveSet::sph_hankel3d(V3::new(0.1, -0.2, 0.05), 0.8, k, 6);
        check_set(&ws, V3::new(0.7, 0.5, 0.9), C64::new(k, 0.0), true);
        // close to the polar axis
        check_set(&ws, V3::new(0.1 + 1e-3, -0.2, 1.5), C64::new(k, 0.0), true);
    }
}

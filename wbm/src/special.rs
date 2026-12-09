//! Special functions needed by the wave based method:
//! cylindrical Bessel/Hankel functions (2D unbounded wave functions, line sources),
//! spherical Bessel/Hankel functions and associated Legendre functions (3D unbounded
//! wave functions) and Gauss-Legendre quadrature rules.
//!
//! Time convention throughout the crate is `e^{+jωt}`, hence outgoing waves are
//! described with Hankel functions of the *second* kind (Pluymers 2006, eq. 6.4).

use num_complex::Complex64 as C64;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

// std's EULER_GAMMA is not stable yet
#[allow(clippy::approx_constant)]
pub const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

fn miller_start(nmax: usize, x: f64) -> usize {
    let base = nmax.max(x.ceil() as usize) as f64;
    let m = (base + 30.0 + 10.0 * base.sqrt()) as usize;
    m + (m % 2) // even
}

/// Cylindrical Bessel functions `J_n(x)` and `Y_n(x)` for `n = 0..=nmax`, real `x > 0`.
///
/// `J_n` is computed with Miller's backward recurrence normalised by
/// `J_0 + 2 Σ J_{2k} = 1`; `Y_0`, `Y_1` follow from Neumann series in the (normalised)
/// `J_n` values and `Y_n` from the (stable) forward recurrence.
pub fn bessel_jy(nmax: usize, x: f64) -> (Vec<f64>, Vec<f64>) {
    assert!(x > 0.0, "bessel_jy requires x > 0 (got {x})");
    let m = miller_start(nmax.max(1), x);
    let mut j = vec![0.0f64; m + 2];
    j[m] = 1e-30;
    for k in (1..=m).rev() {
        j[k - 1] = (2.0 * k as f64 / x) * j[k] - j[k + 1];
        if j[k - 1].abs() > 1e250 {
            for v in j[k - 1..].iter_mut() {
                *v *= 1e-250;
            }
        }
    }
    let mut sum = j[0];
    let mut k = 2;
    while k <= m {
        sum += 2.0 * j[k];
        k += 2;
    }
    for v in j.iter_mut() {
        *v /= sum;
    }
    // Neumann series for Y0 and Y1 (Abramowitz & Stegun 9.1.88, 9.1.89).
    let lg = (0.5 * x).ln() + EULER_GAMMA;
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut k = 1usize;
    while 2 * k < m {
        let sign = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
        s0 += sign * j[2 * k] / k as f64;
        s1 += sign * (2 * k + 1) as f64 * j[2 * k + 1] / (k * (k + 1)) as f64;
        k += 1;
    }
    let y0 = (2.0 / PI) * lg * j[0] - (4.0 / PI) * s0;
    let y1 = (2.0 / PI) * (-j[0] / x + (lg - 1.0) * j[1] - s1);
    let mut y = vec![0.0f64; nmax + 1];
    y[0] = y0;
    if nmax >= 1 {
        y[1] = y1;
    }
    for n in 1..nmax {
        y[n + 1] = (2.0 * n as f64 / x) * y[n] - y[n - 1];
    }
    j.truncate(nmax + 1);
    (j, y)
}

/// Hankel functions of the second kind `H_n^(2)(x) = J_n - j Y_n` and their
/// derivatives with respect to the argument, `n = 0..=nmax`, real `x > 0`.
pub fn hankel2_with_deriv(nmax: usize, x: f64) -> (Vec<C64>, Vec<C64>) {
    let (j, y) = bessel_jy(nmax + 1, x);
    let h: Vec<C64> = (0..=nmax + 1).map(|n| C64::new(j[n], -y[n])).collect();
    let mut d = Vec::with_capacity(nmax + 1);
    for n in 0..=nmax {
        if n == 0 {
            d.push(-h[1]);
        } else {
            d.push(h[n - 1] - h[n] * (n as f64 / x));
        }
    }
    let mut h = h;
    h.truncate(nmax + 1);
    (h, d)
}

/// `H_0^(2)(z)` and `H_1^(2)(z)` for a complex argument (used by 2D line sources in
/// damped fluids). Falls back to the accurate real routine when `z` is real.
pub fn hankel2_01(z: C64) -> (C64, C64) {
    if z.im == 0.0 && z.re > 0.0 {
        let (h, _) = hankel2_with_deriv(1, z.re);
        let (j, y) = bessel_jy(1, z.re);
        let _ = h;
        return (C64::new(j[0], -y[0]), C64::new(j[1], -y[1]));
    }
    let j = C64::new(0.0, 1.0);
    if z.norm() < 12.0 {
        // Power series.
        let q = -z * z * 0.25;
        let mut term0 = C64::new(1.0, 0.0); // (−z²/4)^k / (k!)^2
        let mut term1 = C64::new(1.0, 0.0); // (−z²/4)^k / (k!(k+1)!)
        let mut j0 = term0;
        let mut j1s = term1;
        let mut hk = 0.0; // harmonic number H_k
        let mut y0s = C64::new(0.0, 0.0);
        let mut psi_k1 = -EULER_GAMMA; // ψ(k+1)
        let mut psi_k2 = 1.0 - EULER_GAMMA; // ψ(k+2)
        let mut y1s = term1 * (psi_k1 + psi_k2);
        for k in 1..80 {
            let kf = k as f64;
            term0 = term0 * q / (kf * kf);
            term1 = term1 * q / (kf * (kf + 1.0));
            hk += 1.0 / kf;
            psi_k1 += 1.0 / kf;
            psi_k2 += 1.0 / (kf + 1.0);
            j0 += term0;
            j1s += term1;
            // Y0 series: Σ (−1)^{k+1} H_k (z²/4)^k/(k!)² = −Σ H_k q^k/(k!)²
            y0s -= term0 * hk;
            y1s += term1 * (psi_k1 + psi_k2);
            if term0.norm() < 1e-17 * j0.norm().max(1e-300) && k > 5 {
                break;
            }
        }
        let j1 = z * 0.5 * j1s;
        let lg = (z * 0.5).ln() + EULER_GAMMA;
        let y0 = (2.0 / PI) * (lg * j0 + y0s);
        let y1 = -2.0 / (PI * z) + (2.0 / PI) * (z * 0.5).ln() * j1 - (1.0 / PI) * (z * 0.5) * y1s;
        (j0 - j * y0, j1 - j * y1)
    } else {
        let h = |nu: f64| -> C64 {
            let mu = 4.0 * nu * nu;
            let mut sum = C64::new(1.0, 0.0);
            let mut term = C64::new(1.0, 0.0);
            for k in 1..30 {
                let kf = k as f64;
                let a = (mu - (2.0 * kf - 1.0).powi(2)) / (kf * 8.0);
                let next = term * a * (-j) / z;
                if next.norm() > term.norm() {
                    break;
                }
                term = next;
                sum += term;
                if term.norm() < 1e-17 {
                    break;
                }
            }
            let w = z - nu * PI / 2.0 - PI / 4.0;
            (2.0 / (PI * z)).sqrt() * (-j * w).exp() * sum
        };
        (h(0.0), h(1.0))
    }
}

/// Spherical Bessel functions `j_n(x)`, `y_n(x)`, `n = 0..=nmax`, real `x > 0`.
pub fn sph_jy(nmax: usize, x: f64) -> (Vec<f64>, Vec<f64>) {
    assert!(x > 0.0);
    let (s, c) = x.sin_cos();
    let mut y = vec![0.0f64; nmax + 1];
    y[0] = -c / x;
    if nmax >= 1 {
        y[1] = -c / (x * x) - s / x;
    }
    for n in 1..nmax {
        y[n + 1] = ((2 * n + 1) as f64 / x) * y[n] - y[n - 1];
    }
    let m = miller_start(nmax.max(1), x);
    let mut j = vec![0.0f64; m + 2];
    j[m] = 1e-30;
    for n in (1..=m).rev() {
        j[n - 1] = ((2 * n + 1) as f64 / x) * j[n] - j[n + 1];
        if j[n - 1].abs() > 1e250 {
            for v in j[n - 1..].iter_mut() {
                *v *= 1e-250;
            }
        }
    }
    let j0e = s / x;
    let j1e = s / (x * x) - c / x;
    let scale = if j0e.abs() >= j1e.abs() { j0e / j[0] } else { j1e / j[1] };
    j.truncate(nmax + 1);
    for v in j.iter_mut() {
        *v *= scale;
    }
    (j, y)
}

/// Spherical Hankel functions of the second kind `h_n^(2)(x) = j_n − j y_n` and derivatives.
pub fn sph_hankel2_with_deriv(nmax: usize, x: f64) -> (Vec<C64>, Vec<C64>) {
    let (j, y) = sph_jy(nmax + 1, x);
    let h: Vec<C64> = (0..=nmax + 1).map(|n| C64::new(j[n], -y[n])).collect();
    let mut d = Vec::with_capacity(nmax + 1);
    for n in 0..=nmax {
        if n == 0 {
            d.push(-h[1]);
        } else {
            d.push(h[n - 1] - h[n] * ((n + 1) as f64 / x));
        }
    }
    let mut h = h;
    h.truncate(nmax + 1);
    (h, d)
}

/// Spherical Bessel `j_n` and its derivative (real argument) — used by analytic references.
pub fn sph_j_with_deriv(nmax: usize, x: f64) -> (Vec<f64>, Vec<f64>) {
    let (j, _) = sph_jy(nmax + 1, x);
    let d = (0..=nmax)
        .map(|n| if n == 0 { -j[1] } else { j[n - 1] - (n + 1) as f64 / x * j[n] })
        .collect();
    (j[..=nmax].to_vec(), d)
}

/// Associated Legendre data at a given polar angle, Condon–Shortley phase.
///
/// For `m ≥ 1` the functions are stored divided by `sin θ` (`q[n][m] = P_n^m / sin θ`),
/// which stays finite at the poles and allows a pole-safe gradient evaluation.
pub struct Legendre {
    pub nmax: usize,
    pub cos_t: f64,
    pub sin_t: f64,
    /// `P_n^0` for m = 0, `P_n^m / sinθ` for m ≥ 1. Index `[n*(nmax+2) + m]`.
    q: Vec<f64>,
}

impl Legendre {
    pub fn new(nmax: usize, cos_t: f64, sin_t: f64) -> Self {
        let w = nmax + 2;
        let mut q = vec![0.0; (nmax + 2) * w];
        let x = cos_t;
        // m = 0 : ordinary Legendre polynomials.
        q[0] = 1.0;
        if nmax + 1 >= 1 {
            q[w] = x;
        }
        for n in 2..=nmax + 1 {
            q[n * w] = ((2 * n - 1) as f64 * x * q[(n - 1) * w] - (n - 1) as f64 * q[(n - 2) * w]) / n as f64;
        }
        // m >= 1 : divided by sin θ.
        let mut dfact = 1.0; // (2m−1)!!
        for m in 1..=nmax + 1 {
            dfact *= (2 * m - 1) as f64;
            let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
            q[m * w + m] = sign * dfact * sin_t.powi(m as i32 - 1);
            if m < nmax + 1 {
                q[(m + 1) * w + m] = x * (2 * m + 1) as f64 * q[m * w + m];
            }
            for n in m + 2..=nmax + 1 {
                q[n * w + m] = (x * (2 * n - 1) as f64 * q[(n - 1) * w + m] - (n + m - 1) as f64 * q[(n - 2) * w + m])
                    / (n - m) as f64;
            }
        }
        Legendre { nmax, cos_t, sin_t, q }
    }

    fn qv(&self, n: usize, m: usize) -> f64 {
        if m > n {
            0.0
        } else {
            self.q[n * (self.nmax + 2) + m]
        }
    }

    /// `P_n^m(cos θ)`.
    pub fn p(&self, n: usize, m: usize) -> f64 {
        if m == 0 { self.qv(n, 0) } else { self.sin_t * self.qv(n, m) }
    }

    /// `P_n^m / sin θ` for `m ≥ 1` (finite everywhere).
    pub fn p_over_sin(&self, n: usize, m: usize) -> f64 {
        debug_assert!(m >= 1);
        self.qv(n, m)
    }

    /// `d P_n^m(cos θ) / dθ`.
    pub fn dp_dtheta(&self, n: usize, m: usize) -> f64 {
        if m == 0 {
            if n == 0 { 0.0 } else { self.sin_t * self.qv(n, 1) }
        } else {
            let prev = if n >= 1 { self.qv(n - 1, m) } else { 0.0 };
            n as f64 * self.cos_t * self.qv(n, m) - (n + m) as f64 * prev
        }
    }
}

/// Semi-normalisation factor `sqrt((2−δ_m0) (n−m)!/(n+m)!)` (Schmidt) which keeps the
/// real spherical harmonics bounded by one.
pub fn schmidt_norm(n: usize, m: usize) -> f64 {
    let mut r = 1.0f64;
    for i in (n - m + 1)..=(n + m) {
        r /= i as f64;
    }
    let f = if m == 0 { 1.0 } else { 2.0 };
    (f * r).sqrt()
}

/// Gauss–Legendre nodes and weights on `[-1, 1]` (cached).
pub fn gauss_legendre(n: usize) -> Arc<(Vec<f64>, Vec<f64>)> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Arc<(Vec<f64>, Vec<f64>)>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(v) = cache.lock().unwrap().get(&n) {
        return v.clone();
    }
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    let m = n.div_ceil(2);
    for i in 0..m {
        let mut z = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut pp = 0.0;
        for _ in 0..100 {
            let mut p1 = 1.0;
            let mut p2 = 0.0;
            for j in 0..n {
                let p3 = p2;
                p2 = p1;
                p1 = ((2 * j + 1) as f64 * z * p2 - j as f64 * p3) / (j + 1) as f64;
            }
            pp = n as f64 * (z * p1 - p2) / (z * z - 1.0);
            let z1 = z;
            z = z1 - p1 / pp;
            if (z - z1).abs() < 1e-15 {
                break;
            }
        }
        x[i] = -z;
        x[n - 1 - i] = z;
        w[i] = 2.0 / ((1.0 - z * z) * pp * pp);
        w[n - 1 - i] = w[i];
    }
    let v = Arc::new((x, w));
    cache.lock().unwrap().insert(n, v.clone());
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * b.abs().max(1.0)
    }

    #[test]
    fn bessel_reference_values() {
        let (j, y) = bessel_jy(2, 1.0);
        assert!(close(j[0], 0.7651976865579666, 1e-13));
        assert!(close(j[1], 0.4400505857449335, 1e-13));
        assert!(close(y[0], 0.08825696421567697, 1e-13));
        assert!(close(y[1], -0.7812128213002887, 1e-13));
        let (j, y) = bessel_jy(1, 10.0);
        assert!(close(j[0], -0.2459357644513483, 1e-13));
        assert!(close(j[1], 0.04347274616886144, 1e-13));
        assert!(close(y[0], 0.05567116728359939, 1e-13));
        assert!(close(y[1], 0.24901542420695388, 1e-13));
        let (j, y) = bessel_jy(0, 50.0);
        assert!(close(j[0], 0.05581232766925181, 1e-12));
        assert!(close(y[0], -0.09806499547007708, 1e-12));
        // Wronskian J_{n+1} Y_n − J_n Y_{n+1} = 2/(πx)
        for &x in &[0.01, 0.3, 2.0, 7.7, 33.0, 120.0] {
            let (j, y) = bessel_jy(40, x);
            for n in 0..39 {
                let w = j[n + 1] * y[n] - j[n] * y[n + 1];
                let expect = 2.0 / (PI * x);
                assert!((w - expect).abs() <= 1e-10 * expect, "x={x} n={n} w={w} expect={expect}");
            }
        }
    }

    #[test]
    fn complex_hankel_matches_real() {
        for &x in &[0.5, 3.0, 11.9, 12.1, 30.0] {
            let (j, y) = bessel_jy(1, x);
            let (h0, h1) = hankel2_01(C64::new(x, 1e-300));
            assert!((h0 - C64::new(j[0], -y[0])).norm() < 1e-9, "x={x} h0={h0}");
            assert!((h1 - C64::new(j[1], -y[1])).norm() < 1e-9, "x={x} h1={h1}");
        }
    }

    #[test]
    fn spherical_bessel() {
        let x: f64 = 2.5;
        let (j, y) = sph_jy(3, x);
        let (s, c) = x.sin_cos();
        let j3 = (15.0 / x.powi(3) - 6.0 / x) * s / x - (15.0 / (x * x) - 1.0) * c / x;
        let y2 = (-3.0 / (x * x) + 1.0) * c / x - 3.0 * s / (x * x);
        assert!(close(j[0], s / x, 1e-13));
        assert!(close(j[3], j3, 1e-12));
        assert!(close(y[0], -c / x, 1e-13));
        assert!(close(y[2], y2, 1e-12));
        for &x in &[0.05, 1.0, 9.0, 40.0] {
            let (j, y) = sph_jy(30, x);
            for n in 0..30 {
                // x² (j_{n+1} y_n − j_n y_{n+1}) = 1
                let w = x * x * (j[n + 1] * y[n] - j[n] * y[n + 1]);
                assert!((w - 1.0).abs() < 1e-9, "x={x} n={n} w={w}");
            }
        }
    }

    #[test]
    fn legendre_derivative_and_values() {
        let th: f64 = 0.7;
        let l = Legendre::new(6, th.cos(), th.sin());
        // P_2^1 = -3 x sqrt(1-x^2)
        assert!(close(l.p(2, 1), -3.0 * th.cos() * th.sin(), 1e-13));
        // P_3^3 = -15 (1-x^2)^{3/2}
        assert!(close(l.p(3, 3), -15.0 * th.sin().powi(3), 1e-13));
        let h = 1e-6;
        let lp = Legendre::new(6, (th + h).cos(), (th + h).sin());
        let lm = Legendre::new(6, (th - h).cos(), (th - h).sin());
        for n in 0..=6 {
            for m in 0..=n {
                let fd = (lp.p(n, m) - lm.p(n, m)) / (2.0 * h);
                assert!((fd - l.dp_dtheta(n, m)).abs() < 1e-6 * (1.0 + fd.abs()), "n={n} m={m}");
            }
        }
    }

    #[test]
    fn gauss_rule() {
        let r = gauss_legendre(12);
        let s: f64 = r.0.iter().zip(&r.1).map(|(x, w)| w * x.powi(10)).sum();
        assert!((s - 2.0 / 11.0).abs() < 1e-14);
    }
}

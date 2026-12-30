//! 3D/2D Stratton–Chu far-field transform, Jones polarization analysis, exact analytical 3D
//! sphere and 2D cylinder Mie series, 3D asymptotic Physical Optics (Gordon 1975), 2D open-region
//! EFIE/CFIE Boundary Element Method (BEM), and 3D thin-wire Method of Moments (MoM) antenna and
//! phased-array solver in SI units under the $e^{+j\omega t}$ phasor convention.
//!
//! # Conventions
//! - Phasor convention: $e^{+j\omega t}$, free-space wavenumber $k = 2\pi f / c_0$, wavelength
//!   $\lambda = c_0 / f$, outgoing 3D Green's function $G_{3D}(R) = e^{-jkR} / (4\pi R)$, outgoing
//!   2D Green's function $G_{2D}(R) = -\frac{j}{4} H_0^{(2)}(kR)$.
//! - Spherical coordinates: polar angle $\theta \in [0, \pi]$ measured from $+z$, azimuth angle
//!   $\phi \in [0, 2\pi)$ measured from $+x$ toward $+y$.
//! - Range-normalized electric far field:
//!   $\mathbf{E}_{\text{ff}}(\theta, \phi) = \lim_{r \to \infty} r e^{+jkr} \mathbf{E}(r, \theta, \phi)$ [V].
//!
//! # References
//! - C. A. Balanis, *Advanced Engineering Electromagnetics*, 2nd ed., Wiley, 2012, Ch. 11–12.
//! - C. A. Balanis, *Antenna Theory: Analysis and Design*, 4th ed., Wiley, 2016, Ch. 2, 8 & 12.
//! - C. F. Bohren & D. R. Huffman, *Absorption and Scattering of Light by Small Particles*, Wiley, 1983, Ch. 4.
//! - W. B. Gordon, "Far-field approximations to the Kirchhoff–Helmholtz representations of scattered
//!   fields", *IEEE Trans. Antennas Propag.* 23(4):590–592, 1975.
//! - R. F. Harrington, *Field Computation by Moment Methods*, IEEE Press, 1993.
//! - J. R. Mautz & R. F. Harrington, "H-field, E-field, and combined-field solutions for conducting
//!   bodies of revolution", *AEÜ* 32:157–164, 1978.
//! - W. C. Gibson, *The Method of Moments in Electromagnetics*, 3rd ed., CRC Press, 2021.
//! - K. Kurokawa, "Power waves and the scattering matrix", *IEEE Trans. Microw. Theory Tech.*
//!   13(2):194–202, 1965.
//! - W. J. Wiscombe, "Improved Mie scattering algorithms", *Appl. Opt.* 19(9):1505–1509, 1980.
//! - F. W. J. Olver et al., *NIST Digital Library of Mathematical Functions (DLMF)*, Ch. 10.
//! - I. H. Abbott & A. E. von Doenhoff, *Theory of Wing Sections*, Dover, 1959.

use super::materials::{C0, ETA0, MU0};
use faer::Mat;
use faer::linalg::solvers::Solve;
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::{E, PI};

/// Euler–Mascheroni constant $\gamma_E$.
const EULER_GAMMA_CONST: f64 = 0.577_215_664_901_532_9;
/// Exponential of Euler–Mascheroni constant $\gamma = e^{\gamma_E} \approx 1.781072417990198$.
const EXP_EULER_GAMMA: f64 = 1.781_072_417_990_198;
/// Floor for dB conversions to avoid `-inf` / `NaN` on exact nulls.
const DB_FLOOR: f64 = 1.0e-30;

/// 4-point Gauss–Legendre nodes on $[-1, 1]$.
const GL4_X: [f64; 4] = [
    -0.861_136_311_594_052_6,
    -0.339_981_043_584_856_3,
    0.339_981_043_584_856_3,
    0.861_136_311_594_052_6,
];
/// 4-point Gauss–Legendre weights on $[-1, 1]$.
const GL4_W: [f64; 4] = [
    0.347_854_845_137_453_8,
    0.652_145_154_862_546_1,
    0.652_145_154_862_546_1,
    0.347_854_845_137_453_8,
];

/// 6-point Gauss–Legendre nodes on $[-1, 1]$.
const GL6_X: [f64; 6] = [
    -0.932_469_514_203_152,
    -0.661_209_386_466_264_5,
    -0.238_619_186_083_196_9,
    0.238_619_186_083_196_9,
    0.661_209_386_466_264_5,
    0.932_469_514_203_152,
];
/// 6-point Gauss–Legendre weights on $[-1, 1]$.
const GL6_W: [f64; 6] = [
    0.171_324_492_379_170_4,
    0.360_761_573_048_138_6,
    0.467_913_934_572_691,
    0.467_913_934_572_691,
    0.360_761_573_048_138_6,
    0.171_324_492_379_170_4,
];

/// 8-point Gauss–Legendre nodes on $[0, 1]$.
const GL8_01_T: [f64; 8] = [
    0.019_855_071_751_231_884,
    0.101_666_761_293_186_63,
    0.237_233_795_041_835_5,
    0.408_282_678_752_175_1,
    0.591_717_321_247_824_9,
    0.762_766_204_958_164_5,
    0.898_333_238_706_813_4,
    0.980_144_928_248_768_1,
];
/// 8-point Gauss–Legendre weights on $[0, 1]$.
const GL8_01_W: [f64; 8] = [
    0.050_614_268_145_188_13,
    0.111_190_517_226_687_23,
    0.156_853_322_938_943_64,
    0.181_341_891_689_181,
    0.181_341_891_689_181,
    0.156_853_322_938_943_64,
    0.111_190_517_226_687_23,
    0.050_614_268_145_188_13,
];

/// 7-point Dunavant symmetric quadrature rule on the reference triangle (degree-5 exact).
const DUNAVANT7: [(f64, f64, f64); 7] = [
    (1.0 / 3.0, 1.0 / 3.0, 0.225),
    (0.059_715_871_789_770, 0.470_142_064_105_115, 0.132_394_152_788_506),
    (0.470_142_064_105_115, 0.059_715_871_789_770, 0.132_394_152_788_506),
    (0.470_142_064_105_115, 0.470_142_064_105_115, 0.132_394_152_788_506),
    (0.797_426_985_353_087, 0.101_286_507_323_456, 0.125_939_180_544_827),
    (0.101_286_507_323_456, 0.797_426_985_353_087, 0.125_939_180_544_827),
    (0.101_286_507_323_456, 0.101_286_507_323_456, 0.125_939_180_544_827),
];

// ============================================================================
// Small vector & quadrature helpers
// ============================================================================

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
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(s: f64, a: [f64; 3]) -> [f64; 3] {
    [s * a[0], s * a[1], s * a[2]]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn normalize3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    if n > 0.0 { scale3(1.0 / n, a) } else { [0.0, 0.0, 0.0] }
}

#[inline]
fn cdot3(a: [C64; 3], b: [f64; 3]) -> C64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sinc_unnorm(u: f64) -> f64 {
    if u.abs() < 1.0e-3 {
        let u2 = u * u;
        1.0 - u2 / 6.0 + u2 * u2 / 120.0
    } else {
        u.sin() / u
    }
}

/// Spherical unit vectors `(\hat{r}, \hat{\theta}, \hat{\phi})` at `(theta_rad, phi_rad)`.
#[inline]
fn spherical_basis(theta_rad: f64, phi_rad: f64) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let (st, ct) = theta_rad.sin_cos();
    let (sp, cp) = phi_rad.sin_cos();
    let r_hat = [st * cp, st * sp, ct];
    let t_hat = [ct * cp, ct * sp, -st];
    let p_hat = [-sp, cp, 0.0];
    (r_hat, t_hat, p_hat)
}

/// Orthonormal transverse unit basis `(\hat{\theta}, \hat{\phi})` from an arbitrary unit direction.
fn dir_to_theta_phi(dir: [f64; 3]) -> (f64, f64) {
    let d = normalize3(dir);
    let theta = d[2].clamp(-1.0, 1.0).acos();
    let phi = d[1].atan2(d[0]);
    (theta, phi)
}

/// $e^{j\alpha}$ without losing precision.
#[inline]
fn cis(alpha: f64) -> C64 {
    let (s, c) = alpha.sin_cos();
    C64::new(c, s)
}

/// Computes $n$-point Gauss–Legendre nodes and weights on $[a, b]$ via Newton–Raphson on $P_n$.
fn gauss_legendre_ab(n: usize, a: f64, b: f64) -> (Vec<f64>, Vec<f64>) {
    let n = n.max(1);
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    let m = n.div_ceil(2);
    let xm = 0.5 * (a + b);
    let xl = 0.5 * (b - a);
    for i in 0..m {
        let mut z = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut pp = 0.0;
        for _ in 0..64 {
            let mut p1 = 1.0;
            let mut p2 = 0.0;
            for j in 1..=n {
                let p3 = p2;
                p2 = p1;
                p1 = ((2 * j - 1) as f64 * z * p2 - (j - 1) as f64 * p3) / j as f64;
            }
            pp = n as f64 * (z * p1 - p2) / (z * z - 1.0);
            let z1 = z;
            z = z1 - p1 / pp;
            if (z - z1).abs() <= 1.0e-15 {
                break;
            }
        }
        x[i] = xm - xl * z;
        x[n - 1 - i] = xm + xl * z;
        let wi = 2.0 * xl / ((1.0 - z * z) * pp * pp);
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
    (x, w)
}

#[inline]
fn to_db_power(val: f64) -> f64 {
    10.0 * val.max(DB_FLOOR).log10()
}

/// Checks if a unit-scaled vector `k_inc` is valid and returns normalized `(k_hat, e_hat)`.
fn ortho_e_pol(k_hat: [f64; 3], e_pol: [f64; 3]) -> [f64; 3] {
    let e_perp = sub3(e_pol, scale3(dot3(e_pol, k_hat), k_hat));
    if norm3(e_perp) > 1.0e-12 {
        e_perp
    } else {
        // Fallback if user accidentally passed e_pol parallel to k_hat
        let ref_v = if k_hat[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        normalize3(cross3(ref_v, k_hat))
    }
}

/// Complex $n \times n$ matrix inversion via `faer` partial-pivoting LU.
fn invert_complex_matrix(mat: &[Vec<C64>]) -> Result<Vec<Vec<C64>>, String> {
    let n = mat.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let a = Mat::<C64>::from_fn(n, n, |r, c| mat[r][c]);
    let rhs = Mat::<C64>::from_fn(n, n, |r, c| {
        if r == c { C64::new(1.0, 0.0) } else { C64::new(0.0, 0.0) }
    });
    let lu = a.partial_piv_lu();
    let inv = Solve::solve(&lu, &rhs);
    let mut out = vec![vec![C64::new(0.0, 0.0); n]; n];
    for r in 0..n {
        for c in 0..n {
            let v = inv[(r, c)];
            if !v.re.is_finite() || !v.im.is_finite() {
                return Err("Singular or ill-conditioned complex matrix during inversion".into());
            }
            out[r][c] = v;
        }
    }
    Ok(out)
}

// ============================================================================
// 0. Special Functions (Bessel, Neumann, Hankel, Spherical Bessel/Hankel)
// ============================================================================

/// Cylindrical Bessel functions of the first kind $[J_0(x), \dots, J_{n_{\max}}(x)]$ for $x \ge 0$,
/// computed via downward Miller recurrence with periodic rescaling and the Neumann normalization
/// identity $J_0(x) + 2\sum_{k=1}^{\infty} J_{2k}(x) = 1$ (DLMF §10.6, §10.12).
pub fn bessel_jn(x: f64, n_max: usize) -> Vec<f64> {
    let mut vals = vec![0.0; n_max + 1];
    if x <= 0.0 {
        vals[0] = 1.0;
        return vals;
    }
    let x_int = x.floor() as usize;
    let pad = ((4.5 * x.cbrt()).ceil() as usize + 35).max(45);
    let mut m_start = n_max.max(x_int) + pad;
    if m_start % 2 == 1 {
        m_start += 1;
    }
    let mut j_next = 0.0;
    let mut j_curr = 1.0e-30;
    let mut even_sum = 0.0;
    for k in (1..=m_start).rev() {
        let j_prev = (2.0 * k as f64 / x) * j_curr - j_next;
        j_next = j_curr;
        j_curr = j_prev;
        if j_curr.abs() > 1.0e100 {
            let scale = 1.0e-100;
            j_curr *= scale;
            j_next *= scale;
            even_sum *= scale;
            for v in &mut vals {
                *v *= scale;
            }
        }
        let idx = k - 1;
        if idx <= n_max {
            vals[idx] = j_curr;
        }
        if idx > 0 && idx % 2 == 0 {
            even_sum += j_curr;
        }
    }
    let inv_norm = 1.0 / (vals[0] + 2.0 * even_sum);
    for v in &mut vals {
        *v *= inv_norm;
    }
    vals
}

/// Computes `(J_n, Y_n)` simultaneously up to `n_max` for $x > 0$ using downward Miller recurrence
/// for $J_n$, the uniformly convergent Neumann series for $Y_0(x)$ and $Y_1(x)$ (DLMF §10.8.2),
/// and stable upward recurrence for $Y_n(x)$, $n \ge 2$.
fn bessel_jn_yn(x: f64, n_max: usize) -> (Vec<f64>, Vec<f64>) {
    if x <= 0.0 {
        let mut j = vec![0.0; n_max + 1];
        j[0] = 1.0;
        let y = vec![f64::NEG_INFINITY; n_max + 1];
        return (j, y);
    }
    // Fast ascending series for small arguments x <= 0.1 when only orders 0 and 1 are needed.
    if x <= 0.1 && n_max <= 1 {
        let hx = 0.5 * x;
        let hx2 = -hx * hx;
        let mut j0 = 1.0;
        let mut term = 1.0;
        let mut s0 = 0.0;
        let mut hm = 0.0;
        for m in 1..12 {
            let mf = m as f64;
            term *= hx2 / (mf * mf);
            j0 += term;
            hm += 1.0 / mf;
            s0 -= term * hm;
            if term.abs() < 1.0e-17 {
                break;
            }
        }
        let log_term = hx.ln() + EULER_GAMMA_CONST;
        let y0 = (2.0 / PI) * (log_term * j0 + s0);
        if n_max == 0 {
            return (vec![j0], vec![y0]);
        }
        let mut j1 = hx;
        let mut t1 = hx;
        let mut s1 = hx;
        let mut hm1 = 0.0;
        for m in 1..12 {
            let mf = m as f64;
            t1 *= hx2 / (mf * (mf + 1.0));
            j1 += t1;
            hm1 += 1.0 / mf;
            s1 += t1 * (2.0 * hm1 + 1.0 / (mf + 1.0));
            if t1.abs() < 1.0e-17 * j1.abs().max(1.0) {
                break;
            }
        }
        let y1 = (2.0 / PI) * (log_term * j1 - 1.0 / x - 0.5 * s1);
        return (vec![j0, j1], vec![y0, y1]);
    }

    // DLMF 10.8.2 Neumann sum needs J_0 .. J_{m_max + 2} where m_max is even and past the Airy tail.
    let x_int = x.floor() as usize;
    let pad = ((4.5 * x.cbrt()).ceil() as usize + 35).max(45);
    let mut m_max = n_max.max(x_int + pad);
    if m_max % 2 == 1 {
        m_max += 1;
    }
    let j_all = bessel_jn(x, m_max + 2);
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let half = m_max / 2;
    for m in 1..=half {
        let sign = if m % 2 == 1 { 1.0 } else { -1.0 };
        let inv_m = 1.0 / m as f64;
        s0 += sign * j_all[2 * m] * inv_m;
        s1 += sign * (j_all[2 * m - 1] - j_all[2 * m + 1]) * inv_m;
    }
    let log_term = (0.5 * x).ln() + EULER_GAMMA_CONST;
    let y0 = (2.0 / PI) * (log_term * j_all[0] + 2.0 * s0);
    let y1 = -(2.0 / PI) * (j_all[0] / x - log_term * j_all[1] + s1);

    let mut y = vec![0.0; n_max + 1];
    y[0] = y0;
    if n_max >= 1 {
        y[1] = y1;
    }
    for n in 1..n_max {
        y[n + 1] = (2.0 * n as f64 / x) * y[n] - y[n - 1];
    }
    let j = j_all[..=n_max].to_vec();
    (j, y)
}

/// Cylindrical Neumann (Bessel second kind) functions $[Y_0(x), \dots, Y_{n_{\max}}(x)]$ for $x > 0$.
pub fn bessel_yn(x: f64, n_max: usize) -> Vec<f64> {
    bessel_jn_yn(x, n_max).1
}

/// Cylindrical Hankel functions of the second kind $[H_0^{(2)}(x), \dots, H_{n_{\max}}^{(2)}(x)]$,
/// where $H_n^{(2)}(x) = J_n(x) - j Y_n(x)$ (outgoing under $e^{+j\omega t}$).
pub fn hankel2_n(x: f64, n_max: usize) -> Vec<C64> {
    let (j, y) = bessel_jn_yn(x, n_max);
    j.into_iter().zip(y).map(|(jv, yv)| C64::new(jv, -yv)).collect()
}

/// Fast evaluation of $(H_0^{(2)}(x), H_1^{(2)}(x))$ for 2D BEM kernels.
#[inline]
fn hankel2_01(x: f64) -> (C64, C64) {
    let (j, y) = bessel_jn_yn(x, 1);
    (C64::new(j[0], -y[0]), C64::new(j[1], -y[1]))
}

/// Computes spherical Bessel and Neumann functions $(j_n(x), y_n(x))$ up to `n_max`.
fn sph_bessel_jn_yn(x: f64, n_max: usize) -> (Vec<f64>, Vec<f64>) {
    if x < 1.0e-15 {
        let mut j = vec![0.0; n_max + 1];
        j[0] = 1.0;
        let y = vec![f64::NEG_INFINITY; n_max + 1];
        return (j, y);
    }
    // Upward recurrence for y_n(x) is strictly stable for all n >= 0.
    let mut y = vec![0.0; n_max + 1];
    let (sx, cx) = x.sin_cos();
    y[0] = -cx / x;
    if n_max >= 1 {
        y[1] = -cx / (x * x) - sx / x;
    }
    for n in 1..n_max {
        y[n + 1] = ((2 * n + 1) as f64 / x) * y[n] - y[n - 1];
    }

    // Downward Miller recurrence for j_n(x), normalized against max(|j_0|, |j_1|).
    let x_int = x.floor() as usize;
    let pad = ((4.5 * x.cbrt()).ceil() as usize + 25).max(35);
    let m_start = n_max.max(x_int) + pad;
    let mut j = vec![0.0; n_max + 1];
    let mut j_next = 0.0;
    let mut j_curr = 1.0e-30;
    for k in (1..=m_start).rev() {
        let j_prev = ((2 * k + 1) as f64 / x) * j_curr - j_next;
        j_next = j_curr;
        j_curr = j_prev;
        if j_curr.abs() > 1.0e100 {
            let scale = 1.0e-100;
            j_curr *= scale;
            j_next *= scale;
            for v in &mut j {
                *v *= scale;
            }
        }
        let idx = k - 1;
        if idx <= n_max {
            j[idx] = j_curr;
        }
    }
    let (j0_ex, j1_ex) = if x < 1.0e-3 {
        let x2 = x * x;
        (1.0 - x2 / 6.0 + x2 * x2 / 120.0, x / 3.0 - x * x2 / 30.0 + x * x2 * x2 / 840.0)
    } else {
        (sx / x, sx / (x * x) - cx / x)
    };
    let scale = if n_max == 0 || j0_ex.abs() >= j1_ex.abs() {
        j0_ex / j[0]
    } else {
        j1_ex / j[1]
    };
    for v in &mut j {
        *v *= scale;
    }
    (j, y)
}

/// Spherical Bessel functions of the first kind $[j_0(x), \dots, j_{n_{\max}}(x)]$.
pub fn sph_bessel_jn(x: f64, n_max: usize) -> Vec<f64> {
    sph_bessel_jn_yn(x, n_max).0
}

/// Spherical Neumann functions $[y_0(x), \dots, y_{n_{\max}}(x)]$ for $x > 0$.
pub fn sph_bessel_yn(x: f64, n_max: usize) -> Vec<f64> {
    sph_bessel_jn_yn(x, n_max).1
}

/// Spherical Hankel functions of the second kind $[h_0^{(2)}(x), \dots, h_{n_{\max}}^{(2)}(x)]$,
/// $h_n^{(2)}(x) = j_n(x) - j y_n(x)$.
pub fn sph_hankel2_n(x: f64, n_max: usize) -> Vec<C64> {
    let (j, y) = sph_bessel_jn_yn(x, n_max);
    j.into_iter().zip(y).map(|(jv, yv)| C64::new(jv, -yv)).collect()
}

// ============================================================================
// 1. 3D Stratton–Chu Far-Field Transform & Jones Polarization
// ============================================================================

/// One discrete surface element on a closed Huygens equivalence surface.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HuygensElement {
    /// Element centroid $\mathbf{r}'$ [m].
    pub pos: [f64; 3],
    /// Element surface area $dS'$ [m²].
    pub area: f64,
    /// Outward unit normal $\hat{\mathbf{n}}'$.
    pub normal: [f64; 3],
    /// Equivalent electric surface current $\mathbf{J}_s = \hat{\mathbf{n}}' \times \mathbf{H}$ [A/m].
    pub j_s: [C64; 3],
    /// Equivalent magnetic surface current $\mathbf{M}_s = -\hat{\mathbf{n}}' \times \mathbf{E}$ [V/m].
    pub m_s: [C64; 3],
}

/// Jones polarization parameters derived from far-field `(E_theta, E_phi)` complex components
/// under the $e^{+j\omega t}$ phasor convention (IEEE RHCP/LHCP definition).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct JonesPolarization {
    /// Normalized Jones vector $\theta$-component.
    pub j_theta: C64,
    /// Normalized Jones vector $\phi$-component.
    pub j_phi: C64,
    /// Right-hand circular polarization component $(E_\theta + j E_\phi) / \sqrt{2}$ [V].
    pub e_rhcp: C64,
    /// Left-hand circular polarization component $(E_\theta - j E_\phi) / \sqrt{2}$ [V].
    pub e_lhcp: C64,
    /// Linear axial ratio $AR = (|E_{\text{RHCP}}| + |E_{\text{LHCP}}|) / \bigl||E_{\text{RHCP}}| - |E_{\text{LHCP}}|\bigr| \ge 1$.
    pub axial_ratio: f64,
    /// Axial ratio in decibels $20 \log_{10}(AR)$ [dB].
    pub axial_ratio_db: f64,
    /// Polarization ellipse tilt angle $\tau = \frac{1}{2}\operatorname{atan2}(S_2, S_1)$ [deg].
    pub tilt_deg: f64,
    /// Polarization ellipse ellipticity angle $\chi = \frac{1}{2}\arcsin(S_3 / S_0)$ [deg]
    /// ($+45^\circ$ = pure RHCP, $-45^\circ$ = pure LHCP, $0^\circ$ = linear).
    pub ellipticity_deg: f64,
    /// Stokes parameters `[S0, S1, S2, S3]` [V²].
    pub stokes: [f64; 4],
}

impl JonesPolarization {
    /// Computes normalized Jones vector, RHCP/LHCP components, axial ratio, tilt, ellipticity,
    /// and Stokes parameters from `(e_theta, e_phi)`.
    pub fn from_components(e_theta: C64, e_phi: C64) -> Self {
        let s0 = e_theta.norm_sqr() + e_phi.norm_sqr();
        let norm = s0.sqrt();
        let (j_theta, j_phi) = if norm > 0.0 {
            (e_theta / norm, e_phi / norm)
        } else {
            (C64::new(0.0, 0.0), C64::new(0.0, 0.0))
        };
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        let j = C64::new(0.0, 1.0);
        let e_rhcp = (e_theta + j * e_phi) * inv_sqrt2;
        let e_lhcp = (e_theta - j * e_phi) * inv_sqrt2;
        let mr = e_rhcp.norm();
        let ml = e_lhcp.norm();
        let diff = (mr - ml).abs();
        let axial_ratio = if mr + ml == 0.0 {
            1.0
        } else if diff <= 1.0e-15 * (mr + ml) {
            f64::INFINITY
        } else {
            (mr + ml) / diff
        };
        let axial_ratio_db = if axial_ratio.is_finite() {
            20.0 * axial_ratio.max(1.0).log10()
        } else {
            f64::INFINITY
        };
        let s1 = e_theta.norm_sqr() - e_phi.norm_sqr();
        let cross = e_theta * e_phi.conj();
        let s2 = 2.0 * cross.re;
        let s3 = 2.0 * cross.im;
        let tilt_deg = 0.5 * s2.atan2(s1).to_degrees();
        let ellipticity_deg = if s0 > 0.0 {
            0.5 * (s3 / s0).clamp(-1.0, 1.0).asin().to_degrees()
        } else {
            0.0
        };
        Self {
            j_theta,
            j_phi,
            e_rhcp,
            e_lhcp,
            axial_ratio,
            axial_ratio_db,
            tilt_deg,
            ellipticity_deg,
            stokes: [s0, s1, s2, s3],
        }
    }
}

/// Far-field quantities evaluated at a single spherical direction `(\theta, \phi)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FarFieldSample {
    pub theta_rad: f64,
    pub phi_rad: f64,
    /// Range-normalized electric far field $E_{\text{ff},\theta}$ [V].
    pub e_theta: C64,
    /// Range-normalized electric far field $E_{\text{ff},\phi}$ [V].
    pub e_phi: C64,
    /// Radiation intensity $U = (|E_{\text{ff},\theta}|^2 + |E_{\text{ff},\phi}|^2) / (2\eta_0)$ [W/sr].
    pub intensity_w_sr: f64,
    /// Linear directivity $D = 4\pi U / P_{\text{rad}}$.
    pub directivity_lin: f64,
    /// Directivity in dBi.
    pub directivity_dbi: f64,
    /// Bistatic/monostatic RCS $\sigma = 4\pi |E_{\text{ff}}|^2 / |E_{\text{inc}}|^2$ [m²].
    pub rcs_m2: f64,
    /// Radar cross section in dBsm.
    pub rcs_dbsm: f64,
    pub polarization: JonesPolarization,
}

/// Full 3D radiation / scattering far-field pattern over a spherical `(theta, phi)` grid.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FarFieldPattern {
    pub freq_hz: f64,
    /// Polar grid angles $\theta_i$ [rad] (Gauss–Legendre nodes in $\cos\theta$).
    pub theta_rad: Vec<f64>,
    /// Uniform azimuth grid angles $\phi_j$ [rad] over $[0, 2\pi)$.
    pub phi_rad: Vec<f64>,
    /// Quadrature weights $w_i$ for $\int U(\theta, \phi)\,d(\cos\theta)$ corresponding to `theta_rad`.
    pub theta_weights: Vec<f64>,
    /// Row-major samples indexed by `i_theta * phi_rad.len() + i_phi`.
    pub samples: Vec<FarFieldSample>,
    /// Total radiated power $P_{\text{rad}}$ [W].
    pub p_rad_w: f64,
    /// Peak radiation intensity $U_{\max}$ [W/sr].
    pub max_intensity_w_sr: f64,
    /// Peak linear directivity $D_{\max}$.
    pub max_directivity_lin: f64,
    /// Peak directivity [dBi].
    pub max_directivity_dbi: f64,
    /// Peak gain $G = \eta_{\text{rad}} D_{\max}$ [dBi].
    pub gain_dbi: f64,
    /// Peak realized gain $(1 - |S_{11}|^2) G$ [dBi].
    pub realized_gain_dbi: f64,
    pub peak_theta_rad: f64,
    pub peak_phi_rad: f64,
    /// Half-power beamwidth in the E-plane cut through the peak [deg] (`360.0` if omnidirectional).
    pub hpbw_e_deg: f64,
    /// Half-power beamwidth in the H-plane cut through the peak [deg] (`360.0` if omnidirectional).
    pub hpbw_h_deg: f64,
    /// Front-to-back ratio $10\log_{10}(U(\hat{\mathbf{r}}_{\max}) / U(-\hat{\mathbf{r}}_{\max}))$ [dB].
    pub front_to_back_db: f64,
}

impl FarFieldPattern {
    /// Returns the sample at grid indices `(i_theta, i_phi)`.
    pub fn sample_at(&self, i_theta: usize, i_phi: usize) -> &FarFieldSample {
        &self.samples[i_theta * self.phi_rad.len() + i_phi]
    }
}

/// Computes RCS `(sigma_m2, sigma_dbsm)` from range-normalized scattered far-field components and
/// incident electric field magnitude `e_inc_mag` [V/m].
#[inline]
pub fn rcs_from_far_field(e_theta: C64, e_phi: C64, e_inc_mag: f64) -> (f64, f64) {
    let denom = e_inc_mag * e_inc_mag;
    if denom <= 0.0 {
        return (0.0, to_db_power(0.0));
    }
    let sigma = 4.0 * PI * (e_theta.norm_sqr() + e_phi.norm_sqr()) / denom;
    (sigma, to_db_power(sigma))
}

/// Evaluates the 3D Stratton–Chu far-field radiation integral at a single direction
/// `(\theta, \phi)` (Balanis 2016, Eqs. 12-10 & 12-12).
///
/// Returns range-normalized electric far-field components `(E_ff_theta, E_ff_phi)` [V].
pub fn stratton_chu_eval(
    elements: &[HuygensElement],
    freq_hz: f64,
    theta_rad: f64,
    phi_rad: f64,
) -> (C64, C64) {
    let k = 2.0 * PI * freq_hz / C0;
    let (r_hat, t_hat, p_hat) = spherical_basis(theta_rad, phi_rad);
    let mut n_vec = [C64::new(0.0, 0.0); 3];
    let mut l_vec = [C64::new(0.0, 0.0); 3];
    for el in elements {
        let ph = cis(k * dot3(r_hat, el.pos)) * el.area;
        for c in 0..3 {
            n_vec[c] += el.j_s[c] * ph;
            l_vec[c] += el.m_s[c] * ph;
        }
    }
    let pref = C64::new(0.0, -k / (4.0 * PI));
    let e_th = pref * (cdot3(n_vec, t_hat) * ETA0 + cdot3(l_vec, p_hat));
    let e_ph = pref * (cdot3(n_vec, p_hat) * ETA0 - cdot3(l_vec, t_hat));
    (e_th, e_ph)
}

/// Finds the -3 dB half-power beamwidth [deg] along a periodic 360-degree great-circle cut
/// centered at index `0` where `u_cut[0]` is the peak intensity.
fn hpbw_from_cut(u_cut: &[f64]) -> f64 {
    let n = u_cut.len();
    if n < 4 {
        return 360.0;
    }
    let u_peak = u_cut[0];
    if u_peak <= 0.0 {
        return 360.0;
    }
    let half = 0.5 * u_peak;
    let step_deg = 360.0 / n as f64;
    // Search forward (+angle) from peak index 0
    let mut plus_deg = None;
    for i in 1..=(n / 2) {
        if u_cut[i] <= half {
            let u0 = u_cut[i - 1];
            let u1 = u_cut[i];
            let frac = if (u0 - u1).abs() > 1.0e-30 { (u0 - half) / (u0 - u1) } else { 0.0 };
            plus_deg = Some((i as f64 - 1.0 + frac.clamp(0.0, 1.0)) * step_deg);
            break;
        }
    }
    // Search backward (-angle) from peak index n -> 0
    let mut minus_deg = None;
    for i in 1..=(n / 2) {
        let idx = n - i;
        if u_cut[idx] <= half {
            let prev = if i == 1 { 0 } else { n - i + 1 };
            let u0 = u_cut[prev];
            let u1 = u_cut[idx];
            let frac = if (u0 - u1).abs() > 1.0e-30 { (u0 - half) / (u0 - u1) } else { 0.0 };
            minus_deg = Some((i as f64 - 1.0 + frac.clamp(0.0, 1.0)) * step_deg);
            break;
        }
    }
    match (plus_deg, minus_deg) {
        (Some(p), Some(m)) => (p + m).min(360.0),
        _ => 360.0,
    }
}

/// Evaluates a full 3D far-field pattern from any thread-safe `(theta, phi) -> (E_theta, E_phi)`
/// evaluator using Gauss–Legendre quadrature in $\cos\theta$ and uniform midpoint quadrature in $\phi$.
pub fn far_field_pattern_from_eval<F>(
    freq_hz: f64,
    n_theta: usize,
    n_phi: usize,
    upper_hemisphere_only: bool,
    e_inc_mag: f64,
    rad_eff: f64,
    s11_mag: f64,
    eval: F,
) -> FarFieldPattern
where
    F: Fn(f64, f64) -> (C64, C64) + Sync,
{
    let n_theta = n_theta.max(8);
    let n_phi = n_phi.max(8);
    let u_min = if upper_hemisphere_only { 0.0 } else { -1.0 };
    let (u_nodes, u_weights) = gauss_legendre_ab(n_theta, u_min, 1.0);
    // Order theta from 0 (north pole, u=+1) to pi (south pole, u=-1)
    let theta_rad: Vec<f64> = u_nodes.iter().rev().map(|u| u.clamp(-1.0, 1.0).acos()).collect();
    let theta_weights: Vec<f64> = u_weights.iter().rev().copied().collect();
    let dphi = 2.0 * PI / n_phi as f64;
    let phi_rad: Vec<f64> = (0..n_phi).map(|j| j as f64 * dphi).collect();

    let inv_2eta = 0.5 / ETA0;
    let eval_ref = &eval;
    let theta_ref = &theta_rad;
    let phi_ref = &phi_rad;
    let raw: Vec<(C64, C64, f64)> = (0..n_theta)
        .into_par_iter()
        .flat_map_iter(|it| {
            let th = theta_ref[it];
            phi_ref.iter().map(move |&ph| {
                let (et, ep) = eval_ref(th, ph);
                let u = (et.norm_sqr() + ep.norm_sqr()) * inv_2eta;
                (et, ep, u)
            })
        })
        .collect();

    let mut p_rad_w = 0.0;
    let mut max_u = 0.0;
    let mut peak_it = 0;
    let mut peak_ip = 0;
    for it in 0..n_theta {
        let wt = theta_weights[it] * dphi;
        for ip in 0..n_phi {
            let u = raw[it * n_phi + ip].2;
            p_rad_w += wt * u;
            if u > max_u {
                max_u = u;
                peak_it = it;
                peak_ip = ip;
            }
        }
    }

    let mut samples = Vec::with_capacity(n_theta * n_phi);
    for it in 0..n_theta {
        let th = theta_rad[it];
        for ip in 0..n_phi {
            let ph = phi_rad[ip];
            let (et, ep, u) = raw[it * n_phi + ip];
            let d_lin = if p_rad_w > 0.0 { 4.0 * PI * u / p_rad_w } else { 0.0 };
            let (rcs_m2, rcs_dbsm) = rcs_from_far_field(et, ep, e_inc_mag);
            samples.push(FarFieldSample {
                theta_rad: th,
                phi_rad: ph,
                e_theta: et,
                e_phi: ep,
                intensity_w_sr: u,
                directivity_lin: d_lin,
                directivity_dbi: to_db_power(d_lin),
                rcs_m2,
                rcs_dbsm,
                polarization: JonesPolarization::from_components(et, ep),
            });
        }
    }

    let max_d_lin = if p_rad_w > 0.0 { 4.0 * PI * max_u / p_rad_w } else { 0.0 };
    let max_d_dbi = to_db_power(max_d_lin);
    let eta_c = rad_eff.clamp(0.0, 1.0);
    let gain_lin = eta_c * max_d_lin;
    let mismatch = (1.0 - s11_mag * s11_mag).clamp(0.0, 1.0);
    let gain_dbi = to_db_power(gain_lin);
    let realized_gain_dbi = to_db_power(mismatch * gain_lin);

    let peak_theta = theta_rad[peak_it];
    let peak_phi = phi_rad[peak_ip];
    let (pk_r, pk_t, pk_p) = spherical_basis(peak_theta, peak_phi);
    let (pk_et, pk_ep, _) = raw[peak_it * n_phi + peak_ip];

    // Align E-plane cut with dominant electric polarization direction at the peak.
    let e_dir_vec = if pk_et.norm_sqr() >= pk_ep.norm_sqr() { pk_t } else { pk_p };
    let h_dir_vec = if pk_et.norm_sqr() >= pk_ep.norm_sqr() { pk_p } else { pk_t };

    let n_cut = 720;
    let d_psi = 2.0 * PI / n_cut as f64;
    let eval_cut = |tangent: [f64; 3]| -> Vec<f64> {
        (0..n_cut)
            .map(|i| {
                let psi = i as f64 * d_psi;
                let (s, c) = psi.sin_cos();
                let dir = add3(scale3(c, pk_r), scale3(s, tangent));
                if upper_hemisphere_only && dir[2] < 0.0 {
                    return 0.0;
                }
                let (th, ph) = dir_to_theta_phi(dir);
                let (et, ep) = eval(th, ph);
                (et.norm_sqr() + ep.norm_sqr()) * inv_2eta
            })
            .collect()
    };
    let u_e = eval_cut(e_dir_vec);
    let u_h = eval_cut(h_dir_vec);
    let hpbw_e_deg = hpbw_from_cut(&u_e);
    let hpbw_h_deg = hpbw_from_cut(&u_h);

    let back_dir = scale3(-1.0, pk_r);
    let u_back = if upper_hemisphere_only && back_dir[2] < 0.0 {
        0.0
    } else {
        let (bt, bp) = dir_to_theta_phi(back_dir);
        let (bet, bep) = eval(bt, bp);
        (bet.norm_sqr() + bep.norm_sqr()) * inv_2eta
    };
    let front_to_back_db = if max_u > 0.0 {
        10.0 * (max_u / u_back.max(max_u * 1.0e-12)).log10()
    } else {
        0.0
    };

    FarFieldPattern {
        freq_hz,
        theta_rad,
        phi_rad,
        theta_weights,
        samples,
        p_rad_w,
        max_intensity_w_sr: max_u,
        max_directivity_lin: max_d_lin,
        max_directivity_dbi: max_d_dbi,
        gain_dbi,
        realized_gain_dbi,
        peak_theta_rad: peak_theta,
        peak_phi_rad: peak_phi,
        hpbw_e_deg,
        hpbw_h_deg,
        front_to_back_db,
    }
}

/// Evaluates a full 3D Stratton–Chu far-field radiation / scattering pattern from Huygens surface
/// currents.
pub fn stratton_chu_pattern(
    elements: &[HuygensElement],
    freq_hz: f64,
    n_theta: usize,
    n_phi: usize,
    upper_hemisphere_only: bool,
    e_inc_mag: f64,
    rad_eff: f64,
    s11_mag: f64,
) -> FarFieldPattern {
    far_field_pattern_from_eval(
        freq_hz,
        n_theta,
        n_phi,
        upper_hemisphere_only,
        e_inc_mag,
        rad_eff,
        s11_mag,
        |th, ph| stratton_chu_eval(elements, freq_hz, th, ph),
    )
}

// ============================================================================
// 2. Exact Analytical Mie Series (3D PEC Sphere & 2D PEC Circular Cylinder)
// ============================================================================

/// Result of exact 3D PEC sphere Mie scattering for unit-amplitude $+z$-propagating, $+x$-polarized
/// plane-wave incidence.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MieSphereResult {
    /// Electrical size parameter $ka = 2\pi a / \lambda$.
    pub ka: f64,
    /// Range-normalized scattered far field $E_{\text{ff},\theta}(\theta, \phi)$ [V].
    pub e_theta: C64,
    /// Range-normalized scattered far field $E_{\text{ff},\phi}(\theta, \phi)$ [V].
    pub e_phi: C64,
    /// Bistatic radar cross section $\sigma(\theta, \phi)$ [m²].
    pub rcs_m2: f64,
    /// Bistatic radar cross section [dBsm].
    pub rcs_dbsm: f64,
    /// RCS normalized to geometric cross section $\sigma / (\pi a^2)$.
    pub rcs_norm: f64,
    /// Total extinction / scattering efficiency $Q_{\text{ext}} = Q_{\text{sca}} = \sigma_{\text{sca}} / (\pi a^2)$.
    pub q_ext: f64,
}

/// Exact analytical Mie series for a 3D PEC sphere of radius `radius_m` illuminated by
/// $\mathbf{E}_{\text{inc}} = \hat{\mathbf{x}} e^{-jkz}$ ($\theta = 0$ forward, $\theta = \pi$
/// monostatic backscatter; Balanis 2012, Ch. 11; Bohren & Huffman 1983, Ch. 4).
///
/// Numerically stable to $ka > 40$ using downward Miller recurrence for $j_n(ka)$ and upward
/// recurrence for $y_n(ka)$, stopping at the Wiscombe (1980) criterion.
pub fn mie_pec_sphere_rcs(radius_m: f64, freq_hz: f64, theta_rad: f64, phi_rad: f64) -> MieSphereResult {
    let k = 2.0 * PI * freq_hz / C0;
    let ka = k * radius_m;
    if ka <= 0.0 {
        return MieSphereResult {
            ka: 0.0,
            e_theta: C64::new(0.0, 0.0),
            e_phi: C64::new(0.0, 0.0),
            rcs_m2: 0.0,
            rcs_dbsm: to_db_power(0.0),
            rcs_norm: 0.0,
            q_ext: 0.0,
        };
    }
    let n_stop = (ka + 4.3 * ka.cbrt() + 6.0).ceil() as usize;
    let (jn, yn) = sph_bessel_jn_yn(ka, n_stop);
    let mu = theta_rad.cos();
    let (sp, cp) = phi_rad.sin_cos();

    let mut pi_prev = 0.0;
    let mut pi_curr = 1.0;
    let mut s1 = C64::new(0.0, 0.0);
    let mut s2 = C64::new(0.0, 0.0);
    let mut q_sum = 0.0;

    let mut psi_prev = ka * jn[0];
    let mut xi_prev = C64::new(psi_prev, -ka * yn[0]);
    for n in 1..=n_stop {
        let nf = n as f64;
        let psi_n = ka * jn[n];
        let xi_n = C64::new(psi_n, -ka * yn[n]);
        let psi_p = psi_prev - (nf / ka) * psi_n;
        let xi_p = xi_prev - (nf / ka) * xi_n;
        let an = C64::new(psi_p, 0.0) / xi_p;
        let bn = C64::new(psi_n, 0.0) / xi_n;
        psi_prev = psi_n;
        xi_prev = xi_n;

        let tau_n = nf * mu * pi_curr - (nf + 1.0) * pi_prev;
        let coeff = (2.0 * nf + 1.0) / (nf * (nf + 1.0));
        s1 += (bn * pi_curr + an * tau_n) * coeff;
        s2 += (bn * tau_n + an * pi_curr) * coeff;
        q_sum += (2.0 * nf + 1.0) * (an.norm_sqr() + bn.norm_sqr());

        let pi_next = if n < n_stop {
            ((2.0 * nf + 1.0) * mu * pi_curr - (nf + 1.0) * pi_prev) / nf
        } else {
            0.0
        };
        pi_prev = pi_curr;
        pi_curr = pi_next;

        if an.norm() + bn.norm() < 1.0e-16 && nf > ka {
            break;
        }
    }

    let j_over_k = C64::new(0.0, 1.0 / k);
    let e_theta = j_over_k * s2 * cp;
    let e_phi = -j_over_k * s1 * sp;
    let (rcs_m2, rcs_dbsm) = rcs_from_far_field(e_theta, e_phi, 1.0);
    let geom = PI * radius_m * radius_m;
    let q_ext = 2.0 * q_sum / (ka * ka);
    MieSphereResult {
        ka,
        e_theta,
        e_phi,
        rcs_m2,
        rcs_dbsm,
        rcs_norm: rcs_m2 / geom,
        q_ext,
    }
}

/// Exact monostatic (backscatter, $\theta = \pi$) RCS of a 3D PEC sphere normalized to $\pi a^2$.
///
/// Key benchmarks: Rayleigh limit $\to 9 (ka)^4$, first Mie resonance peak at $a/\lambda \approx 0.16364$
/// ($\sigma / (\pi a^2) \approx 3.655$), optical limit $ka \gg 1 \to 1.0$.
pub fn mie_pec_sphere_monostatic_rcs(radius_m: f64, freq_hz: f64) -> f64 {
    let k = 2.0 * PI * freq_hz / C0;
    let ka = k * radius_m;
    if ka <= 0.0 {
        return 0.0;
    }
    let n_stop = (ka + 4.3 * ka.cbrt() + 6.0).ceil() as usize;
    let (jn, yn) = sph_bessel_jn_yn(ka, n_stop);
    let mut psi_prev = ka * jn[0];
    let mut xi_prev = C64::new(psi_prev, -ka * yn[0]);
    let mut sum = C64::new(0.0, 0.0);
    for n in 1..=n_stop {
        let nf = n as f64;
        let psi_n = ka * jn[n];
        let xi_n = C64::new(psi_n, -ka * yn[n]);
        let psi_p = psi_prev - (nf / ka) * psi_n;
        let xi_p = xi_prev - (nf / ka) * xi_n;
        let an = C64::new(psi_p, 0.0) / xi_p;
        let bn = C64::new(psi_n, 0.0) / xi_n;
        psi_prev = psi_n;
        xi_prev = xi_n;
        let sign = if n % 2 == 1 { -1.0 } else { 1.0 };
        sum += (an - bn) * (sign * (nf + 0.5));
        if an.norm() + bn.norm() < 1.0e-16 && nf > ka {
            break;
        }
    }
    4.0 * sum.norm_sqr() / (ka * ka)
}

/// Exact analytical Mie series for the 2D echo width $\sigma_{2D}(\phi)$ [m] of an infinite PEC
/// circular cylinder of radius `radius_m` under $+x$-propagating plane-wave incidence
/// ($\phi = 0$ forward scattering, $\phi = \pi$ monostatic backscatter; Balanis 2012, §11.2).
///
/// `is_tm = true` selects $\text{TM}_z$ ($E_z$ polarization); `false` selects $\text{TE}_z$ ($H_z$ polarization).
pub fn mie_pec_cylinder_2d(radius_m: f64, freq_hz: f64, phi_rad: f64, is_tm: bool) -> f64 {
    let k = 2.0 * PI * freq_hz / C0;
    let ka = k * radius_m;
    if ka <= 0.0 {
        return 0.0;
    }
    let n_stop = (ka + 4.3 * ka.cbrt() + 6.0).ceil() as usize;
    let (j, y) = bessel_jn_yn(ka, n_stop.max(1));
    let mut sum = C64::new(0.0, 0.0);
    for n in 0..=n_stop {
        let eps_n = if n == 0 { 1.0 } else { 2.0 };
        let h_n = C64::new(j[n], -y[n]);
        let c_n = if is_tm {
            C64::new(-j[n], 0.0) / h_n
        } else {
            let (jp, hp) = if n == 0 {
                (-j[1], -C64::new(j[1], -y[1]))
            } else {
                let h_prev = C64::new(j[n - 1], -y[n - 1]);
                let nf_ka = n as f64 / ka;
                (j[n - 1] - nf_ka * j[n], h_prev - h_n * nf_ka)
            };
            C64::new(-jp, 0.0) / hp
        };
        sum += c_n * (eps_n * (n as f64 * phi_rad).cos());
        if c_n.norm() < 1.0e-16 && n as f64 > ka {
            break;
        }
    }
    4.0 * sum.norm_sqr() / k
}

// ============================================================================
// 3. 3D Asymptotic Physical Optics (PO) — Gordon (1975) Triangular Facet Integral
// ============================================================================

/// One planar triangular facet for Physical Optics asymptotic scattering.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PoFacet {
    pub v0: [f64; 3],
    pub v1: [f64; 3],
    pub v2: [f64; 3],
    /// Outward unit normal $\hat{\mathbf{n}}$.
    pub normal: [f64; 3],
}

impl PoFacet {
    /// Constructs a facet with CCW vertex ordering defining the outward unit normal.
    pub fn from_vertices(v0: [f64; 3], v1: [f64; 3], v2: [f64; 3]) -> Self {
        let n = normalize3(cross3(sub3(v1, v0), sub3(v2, v0)));
        Self { v0, v1, v2, normal: n }
    }

    /// Facet area [m²].
    pub fn area(&self) -> f64 {
        0.5 * norm3(cross3(sub3(self.v1, self.v0), sub3(self.v2, self.v0)))
    }
}

/// Output of single-bounce Physical Optics asymptotic scattering.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PoScatterResult {
    pub freq_hz: f64,
    pub e_theta: Vec<C64>,
    pub e_phi: Vec<C64>,
    pub rcs_m2: Vec<f64>,
    pub rcs_dbsm: Vec<f64>,
    /// Number of facets passing the illumination test $\hat{\mathbf{n}}\cdot\hat{\mathbf{k}}_{\text{inc}} < 0$.
    pub lit_facets: usize,
}

/// Exact closed-form Gordon (1975) integral $\iint_T e^{jk\,\mathbf{w}\cdot\mathbf{r}'}\,dS'$
/// over a flat triangle with outward normal `n_hat`, falling back to 7-point Dunavant quadrature
/// when $k|\mathbf{w}_t| L_{\max} < 10^{-2}$ to avoid removable $0/0$ cancellation.
fn gordon_triangle_integral(facet: &PoFacet, w: [f64; 3], k: f64) -> C64 {
    let v0 = facet.v0;
    let mut v1 = facet.v1;
    let mut v2 = facet.v2;
    let mut n_geom = cross3(sub3(v1, v0), sub3(v2, v0));
    let area = 0.5 * norm3(n_geom);
    if area <= 0.0 {
        return C64::new(0.0, 0.0);
    }
    if dot3(n_geom, facet.normal) < 0.0 {
        std::mem::swap(&mut v1, &mut v2);
        n_geom = scale3(-1.0, n_geom);
    }
    let nh = scale3(1.0 / (2.0 * area), n_geom);
    let rc = scale3(1.0 / 3.0, add3(add3(v0, v1), v2));
    let wt = sub3(w, scale3(dot3(w, nh), nh));
    let wt_norm = norm3(wt);
    let p = [sub3(v0, rc), sub3(v1, rc), sub3(v2, rc)];
    let e0 = sub3(p[1], p[0]);
    let e1 = sub3(p[2], p[1]);
    let e2 = sub3(p[0], p[2]);
    let max_edge = norm3(e0).max(norm3(e1)).max(norm3(e2));
    let phase_c = cis(k * dot3(w, rc));

    if k * wt_norm * max_edge < 1.0e-2 {
        let mut sum = C64::new(0.0, 0.0);
        for &(l1, l2, wd) in &DUNAVANT7 {
            let l0 = 1.0 - l1 - l2;
            let pt = add3(add3(scale3(l0, p[0]), scale3(l1, p[1])), scale3(l2, p[2]));
            sum += cis(k * dot3(wt, pt)) * wd;
        }
        return sum * phase_c * area;
    }

    let edges = [e0, e1, e2];
    let mut sum = C64::new(0.0, 0.0);
    for i in 0..3 {
        let a_edge = edges[i];
        let cm = scale3(0.5, add3(p[i], p[(i + 1) % 3]));
        let u = 0.5 * k * dot3(wt, a_edge);
        let cross_term = dot3(nh, cross3(wt, a_edge));
        sum += cis(k * dot3(wt, cm)) * (cross_term * sinc_unnorm(u));
    }
    phase_c * sum / C64::new(0.0, k * wt_norm * wt_norm)
}

/// Evaluates single-bounce Physical Optics (PO) scattering from a triangulated PEC surface using
/// $\mathbf{J}_{\text{PO}} = 2 \hat{\mathbf{n}} \times \mathbf{H}_{\text{inc}}$ on illuminated
/// facets ($\hat{\mathbf{n}}\cdot\hat{\mathbf{k}}_{\text{inc}} < 0$), exact Gordon (1975) facet
/// integration, and Stratton–Chu far-field radiation.
///
/// Note: single-bounce PO is exact for convex plates/targets in the high-frequency limit; multi-bounce
/// retroreflection in concave cavities such as a $90^\circ$ dihedral requires shooting-and-bouncing
/// rays (SBR) or iterative PO.
pub fn solve_po_scattering(
    facets: &[PoFacet],
    freq_hz: f64,
    k_inc_dir: [f64; 3],
    e_inc_pol: [f64; 3],
    obs_dirs: &[[f64; 3]],
) -> PoScatterResult {
    let k = 2.0 * PI * freq_hz / C0;
    let k_hat = normalize3(k_inc_dir);
    let e_vec = ortho_e_pol(k_hat, e_inc_pol);
    let e_inc_mag = norm3(e_vec);
    let h_vec = scale3(1.0 / ETA0, cross3(k_hat, e_vec));

    let lit: Vec<(&PoFacet, [f64; 3])> = facets
        .iter()
        .filter_map(|f| {
            let n_hat = normalize3(f.normal);
            if dot3(n_hat, k_hat) < 0.0 {
                let j0 = scale3(2.0, cross3(n_hat, h_vec));
                Some((f, j0))
            } else {
                None
            }
        })
        .collect();
    let lit_facets = lit.len();
    let pref = C64::new(0.0, -k * ETA0 / (4.0 * PI));

    let results: Vec<(C64, C64, f64, f64)> = obs_dirs
        .par_iter()
        .map(|&obs| {
            let r_hat = normalize3(obs);
            let (th, ph) = dir_to_theta_phi(r_hat);
            let (_, t_hat, p_hat) = spherical_basis(th, ph);
            let w = sub3(r_hat, k_hat);
            let mut n_vec = [C64::new(0.0, 0.0); 3];
            for &(facet, j0) in &lit {
                let ii = gordon_triangle_integral(facet, w, k);
                n_vec[0] += ii * j0[0];
                n_vec[1] += ii * j0[1];
                n_vec[2] += ii * j0[2];
            }
            let e_th = pref * cdot3(n_vec, t_hat);
            let e_ph = pref * cdot3(n_vec, p_hat);
            let (rcs, dbsm) = rcs_from_far_field(e_th, e_ph, e_inc_mag);
            (e_th, e_ph, rcs, dbsm)
        })
        .collect();

    let mut e_theta = Vec::with_capacity(results.len());
    let mut e_phi = Vec::with_capacity(results.len());
    let mut rcs_m2 = Vec::with_capacity(results.len());
    let mut rcs_dbsm = Vec::with_capacity(results.len());
    for (et, ep, r, db) in results {
        e_theta.push(et);
        e_phi.push(ep);
        rcs_m2.push(r);
        rcs_dbsm.push(db);
    }
    PoScatterResult { freq_hz, e_theta, e_phi, rcs_m2, rcs_dbsm, lit_facets }
}

/// Generates a flat PEC rectangular plate in the $xy$-plane centered at the origin with normal $+\hat{\mathbf{z}}$.
pub fn po_flat_plate(wx: f64, wy: f64, nx: usize, ny: usize) -> Vec<PoFacet> {
    let nx = nx.max(1);
    let ny = ny.max(1);
    let dx = wx / nx as f64;
    let dy = wy / ny as f64;
    let mut out = Vec::with_capacity(2 * nx * ny);
    for ix in 0..nx {
        let x0 = -0.5 * wx + ix as f64 * dx;
        let x1 = x0 + dx;
        for iy in 0..ny {
            let y0 = -0.5 * wy + iy as f64 * dy;
            let y1 = y0 + dy;
            let v00 = [x0, y0, 0.0];
            let v10 = [x1, y0, 0.0];
            let v11 = [x1, y1, 0.0];
            let v01 = [x0, y1, 0.0];
            out.push(PoFacet::from_vertices(v00, v10, v11));
            out.push(PoFacet::from_vertices(v00, v11, v01));
        }
    }
    out
}

/// Generates a closed triangulated PEC sphere centered at the origin with outward normals.
pub fn po_sphere(radius: f64, n_theta: usize, n_phi: usize) -> Vec<PoFacet> {
    let nt = n_theta.max(4);
    let np = n_phi.max(6);
    let pt = |it: usize, ip: usize| -> [f64; 3] {
        let th = PI * it as f64 / nt as f64;
        let ph = 2.0 * PI * (ip % np) as f64 / np as f64;
        let (st, ct) = th.sin_cos();
        let (sp, cp) = ph.sin_cos();
        [radius * st * cp, radius * st * sp, radius * ct]
    };
    let mut out = Vec::with_capacity(2 * (nt - 1) * np);
    let north = [0.0, 0.0, radius];
    let south = [0.0, 0.0, -radius];
    for ip in 0..np {
        out.push(PoFacet::from_vertices(north, pt(1, ip), pt(1, ip + 1)));
    }
    for it in 1..(nt - 1) {
        for ip in 0..np {
            let a = pt(it, ip);
            let b = pt(it + 1, ip);
            let c = pt(it + 1, ip + 1);
            let d = pt(it, ip + 1);
            out.push(PoFacet::from_vertices(a, b, c));
            out.push(PoFacet::from_vertices(a, c, d));
        }
    }
    for ip in 0..np {
        out.push(PoFacet::from_vertices(pt(nt - 1, ip), south, pt(nt - 1, ip + 1)));
    }
    out
}

/// Generates a closed triangulated PEC circular cylinder aligned with the $z$-axis, centered at the origin.
pub fn po_cylinder(radius: f64, height: f64, n_theta: usize, nz: usize) -> Vec<PoFacet> {
    let nt = n_theta.max(6);
    let nz = nz.max(1);
    let z_bot = -0.5 * height;
    let dz = height / nz as f64;
    let ring = |iz: usize, it: usize| -> [f64; 3] {
        let ang = 2.0 * PI * (it % nt) as f64 / nt as f64;
        let (s, c) = ang.sin_cos();
        [radius * c, radius * s, z_bot + iz as f64 * dz]
    };
    let mut out = Vec::with_capacity(2 * nt * nz + 2 * nt);
    for iz in 0..nz {
        for it in 0..nt {
            let a = ring(iz, it);
            let b = ring(iz, it + 1);
            let c = ring(iz + 1, it + 1);
            let d = ring(iz + 1, it);
            out.push(PoFacet::from_vertices(a, b, c));
            out.push(PoFacet::from_vertices(a, c, d));
        }
    }
    let c_top = [0.0, 0.0, z_bot + height];
    let c_bot = [0.0, 0.0, z_bot];
    for it in 0..nt {
        out.push(PoFacet::from_vertices(c_top, ring(nz, it), ring(nz, it + 1)));
        out.push(PoFacet::from_vertices(c_bot, ring(0, it + 1), ring(0, it)));
    }
    out
}

/// Generates a PEC dihedral corner reflector composed of two plates of width `w` and length `l`
/// along the $y$-axis meeting at interior opening angle `angle_deg` symmetric about the $+z$ axis.
pub fn po_dihedral(w: f64, l: f64, angle_deg: f64) -> Vec<PoFacet> {
    let half = 0.5 * angle_deg.clamp(1.0, 179.0).to_radians();
    let (sa, ca) = half.sin_cos();
    let hy = 0.5 * l;
    let mut out = Vec::with_capacity(4);

    // Plate 1 (+x side): outward normal (-ca, 0, sa) facing the interior bisector (+z)
    let p1_0 = [0.0, -hy, 0.0];
    let p1_1 = [0.0, hy, 0.0];
    let p1_2 = [w * sa, hy, w * ca];
    let p1_3 = [w * sa, -hy, w * ca];
    out.push(PoFacet::from_vertices(p1_0, p1_2, p1_1));
    out.push(PoFacet::from_vertices(p1_0, p1_3, p1_2));

    // Plate 2 (-x side): outward normal (+ca, 0, sa) facing the interior bisector (+z)
    let p2_0 = [0.0, -hy, 0.0];
    let p2_1 = [-w * sa, -hy, w * ca];
    let p2_2 = [-w * sa, hy, w * ca];
    let p2_3 = [0.0, hy, 0.0];
    out.push(PoFacet::from_vertices(p2_0, p2_2, p2_1));
    out.push(PoFacet::from_vertices(p2_0, p2_3, p2_2));
    out
}

// ============================================================================
// 4. 2D Open-Region EFIE / CFIE BEM
// ============================================================================

/// Configuration for the 2D open-region PEC Boundary Element Method (Method of Moments) solver.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bem2dConfig {
    /// Operating frequency [Hz].
    pub freq_hz: f64,
    /// Propagation direction angle $\phi_{\text{inc}}$ [rad] of the unit-amplitude plane wave
    /// ($\hat{\mathbf{k}}_{\text{inc}} = (\cos\phi_{\text{inc}}, \sin\phi_{\text{inc}})$;
    /// `0.0` propagates along $+x$ so backscatter is at $\phi = \pi$).
    pub inc_angle_rad: f64,
    /// `true` for $\text{TM}_z$ ($E_z$ polarization); `false` for $\text{TE}_z$ ($H_z$ polarization).
    pub is_tm: bool,
    /// CFIE combination weight $\alpha \in [0, 1]$: `1.0` = pure EFIE, `0.0` = pure MFIE,
    /// `0.5` = resonance-free CFIE (default recommended for closed contours). Forced to `1.0` when
    /// `is_closed == false`.
    pub alpha_cfie: f64,
    /// `true` if the contour vertices define a closed loop (last connects back to first);
    /// `false` for an open strip/sheet.
    pub is_closed: bool,
    /// Far-field observation angles $\phi$ [rad] at which 2D echo width $\sigma_{2D}(\phi)$ is evaluated.
    pub obs_angles_rad: Vec<f64>,
}

/// Output of the 2D PEC EFIE/CFIE BEM solver.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bem2dResult {
    pub freq_hz: f64,
    pub is_tm: bool,
    /// Midpoint coordinates of boundary segments [m].
    pub seg_centers: Vec<[f64; 2]>,
    /// Segment lengths $\Delta s_i$ [m].
    pub seg_lengths: Vec<f64>,
    /// Induced surface current density $J_z(s)$ [A/m] ($\text{TM}_z$) or segment-averaged
    /// tangential current $J_t(s) = -H_z^+(s)$ [A/m] ($\text{TE}_z$, scaled by unit incident
    /// $H_z^{\text{inc}} = 1$ A/m).
    pub surface_current: Vec<C64>,
    pub obs_angles_rad: Vec<f64>,
    /// Bistatic 2D echo width $\sigma_{2D}(\phi)$ [m].
    pub echo_width_m: Vec<f64>,
    /// Bistatic 2D echo width $10\log_{10}(\sigma_{2D})$ [dBm].
    pub echo_width_db: Vec<f64>,
    /// Monostatic (backscatter, $\phi = \phi_{\text{inc}} + \pi$) 2D echo width [m].
    pub monostatic_echo_width_m: f64,
}

/// Generates a CCW circular 2D contour of radius `radius` with `n` segments.
pub fn bem_contour_circle(radius: f64, n: usize) -> Vec<[f64; 2]> {
    let n = n.max(8);
    (0..n)
        .map(|i| {
            let ang = 2.0 * PI * i as f64 / n as f64;
            [radius * ang.cos(), radius * ang.sin()]
        })
        .collect()
}

/// Generates a CCW square 2D contour of side `side` centered at the origin.
pub fn bem_contour_square(side: f64, n_per_side: usize) -> Vec<[f64; 2]> {
    let m = n_per_side.max(2);
    let h = 0.5 * side;
    let mut pts = Vec::with_capacity(4 * m);
    for i in 0..m {
        pts.push([-h + side * i as f64 / m as f64, -h]);
    }
    for i in 0..m {
        pts.push([h, -h + side * i as f64 / m as f64]);
    }
    for i in 0..m {
        pts.push([h - side * i as f64 / m as f64, h]);
    }
    for i in 0..m {
        pts.push([-h, h - side * i as f64 / m as f64]);
    }
    pts
}

/// Generates a CCW elliptical 2D contour with semi-axes `(semi_a, semi_b)`.
pub fn bem_contour_ellipse(semi_a: f64, semi_b: f64, n: usize) -> Vec<[f64; 2]> {
    let n = n.max(8);
    (0..n)
        .map(|i| {
            let ang = 2.0 * PI * i as f64 / n as f64;
            [semi_a * ang.cos(), semi_b * ang.sin()]
        })
        .collect()
}

/// Generates a CCW symmetric NACA 00xx airfoil contour with closed trailing edge
/// (Abbott & von Doenhoff 1959) using cosine spacing along the chord.
pub fn bem_contour_naca00xx(chord: f64, thickness_ratio: f64, n_half: usize) -> Vec<[f64; 2]> {
    let nh = n_half.max(8);
    let yt = |xc: f64| -> f64 {
        5.0 * thickness_ratio
            * chord
            * (0.2969 * xc.sqrt()
                - 0.1260 * xc
                - 0.3516 * xc * xc
                + 0.2843 * xc * xc * xc
                - 0.1036 * xc * xc * xc * xc)
    };
    let mut pts = Vec::with_capacity(2 * nh);
    // Lower surface: leading edge -> trailing edge
    for i in 0..nh {
        let xc = 0.5 * (1.0 - (PI * i as f64 / nh as f64).cos());
        pts.push([xc * chord, -yt(xc)]);
    }
    // Upper surface: trailing edge -> leading edge
    for i in 0..nh {
        let xc = 0.5 * (1.0 + (PI * i as f64 / nh as f64).cos());
        pts.push([xc * chord, yt(xc)]);
    }
    pts
}

/// Generates an open flat strip contour along the $x$-axis from `-width/2` to `+width/2` (`n + 1` vertices).
pub fn bem_contour_strip(width: f64, n: usize) -> Vec<[f64; 2]> {
    let n = n.max(2);
    (0..=n).map(|i| [-0.5 * width + width * i as f64 / n as f64, 0.0]).collect()
}

/// Ensures a closed 2D polygon is ordered CCW so `(t_y, -t_x)` is the outward unit normal.
fn orient_closed_ccw(contour: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let n = contour.len();
    let mut area2 = 0.0;
    for i in 0..n {
        let a = contour[i];
        let b = contour[(i + 1) % n];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    let mut pts = contour.to_vec();
    if area2 < 0.0 {
        pts.reverse();
    }
    pts
}

struct Bem2dGeom {
    p0: Vec<[f64; 2]>,
    p1: Vec<[f64; 2]>,
    mid: Vec<[f64; 2]>,
    ds: Vec<f64>,
    tang: Vec<[f64; 2]>,
    norm: Vec<[f64; 2]>,
    is_closed: bool,
}

impl Bem2dGeom {
    fn from_contour(contour: &[[f64; 2]], is_closed: bool) -> Result<Self, String> {
        let min_pts = if is_closed { 3 } else { 2 };
        if contour.len() < min_pts {
            return Err("Insufficient vertices for 2D BEM contour".into());
        }
        let pts = if is_closed { orient_closed_ccw(contour) } else { contour.to_vec() };
        let n_seg = if is_closed { pts.len() } else { pts.len() - 1 };
        let mut p0 = Vec::with_capacity(n_seg);
        let mut p1 = Vec::with_capacity(n_seg);
        let mut mid = Vec::with_capacity(n_seg);
        let mut ds = Vec::with_capacity(n_seg);
        let mut tang = Vec::with_capacity(n_seg);
        let mut norm = Vec::with_capacity(n_seg);
        for i in 0..n_seg {
            let a = pts[i];
            let b = pts[(i + 1) % pts.len()];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len = dx.hypot(dy);
            if len <= 1.0e-15 {
                return Err("Degenerate zero-length segment in 2D BEM contour".into());
            }
            let tx = dx / len;
            let ty = dy / len;
            p0.push(a);
            p1.push(b);
            mid.push([0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])]);
            ds.push(len);
            tang.push([tx, ty]);
            norm.push([ty, -tx]);
        }
        Ok(Self { p0, p1, mid, ds, tang, norm, is_closed })
    }
}

/// Self-segment TMz EFIE integral $\int_{-\Delta s/2}^{\Delta s/2} H_0^{(2)}(k|s|)\,ds$ using
/// exact logarithmic singularity subtraction (Harrington 1993) plus GL4 integration of the smooth
/// remainder for high accuracy even on moderately coarse segments.
fn bem_tm_self_h0_integral(k: f64, ds: f64) -> C64 {
    let half = 0.5 * ds;
    let c = 0.5 * EXP_EULER_GAMMA * k;
    let sing = C64::new(ds, -(2.0 / PI) * ds * (c * half / E).ln());
    let mut rem = C64::new(0.0, 0.0);
    // Integrate smooth remainder over [0, half] and double by symmetry.
    for i in 0..4 {
        let s = 0.5 * (GL4_X[i] + 1.0) * half;
        if s > 1.0e-15 {
            let (h0, _) = hankel2_01(k * s);
            let h_sing = C64::new(1.0, -(2.0 / PI) * (c * s).ln());
            rem += (h0 - h_sing) * (GL4_W[i] * half);
        }
    }
    sing + rem
}

/// Evaluates $\int_0^L \int_0^L f(s) g(s') H_0^{(2)}(k|s-s'|)\,ds\,ds'$ on a single segment
/// with exact logarithmic singularity subtraction for linear functions `f(t) = f0 + (f1 - f0)*t`.
fn bem_self_hat_h0(k: f64, len: f64, f0: f64, f1: f64, g0: f64, g1: f64) -> C64 {
    let c = 0.5 * EXP_EULER_GAMMA * k;
    let c_log = C64::new(0.0, -2.0 / PI);
    let g_slope = (g1 - g0) / len;
    let mut tot = C64::new(0.0, 0.0);
    for oi in 0..4 {
        let t = 0.5 * (GL4_X[oi] + 1.0);
        let s = t * len;
        let fs = f0 + (f1 - f0) * t;
        let mut inner = C64::new(0.0, 0.0);
        for &(sa, sb) in &[(0.0, s), (s, len)] {
            let hl = 0.5 * (sb - sa);
            if hl <= 1.0e-15 {
                continue;
            }
            let md = 0.5 * (sa + sb);
            for ii in 0..4 {
                let sp = md + GL4_X[ii] * hl;
                let d = (s - sp).abs();
                let gs = g0 + g_slope * sp;
                let rem = if d < 1.0e-15 {
                    C64::new(0.0, 0.0)
                } else {
                    let (h0, _) = hankel2_01(k * d);
                    h0 - (C64::new(1.0, 0.0) + c_log * (c * d).ln())
                };
                inner += rem * (GL4_W[ii] * hl * gs);
            }
        }
        let g_at_s = g0 + g_slope * s;
        let i1 = len;
        let i2 = 0.5 * len * len - s * len;
        let il0 = (if s > 0.0 { s * ((c * s).ln() - 1.0) } else { 0.0 })
            + (if len - s > 0.0 { (len - s) * ((c * (len - s)).ln() - 1.0) } else { 0.0 });
        let u1 = -s;
        let u2 = len - s;
        let il1 = (if u2 != 0.0 { 0.5 * u2 * u2 * ((c * u2.abs()).ln() - 0.5) } else { 0.0 })
            - (if u1 != 0.0 { 0.5 * u1 * u1 * ((c * u1.abs()).ln() - 0.5) } else { 0.0 });
        let sing = (C64::new(i1, 0.0) + c_log * il0) * g_at_s
            + (C64::new(i2, 0.0) + c_log * il1) * g_slope;
        tot += (inner + sing) * (GL4_W[oi] * 0.5 * len * fs);
    }
    tot
}

/// Graded 8-point Gauss–Legendre quadrature for two segments meeting at `p1[sm] == p0[sq]`,
/// clustering nodes quadratically near the shared vertex to resolve the integrable $\ln R$ corner.
fn bem_adj_hat_h0(
    geom: &Bem2dGeom,
    k: f64,
    sm: usize,
    fm0: f64,
    fm1: f64,
    sq: usize,
    fq0: f64,
    fq1: f64,
) -> C64 {
    let lm = geom.ds[sm];
    let lq = geom.ds[sq];
    let pm0 = geom.p0[sm];
    let pm1 = geom.p1[sm];
    let pq0 = geom.p0[sq];
    let pq1 = geom.p1[sq];
    let mut tot = C64::new(0.0, 0.0);
    for i in 0..8 {
        let ti = GL8_01_T[i];
        let u = ti * ti;
        let du = 2.0 * ti * GL8_01_W[i];
        let tm = 1.0 - u;
        let rmx = pm0[0] + tm * (pm1[0] - pm0[0]);
        let rmy = pm0[1] + tm * (pm1[1] - pm0[1]);
        let vm = fm0 + (fm1 - fm0) * tm;
        for j in 0..8 {
            let tj = GL8_01_T[j];
            let v = tj * tj;
            let dv = 2.0 * tj * GL8_01_W[j];
            let tq = v;
            let rqx = pq0[0] + tq * (pq1[0] - pq0[0]);
            let rqy = pq0[1] + tq * (pq1[1] - pq0[1]);
            let r = (rmx - rqx).hypot(rmy - rqy);
            if r < 1.0e-15 {
                continue;
            }
            let (h0, _) = hankel2_01(k * r);
            let vq = fq0 + (fq1 - fq0) * tq;
            tot += h0 * (du * dv * lm * lq * vm * vq);
        }
    }
    tot
}

/// Solves 2D open-region electromagnetic scattering from an arbitrary PEC contour using EFIE, MFIE,
/// or resonance-free CFIE BEM.
///
/// - **$\text{TM}_z$**: pulse basis + point matching with exact logarithmic self-term extraction
///   (Harrington 1993) and exact discrete Gauss solid-angle column-sum diagonal for the adjoint
///   MFIE operator, giving $O(h^2)$ accuracy on smooth and cornered closed contours alike.
/// - **$\text{TE}_z$**: Galerkin piecewise-linear hat basis (`\Lambda_m`) for both EFIE and MFIE,
///   eliminating hypersingular finite-difference artifacts and naturally enforcing zero endpoint
///   currents on open strips.
pub fn solve_bem_2d_pec_cylinder(contour: &[[f64; 2]], config: &Bem2dConfig) -> Result<Bem2dResult, String> {
    if config.freq_hz <= 0.0 {
        return Err("Frequency must be positive".into());
    }
    let geom = Bem2dGeom::from_contour(contour, config.is_closed)?;
    let k = 2.0 * PI * config.freq_hz / C0;
    let alpha = if geom.is_closed { config.alpha_cfie.clamp(0.0, 1.0) } else { 1.0 };
    let (ky, kx) = config.inc_angle_rad.sin_cos();

    let (seg_currents, echo_fn_data) = if config.is_tm {
        solve_bem_2d_tm(&geom, k, alpha, kx, ky)?
    } else {
        solve_bem_2d_te(&geom, k, alpha, kx, ky)?
    };

    let eval_echo = |phi: f64| -> f64 {
        let (sy, cx) = phi.sin_cos();
        let mut ff = C64::new(0.0, 0.0);
        if config.is_tm {
            for q in 0..geom.ds.len() {
                let phase = cis(k * (cx * geom.mid[q][0] + sy * geom.mid[q][1]));
                ff += seg_currents[q] * phase * geom.ds[q];
            }
            0.25 * k * ETA0 * ETA0 * ff.norm_sqr()
        } else {
            let j_nod = &echo_fn_data;
            let n_seg = geom.ds.len();
            for q in 0..n_seg {
                let ja = j_nod[q];
                let jb = if geom.is_closed { j_nod[(q + 1) % n_seg] } else { j_nod[q + 1] };
                let rn = cx * geom.norm[q][0] + sy * geom.norm[q][1];
                let len = geom.ds[q];
                for i in 0..4 {
                    let t = 0.5 * (GL4_X[i] + 1.0);
                    let rx = geom.p0[q][0] + t * (geom.p1[q][0] - geom.p0[q][0]);
                    let ry = geom.p0[q][1] + t * (geom.p1[q][1] - geom.p0[q][1]);
                    let jt = ja * (1.0 - t) + jb * t;
                    ff += jt * cis(k * (cx * rx + sy * ry)) * (GL4_W[i] * 0.5 * len * rn);
                }
            }
            0.25 * k * ff.norm_sqr()
        }
    };

    let echo_width_m: Vec<f64> = config.obs_angles_rad.par_iter().map(|&p| eval_echo(p)).collect();
    let echo_width_db: Vec<f64> = echo_width_m.iter().map(|&s| to_db_power(s)).collect();
    let monostatic_echo_width_m = eval_echo(config.inc_angle_rad + PI);

    Ok(Bem2dResult {
        freq_hz: config.freq_hz,
        is_tm: config.is_tm,
        seg_centers: geom.mid,
        seg_lengths: geom.ds,
        surface_current: seg_currents,
        obs_angles_rad: config.obs_angles_rad.clone(),
        echo_width_m,
        echo_width_db,
        monostatic_echo_width_m,
    })
}

fn solve_bem_2d_tm(
    geom: &Bem2dGeom,
    k: f64,
    alpha: f64,
    kx: f64,
    ky: f64,
) -> Result<(Vec<C64>, Vec<C64>), String> {
    let n = geom.ds.len();
    let use_mfie = geom.is_closed && alpha < 1.0;

    // Assemble rows in parallel; record off-diagonal static double-layer weights for Gauss column sum.
    let rows: Vec<(Vec<C64>, Vec<f64>, C64)> = (0..n)
        .into_par_iter()
        .map(|m| {
            let rm = geom.mid[m];
            let nm = geom.norm[m];
            let e_inc = cis(-k * (kx * rm[0] + ky * rm[1]));
            let v_efie = e_inc / ETA0;
            let v_mfie = e_inc * (-(nm[0] * kx + nm[1] * ky) / ETA0);
            let rhs_m = v_efie * alpha + v_mfie * (1.0 - alpha);

            let mut row = vec![C64::new(0.0, 0.0); n];
            let mut s_row = if use_mfie { vec![0.0; n] } else { Vec::new() };
            for q in 0..n {
                if m == q {
                    continue;
                }
                let half = 0.5 * geom.ds[q];
                let mq = geom.mid[q];
                let tq = geom.tang[q];
                let is_adj = (m + 1 == q)
                    || (q + 1 == m)
                    || (geom.is_closed && ((m == 0 && q + 1 == n) || (q == 0 && m + 1 == n)));
                let mut ie = C64::new(0.0, 0.0);
                let mut im = C64::new(0.0, 0.0);
                let mut stat = 0.0;
                if is_adj {
                    for i in 0..8 {
                        let gx = 2.0 * GL8_01_T[i] - 1.0;
                        let gw = 2.0 * GL8_01_W[i];
                        let dx = rm[0] - (mq[0] + gx * half * tq[0]);
                        let dy = rm[1] - (mq[1] + gx * half * tq[1]);
                        let r = dx.hypot(dy);
                        let (h0, h1) = hankel2_01(k * r);
                        let nd = (nm[0] * dx + nm[1] * dy) / r;
                        ie += h0 * gw;
                        if use_mfie {
                            im += h1 * (gw * nd);
                            stat += gw * half * (-nd / (2.0 * PI * r));
                        }
                    }
                } else {
                    for i in 0..4 {
                        let gx = GL4_X[i];
                        let gw = GL4_W[i];
                        let dx = rm[0] - (mq[0] + gx * half * tq[0]);
                        let dy = rm[1] - (mq[1] + gx * half * tq[1]);
                        let r = dx.hypot(dy);
                        let (h0, h1) = hankel2_01(k * r);
                        let nd = (nm[0] * dx + nm[1] * dy) / r;
                        ie += h0 * gw;
                        if use_mfie {
                            im += h1 * (gw * nd);
                            stat += gw * half * (-nd / (2.0 * PI * r));
                        }
                    }
                }
                let ze = ie * (0.25 * k * half);
                let zm = if use_mfie { im * C64::new(0.0, 0.25 * k * half) } else { C64::new(0.0, 0.0) };
                row[q] = ze * alpha + zm * (1.0 - alpha);
                if use_mfie {
                    s_row[q] = stat;
                }
            }
            (row, s_row, rhs_m)
        })
        .collect();

    let mut z_mat = Mat::<C64>::zeros(n, n);
    let mut rhs = Mat::<C64>::zeros(n, 1);
    for m in 0..n {
        rhs[(m, 0)] = rows[m].2;
        for q in 0..n {
            if m != q {
                z_mat[(m, q)] = rows[m].0[q];
            }
        }
    }
    for q in 0..n {
        let ze_d = bem_tm_self_h0_integral(k, geom.ds[q]) * (0.25 * k);
        // Discrete Gauss flux identity for adjoint double-layer operator K' on closed curves:
        // \oint_\Gamma (-1/(2\pi) \hat{n}(r)\cdot(r - r_q)/|r - r_q|^2) ds(r) = -1/2.
        let zm_d = if use_mfie {
            let mut col_sum = 0.0;
            for m in 0..n {
                if m != q {
                    col_sum += rows[m].1[q] * (geom.ds[m] / geom.ds[q]);
                }
            }
            C64::new(-col_sum, 0.0)
        } else {
            C64::new(0.0, 0.0)
        };
        z_mat[(q, q)] = ze_d * alpha + zm_d * (1.0 - alpha);
    }

    let lu = z_mat.partial_piv_lu();
    let sol = Solve::solve(&lu, &rhs);
    let mut j_cur = Vec::with_capacity(n);
    for i in 0..n {
        let v = sol[(i, 0)];
        if !v.re.is_finite() || !v.im.is_finite() {
            return Err("Singular 2D TM BEM matrix".into());
        }
        j_cur.push(v);
    }
    Ok((j_cur, Vec::new()))
}

fn solve_bem_2d_te(
    geom: &Bem2dGeom,
    k: f64,
    alpha: f64,
    kx: f64,
    ky: f64,
) -> Result<(Vec<C64>, Vec<C64>), String> {
    let n_seg = geom.ds.len();
    // Closed loop: N hat basis functions at vertices 0..N.
    // Open strip: N-1 interior hat basis functions at vertices 1..N-1 (zero current at tips).
    let n_basis = if geom.is_closed { n_seg } else { n_seg - 1 };
    if n_basis == 0 {
        return Err("Open 2D strip requires at least 2 segments for TEz Galerkin BEM".into());
    }
    let use_mfie = geom.is_closed && alpha < 1.0;
    let ex = -ky;
    let ey = kx;

    let basis_segs = |m: usize| -> [(usize, f64, f64, f64); 2] {
        if geom.is_closed {
            let s0 = (m + n_seg - 1) % n_seg;
            let s1 = m;
            [(s0, 0.0, 1.0, 1.0 / geom.ds[s0]), (s1, 1.0, 0.0, -1.0 / geom.ds[s1])]
        } else {
            let s0 = m;
            let s1 = m + 1;
            [(s0, 0.0, 1.0, 1.0 / geom.ds[s0]), (s1, 1.0, 0.0, -1.0 / geom.ds[s1])]
        }
    };

    let seg_pair_efie = |sm: usize, fm0: f64, fm1: f64, dfm: f64, sq: usize, fq0: f64, fq1: f64, dfq: f64| -> C64 {
        let lm = geom.ds[sm];
        let lq = geom.ds[sq];
        let tdot = geom.tang[sm][0] * geom.tang[sq][0] + geom.tang[sm][1] * geom.tang[sq][1];
        let (i_vec, i_sca) = if sm == sq {
            (
                bem_self_hat_h0(k, lm, fm0, fm1, fq0, fq1),
                bem_self_hat_h0(k, lm, dfm, dfm, dfq, dfq),
            )
        } else if (geom.is_closed && (sm + 1) % n_seg == sq) || (!geom.is_closed && sm + 1 == sq) {
            (
                bem_adj_hat_h0(geom, k, sm, fm0, fm1, sq, fq0, fq1),
                bem_adj_hat_h0(geom, k, sm, dfm, dfm, sq, dfq, dfq),
            )
        } else if (geom.is_closed && (sq + 1) % n_seg == sm) || (!geom.is_closed && sq + 1 == sm) {
            (
                bem_adj_hat_h0(geom, k, sq, fq0, fq1, sm, fm0, fm1),
                bem_adj_hat_h0(geom, k, sq, dfq, dfq, sm, dfm, dfm),
            )
        } else {
            let mut iv = C64::new(0.0, 0.0);
            let mut is = C64::new(0.0, 0.0);
            let pm0 = geom.p0[sm];
            let pm1 = geom.p1[sm];
            let pq0 = geom.p0[sq];
            let pq1 = geom.p1[sq];
            for oi in 0..4 {
                let tm = 0.5 * (GL4_X[oi] + 1.0);
                let rmx = pm0[0] + tm * (pm1[0] - pm0[0]);
                let rmy = pm0[1] + tm * (pm1[1] - pm0[1]);
                let vm = fm0 + (fm1 - fm0) * tm;
                for ii in 0..4 {
                    let tq = 0.5 * (GL4_X[ii] + 1.0);
                    let rqx = pq0[0] + tq * (pq1[0] - pq0[0]);
                    let rqy = pq0[1] + tq * (pq1[1] - pq0[1]);
                    let r = (rmx - rqx).hypot(rmy - rqy);
                    let (h0, _) = hankel2_01(k * r);
                    let w = h0 * (GL4_W[oi] * GL4_W[ii] * 0.25 * lm * lq);
                    let vq = fq0 + (fq1 - fq0) * tq;
                    iv += w * (vm * vq);
                    is += w * (dfm * dfq);
                }
            }
            (iv, is)
        };
        (i_vec * (k * tdot) - i_sca / k) * 0.25
    };

    let seg_pair_mfie = |sm: usize, fm0: f64, fm1: f64, sq: usize, fq0: f64, fq1: f64| -> C64 {
        if sm == sq {
            let lm = geom.ds[sm];
            return C64::new(
                0.5 * lm * (2.0 * fm0 * fq0 + fm0 * fq1 + fm1 * fq0 + 2.0 * fm1 * fq1) / 6.0,
                0.0,
            );
        }
        let lm = geom.ds[sm];
        let lq = geom.ds[sq];
        let nq = geom.norm[sq];
        let pm0 = geom.p0[sm];
        let pm1 = geom.p1[sm];
        let pq0 = geom.p0[sq];
        let pq1 = geom.p1[sq];
        let mut tot = C64::new(0.0, 0.0);
        for oi in 0..4 {
            let tm = 0.5 * (GL4_X[oi] + 1.0);
            let rmx = pm0[0] + tm * (pm1[0] - pm0[0]);
            let rmy = pm0[1] + tm * (pm1[1] - pm0[1]);
            let vm = fm0 + (fm1 - fm0) * tm;
            for ii in 0..4 {
                let tq = 0.5 * (GL4_X[ii] + 1.0);
                let dx = rmx - (pq0[0] + tq * (pq1[0] - pq0[0]));
                let dy = rmy - (pq0[1] + tq * (pq1[1] - pq0[1]));
                let r = dx.hypot(dy);
                if r < 1.0e-14 {
                    continue;
                }
                let (_, h1) = hankel2_01(k * r);
                let vq = fq0 + (fq1 - fq0) * tq;
                let nd = (nq[0] * dx + nq[1] * dy) / r;
                tot += h1 * (GL4_W[oi] * GL4_W[ii] * 0.25 * lm * lq * vm * vq * nd);
            }
        }
        tot * C64::new(0.0, 0.25 * k)
    };

    let rows: Vec<(Vec<C64>, C64)> = (0..n_basis)
        .into_par_iter()
        .map(|m| {
            let m_segs = basis_segs(m);
            let mut ve = C64::new(0.0, 0.0);
            let mut vm = C64::new(0.0, 0.0);
            for &(seg, f0, f1, _) in &m_segs {
                let len = geom.ds[seg];
                let te = geom.tang[seg][0] * ex + geom.tang[seg][1] * ey;
                for i in 0..4 {
                    let t = 0.5 * (GL4_X[i] + 1.0);
                    let rx = geom.p0[seg][0] + t * (geom.p1[seg][0] - geom.p0[seg][0]);
                    let ry = geom.p0[seg][1] + t * (geom.p1[seg][1] - geom.p0[seg][1]);
                    let ph = cis(-k * (kx * rx + ky * ry));
                    let fv = f0 + (f1 - f0) * t;
                    let w = GL4_W[i] * 0.5 * len * fv;
                    ve += ph * (w * te);
                    if use_mfie {
                        vm -= ph * w;
                    }
                }
            }
            let rhs_m = ve * alpha + vm * (1.0 - alpha);
            let mut row = vec![C64::new(0.0, 0.0); n_basis];
            for q in 0..n_basis {
                let q_segs = basis_segs(q);
                let mut ze = C64::new(0.0, 0.0);
                let mut zm = C64::new(0.0, 0.0);
                for &(sm, fm0, fm1, dfm) in &m_segs {
                    for &(sq, fq0, fq1, dfq) in &q_segs {
                        ze += seg_pair_efie(sm, fm0, fm1, dfm, sq, fq0, fq1, dfq);
                        if use_mfie {
                            zm += seg_pair_mfie(sm, fm0, fm1, sq, fq0, fq1);
                        }
                    }
                }
                row[q] = ze * alpha + zm * (1.0 - alpha);
            }
            (row, rhs_m)
        })
        .collect();

    let z_mat = Mat::<C64>::from_fn(n_basis, n_basis, |r, c| rows[r].0[c]);
    let rhs = Mat::<C64>::from_fn(n_basis, 1, |r, _| rows[r].1);
    let lu = z_mat.partial_piv_lu();
    let sol = Solve::solve(&lu, &rhs);

    let n_nodes = if geom.is_closed { n_seg } else { n_seg + 1 };
    let mut j_nod = vec![C64::new(0.0, 0.0); n_nodes];
    for i in 0..n_basis {
        let v = sol[(i, 0)];
        if !v.re.is_finite() || !v.im.is_finite() {
            return Err("Singular 2D TE BEM matrix".into());
        }
        if geom.is_closed {
            j_nod[i] = v;
        } else {
            j_nod[i + 1] = v;
        }
    }
    let mut seg_avg = Vec::with_capacity(n_seg);
    for s in 0..n_seg {
        let ja = j_nod[s];
        let jb = if geom.is_closed { j_nod[(s + 1) % n_seg] } else { j_nod[s + 1] };
        seg_avg.push((ja + jb) * 0.5);
    }
    Ok((seg_avg, j_nod))
}

// ============================================================================
// 5. 3D Thin-Wire Method of Moments Antenna & Phased-Array Solver
// ============================================================================

/// One straight thin-wire element in 3D space.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WireAntenna {
    /// Start endpoint [m].
    pub p0: [f64; 3],
    /// End endpoint [m].
    pub p1: [f64; 3],
    /// Wire radius $a$ [m] (reduced kernel assumes $a \ll \lambda$ and $\Delta s \gtrsim 2a$).
    pub radius_m: f64,
    /// Number of uniform discretization segments along this wire.
    pub n_segments: usize,
    /// Optional bulk conductivity $\sigma$ [S/m] for skin-effect wire loss (`0.0` or `inf` = PEC).
    pub sigma_s_m: f64,
}

/// One delta-gap voltage feed port on a wire element.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WirePort {
    /// Index into `WireMomConfig::wires`.
    pub element_idx: usize,
    /// Normalized location along the wire in `[0.0, 1.0]` (`0.5` = center feed, `0.0` = base feed).
    pub frac: f64,
    /// Complex excitation voltage $V_p$ [V] (and incident wave weight for active S-parameters).
    pub voltage: C64,
    /// Port reference impedance $Z_{0,p}$ [$\Omega$] (typically `50.0`).
    pub z0_ohm: f64,
}

/// Optional lumped series impedance load attached at a wire node (e.g., matching load or trap).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WireLoad {
    /// Index into `WireMomConfig::wires`.
    pub element_idx: usize,
    /// Normalized location along the wire in `[0.0, 1.0]`.
    pub frac: f64,
    /// Series lumped impedance $Z_L$ [$\Omega$].
    pub impedance: C64,
}

/// Configuration for the 3D thin-wire Method of Moments solver.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WireMomConfig {
    /// Operating frequency [Hz].
    pub freq_hz: f64,
    pub wires: Vec<WireAntenna>,
    pub ports: Vec<WirePort>,
    pub loads: Vec<WireLoad>,
    /// Optional infinite PEC ground plane at $z = z_g$ [m] enforced via exact image theory.
    pub ground_z: Option<f64>,
    /// Number of polar Gauss–Legendre angles for the 3D far-field pattern.
    pub n_theta: usize,
    /// Number of azimuth angles for the 3D far-field pattern.
    pub n_phi: usize,
}

/// Complex current distribution sampled along one wire segment.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WireSegmentCurrent {
    pub element_idx: usize,
    pub p0: [f64; 3],
    pub p1: [f64; 3],
    pub i_start: C64,
    pub i_end: C64,
    pub i_mid: C64,
}

/// Complete output of the 3D thin-wire Method of Moments solver.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WireMomResult {
    pub freq_hz: f64,
    pub n_basis: usize,
    /// $P \times P$ multi-port mutual impedance matrix $\mathbf{Z}_{\text{port}} = \mathbf{Y}_{\text{port}}^{-1}$ [$\Omega$].
    pub z_port: Vec<Vec<C64>>,
    /// $P \times P$ multi-port admittance matrix $\mathbf{Y}_{\text{port}}$ [S].
    pub y_port: Vec<Vec<C64>>,
    /// $P \times P$ power-wave scattering matrix $\mathbf{S}$ referenced to each port's `z0_ohm`.
    pub s_matrix: Vec<Vec<C64>>,
    /// Driven port currents $I_p$ [A] under the specified `port.voltage` excitation vector.
    pub port_currents: Vec<C64>,
    /// Active input impedance $Z_{\text{in},p}^{\text{act}} = V_p / I_p$ [$\Omega$].
    pub active_z_in: Vec<C64>,
    /// Active scan reflection coefficient $\Gamma_p^{\text{act}} = (\mathbf{S}\mathbf{a})_p / a_p$.
    pub active_s: Vec<C64>,
    /// Total time-averaged input power $P_{\text{in}} = \frac{1}{2}\operatorname{Re}(\mathbf{V}^H \mathbf{I})$ [W].
    pub input_power_w: f64,
    /// Total radiated power $P_{\text{rad}}$ integrated from the Stratton–Chu far field [W].
    pub radiated_power_w: f64,
    /// Radiation efficiency $\eta_{\text{rad}} = P_{\text{rad}} / P_{\text{in}} \in [0, 1]$.
    pub radiation_efficiency: f64,
    pub segment_currents: Vec<WireSegmentCurrent>,
    pub pattern: FarFieldPattern,
}

#[derive(Clone, Copy)]
struct WireSeg {
    elem_idx: usize,
    p0: [f64; 3],
    p1: [f64; 3],
    tang: [f64; 3],
    len: f64,
    radius: f64,
    z_skin_per_m: C64,
}

/// One piecewise-linear basis contribution on a single wire segment.
#[derive(Clone, Copy)]
struct WireBasisPart {
    seg_idx: usize,
    /// Value at `seg.p0` (`0.0` for rising half, `1.0` for falling half).
    f0: f64,
    /// Value at `seg.p1` (`1.0` for rising half, `0.0` for falling half).
    f1: f64,
    /// Constant derivative $df / ds$ [1/m].
    df: f64,
}

/// Exact reduced-kernel singularity-extracted MPIE coupling between two arbitrary 3D segments
/// `seg_a` (test) and `seg_b` (source, optionally mirrored across PEC ground plane $z = z_g$).
fn wire_seg_pair_z(
    seg_a: &WireSeg,
    pa: &WireBasisPart,
    seg_b: &WireSeg,
    pb: &WireBasisPart,
    k: f64,
    mirror_z: Option<f64>,
) -> C64 {
    let (b_p0, b_p1, b_tang, fb0, fb1, dfb) = if let Some(zg) = mirror_z {
        // Horizontal current flips sign, vertical current preserves sign; image charge flips sign.
        let p0 = [seg_b.p0[0], seg_b.p0[1], 2.0 * zg - seg_b.p0[2]];
        let p1 = [seg_b.p1[0], seg_b.p1[1], 2.0 * zg - seg_b.p1[2]];
        let t = [-seg_b.tang[0], -seg_b.tang[1], seg_b.tang[2]];
        // Parametric coordinate s' along mirrored segment retains direction from p0 to p1:
        // vector term uses t_img; charge term is -div'(J) = -pb.df!
        (p0, p1, t, pb.f0, pb.f1, -pb.df)
    } else {
        (seg_b.p0, seg_b.p1, seg_b.tang, pb.f0, pb.f1, pb.df)
    };

    // Exact tangent along b's geometric axis (p1 - p0)/L for projection.
    let b_axis = scale3(1.0 / seg_b.len, sub3(b_p1, b_p0));
    let tdot = dot3(seg_a.tang, b_tang);
    let a_eff2 = 0.5 * (seg_a.radius * seg_a.radius + seg_b.radius * seg_b.radius);
    let la = seg_a.len;
    let lb = seg_b.len;
    let b_slope = (fb1 - fb0) / lb;

    let mid_dist = norm3(sub3(
        scale3(0.5, add3(seg_a.p0, seg_a.p1)),
        scale3(0.5, add3(b_p0, b_p1)),
    ));
    let near = mid_dist < 2.5 * la.max(lb);

    let mut iv = C64::new(0.0, 0.0);
    let mut isc = C64::new(0.0, 0.0);

    let outer_pts: &[f64] = if near { &GL6_X } else { &GL4_X };
    let outer_wts: &[f64] = if near { &GL6_W } else { &GL4_W };

    for oi in 0..outer_pts.len() {
        let ta = 0.5 * (outer_pts[oi] + 1.0);
        let r = add3(seg_a.p0, scale3(ta * la, seg_a.tang));
        let fa = pa.f0 + (pa.f1 - pa.f0) * ta;
        let wa = outer_wts[oi] * 0.5 * la;

        let rel = sub3(r, b_p0);
        let s0 = dot3(rel, b_axis);
        let d_perp = sub3(rel, scale3(s0, b_axis));
        let d2 = dot3(d_perp, d_perp) + a_eff2;
        let d = d2.sqrt();

        let (inner_v, inner_s) = if d < 2.5 * lb {
            let mut sm_v = C64::new(0.0, 0.0);
            let mut sm_s = C64::new(0.0, 0.0);
            for ii in 0..4 {
                let tb = 0.5 * (GL4_X[ii] + 1.0);
                let sp = tb * lb;
                let u = sp - s0;
                let rr = u.hypot(d);
                let kr = k * rr;
                let half_sin = (0.5 * kr).sin();
                // Cancellation-free (exp(-j k R) - 1) / R
                let g_sm = C64::new(-2.0 * half_sin * half_sin / rr, -kr.sin() / rr);
                let wb = GL4_W[ii] * 0.5 * lb;
                let fb = fb0 + (fb1 - fb0) * tb;
                sm_v += g_sm * (wb * fb);
                sm_s += g_sm * (wb * dfb);
            }
            let u1 = -s0;
            let u2 = lb - s0;
            let i0 = (u2 / d).asinh() - (u1 / d).asinh();
            let r1 = u1.hypot(d);
            let r2 = u2.hypot(d);
            let i1 = if (r2 - r1).abs() < 0.25 * (r1 + r2) {
                (u2 * u2 - u1 * u1) / (r1 + r2)
            } else {
                r2 - r1
            };
            let st_v = (fb0 + b_slope * s0) * i0 + b_slope * i1;
            let st_s = dfb * i0;
            (sm_v + st_v, sm_s + st_s)
        } else {
            let mut fv = C64::new(0.0, 0.0);
            let mut fs = C64::new(0.0, 0.0);
            for ii in 0..4 {
                let tb = 0.5 * (GL4_X[ii] + 1.0);
                let sp = tb * lb;
                let rr = (sp - s0).hypot(d);
                let g = cis(-k * rr) / rr;
                let wb = GL4_W[ii] * 0.5 * lb;
                let fb = fb0 + (fb1 - fb0) * tb;
                fv += g * (wb * fb);
                fs += g * (wb * dfb);
            }
            (fv, fs)
        };

        iv += inner_v * (wa * fa * tdot);
        isc += inner_s * (wa * pa.df);
    }

    let inv_4pi = 1.0 / (4.0 * PI);
    C64::new(0.0, ETA0 * inv_4pi) * (iv * k - isc / k)
}

/// Evaluates the far-field radiation integral of a linear segment current distribution
/// $I(t) = (1-t) I_a + t I_b$ analytically (with Taylor fallback for tiny electrical length).
fn wire_segment_far_field_n(
    p0: [f64; 3],
    p1: [f64; 3],
    i_start: C64,
    i_end: C64,
    r_hat: [f64; 3],
    k: f64,
) -> [C64; 3] {
    let dp = sub3(p1, p0);
    let len = norm3(dp);
    if len <= 0.0 {
        return [C64::new(0.0, 0.0); 3];
    }
    let tang = scale3(1.0 / len, dp);
    let mid = scale3(0.5, add3(p0, p1));
    let alpha = k * len * dot3(r_hat, tang);
    let half_a = 0.5 * alpha;
    let i0 = sinc_unnorm(half_a);
    let i1 = if alpha.abs() < 1.0e-3 {
        let a2 = alpha * alpha;
        C64::new(0.0, alpha / 12.0 - alpha * a2 / 480.0)
    } else {
        C64::new(0.0, (sinc_unnorm(half_a) - half_a.cos()) / alpha)
    };
    let i_mid = (i_start + i_end) * 0.5;
    let d_i = i_end - i_start;
    let ph = cis(k * dot3(r_hat, mid)) * len;
    let amp = ph * (i_mid * i0 + d_i * i1);
    [amp * tang[0], amp * tang[1], amp * tang[2]]
}

/// Solves 3D thin-wire antenna and phased-array radiation using Galerkin piecewise-linear
/// (triangular hat) Method of Moments on the mixed-potential EFIE with exact reduced-kernel
/// singularity extraction and optional PEC ground-plane image theory.
pub fn solve_wire_mom(config: &WireMomConfig) -> Result<WireMomResult, String> {
    if config.freq_hz <= 0.0 {
        return Err("Frequency must be positive".into());
    }
    if config.wires.is_empty() {
        return Err("Wire MoM configuration requires at least one wire".into());
    }
    if config.ports.is_empty() {
        return Err("Wire MoM configuration requires at least one feed port".into());
    }

    let omega = 2.0 * PI * config.freq_hz;
    let k = omega / C0;
    let mut segs: Vec<WireSeg> = Vec::new();
    let mut elem_nodes: Vec<Vec<usize>> = Vec::with_capacity(config.wires.len());
    let mut node_coords: Vec<[f64; 3]> = Vec::new();

    let mut total_len = 0.0;
    for w in &config.wires {
        let wl = norm3(sub3(w.p1, w.p0));
        if wl <= 1.0e-12 || w.radius_m <= 0.0 || w.n_segments == 0 {
            return Err("Invalid wire geometry (zero length, non-positive radius, or zero segments)".into());
        }
        total_len += wl;
    }
    let merge_tol = 1.0e-9 * (total_len / config.wires.len() as f64).max(1.0e-6);

    let find_or_insert = |coords: &mut Vec<[f64; 3]>, p: [f64; 3]| -> usize {
        for (i, &c) in coords.iter().enumerate() {
            if norm3(sub3(c, p)) <= merge_tol {
                return i;
            }
        }
        let idx = coords.len();
        coords.push(p);
        idx
    };

    let mut seg_nodes: Vec<(usize, usize)> = Vec::new();
    for (ei, w) in config.wires.iter().enumerate() {
        let dp = sub3(w.p1, w.p0);
        let wl = norm3(dp);
        let tang = scale3(1.0 / wl, dp);
        let z_skin = if w.sigma_s_m.is_finite() && w.sigma_s_m > 0.0 {
            let rs = (omega * MU0 / (2.0 * w.sigma_s_m)).sqrt();
            let zp = rs / (2.0 * PI * w.radius_m);
            C64::new(zp, zp)
        } else {
            C64::new(0.0, 0.0)
        };
        let mut nodes = Vec::with_capacity(w.n_segments + 1);
        for i in 0..=w.n_segments {
            let frac = i as f64 / w.n_segments as f64;
            let p = add3(w.p0, scale3(frac, dp));
            nodes.push(find_or_insert(&mut node_coords, p));
        }
        let seg_len = wl / w.n_segments as f64;
        for i in 0..w.n_segments {
            let n0 = nodes[i];
            let n1 = nodes[i + 1];
            segs.push(WireSeg {
                elem_idx: ei,
                p0: node_coords[n0],
                p1: node_coords[n1],
                tang,
                len: seg_len,
                radius: w.radius_m,
                z_skin_per_m: z_skin,
            });
            seg_nodes.push((n0, n1));
        }
        elem_nodes.push(nodes);
    }

    // Build incident segment adjacency per node.
    let mut adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); node_coords.len()];
    for (si, &(n0, n1)) in seg_nodes.iter().enumerate() {
        adj[n0].push((si, false)); // segment leaves n0: falling half (1 -> 0)
        adj[n1].push((si, true));  // segment enters n1: rising half (0 -> 1)
    }

    let is_grounded = |node_idx: usize| -> bool {
        if let Some(zg) = config.ground_z {
            (node_coords[node_idx][2] - zg).abs() <= merge_tol
        } else {
            false
        }
    };

    // Construct basis functions (full hat at interior nodes, half-hat at grounded monopole bases,
    // d - 1 KCL branch pairs at junctions).
    let mut basis_parts: Vec<Vec<WireBasisPart>> = Vec::new();
    let mut node_to_basis: Vec<Option<usize>> = vec![None; node_coords.len()];

    for (ni, inc) in adj.iter().enumerate() {
        if inc.is_empty() {
            continue;
        }
        if is_grounded(ni) {
            for &(si, is_end) in inc {
                let len = segs[si].len;
                let part = if is_end {
                    WireBasisPart { seg_idx: si, f0: 0.0, f1: 1.0, df: 1.0 / len }
                } else {
                    WireBasisPart { seg_idx: si, f0: 1.0, f1: 0.0, df: -1.0 / len }
                };
                let b_idx = basis_parts.len();
                basis_parts.push(vec![part]);
                if node_to_basis[ni].is_none() {
                    node_to_basis[ni] = Some(b_idx);
                }
            }
        } else if inc.len() == 1 {
            // Free open tip: I = 0
            continue;
        } else {
            // Reference segment 0 enters positively; each remaining segment k leaves negatively
            // so total current obeys KCL at junctions (and reduces to standard hat for deg == 2).
            let (s_ref, ref_is_end) = inc[0];
            let l_ref = segs[s_ref].len;
            let p_ref = if ref_is_end {
                WireBasisPart { seg_idx: s_ref, f0: 0.0, f1: 1.0, df: 1.0 / l_ref }
            } else {
                WireBasisPart { seg_idx: s_ref, f0: -1.0, f1: 0.0, df: 1.0 / l_ref }
            };
            for &(sk, k_is_end) in &inc[1..] {
                let lk = segs[sk].len;
                let pk = if k_is_end {
                    WireBasisPart { seg_idx: sk, f0: 0.0, f1: -1.0, df: -1.0 / lk }
                } else {
                    WireBasisPart { seg_idx: sk, f0: 1.0, f1: 0.0, df: -1.0 / lk }
                };
                let b_idx = basis_parts.len();
                basis_parts.push(vec![p_ref, pk]);
                if node_to_basis[ni].is_none() {
                    node_to_basis[ni] = Some(b_idx);
                }
            }
        }
    }

    let n_basis = basis_parts.len();
    if n_basis == 0 {
        return Err("No active basis functions (increase n_segments >= 2 or ground monopole base)".into());
    }

    let resolve_node_basis = |elem_idx: usize, frac: f64| -> Result<usize, String> {
        let w = config
            .wires
            .get(elem_idx)
            .ok_or_else(|| format!("Wire index {elem_idx} out of range"))?;
        let local = (frac.clamp(0.0, 1.0) * w.n_segments as f64).round() as usize;
        let node_idx = elem_nodes[elem_idx][local];
        node_to_basis[node_idx].ok_or_else(|| {
            format!("Port/load at wire {elem_idx} frac={frac} lands on an ungrounded open tip")
        })
    };

    let mut port_basis = Vec::with_capacity(config.ports.len());
    for (pi, port) in config.ports.iter().enumerate() {
        if port.z0_ohm <= 0.0 {
            return Err(format!("Port {pi} reference impedance z0_ohm must be positive"));
        }
        let b = resolve_node_basis(port.element_idx, port.frac)?;
        if port_basis.contains(&b) {
            return Err(format!("Multiple ports map to the same wire basis node {b}"));
        }
        port_basis.push(b);
    }

    // Assemble symmetric M x M impedance matrix in parallel (upper triangle only, then mirror).
    let upper_rows: Vec<Vec<C64>> = (0..n_basis)
        .into_par_iter()
        .map(|m| {
            let mut row = vec![C64::new(0.0, 0.0); n_basis - m];
            for q in m..n_basis {
                let mut val = C64::new(0.0, 0.0);
                for pm in &basis_parts[m] {
                    let sm = &segs[pm.seg_idx];
                    for pq in &basis_parts[q] {
                        let sq = &segs[pq.seg_idx];
                        val += wire_seg_pair_z(sm, pm, sq, pq, k, None);
                        if config.ground_z.is_some() {
                            val += wire_seg_pair_z(sm, pm, sq, pq, k, config.ground_z);
                        }
                        if pm.seg_idx == pq.seg_idx
                            && (sm.z_skin_per_m.re != 0.0 || sm.z_skin_per_m.im != 0.0)
                        {
                            let l2 = sm.len
                                * (2.0 * pm.f0 * pq.f0 + pm.f0 * pq.f1 + pm.f1 * pq.f0 + 2.0 * pm.f1 * pq.f1)
                                / 6.0;
                            val += sm.z_skin_per_m * l2;
                        }
                    }
                }
                row[q - m] = val;
            }
            row
        })
        .collect();

    let mut z_mat = Mat::<C64>::zeros(n_basis, n_basis);
    for m in 0..n_basis {
        for q in m..n_basis {
            let v = upper_rows[m][q - m];
            z_mat[(m, q)] = v;
            z_mat[(q, m)] = v;
        }
    }

    // Apply optional lumped series impedance loads.
    for load in &config.loads {
        let b = resolve_node_basis(load.element_idx, load.frac)?;
        z_mat[(b, b)] += load.impedance;
    }

    let n_ports = config.ports.len();
    let lu = z_mat.partial_piv_lu();
    let rhs = Mat::<C64>::from_fn(n_basis, n_ports, |r, c| {
        if r == port_basis[c] { C64::new(1.0, 0.0) } else { C64::new(0.0, 0.0) }
    });
    let sol_cols = Solve::solve(&lu, &rhs);

    // Multi-port admittance matrix Y_port, impedance matrix Z_port, and power-wave S-matrix.
    let mut y_port = vec![vec![C64::new(0.0, 0.0); n_ports]; n_ports];
    for p in 0..n_ports {
        for q in 0..n_ports {
            let v = sol_cols[(port_basis[p], q)];
            if !v.re.is_finite() || !v.im.is_finite() {
                return Err("Singular 3D wire MoM impedance matrix".into());
            }
            y_port[p][q] = v;
        }
    }
    let z_port = invert_complex_matrix(&y_port)?;

    // Normalized power-wave S = (z_norm + I)^{-1} (z_norm - I), z_norm = F Z_port F (Kurokawa 1965).
    let inv_sqrt_z0: Vec<f64> = config.ports.iter().map(|p| 1.0 / p.z0_ohm.sqrt()).collect();
    let mut z_plus = vec![vec![C64::new(0.0, 0.0); n_ports]; n_ports];
    let mut z_minus = vec![vec![C64::new(0.0, 0.0); n_ports]; n_ports];
    for p in 0..n_ports {
        for q in 0..n_ports {
            let zn = z_port[p][q] * (inv_sqrt_z0[p] * inv_sqrt_z0[q]);
            let eye = if p == q { 1.0 } else { 0.0 };
            z_plus[p][q] = zn + C64::new(eye, 0.0);
            z_minus[p][q] = zn - C64::new(eye, 0.0);
        }
    }
    let z_plus_inv = invert_complex_matrix(&z_plus)?;
    let mut s_matrix = vec![vec![C64::new(0.0, 0.0); n_ports]; n_ports];
    for p in 0..n_ports {
        for q in 0..n_ports {
            let mut sum = C64::new(0.0, 0.0);
            for r in 0..n_ports {
                sum += z_plus_inv[p][r] * z_minus[r][q];
            }
            s_matrix[p][q] = sum;
        }
    }

    // Superpose basis currents under the driven voltage vector port.voltage.
    let mut basis_i = vec![C64::new(0.0, 0.0); n_basis];
    for q in 0..n_ports {
        let vq = config.ports[q].voltage;
        for b in 0..n_basis {
            basis_i[b] += sol_cols[(b, q)] * vq;
        }
    }
    let port_currents: Vec<C64> = port_basis.iter().map(|&b| basis_i[b]).collect();
    let active_z_in: Vec<C64> = config
        .ports
        .iter()
        .zip(&port_currents)
        .map(|(p, &ip)| {
            if ip.norm() > 1.0e-30 {
                p.voltage / ip
            } else {
                C64::new(f64::INFINITY, 0.0)
            }
        })
        .collect();

    let a_wave: Vec<C64> = config
        .ports
        .iter()
        .zip(&inv_sqrt_z0)
        .map(|(p, &f)| p.voltage * f)
        .collect();
    let active_s: Vec<C64> = (0..n_ports)
        .map(|p| {
            if a_wave[p].norm() <= 1.0e-30 {
                C64::new(0.0, 0.0)
            } else {
                let mut sa = C64::new(0.0, 0.0);
                for q in 0..n_ports {
                    sa += s_matrix[p][q] * a_wave[q];
                }
                sa / a_wave[p]
            }
        })
        .collect();

    let mut input_power_w = 0.0;
    for p in 0..n_ports {
        input_power_w += 0.5 * (config.ports[p].voltage.conj() * port_currents[p]).re;
    }

    // Reconstruct segment endpoint currents.
    let mut seg_i0 = vec![C64::new(0.0, 0.0); segs.len()];
    let mut seg_i1 = vec![C64::new(0.0, 0.0); segs.len()];
    for (b, parts) in basis_parts.iter().enumerate() {
        let ib = basis_i[b];
        for p in parts {
            seg_i0[p.seg_idx] += ib * p.f0;
            seg_i1[p.seg_idx] += ib * p.f1;
        }
    }
    let segment_currents: Vec<WireSegmentCurrent> = segs
        .iter()
        .enumerate()
        .map(|(si, s)| WireSegmentCurrent {
            element_idx: s.elem_idx,
            p0: s.p0,
            p1: s.p1,
            i_start: seg_i0[si],
            i_end: seg_i1[si],
            i_mid: (seg_i0[si] + seg_i1[si]) * 0.5,
        })
        .collect();

    // Far-field radiation pattern (upper hemisphere only if infinite PEC ground plane is present).
    let upper_only = config.ground_z.is_some();
    let eval_ff = |theta: f64, phi: f64| -> (C64, C64) {
        let (r_hat, t_hat, p_hat) = spherical_basis(theta, phi);
        let mut n_vec = [C64::new(0.0, 0.0); 3];
        for sc in &segment_currents {
            let n_seg = wire_segment_far_field_n(sc.p0, sc.p1, sc.i_start, sc.i_end, r_hat, k);
            for c in 0..3 {
                n_vec[c] += n_seg[c];
            }
            if let Some(zg) = config.ground_z {
                let ip0 = [sc.p0[0], sc.p0[1], 2.0 * zg - sc.p0[2]];
                let ip1 = [sc.p1[0], sc.p1[1], 2.0 * zg - sc.p1[2]];
                // Mirrored geometry has tangent (tx, ty, -tz) while the electric image current
                // carries (-tx, -ty, +tz) = -(tx, ty, -tz), so all three components negate.
                let n_img = wire_segment_far_field_n(ip0, ip1, sc.i_start, sc.i_end, r_hat, k);
                n_vec[0] -= n_img[0];
                n_vec[1] -= n_img[1];
                n_vec[2] -= n_img[2];
            }
        }
        let pref = C64::new(0.0, -k * ETA0 / (4.0 * PI));
        (pref * cdot3(n_vec, t_hat), pref * cdot3(n_vec, p_hat))
    };

    // First pass computes P_rad and directivity; then apply exact radiation efficiency and active S11.
    let mut pattern = far_field_pattern_from_eval(
        config.freq_hz,
        config.n_theta,
        config.n_phi,
        upper_only,
        1.0,
        1.0,
        0.0,
        eval_ff,
    );
    let radiated_power_w = pattern.p_rad_w;
    let radiation_efficiency = if input_power_w > 1.0e-30 {
        (radiated_power_w / input_power_w).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let s11_mag = active_s[0].norm().min(1.0);
    let gain_lin = radiation_efficiency * pattern.max_directivity_lin;
    pattern.gain_dbi = to_db_power(gain_lin);
    pattern.realized_gain_dbi = to_db_power((1.0 - s11_mag * s11_mag).clamp(0.0, 1.0) * gain_lin);

    Ok(WireMomResult {
        freq_hz: config.freq_hz,
        n_basis,
        z_port,
        y_port,
        s_matrix,
        port_currents,
        active_z_in,
        active_s,
        input_power_w,
        radiated_power_w,
        radiation_efficiency,
        segment_currents,
        pattern,
    })
}

/// Convenience builder for a center-fed $z$-directed free-space dipole antenna.
pub fn wire_dipole_config(freq_hz: f64, length_m: f64, radius_m: f64, n_segments: usize) -> WireMomConfig {
    // Ensure even segment count so frac=0.5 lands directly on the exact midpoint node.
    let n_even = if n_segments % 2 == 1 { n_segments + 1 } else { n_segments }.max(4);
    WireMomConfig {
        freq_hz,
        wires: vec![WireAntenna {
            p0: [0.0, 0.0, -0.5 * length_m],
            p1: [0.0, 0.0, 0.5 * length_m],
            radius_m,
            n_segments: n_even,
            sigma_s_m: 0.0,
        }],
        ports: vec![WirePort {
            element_idx: 0,
            frac: 0.5,
            voltage: C64::new(1.0, 0.0),
            z0_ohm: 50.0,
        }],
        loads: Vec::new(),
        ground_z: None,
        n_theta: 37,
        n_phi: 36,
    }
}

/// Convenience builder for a base-fed $z$-directed monopole over an infinite PEC ground plane at $z = 0$.
pub fn wire_monopole_config(freq_hz: f64, height_m: f64, radius_m: f64, n_segments: usize) -> WireMomConfig {
    WireMomConfig {
        freq_hz,
        wires: vec![WireAntenna {
            p0: [0.0, 0.0, 0.0],
            p1: [0.0, 0.0, height_m],
            radius_m,
            n_segments: n_segments.max(4),
            sigma_s_m: 0.0,
        }],
        ports: vec![WirePort {
            element_idx: 0,
            frac: 0.0,
            voltage: C64::new(1.0, 0.0),
            z0_ohm: 50.0,
        }],
        loads: Vec::new(),
        ground_z: Some(0.0),
        n_theta: 37,
        n_phi: 36,
    }
}

/// Convenience builder for an $N$-element uniform linear phased array of $z$-directed dipoles
/// arrayed along the $x$-axis with spacing `spacing_m` and progressive phase shift `phase_step_rad`.
pub fn wire_linear_array_config(
    freq_hz: f64,
    n_elements: usize,
    spacing_m: f64,
    dipole_length_m: f64,
    radius_m: f64,
    n_segments: usize,
    phase_step_rad: f64,
) -> WireMomConfig {
    let n_el = n_elements.max(1);
    let n_even = if n_segments % 2 == 1 { n_segments + 1 } else { n_segments }.max(4);
    let mut wires = Vec::with_capacity(n_el);
    let mut ports = Vec::with_capacity(n_el);
    let x0 = -0.5 * (n_el - 1) as f64 * spacing_m;
    for i in 0..n_el {
        let x = x0 + i as f64 * spacing_m;
        wires.push(WireAntenna {
            p0: [x, 0.0, -0.5 * dipole_length_m],
            p1: [x, 0.0, 0.5 * dipole_length_m],
            radius_m,
            n_segments: n_even,
            sigma_s_m: 0.0,
        });
        ports.push(WirePort {
            element_idx: i,
            frac: 0.5,
            voltage: cis(i as f64 * phase_step_rad),
            z0_ohm: 50.0,
        });
    }
    WireMomConfig {
        freq_hz,
        wires,
        ports,
        loads: Vec::new(),
        ground_z: None,
        n_theta: 37,
        n_phi: 72,
    }
}


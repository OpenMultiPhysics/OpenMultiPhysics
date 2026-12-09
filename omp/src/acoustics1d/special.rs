//! Special functions of the duct acoustics and Rayleigh radiation models: Bessel function J1 and
//! Struve function H1 of a real argument (radiation impedance of a baffled circular piston) and the
//! ratio `F(z) = 2 J1(z) / (z J0(z))` of a complex argument (thermoviscous boundary layer of a
//! circular tube, Zwikker–Kosten / Stinson).
//!
//! Real J1 and H1 are evaluated from their power series for small arguments and from the integral
//! representations
//!
//! ```text
//! J1(x) = 1/(2π) ∫_0^{2π} cos(θ − x sin θ) dθ        (periodic trapezoid rule, exponentially convergent)
//! H1(x) = (2x/π) ∫_0^{π/2} sin(x cos θ) sin²θ dθ       (composite Simpson rule)
//! ```
//!
//! for larger ones, which are accurate to better than 1e-9 for 0 ≤ x ≤ 100.

use num_complex::Complex64 as C;
use std::f64::consts::PI;

/// Bessel function of the first kind and first order, `J1(x)`, real `x`.
pub fn j1(x: f64) -> f64 {
    let ax = x.abs();
    let v = if ax < 12.0 {
        // J1(x) = (x/2) Σ (−x²/4)^k / (k! (k+1)!)
        let q = -ax * ax / 4.0;
        let mut term = 1.0;
        let mut sum = 1.0;
        for k in 1..60 {
            term *= q / (k as f64 * (k as f64 + 1.0));
            sum += term;
            if term.abs() < 1e-18 * sum.abs() {
                break;
            }
        }
        0.5 * ax * sum
    } else {
        let n = 2 * (ax as usize) + 96;
        let mut s = 0.0;
        for i in 0..n {
            let th = 2.0 * PI * i as f64 / n as f64;
            s += (th - ax * th.sin()).cos();
        }
        s / n as f64
    };
    if x < 0.0 { -v } else { v }
}

/// Struve function `H1(x)` of real `x` (even in `x`).
pub fn struve_h1(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-12 {
        return 0.0;
    }
    // H1(x) = Σ (−1)^k (x/2)^{2k+2} / (Γ(k+3/2) Γ(k+5/2)), Γ(3/2) Γ(5/2) = 3π/8
    if ax < 4.0 {
        let q = -(ax * ax) / 4.0;
        let mut term = (ax * ax / 4.0) * 8.0 / (3.0 * PI);
        let mut sum = term;
        for k in 0..80 {
            // ratio of consecutive terms: q / ((k + 3/2)(k + 5/2))
            let kf = k as f64;
            term *= q / ((kf + 1.5) * (kf + 2.5));
            sum += term;
            if term.abs() < 1e-18 * sum.abs().max(1e-300) {
                break;
            }
        }
        return sum;
    }
    let n = 2 * (200 + (40.0 * ax) as usize);
    let h = 0.5 * PI / n as f64;
    let f = |t: f64| (ax * t.cos()).sin() * t.sin() * t.sin();
    let mut s = f(0.0) + f(0.5 * PI);
    for i in 1..n {
        s += f(h * i as f64) * if i % 2 == 1 { 4.0 } else { 2.0 };
    }
    2.0 * ax / PI * s * h / 3.0
}

/// Real and imaginary parts `(R1, X1)` of the normalized radiation impedance `Z/(ρ c S)` of a baffled circular
/// piston at `x = 2 k a`: `R1 = 1 − 2 J1(x)/x`, `X1 = 2 H1(x)/x` (Rayleigh; e^{jωt} convention, the reactance is
/// a positive mass).
pub fn piston_impedance(x: f64) -> (f64, f64) {
    let x = x.abs();
    if x < 1e-9 {
        return (x * x / 8.0, 4.0 * x / (3.0 * PI));
    }
    let r1 = if x < 2.0 {
        // R1 = −Σ_{k≥1} (−x²/4)^k / (k! (k+1)!): no cancellation against the leading 1
        let q = -x * x / 4.0;
        let mut term = 1.0;
        let mut sum = 0.0;
        for k in 1..40 {
            term *= q / (k as f64 * (k as f64 + 1.0));
            sum -= term;
            if term.abs() < 1e-20 {
                break;
            }
        }
        sum
    } else {
        1.0 - 2.0 * j1(x) / x
    };
    (r1, 2.0 * struve_h1(x) / x)
}

/// `F(z) = 2 J1(z) / (z J0(z))` for complex `z`. `F → 1` for `z → 0` and `F → −2j/z` for large `z` with
/// `Im z < 0` (the combination `z = a sqrt(−jωρ/μ)` of the e^{jωt} convention): the factor of the effective
/// density `ρ/(1 − F)` and bulk modulus `γ p0/(1 + (γ − 1) F)` of a circular tube. `F` is even in `z`.
pub fn bessel_f(z: C) -> C {
    let r = z.norm();
    // the Hankel expansion is used when the exponentially small partner H^(2) is negligible: large |Im z|
    let z = if z.im > 0.0 { -z } else { z };
    if r >= 18.0 && -z.im >= 0.3 * r {
        return hankel_f(z);
    }
    // power series: J0 = Σ q^k/(k!)², 2 J1/z = Σ q^k/(k!(k+1)!), q = −z²/4
    let q = -(z * z) * 0.25;
    let (mut t0, mut t1) = (C::new(1.0, 0.0), C::new(1.0, 0.0));
    let (mut j0, mut a1) = (t0, t1);
    for k in 1..400 {
        let kf = k as f64;
        t0 = t0 * q / (kf * kf);
        t1 = t1 * q / (kf * (kf + 1.0));
        j0 += t0;
        a1 += t1;
        if t0.norm() < 1e-17 * j0.norm() && t1.norm() < 1e-17 * a1.norm() {
            break;
        }
    }
    a1 / j0
}

/// Large-argument branch of [`bessel_f`] for `Im z < 0`: `J1/J0 → −j S1(z)/S0(z)` with the Hankel sums
/// `S_ν = Σ j^k a_k(ν) / z^k`, `a_k(ν) = a_{k−1}(ν) (4ν² − (2k−1)²) / (8k)`.
fn hankel_f(z: C) -> C {
    let j = C::new(0.0, 1.0);
    let sum = |nu: f64| -> C {
        let mut a = 1.0;
        let mut zk = C::new(1.0, 0.0);
        let mut s = C::new(1.0, 0.0);
        let mut last = f64::INFINITY;
        for k in 1..40 {
            let kf = k as f64;
            a *= (4.0 * nu * nu - (2.0 * kf - 1.0).powi(2)) / (8.0 * kf);
            zk = zk * j / z;
            let t = a * zk;
            // an asymptotic series: stop at its smallest term
            if t.norm() > last {
                break;
            }
            last = t.norm();
            s += t;
            if t.norm() < 1e-17 {
                break;
            }
        }
        s
    };
    -j * 2.0 * sum(1.0) / (z * sum(0.0))
}

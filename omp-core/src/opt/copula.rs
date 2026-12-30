//! Marginal probability distributions (`cdf`, `inv_cdf`, `mean`, `sample`), IEEE-accurate special
//! functions (`erfc`, `norm_inv_cdf`, `inv_log_norm_cdf`, `ln_gamma`, `beta_inc`), and Nataf /
//! Gaussian Copula with eigendecomposition PSD repair (`faer`).

use crate::opt::schema::{CorrelationSpec, Distribution, UncertainVar};
use faer::linalg::solvers::Llt;
use faer::{Mat, Side};
use rand::Rng;
use std::collections::HashMap;
use std::f64::consts::{LN_2, PI, SQRT_2, TAU};
use std::sync::OnceLock;

const LOG_SQRT_2PI: f64 = 0.5 * (LN_2 + 1.144_729_885_849_400_2); // 0.5 * ln(2 * pi)

/// Complementary error function `erfc(x)` accurate to ~1e-15 across all `f64`.
pub fn erfc(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 0.46875 {
        let y = ax * ax;
        let num = (((0.185_777_706_184_603_15 * y + 3.161_123_743_870_565_6) * y + 113.864_154_151_050_16) * y
            + 377.485_237_685_302_02)
            * y
            + 3_209.377_589_138_469_5;
        let den = (((y + 23.601_290_952_344_12) * y + 244.024_637_934_444_17) * y + 1_282.616_526_077_372_3) * y
            + 2_844.236_833_439_170_6;
        let erf_val = ax * (num / den);
        if x >= 0.0 { 1.0 - erf_val } else { 1.0 + erf_val }
    } else if ax <= 4.0 {
        let num = (((((((2.153_115_354_744_038_5e-8 * ax + 0.564_188_496_988_670_1) * ax + 8.883_149_794_388_376)
            * ax
            + 66.119_190_637_141_63)
            * ax
            + 298.635_138_197_400_13)
            * ax
            + 881.952_221_241_769_1)
            * ax
            + 1_712.047_612_634_070_6)
            * ax
            + 2_051.078_377_826_071_5)
            * ax
            + 1_230.339_354_797_997_3;
        let den = (((((((ax + 15.744_926_110_709_835) * ax + 117.693_950_891_312_5) * ax + 537.181_101_862_009_9)
            * ax
            + 1_621.389_574_566_690_2)
            * ax
            + 3_290.799_235_733_459_6)
            * ax
            + 4_362.619_090_143_247)
            * ax
            + 3_439.367_674_143_721_6)
            * ax
            + 1_230.339_354_803_749_4;
        let res = (-ax * ax).exp() * (num / den);
        if x >= 0.0 { res } else { 2.0 - res }
    } else if ax > 27.0 {
        if x >= 0.0 { 0.0 } else { 2.0 }
    } else {
        // Modified Lentz continued fraction for erfc(ax) in ax > 4
        let tiny = 1e-300;
        let mut c = ax;
        let mut d = 0.0f64;
        let mut f = ax;
        for k in 1..45 {
            let ak = 0.5 * (k as f64);
            d = ax + ak * d;
            if d.abs() < tiny {
                d = tiny;
            }
            c = ax + ak / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        let res = (-ax * ax).exp() / (PI.sqrt() * f);
        if x >= 0.0 { res } else { 2.0 - res }
    }
}

/// Error function `erf(x)`.
#[inline]
pub fn erf(x: f64) -> f64 {
    1.0 - erfc(x)
}

/// Standard normal PDF `phi(z)`.
#[inline]
pub fn norm_pdf(z: f64) -> f64 {
    (-0.5 * z * z - LOG_SQRT_2PI).exp()
}

/// Standard normal CDF `Phi(z)`.
#[inline]
pub fn norm_cdf(z: f64) -> f64 {
    0.5 * erfc(-z / SQRT_2)
}

/// Overflow/underflow-safe `ln(Phi(z))` for all `z in R`.
pub fn log_norm_cdf(z: f64) -> f64 {
    if z > -36.0 {
        norm_cdf(z).max(1e-300).ln()
    } else {
        let inv_z2 = 1.0 / (z * z);
        let series = 1.0 + inv_z2 * (-1.0 + inv_z2 * (3.0 + inv_z2 * (-15.0 + inv_z2 * (105.0 - 945.0 * inv_z2))));
        -0.5 * z * z - LOG_SQRT_2PI - (-z).ln() + series.max(1e-16).ln()
    }
}

/// Computes `Phi^{-1}(exp(log_p))` accurately in log-probability space across deep tails
/// (`log_p < -34` via asymptotic inversion + Newton refinement on `log_norm_cdf`).
pub fn inv_log_norm_cdf(log_p: f64) -> f64 {
    if log_p.is_nan() {
        return f64::NAN;
    }
    if log_p >= 0.0 {
        return f64::INFINITY;
    }
    if log_p == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if log_p > -LN_2 {
        let log_q = (-log_p.exp_m1()).ln();
        return -inv_log_norm_cdf(log_q);
    }
    if log_p >= -34.0 {
        return norm_inv_cdf(log_p.exp());
    }
    // Asymptotic seed: z^2 + ln(z^2) ~ -2 * (log_p + 0.5*ln(2*pi))
    let u = -2.0 * (log_p + LOG_SQRT_2PI);
    let mut w = u.max(1.0);
    w = (u - w.max(1.0).ln()).max(1.0);
    w = (u - w.max(1.0).ln()).max(1.0);
    let mut z = -w.sqrt();
    for _ in 0..16 {
        let lcdf = log_norm_cdf(z);
        let err = lcdf - log_p;
        let log_deriv = -0.5 * z * z - LOG_SQRT_2PI - lcdf;
        let deriv = log_deriv.exp();
        if !deriv.is_finite() || deriv <= 0.0 {
            break;
        }
        let step = err / deriv;
        z = (z - step).min(-1e-12);
        if step.abs() <= 1e-14 * z.abs().max(1.0) {
            break;
        }
    }
    z
}

/// Standard normal inverse CDF `Phi^{-1}(p)` using Acklam (2000) rational approximation
/// refined by one Halley step to ~1e-15 relative accuracy, with `inv_log_norm_cdf` fallback
/// in the deep left tail (`1e-300 <= p < 1e-15`).
pub fn norm_inv_cdf(p: f64) -> f64 {
    let p = p.clamp(1e-300, 1.0 - 0.5 * f64::EPSILON);
    if p < 1e-15 {
        return inv_log_norm_cdf(p.ln());
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] =
        [7.784_695_709_041_462e-3, 3.224_671_290_700_398e-1, 2.445_134_137_142_996, 3.754_408_661_907_416];

    let plow = 0.02425;
    let mut x = if p < plow {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - plow {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // One Halley refinement step
    let err = if p < 0.5 { 0.5 * erfc(-x / SQRT_2) - p } else { (1.0 - p) - 0.5 * erfc(x / SQRT_2) };
    let u = err * TAU.sqrt() * (0.5 * x * x).exp();
    x -= u / (1.0 + 0.5 * x * u);
    x
}

/// Natural log of the Gamma function `ln(Gamma(z))` via Lanczos (`g = 7, n = 9`).
pub fn ln_gamma(mut z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        return (PI / (PI * z).sin()).ln() - ln_gamma(1.0 - z);
    }
    z -= 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    LOG_SQRT_2PI + (z + 0.5) * t.ln() - t + x.ln()
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAXIT: usize = 250;
    const EPS: f64 = 3e-15;
    const FPMIN: f64 = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAXIT {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function `I_x(a, b)` (Beta(a, b) CDF on `[0, 1]`).
pub fn beta_inc(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_b = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);
    let bt = (-ln_b + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) { bt * betacf(a, b, x) / a } else { 1.0 - bt * betacf(b, a, 1.0 - x) / b }
}

/// Inverse regularized incomplete beta function `I_x^{-1}(a, b) = p` via bracketed
/// Newton–Raphson with bisection safeguard.
pub fn inv_beta_inc(a: f64, b: f64, p: f64) -> f64 {
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    let ln_beta = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);
    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    // Good initial guess (mean or normal approx)
    let mean = a / (a + b);
    let mut x = if a > 1.0 && b > 1.0 {
        let var = (a * b) / ((a + b).powi(2) * (a + b + 1.0));
        (mean + var.sqrt() * norm_inv_cdf(p)).clamp(1e-6, 1.0 - 1e-6)
    } else {
        mean.clamp(1e-6, 1.0 - 1e-6)
    };

    for _ in 0..80 {
        let fx = beta_inc(a, b, x) - p;
        if fx.abs() < 1e-13 || (hi - lo) < 1e-14 {
            break;
        }
        if fx < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let log_pdf = (a - 1.0) * x.max(1e-300).ln() + (b - 1.0) * (1.0 - x).max(1e-300).ln() - ln_beta;
        let pdf = log_pdf.exp();
        let next = if pdf > 1e-30 { x - fx / pdf } else { 0.5 * (lo + hi) };
        x = if next > lo && next < hi { next } else { 0.5 * (lo + hi) };
    }
    x
}

fn prepare_empirical(values: &[f64], weights: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
    if values.is_empty() {
        return Err("Empirical distribution values cannot be empty".into());
    }
    let mut pairs: Vec<(f64, f64)> = if weights.is_empty() {
        let w = 1.0 / values.len() as f64;
        values.iter().map(|&v| (v, w)).collect()
    } else {
        if weights.len() != values.len() {
            return Err("Empirical distribution weights length must match values length".into());
        }
        let sum: f64 = weights.iter().sum();
        if sum <= 0.0 || !sum.is_finite() {
            return Err("Empirical distribution weights must sum to a positive finite number".into());
        }
        values.iter().zip(weights.iter()).map(|(&v, &w)| (v, w.max(0.0) / sum)).collect()
    };
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut xs: Vec<f64> = Vec::with_capacity(pairs.len());
    let mut cum: Vec<f64> = Vec::with_capacity(pairs.len());
    let mut acc = 0.0;
    for (v, w) in pairs {
        if !v.is_finite() {
            return Err("Empirical distribution values must be finite".into());
        }
        acc += w;
        if let Some(&last_x) = xs.last()
            && (v == last_x || (v - last_x).abs() <= 1e-12 * v.abs().max(last_x.abs()))
        {
            *cum.last_mut().unwrap() = acc.min(1.0);
            continue;
        }
        xs.push(v);
        cum.push(acc.min(1.0));
    }
    if let Some(last) = cum.last_mut() {
        *last = 1.0;
    }
    Ok((xs, cum))
}

#[inline]
fn log1mexp(x: f64) -> f64 {
    if x >= 0.0 {
        f64::NEG_INFINITY
    } else if x > -LN_2 {
        (-x.exp_m1()).ln()
    } else {
        (-x.exp()).ln_1p()
    }
}

#[inline]
fn log_sum_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY && b == f64::NEG_INFINITY {
        f64::NEG_INFINITY
    } else if a >= b {
        a + (b - a).exp().ln_1p()
    } else {
        b + (a - b).exp().ln_1p()
    }
}

/// Evaluates the exact closed-form mean `E[X]` for a marginal [`Distribution`].
pub fn mean(dist: &Distribution) -> f64 {
    match dist {
        Distribution::Normal { mean, .. } => *mean,
        Distribution::TruncatedNormal { mean, std, lo, hi } => {
            if *std <= 0.0 || *lo >= *hi {
                return if lo.is_finite() && hi.is_finite() { 0.5 * (*lo + *hi) } else { *mean };
            }
            let mut a = (*lo - mean) / std;
            let mut b = (*hi - mean) / std;
            if a.is_infinite() && a < 0.0 && b.is_infinite() && b > 0.0 {
                return *mean;
            }
            let reflect = (b.is_infinite() && b > 0.0) || (!a.is_infinite() && !b.is_infinite() && a + b > 0.0);
            if reflect {
                std::mem::swap(&mut a, &mut b);
                a = -a;
                b = -b;
            }
            let delta = if b <= 0.0 {
                let la = if a.is_infinite() { f64::NEG_INFINITY } else { log_norm_cdf(a) };
                let lb = log_norm_cdf(b);
                if !a.is_infinite() && la >= lb {
                    0.5 * (a + b)
                } else {
                    let log_z = lb + log1mexp(la - lb);
                    let lphi_a = if a.is_infinite() { f64::NEG_INFINITY } else { -0.5 * a * a - LOG_SQRT_2PI };
                    let lphi_b = -0.5 * b * b - LOG_SQRT_2PI;
                    let diff_factor = if lphi_a == f64::NEG_INFINITY { 1.0 } else { -(lphi_a - lphi_b).exp_m1() };
                    -((lphi_b - log_z).exp() * diff_factor)
                }
            } else {
                let pa = if a.is_infinite() { 0.0 } else { norm_cdf(a) };
                let pb = norm_cdf(b);
                let denom = pb - pa;
                if denom <= 1e-10 {
                    0.5 * (a + b) - 0.5 * (a + b) * (b - a).powi(2) / 12.0
                } else {
                    let phi_a = if a.is_infinite() { 0.0 } else { norm_pdf(a) };
                    let phi_b = norm_pdf(b);
                    (phi_a - phi_b) / denom
                }
            };
            let shift = if reflect { -delta } else { delta };
            let m = mean + std * shift;
            m.clamp(*lo, *hi)
        }
        Distribution::LogNormal { mu_ln, sigma_ln } => (mu_ln + 0.5 * sigma_ln * sigma_ln).exp(),
        Distribution::Uniform { lo, hi } => 0.5 * (*lo + *hi),
        Distribution::Triangular { lo, mode, hi } => (*lo + *mode + *hi) / 3.0,
        Distribution::Weibull { shape, scale } => scale * ln_gamma(1.0 + 1.0 / shape).exp(),
        Distribution::Beta { alpha, beta, lo, hi } => lo + (hi - lo) * (*alpha / (*alpha + *beta)),
        Distribution::Empirical { values, weights } => {
            if values.is_empty() {
                return 0.0;
            }
            if weights.is_empty() {
                values.iter().sum::<f64>() / values.len() as f64
            } else if weights.len() == values.len() {
                let w_sum: f64 = weights.iter().map(|w| w.max(0.0)).sum();
                if w_sum <= 0.0 || !w_sum.is_finite() {
                    0.0
                } else {
                    values.iter().zip(weights.iter()).map(|(&v, &w)| v * w.max(0.0)).sum::<f64>() / w_sum
                }
            } else {
                0.0
            }
        }
    }
}

/// Evaluates the cumulative distribution function `F(x)` for a marginal [`Distribution`].
pub fn cdf(dist: &Distribution, x: f64) -> f64 {
    match dist {
        Distribution::Normal { mean, std } => norm_cdf((x - mean) / std),
        Distribution::TruncatedNormal { mean, std, lo, hi } => {
            if x <= *lo {
                return 0.0;
            }
            if x >= *hi {
                return 1.0;
            }
            if *std <= 0.0 || *lo >= *hi {
                return 0.5;
            }
            let mut a = (*lo - mean) / std;
            let mut b = (*hi - mean) / std;
            let mut z = (x - mean) / std;
            if a.is_infinite() && a < 0.0 && b.is_infinite() && b > 0.0 {
                return norm_cdf(z);
            }
            let reflect = (b.is_infinite() && b > 0.0) || (!a.is_infinite() && !b.is_infinite() && a + b > 0.0);
            if reflect {
                std::mem::swap(&mut a, &mut b);
                a = -a;
                b = -b;
                z = -z;
            }
            let val = if b <= 0.0 {
                let la = if a.is_infinite() { f64::NEG_INFINITY } else { log_norm_cdf(a) };
                let lb = log_norm_cdf(b);
                if !a.is_infinite() && la >= lb {
                    ((z - a) / (b - a)).clamp(0.0, 1.0)
                } else {
                    let lz = log_norm_cdf(z);
                    let log_num = lz + log1mexp(la - lz);
                    let log_den = lb + log1mexp(la - lb);
                    (log_num - log_den).exp().clamp(0.0, 1.0)
                }
            } else {
                let pa = if a.is_infinite() { 0.0 } else { norm_cdf(a) };
                let pb = norm_cdf(b);
                let denom = pb - pa;
                if denom <= 1e-15 {
                    ((z - a) / (b - a)).clamp(0.0, 1.0)
                } else {
                    ((norm_cdf(z) - pa) / denom).clamp(0.0, 1.0)
                }
            };
            if reflect { (1.0 - val).clamp(0.0, 1.0) } else { val }
        }
        Distribution::LogNormal { mu_ln, sigma_ln } => {
            if x <= 0.0 {
                0.0
            } else {
                norm_cdf((x.ln() - mu_ln) / sigma_ln)
            }
        }
        Distribution::Uniform { lo, hi } => ((x - lo) / (hi - lo)).clamp(0.0, 1.0),
        Distribution::Triangular { lo, mode, hi } => {
            if x <= *lo {
                0.0
            } else if x >= *hi {
                1.0
            } else if x <= *mode {
                let denom = (*hi - *lo) * (*mode - *lo);
                if denom <= 0.0 { 0.0 } else { ((x - *lo).powi(2) / denom).clamp(0.0, 1.0) }
            } else {
                let denom = (*hi - *lo) * (*hi - *mode);
                if denom <= 0.0 { 1.0 } else { (1.0 - (*hi - x).powi(2) / denom).clamp(0.0, 1.0) }
            }
        }
        Distribution::Weibull { shape, scale } => {
            if x <= 0.0 {
                0.0
            } else {
                -(-(x / scale).powf(*shape)).exp_m1()
            }
        }
        Distribution::Beta { alpha, beta, lo, hi } => {
            let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
            beta_inc(*alpha, *beta, t)
        }
        Distribution::Empirical { values, weights } => {
            let Ok((xs, cum)) = prepare_empirical(values, weights) else {
                return 0.0;
            };
            let idx = xs.partition_point(|&v| v <= x);
            if idx == 0 { 0.0 } else { cum[idx - 1] }
        }
    }
}

/// Evaluates the quantile function `F^{-1}(p)` for a marginal [`Distribution`].
pub fn inv_cdf(dist: &Distribution, p: f64) -> f64 {
    let p_clamp = p.clamp(1e-15, 1.0 - 1e-15);
    match dist {
        Distribution::Normal { mean, std } => mean + std * norm_inv_cdf(p_clamp),
        Distribution::TruncatedNormal { mean, std, lo, hi } => {
            if *std <= 0.0 || *lo >= *hi {
                return if lo.is_finite() && hi.is_finite() {
                    (*lo + p_clamp * (*hi - *lo)).clamp(*lo, *hi)
                } else {
                    *mean
                };
            }
            if p <= 0.0 && lo.is_finite() {
                return *lo;
            }
            if p >= 1.0 && hi.is_finite() {
                return *hi;
            }
            let p_tn = p.clamp(1e-300, 1.0 - 0.5 * f64::EPSILON);
            let mut a = (*lo - mean) / std;
            let mut b = (*hi - mean) / std;
            if a.is_infinite() && a < 0.0 && b.is_infinite() && b > 0.0 {
                return mean + std * norm_inv_cdf(p_tn);
            }
            let reflect = (b.is_infinite() && b > 0.0) || (!a.is_infinite() && !b.is_infinite() && a + b > 0.0);
            let (p_eff, log_p_eff, log_1mp_eff) = if reflect {
                std::mem::swap(&mut a, &mut b);
                a = -a;
                b = -b;
                let lp = if p_tn < 0.5 { (-p_tn).ln_1p() } else { (1.0 - p_tn).max(1e-300).ln() };
                ((1.0 - p_tn).clamp(1e-300, 1.0 - 0.5 * f64::EPSILON), lp, p_tn.ln())
            } else {
                let l1mp = if p_tn < 0.5 { (-p_tn).ln_1p() } else { (1.0 - p_tn).max(1e-300).ln() };
                (p_tn, p_tn.ln(), l1mp)
            };
            let z = if b <= 0.0 {
                let la = if a.is_infinite() { f64::NEG_INFINITY } else { log_norm_cdf(a) };
                let lb = log_norm_cdf(b);
                if !a.is_infinite() && la >= lb {
                    a + p_eff * (b - a)
                } else {
                    let log_z = lb + log1mexp(la - lb);
                    let log_phi_z = if log_1mp_eff < -LN_2 {
                        let d = (log_1mp_eff + log_z - lb).min(0.0);
                        (lb + log1mexp(d)).max(la)
                    } else {
                        log_sum_exp(la, log_p_eff + log_z).min(lb)
                    };
                    inv_log_norm_cdf(log_phi_z).clamp(a, b)
                }
            } else {
                let pa = if a.is_infinite() { 0.0 } else { norm_cdf(a) };
                let pb = norm_cdf(b);
                let denom = pb - pa;
                if denom <= 1e-15 {
                    a + p_eff * (b - a)
                } else if p_eff <= 0.5 {
                    let u = pa + p_eff * denom;
                    let z_raw = if u >= 1e-15 {
                        norm_inv_cdf(u)
                    } else {
                        let la = if a.is_infinite() { f64::NEG_INFINITY } else { log_norm_cdf(a) };
                        inv_log_norm_cdf(log_sum_exp(la, log_p_eff + denom.ln()))
                    };
                    z_raw.clamp(a, b)
                } else {
                    let q_b = norm_cdf(-b);
                    let one_minus_u = q_b + (1.0 - p_eff) * denom;
                    let z_raw = if one_minus_u >= 1e-15 {
                        -norm_inv_cdf(one_minus_u)
                    } else {
                        let lqb = log_norm_cdf(-b);
                        -inv_log_norm_cdf(log_sum_exp(lqb, log_1mp_eff + denom.ln()))
                    };
                    z_raw.clamp(a, b)
                }
            };
            let z_final = if reflect { -z } else { z };
            (mean + std * z_final).clamp(*lo, *hi)
        }
        Distribution::LogNormal { mu_ln, sigma_ln } => (mu_ln + sigma_ln * norm_inv_cdf(p_clamp)).exp(),
        Distribution::Uniform { lo, hi } => lo + p.clamp(0.0, 1.0) * (hi - lo),
        Distribution::Triangular { lo, mode, hi } => {
            let p0 = p.clamp(0.0, 1.0);
            let c = (mode - lo) / (hi - lo);
            if p0 <= c {
                lo + (p0 * (hi - lo) * (mode - lo)).max(0.0).sqrt()
            } else {
                hi - ((1.0 - p0) * (hi - lo) * (hi - mode)).max(0.0).sqrt()
            }
        }
        Distribution::Weibull { shape, scale } => {
            let neg_ln = -(-p_clamp).ln_1p();
            scale * neg_ln.powf(1.0 / shape)
        }
        Distribution::Beta { alpha, beta, lo, hi } => {
            let t = inv_beta_inc(*alpha, *beta, p_clamp);
            lo + (hi - lo) * t
        }
        Distribution::Empirical { values, weights } => {
            let Ok((xs, cum)) = prepare_empirical(values, weights) else {
                return 0.0;
            };
            let idx = cum.partition_point(|&c| c < p.clamp(0.0, 1.0));
            xs[idx.min(xs.len() - 1)]
        }
    }
}

/// Draws a single independent random sample from `dist`.
pub fn sample_marginal(dist: &Distribution, rng: &mut impl Rng) -> f64 {
    let u: f64 = rng.random();
    inv_cdf(dist, u)
}

/// Precomputed empirical tables alongside marginal distributions for fast repeated `inv_cdf`/`cdf`.
#[derive(Clone, Debug)]
pub(crate) enum PreparedMarginal {
    Direct(Distribution),
    Empirical { xs: Vec<f64>, cum: Vec<f64> },
}

impl PreparedMarginal {
    pub(crate) fn from_dist(dist: &Distribution) -> Result<Self, String> {
        match dist {
            Distribution::Normal { mean, std } => {
                if !mean.is_finite() || !std.is_finite() || *std <= 0.0 {
                    return Err(format!("Normal requires finite mean and std > 0 (got mean={mean}, std={std})"));
                }
                Ok(Self::Direct(dist.clone()))
            }
            Distribution::TruncatedNormal { mean, std, lo, hi } => {
                if !mean.is_finite() || !std.is_finite() || *std <= 0.0 || !lo.is_finite() || !hi.is_finite() || lo >= hi
                {
                    return Err(format!(
                        "TruncatedNormal requires finite mean, std > 0, and finite lo < hi (got mean={mean}, std={std}, lo={lo}, hi={hi})"
                    ));
                }
                Ok(Self::Direct(dist.clone()))
            }
            Distribution::LogNormal { mu_ln, sigma_ln } => {
                if !mu_ln.is_finite() || !sigma_ln.is_finite() || *sigma_ln <= 0.0 {
                    return Err(format!(
                        "LogNormal requires finite mu_ln and sigma_ln > 0 (got mu_ln={mu_ln}, sigma_ln={sigma_ln})"
                    ));
                }
                Ok(Self::Direct(dist.clone()))
            }
            Distribution::Uniform { lo, hi } => {
                if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                    return Err(format!("Uniform requires finite lo < hi (got lo={lo}, hi={hi})"));
                }
                Ok(Self::Direct(dist.clone()))
            }
            Distribution::Triangular { lo, mode, hi } => {
                if !lo.is_finite() || !mode.is_finite() || !hi.is_finite() || lo >= hi || mode < lo || mode > hi {
                    return Err(format!(
                        "Triangular requires finite lo < hi and lo <= mode <= hi (got lo={lo}, mode={mode}, hi={hi})"
                    ));
                }
                Ok(Self::Direct(dist.clone()))
            }
            Distribution::Weibull { shape, scale } => {
                if !shape.is_finite() || !scale.is_finite() || *shape <= 0.0 || *scale <= 0.0 {
                    return Err(format!(
                        "Weibull requires finite shape > 0 and scale > 0 (got shape={shape}, scale={scale})"
                    ));
                }
                Ok(Self::Direct(dist.clone()))
            }
            Distribution::Beta { alpha, beta, lo, hi } => {
                if !alpha.is_finite()
                    || !beta.is_finite()
                    || !lo.is_finite()
                    || !hi.is_finite()
                    || *alpha <= 0.0
                    || *beta <= 0.0
                    || lo >= hi
                {
                    return Err(format!(
                        "Beta requires finite alpha > 0, beta > 0, and lo < hi (got alpha={alpha}, beta={beta}, lo={lo}, hi={hi})"
                    ));
                }
                Ok(Self::Direct(dist.clone()))
            }
            Distribution::Empirical { values, weights } => {
                let (xs, cum) = prepare_empirical(values, weights)?;
                Ok(Self::Empirical { xs, cum })
            }
        }
    }

    #[allow(dead_code)]
    pub(crate) fn cdf(&self, x: f64) -> f64 {
        match self {
            Self::Direct(d) => cdf(d, x),
            Self::Empirical { xs, cum } => {
                let idx = xs.partition_point(|&v| v <= x);
                if idx == 0 { 0.0 } else { cum[idx - 1] }
            }
        }
    }

    /// Evaluates continuous CDF for parametric distributions or mid-step probability
    /// `0.5 * (prev + cum[i])` strictly in `(0, 1)` for empirical atoms (preventing extreme
    /// normal-score mapping `F = 1` on the largest empirical atom).
    pub(crate) fn cdf_midstep(&self, x: f64) -> f64 {
        match self {
            Self::Direct(d) => cdf(d, x),
            Self::Empirical { xs, cum } => {
                let idx = xs.partition_point(|&v| v <= x);
                let i = idx.saturating_sub(1).min(xs.len() - 1);
                let prev = if i == 0 { 0.0 } else { cum[i - 1] };
                (0.5 * (prev + cum[i])).clamp(1e-15, 1.0 - 1e-15)
            }
        }
    }

    pub(crate) fn inv_cdf(&self, p: f64) -> f64 {
        match self {
            Self::Direct(d) => inv_cdf(d, p),
            Self::Empirical { xs, cum } => {
                let idx = cum.partition_point(|&c| c < p.clamp(0.0, 1.0));
                xs[idx.min(xs.len() - 1)]
            }
        }
    }
}

/// Returns cached 20-point probabilists' Gauss–Hermite nodes and weights `(z_k, w_k)`
/// for `E[f(Z)] ≈ sum_k w_k f(z_k)`, `Z ~ N(0, 1)`, via Golub–Welsch eigendecomposition.
fn gauss_hermite_20() -> &'static (Vec<f64>, Vec<f64>) {
    static GH20: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();
    GH20.get_or_init(|| {
        const M: usize = 20;
        let mut jacobi = Mat::<f64>::zeros(M, M);
        for k in 0..(M - 1) {
            let off = ((k + 1) as f64).sqrt();
            jacobi[(k, k + 1)] = off;
            jacobi[(k + 1, k)] = off;
        }
        let evd = jacobi.self_adjoint_eigen(Side::Lower).expect("20x20 Hermite Jacobi eigendecomposition");
        let evals = evd.S().column_vector();
        let u = evd.U();
        let mut nodes = Vec::with_capacity(M);
        let mut weights = Vec::with_capacity(M);
        for k in 0..M {
            nodes.push(evals[k]);
            weights.push(u[(0, k)] * u[(0, k)]);
        }
        (nodes, weights)
    })
}

fn brent_root(mut f: impl FnMut(f64) -> f64, lo: f64, hi: f64, flo: f64, fhi: f64) -> f64 {
    if flo.abs() < 1e-12 {
        return lo;
    }
    if fhi.abs() < 1e-12 {
        return hi;
    }
    let (mut a, mut fa) = (lo, flo);
    let (mut b, mut fb) = (hi, fhi);
    let (mut c, mut fc) = (a, fa);
    if fb.abs() > fc.abs() {
        std::mem::swap(&mut b, &mut c);
        std::mem::swap(&mut fb, &mut fc);
        a = c;
        fa = fc;
    }
    let mut d = b - a;
    let mut e = d;
    for _ in 0..80 {
        if fb.abs() < 1e-12 {
            return b;
        }
        if fb.abs() > fc.abs() {
            a = b;
            fa = fb;
            b = c;
            fb = fc;
            c = a;
            fc = fa;
        }
        let tol_act = 2.0 * f64::EPSILON * b.abs() + 1e-10;
        let m = 0.5 * (c - b);
        if m.abs() <= tol_act || fb == 0.0 {
            return b;
        }
        if e.abs() >= tol_act && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (mut p, mut q) = if (a - c).abs() < 1e-15 {
                (2.0 * m * s, 1.0 - s)
            } else {
                let q_val = fa / fc;
                let r_val = fb / fc;
                (
                    s * (2.0 * m * q_val * (q_val - r_val) - (b - a) * (r_val - 1.0)),
                    (q_val - 1.0) * (r_val - 1.0) * (s - 1.0),
                )
            };
            if p > 0.0 {
                q = -q;
            } else {
                p = -p;
            }
            let s_tmp = e;
            e = d;
            if 2.0 * p < 3.0 * m * q - (tol_act * q).abs() && 2.0 * p < (s_tmp * q).abs() {
                d = p / q;
            } else {
                d = m;
                e = m;
            }
        } else {
            d = m;
            e = m;
        }
        a = b;
        fa = fb;
        b += if d.abs() > tol_act {
            d
        } else if m > 0.0 {
            tol_act
        } else {
            -tol_act
        };
        fb = f(b);
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
            d = b - c;
            e = d;
        }
    }
    b
}

/// Gaussian / Nataf Copula connecting arbitrary marginal distributions via a correlated
/// standard-normal latent vector `Z_c = L * Z` where `R = L * L^T`.
///
/// * [`GaussianCopula::new`] treats `spec.pairs` directly as the latent normal-score correlation
///   matrix `R_ij` (equal to Pearson `r_ij` for Normal marginals, and giving Spearman rank
///   correlation `rho_S = (6 / pi) * arcsin(R_ij / 2)` for continuous marginals).
/// * [`GaussianCopula::new_nataf`] treats `spec.pairs` as physical Pearson correlations `rho_ij`
///   and solves the Nataf (1962) integral equation to obtain `R_ij`.
#[derive(Clone, Debug)]
pub struct GaussianCopula {
    pub var_names: Vec<String>,
    marginals: Vec<PreparedMarginal>,
    pub corr_matrix: Mat<f64>,
    l_chol: Mat<f64>,
}

impl GaussianCopula {
    fn validate_inputs(
        vars: &[UncertainVar],
        spec: &CorrelationSpec,
    ) -> Result<(Vec<String>, Vec<PreparedMarginal>, Vec<(usize, usize, f64)>), String> {
        let d = vars.len();
        if d == 0 {
            return Err("GaussianCopula requires at least one uncertain variable".into());
        }
        let mut name_to_idx = HashMap::with_capacity(d);
        let mut marginals = Vec::with_capacity(d);
        let mut var_names = Vec::with_capacity(d);
        for (i, v) in vars.iter().enumerate() {
            let name = v.param.trim().to_string();
            if name.is_empty() {
                return Err(format!("uncertain variable #{} has an empty parameter name", i + 1));
            }
            if name_to_idx.insert(name.clone(), i).is_some() {
                return Err(format!("duplicate uncertain variable '{name}'"));
            }
            var_names.push(name);
            marginals.push(PreparedMarginal::from_dist(&v.dist)?);
        }

        let mut pairs = Vec::with_capacity(spec.pairs.len());
        for (a, b, rho) in &spec.pairs {
            let ia = *name_to_idx
                .get(a.trim())
                .ok_or_else(|| format!("correlation references unknown variable '{}'", a.trim()))?;
            let ib = *name_to_idx
                .get(b.trim())
                .ok_or_else(|| format!("correlation references unknown variable '{}'", b.trim()))?;
            if ia == ib {
                return Err(format!("self-correlation specified for '{}'", a.trim()));
            }
            if !rho.is_finite() || rho.abs() > 1.0 {
                return Err(format!("correlation ({}, {}) = {rho} must satisfy |rho| <= 1", a.trim(), b.trim()));
            }
            pairs.push((ia, ib, *rho));
        }
        Ok((var_names, marginals, pairs))
    }

    fn build_from_corr(
        var_names: Vec<String>,
        marginals: Vec<PreparedMarginal>,
        mut corr: Mat<f64>,
    ) -> Result<(Self, Option<String>), String> {
        let d = var_names.len();
        let mut warning = None;
        let llt_res: Result<Llt<f64>, _> = corr.llt(Side::Lower);
        let l_chol = match llt_res {
            Ok(llt) => {
                let l_ref = llt.L();
                Mat::<f64>::from_fn(d, d, |i, j| if i >= j { l_ref[(i, j)] } else { 0.0 })
            }
            Err(_) => {
                // Repair non-PSD correlation matrix via eigendecomposition clipping + unit-diagonal scaling
                let evd = corr
                    .self_adjoint_eigen(Side::Lower)
                    .map_err(|_| "correlation matrix eigendecomposition failed".to_string())?;
                let evals = evd.S().column_vector();
                let u = evd.U();
                let mut min_eig = f64::INFINITY;
                let clipped: Vec<f64> = (0..d)
                    .map(|i| {
                        let lam = evals[i];
                        min_eig = min_eig.min(lam);
                        lam.max(1e-8)
                    })
                    .collect();
                let mut repaired = Mat::<f64>::zeros(d, d);
                for i in 0..d {
                    for j in 0..=i {
                        let mut acc = 0.0;
                        for k in 0..d {
                            acc += u[(i, k)] * clipped[k] * u[(j, k)];
                        }
                        repaired[(i, j)] = acc;
                        repaired[(j, i)] = acc;
                    }
                }
                let diag_sqrt: Vec<f64> = (0..d).map(|i| repaired[(i, i)].max(1e-12).sqrt()).collect();
                for i in 0..d {
                    for j in 0..d {
                        repaired[(i, j)] /= diag_sqrt[i] * diag_sqrt[j];
                    }
                    repaired[(i, i)] = 1.0;
                }
                corr = repaired;
                let llt = corr
                    .llt(Side::Lower)
                    .map_err(|_| "repaired correlation matrix Cholesky factorization failed".to_string())?;
                warning = Some(format!(
                    "correlation matrix was not positive definite (min eigenvalue = {min_eig:.3e}); repaired via eigenvalue clipping and diagonal renormalization"
                ));
                let l_ref = llt.L();
                Mat::<f64>::from_fn(d, d, |i, j| if i >= j { l_ref[(i, j)] } else { 0.0 })
            }
        };

        Ok((Self { var_names, marginals, corr_matrix: corr, l_chol }, warning))
    }

    /// Constructs a Gaussian Copula treating `spec.pairs` directly as normal-score (latent
    /// standard-normal) correlations `R_ij`, repairing any non-PSD matrix via eigenvalue clipping
    /// (`>= 1e-8`) and diagonal renormalization.
    pub fn new(vars: &[UncertainVar], spec: &CorrelationSpec) -> Result<(Self, Option<String>), String> {
        let (var_names, marginals, pairs) = Self::validate_inputs(vars, spec)?;
        let d = var_names.len();
        let mut corr = Mat::<f64>::from_fn(d, d, |i, j| if i == j { 1.0 } else { 0.0 });
        for (ia, ib, rho) in pairs {
            corr[(ia, ib)] = rho;
            corr[(ib, ia)] = rho;
        }
        Self::build_from_corr(var_names, marginals, corr)
    }

    /// Constructs a Nataf-transformed Gaussian Copula treating `spec.pairs` as physical Pearson
    /// correlations `rho_ij`. Uses exact closed forms for Normal/Uniform pairs and 20-point
    /// Gauss–Hermite quadrature with Brent root-finding for general marginals, clamping infeasible
    /// pairs to their marginal Fréchet–Hoeffding bounds (emitting a warning) and repairing any
    /// resulting non-PSD latent correlation matrix.
    pub fn new_nataf(vars: &[UncertainVar], spec: &CorrelationSpec) -> Result<(Self, Option<String>), String> {
        let (var_names, marginals, pairs) = Self::validate_inputs(vars, spec)?;
        let d = var_names.len();
        let mut corr = Mat::<f64>::from_fn(d, d, |i, j| if i == j { 1.0 } else { 0.0 });
        let mut notes: Vec<String> = Vec::new();
        let (gh_nodes, gh_weights) = gauss_hermite_20();

        let mut gh_cache: Option<Vec<(Vec<f64>, f64, f64)>> = None;
        let ensure_gh_cache = |cache: &mut Option<Vec<(Vec<f64>, f64, f64)>>| {
            cache.get_or_insert_with(|| {
                marginals
                    .iter()
                    .map(|m| {
                        let vals: Vec<f64> = gh_nodes.iter().map(|&z| m.inv_cdf(norm_cdf(z))).collect();
                        let mu: f64 = gh_weights.iter().zip(&vals).map(|(w, v)| w * v).sum();
                        let var: f64 = gh_weights.iter().zip(&vals).map(|(w, v)| w * (v - mu) * (v - mu)).sum();
                        let std = var.max(0.0).sqrt();
                        let std_vals: Vec<f64> = if std > 1e-15 {
                            vals.iter().map(|&v| (v - mu) / std).collect()
                        } else {
                            vec![0.0; vals.len()]
                        };
                        (std_vals, mu, std)
                    })
                    .collect()
            });
        };

        for (ia, ib, rho) in pairs {
            let r_latent = if rho.abs() < 1e-15 {
                0.0
            } else {
                match (&vars[ia].dist, &vars[ib].dist) {
                    (Distribution::Normal { .. }, Distribution::Normal { .. }) => rho,
                    (Distribution::Uniform { .. }, Distribution::Uniform { .. }) => 2.0 * (PI * rho / 6.0).sin(),
                    (Distribution::Normal { .. }, Distribution::Uniform { .. })
                    | (Distribution::Uniform { .. }, Distribution::Normal { .. }) => {
                        let max_rho = (3.0 / PI).sqrt();
                        if rho.abs() > max_rho + 1e-12 {
                            notes.push(format!(
                                "Nataf correlation ({}, {}) = {rho:.4} clamped to Normal-Uniform feasible bound [{:.4}, {:.4}]",
                                var_names[ia], var_names[ib], -max_rho, max_rho
                            ));
                        }
                        (rho * (PI / 3.0).sqrt()).clamp(-1.0, 1.0)
                    }
                    _ => {
                        ensure_gh_cache(&mut gh_cache);
                        let cache_ref = gh_cache.as_ref().unwrap();
                        let (ref ui, _, si) = cache_ref[ia];
                        let (_, muj, sj) = cache_ref[ib];
                        if si <= 1e-15 || sj <= 1e-15 {
                            notes.push(format!(
                                "Nataf correlation ({}, {}) = {rho:.4} ignored because marginal variance is zero",
                                var_names[ia], var_names[ib]
                            ));
                            0.0
                        } else {
                            let eval_corr = |r: f64| -> f64 {
                                let r_c = r.clamp(-1.0, 1.0);
                                let s = (1.0 - r_c * r_c).max(0.0).sqrt();
                                if s <= 1e-14 {
                                    let sign = if r_c >= 0.0 { 1.0 } else { -1.0 };
                                    return gh_weights
                                        .iter()
                                        .enumerate()
                                        .map(|(k, &wk)| {
                                            let z2 = sign * gh_nodes[k];
                                            let x2 = marginals[ib].inv_cdf(norm_cdf(z2));
                                            wk * ui[k] * ((x2 - muj) / sj)
                                        })
                                        .sum();
                                }
                                let mut acc = 0.0;
                                for (k, &wk) in gh_weights.iter().enumerate() {
                                    let zk = gh_nodes[k];
                                    let mut inner = 0.0;
                                    for (l, &wl) in gh_weights.iter().enumerate() {
                                        let z2 = r_c * zk + s * gh_nodes[l];
                                        let x2 = marginals[ib].inv_cdf(norm_cdf(z2));
                                        inner += wl * ((x2 - muj) / sj);
                                    }
                                    acc += wk * ui[k] * inner;
                                }
                                acc
                            };

                            let rho_max = eval_corr(1.0);
                            let rho_min = eval_corr(-1.0);
                            if rho >= rho_max {
                                if rho > rho_max + 1e-6 {
                                    notes.push(format!(
                                        "Nataf correlation ({}, {}) = {rho:.4} clamped to feasible upper bound {rho_max:.4}",
                                        var_names[ia], var_names[ib]
                                    ));
                                }
                                1.0
                            } else if rho <= rho_min {
                                if rho < rho_min - 1e-6 {
                                    notes.push(format!(
                                        "Nataf correlation ({}, {}) = {rho:.4} clamped to feasible lower bound {rho_min:.4}",
                                        var_names[ia], var_names[ib]
                                    ));
                                }
                                -1.0
                            } else if rho > 0.0 {
                                brent_root(|r| eval_corr(r) - rho, 0.0, 1.0, -rho, rho_max - rho)
                            } else {
                                brent_root(|r| eval_corr(r) - rho, -1.0, 0.0, rho_min - rho, -rho)
                            }
                        }
                    }
                }
            };
            corr[(ia, ib)] = r_latent;
            corr[(ib, ia)] = r_latent;
        }

        let (cop, psd_warn) = Self::build_from_corr(var_names, marginals, corr)?;
        if let Some(w) = psd_warn {
            notes.push(w);
        }
        let warning = if notes.is_empty() { None } else { Some(notes.join("; ")) };
        Ok((cop, warning))
    }

    pub fn dim(&self) -> usize {
        self.var_names.len()
    }

    pub fn l_factor(&self) -> &Mat<f64> {
        &self.l_chol
    }

    /// Maps an independent uniform vector `u in [0, 1]^d` through the Gaussian Copula into
    /// correlated physical uncertain parameter values.
    pub fn to_physical_from_unit(&self, u: &[f64]) -> Vec<f64> {
        let d = self.dim();
        let mut z = Vec::with_capacity(d);
        for j in 0..d {
            z.push(norm_inv_cdf(u.get(j).copied().unwrap_or(0.5)));
        }
        let mut out = Vec::with_capacity(d);
        for i in 0..d {
            let mut zc = 0.0;
            for j in 0..=i {
                zc += self.l_chol[(i, j)] * z[j];
            }
            let uc = norm_cdf(zc);
            out.push(self.marginals[i].inv_cdf(uc));
        }
        out
    }

    /// Maps a physical parameter vector `x` back to independent standard normals `Z` via `L^{-1} Phi^{-1}(F(x))`.
    pub fn to_std_normal_from_physical(&self, x: &[f64]) -> Vec<f64> {
        let d = self.dim();
        let mut zc = vec![0.0; d];
        for i in 0..d {
            let u = self.marginals[i].cdf_midstep(x.get(i).copied().unwrap_or(0.0));
            zc[i] = norm_inv_cdf(u);
        }
        // Forward substitution L * z = zc
        let mut z = vec![0.0; d];
        for i in 0..d {
            let mut sum = zc[i];
            for j in 0..i {
                sum -= self.l_chol[(i, j)] * z[j];
            }
            z[i] = sum / self.l_chol[(i, i)].max(1e-12);
        }
        z
    }
}

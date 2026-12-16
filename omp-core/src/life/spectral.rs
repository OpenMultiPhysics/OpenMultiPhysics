//! Frequency-domain fatigue of random vibration: Welch PSD estimate of a result channel, spectral
//! moments, Dirlik's rainflow-range density, the narrow-band (Rayleigh) and Tovo-Benasciutti
//! approximations, and Steinberg's three-band technique for PCB / electronics random vibration.
//!
//! # Equations
//! One-sided PSD $G(f)$ [unit²/Hz] of a zero-mean Gaussian stress; spectral moments
//! $m_n = \int f^n G(f)\, df$ (f in Hz); $\sigma = \sqrt{m_0}$; zero-upcrossing rate
//! $E[0] = \sqrt{m_2/m_0}$ and peak rate $E[P] = \sqrt{m_4/m_2}$ [1/s]; irregularity factors
//! $\alpha_i = m_i / \sqrt{m_0 m_{2i}}$. With the S-N law of stress ranges $N S^k = K$
//! ([`crate::life::sn::SnCurve::k_exp`], [`crate::life::sn::SnCurve::k_const`]) the expected damage
//! in time $T$ is $D = E[0]\, T\, E[S^k] / K$ for Bendat's narrow-band approximation and
//! $D = E[P]\, T\, E[S^k] / K$ for Dirlik's wide-band range density.
//!
//! * Narrow band (Bendat 1964): ranges $S = 2A$ with Rayleigh amplitudes at the zero-upcrossing
//!   rate $E[0] = \sqrt{m_2/m_0}$, $E[S^k] = (2\sqrt{2 m_0})^k\, \Gamma(1 + k/2)$,
//!   $D_{NB} = E[0]\, T\, E[S^k] / K$.
//! * Dirlik (1985): $E[S^k] = (2\sqrt{m_0})^k \left[D_1 Q^k \Gamma(1+k) + (\sqrt2)^k \Gamma(1+k/2)(D_2 |R|^k + D_3)\right]$ with
//!   $x_m = (m_1/m_0)\sqrt{m_2/m_4}$, $\gamma = m_2/\sqrt{m_0 m_4}$, $D_1 = 2(x_m - \gamma^2)/(1+\gamma^2)$,
//!   $R = (\gamma - x_m - D_1^2)/(1 - \gamma - D_1 + D_1^2)$, $D_2 = (1 - \gamma - D_1 + D_1^2)/(1 - R)$, $D_3 = 1 - D_1 - D_2$,
//!   $Q = 1.25(\gamma - D_3 - D_2 R)/D_1$. This is the mean of $S^k$ under the density
//!   $p(S) = \frac{1}{2\sqrt{m_0}}\left[\frac{D_1}{Q} e^{-Z/Q} + \frac{D_2 Z}{R^2} e^{-Z^2/2R^2} + D_3 Z e^{-Z^2/2}\right]$, $Z = S/(2\sqrt{m_0})$.
//! * Tovo-Benasciutti: $D_{TB} = [b + (1-b)\alpha_2^{k-1}]\, D_{NB}$, weighting Bendat's narrow-band
//!   damage $D_{NB}$ (at the zero-upcrossing rate $E[0]$) with
//!   $b = \frac{(\alpha_1 - \alpha_2)\left[1.112(1 + \alpha_1\alpha_2 - (\alpha_1+\alpha_2)) e^{2.11\alpha_2} + (\alpha_1 - \alpha_2)\right]}{(\alpha_2 - 1)^2}$.
//!   (For flat band-limited white noise 20..2000 Hz at $\alpha_2 = 0.749$, $D_{TB}/D_{NB} = 0.812 / 0.707$
//!   and $D_{DK}/D_{NB} = 0.808 / 0.752$ for $k = 3 / 5$.)
//! * Steinberg three-band: the response is Gaussian, so $1\sigma$, $2\sigma$ and $3\sigma$ levels act
//!   during 68.3 %, 27.1 % and 4.33 % of the time. With the natural frequency $f_n$ and
//!   $N_j = N_{ref} (Z_{allow} / (j \sigma_Z))^b$ ($b$ = 6.4 for electronics, $N_{ref} = 2\cdot10^7$ at the allowable
//!   amplitude) the damage is $D = f_n T \sum_j p_j / N_j$. The allowable amplitude of a board-mounted
//!   component is $Z_{allow} = 0.00022\, B / (C h r \sqrt{L})$ (inches).

use num_complex::Complex64 as C;
use std::f64::consts::PI;

/// Gamma function (Lanczos approximation, g = 7, n = 9; relative error below 1e-13 for x > 0).
pub fn gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const COEF: [f64; 9] = [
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
    if x < 0.5 {
        PI / ((PI * x).sin() * gamma(1.0 - x))
    } else {
        let x = x - 1.0;
        let mut a = COEF[0];
        let t = x + G + 0.5;
        for (i, c) in COEF.iter().enumerate().skip(1) {
            a += c / (x + i as f64);
        }
        (2.0 * PI).sqrt() * t.powf(x + 0.5) * (-t).exp() * a
    }
}

/// In-place radix-2 FFT (length a power of two).
fn fft(a: &mut [C]) {
    let n = a.len();
    if n <= 1 {
        return;
    }
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let w = C::from_polar(1.0, -2.0 * PI / len as f64);
        for s in (0..n).step_by(len) {
            let mut wk = C::new(1.0, 0.0);
            for k in 0..len / 2 {
                let u = a[s + k];
                let v = a[s + k + len / 2] * wk;
                a[s + k] = u + v;
                a[s + k + len / 2] = u - v;
                wk *= w;
            }
        }
        len <<= 1;
    }
}

/// One-sided power spectral density on a uniform frequency grid.
#[derive(Clone, Debug, Default)]
pub struct Psd {
    /// frequencies [Hz] (without 0)
    pub f: Vec<f64>,
    /// PSD [unit^2/Hz]
    pub g: Vec<f64>,
    /// bin width [Hz]
    pub df: f64,
}

/// Largest power of two not above `n` (at least 1).
fn prev_pow2(n: usize) -> usize {
    if n < 2 { 1 } else { 1usize << (usize::BITS - 1 - n.leading_zeros()) }
}

/// Welch estimate (Hann window, 50 % overlap, segment mean removed) of the uniformly sampled signal
/// `x` (sample time `dt`) in about `nseg` segments (`nseg = 0`: 8). The integral of the PSD equals
/// the variance of the signal (window energy normalized).
pub fn welch_psd(x: &[f64], dt: f64, nseg: usize) -> Result<Psd, String> {
    let n = x.len();
    if n < 32 || !(dt > 0.0) {
        return Err("a PSD needs at least 32 uniformly sampled values".into());
    }
    let nseg = if nseg == 0 { 8 } else { nseg };
    let l = prev_pow2((2 * n) / (nseg + 1)).clamp(16, prev_pow2(n));
    let w: Vec<f64> = (0..l).map(|j| 0.5 * (1.0 - (2.0 * PI * j as f64 / l as f64).cos())).collect();
    let sw2: f64 = w.iter().map(|v| v * v).sum();
    let mut acc = vec![0.0; l / 2 + 1];
    let mut count = 0usize;
    let mut start = 0;
    while start + l <= n {
        let seg = &x[start..start + l];
        let mean = seg.iter().sum::<f64>() / l as f64;
        let mut buf: Vec<C> = seg.iter().zip(&w).map(|(v, w)| C::new((v - mean) * w, 0.0)).collect();
        fft(&mut buf);
        for (k, a) in acc.iter_mut().enumerate() {
            *a += buf[k].norm_sqr();
        }
        count += 1;
        start += l / 2;
    }
    if count == 0 {
        return Err("signal shorter than one PSD segment".into());
    }
    let df = 1.0 / (l as f64 * dt);
    let scale = 2.0 * dt / (sw2 * count as f64);
    let f: Vec<f64> = (1..=l / 2).map(|k| k as f64 * df).collect();
    let g: Vec<f64> = (1..=l / 2).map(|k| acc[k] * scale).collect();
    Ok(Psd { f, g, df })
}

/// Spectral moments of a one-sided PSD.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moments {
    pub m0: f64,
    pub m1: f64,
    pub m2: f64,
    pub m4: f64,
}

/// Moments $m_n = \int f^n G df$ over the band `[f_lo, f_hi]` Hz (`f_hi <= 0`: no upper limit) of a PSD
/// given on the grid `f`, `g` (trapezoid rule).
pub fn psd_moments(f: &[f64], g: &[f64], f_lo: f64, f_hi: f64) -> Moments {
    let hi = if f_hi > 0.0 { f_hi } else { f64::INFINITY };
    let mut m = [0.0f64; 4];
    for i in 1..f.len().min(g.len()) {
        if f[i] < f_lo || f[i - 1] > hi {
            continue;
        }
        let df = f[i] - f[i - 1];
        for (j, p) in [0, 1, 2, 4].iter().enumerate() {
            let a = f[i - 1].powi(*p) * g[i - 1];
            let b = f[i].powi(*p) * g[i];
            m[j] += 0.5 * (a + b) * df;
        }
    }
    Moments { m0: m[0], m1: m[1], m2: m[2], m4: m[3] }
}

impl Moments {
    /// Rate of zero upcrossings E[0] [1/s].
    pub fn e0(&self) -> f64 {
        (self.m2 / self.m0).sqrt()
    }
    /// Rate of peaks E[P] [1/s].
    pub fn ep(&self) -> f64 {
        (self.m4 / self.m2).sqrt()
    }
    /// alpha_1 = m1 / sqrt(m0 m2).
    pub fn alpha1(&self) -> f64 {
        self.m1 / (self.m0 * self.m2).sqrt()
    }
    /// alpha_2 = m2 / sqrt(m0 m4) (irregularity factor, 1 = narrow band).
    pub fn alpha2(&self) -> f64 {
        self.m2 / (self.m0 * self.m4).sqrt()
    }
    /// Standard deviation sqrt(m0).
    pub fn sigma(&self) -> f64 {
        self.m0.sqrt()
    }
    fn valid(&self) -> bool {
        self.m0 > 0.0
            && self.m1 > 0.0
            && self.m2 > 0.0
            && self.m4 > 0.0
            && [self.m0, self.m1, self.m2, self.m4].iter().all(|v| v.is_finite())
    }
}

/// Dirlik coefficients.
#[derive(Clone, Copy, Debug)]
pub struct DirlikCoef {
    pub d1: f64,
    pub d2: f64,
    pub d3: f64,
    pub q: f64,
    pub r: f64,
}

/// Dirlik coefficients of the moments, or `None` when the formula degenerates (a perfectly narrow band).
pub fn dirlik_coef(m: &Moments) -> Option<DirlikCoef> {
    if !m.valid() {
        return None;
    }
    let xm = m.m1 / m.m0 * (m.m2 / m.m4).sqrt();
    let g = m.alpha2();
    let d1 = 2.0 * (xm - g * g) / (1.0 + g * g);
    let den = 1.0 - g - d1 + d1 * d1;
    if den.abs() < 1e-12 || d1 <= 1e-12 {
        return None;
    }
    let r = (g - xm - d1 * d1) / den;
    let d2 = den / (1.0 - r);
    let d3 = 1.0 - d1 - d2;
    let q = 1.25 * (g - d3 - d2 * r) / d1;
    if ![d1, d2, d3, q, r].iter().all(|v| v.is_finite()) || q <= 0.0 || r.abs() < 1e-12 {
        return None;
    }
    Some(DirlikCoef { d1, d2, d3, q, r })
}

/// Dirlik probability density of the normalized range $Z = S / (2\sqrt{m_0})$ times $2\sqrt{m_0}$
/// (a density in Z).
pub fn dirlik_pdf_z(c: &DirlikCoef, z: f64) -> f64 {
    c.d1 / c.q * (-z / c.q).exp()
        + c.d2 * z / (c.r * c.r) * (-z * z / (2.0 * c.r * c.r)).exp()
        + c.d3 * z * (-z * z / 2.0).exp()
}

/// $E[S^k]$ of the Dirlik range density.
pub fn dirlik_range_moment(m: &Moments, c: &DirlikCoef, k: f64) -> f64 {
    (2.0 * m.sigma()).powf(k)
        * (c.d1 * c.q.powf(k) * gamma(1.0 + k)
            + 2f64.sqrt().powf(k) * gamma(1.0 + 0.5 * k) * (c.d2 * c.r.abs().powf(k) + c.d3))
}

/// $E[S^k]$ of Rayleigh-distributed ranges (narrow band).
pub fn narrow_band_range_moment(m: &Moments, k: f64) -> f64 {
    (2.0 * (2.0 * m.m0).sqrt()).powf(k) * gamma(1.0 + 0.5 * k)
}

/// Narrow-band damage (Bendat 1964) in `t` seconds for $N S^k = K$: Rayleigh range distribution at the
/// mean zero-upcrossing rate $E[0^+] = \sqrt{m_2 / m_0}$, $D_{NB} = E[0^+]\, t\, E[S^k] / K$.
pub fn damage_narrow_band(m: &Moments, k: f64, kc: f64, t: f64) -> f64 {
    m.e0() * t * narrow_band_range_moment(m, k) / kc
}

/// Dirlik damage in `t` seconds; falls back to the narrow-band value when the coefficients degenerate.
pub fn damage_dirlik(m: &Moments, k: f64, kc: f64, t: f64) -> f64 {
    match dirlik_coef(m) {
        Some(c) => m.ep() * t * dirlik_range_moment(m, &c, k) / kc,
        None => damage_narrow_band(m, k, kc, t),
    }
}

/// Tovo-Benasciutti weight b.
pub fn tovo_benasciutti_b(m: &Moments) -> f64 {
    let (a1, a2) = (m.alpha1(), m.alpha2());
    let den = (a2 - 1.0) * (a2 - 1.0);
    if den < 1e-12 {
        return 1.0;
    }
    let num = (a1 - a2) * (1.112 * (1.0 + a1 * a2 - (a1 + a2)) * (2.11 * a2).exp() + (a1 - a2));
    (num / den).clamp(0.0, 1.0)
}

/// Tovo-Benasciutti damage in `t` seconds: Bendat's narrow-band damage (`damage_narrow_band`,
/// evaluated at the zero-upcrossing rate $E[0^+]$) times $b + (1 - b)\alpha_2^{k-1}$.
pub fn damage_tovo_benasciutti(m: &Moments, k: f64, kc: f64, t: f64) -> f64 {
    let b = tovo_benasciutti_b(m);
    (b + (1.0 - b) * m.alpha2().powf(k - 1.0)) * damage_narrow_band(m, k, kc, t)
}

/// Time fractions of the 1, 2 and 3 sigma levels (Steinberg).
pub const STEINBERG_FRACTIONS: [f64; 3] = [0.683, 0.271, 0.0433];

/// Steinberg three-band constants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Steinberg {
    /// amplitude that survives `n_ref` cycles when applied constantly [same unit as sigma]
    pub z_allow: f64,
    /// reference cycles (2e7)
    pub n_ref: f64,
    /// fatigue exponent of the solder / lead (6.4)
    pub b: f64,
}

impl Steinberg {
    /// Cycles to failure at a constant amplitude `z`.
    pub fn cycles(&self, z: f64) -> f64 {
        self.n_ref * (self.z_allow / z).powf(self.b)
    }
    /// Damage accumulation rate [1/s] at natural frequency `fn_hz` and 1 sigma response `sigma`.
    pub fn damage_rate(&self, fn_hz: f64, sigma: f64) -> f64 {
        fn_hz * (0..3).map(|j| STEINBERG_FRACTIONS[j] / self.cycles((j + 1) as f64 * sigma)).sum::<f64>()
    }
    /// Damage in `t` seconds.
    pub fn damage(&self, fn_hz: f64, sigma: f64, t: f64) -> f64 {
        self.damage_rate(fn_hz, sigma) * t
    }
}

/// Steinberg's allowable single-amplitude displacement [m] at the center of a PCB: $0.00022\,B / (C h r \sqrt{L})$
/// in inches. `b` board edge parallel to the component [m], `c` component constant (1 DIP, 1.26 axial
/// leaded, 2.25 BGA ...), `h` board thickness [m], `r` relative position factor (1 at the center), `l`
/// component length [m].
pub fn steinberg_z_allow(b: f64, c: f64, h: f64, r: f64, l: f64) -> f64 {
    const IN: f64 = 0.0254;
    0.00022 * (b / IN) / (c * (h / IN) * r * (l / IN).sqrt()) * IN
}

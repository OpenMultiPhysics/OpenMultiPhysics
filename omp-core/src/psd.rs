//! Modal and frequency-response random vibration (Power Spectral Density, PSD) analysis.
//!
//! Implements textbook stationary Gaussian random vibration in the frequency domain:
//! * **Input PSD interpolation** ([`PsdCurve`]) — piecewise power-law (log-log linear, standard
//!   dB/octave breakpoints per MIL-STD-810H / NASA-STD-7001B) and analytical band RMS integration.
//! * **Resonance-clustered adaptive frequency grid** ([`build_frequency_grid`]) — geometric
//!   baseline refined with two-zone Lorentzian tangent cores ($|f - f_r| \le 6\zeta_r f_r$) and
//!   geometric wings around each natural frequency so high-$Q$ resonant peaks are accurately
//!   resolved.
//! * **Modal / FRF response with cross-modal correlation** ([`modal_coord_frf`],
//!   [`eval_channel_psd_and_metrics`], [`cross_modal_cov_matrix`]) — includes full complex modal
//!   interference $H_i^*(f) H_j(f)$ for closely spaced modes (Complete Quadratic Combination,
//!   Der Kiureghian 1980; Bendat & Piersol 2010).
//! * **3D tensor von Mises RMS** ([`random_von_mises_psd_at`], [`random_von_mises_rms`]) — exact
//!   quadratic-form covariance trace $\sqrt{\operatorname{tr}(\mathbf{Q}_{\text{vM}} \mathbf{C}_\sigma)}$
//!   (Preumont 1994; Segalman & Fulcher 2000).
//! * **Spectral moments & Rice statistics** ([`SpectralStats`], [`spectral_stats`]) — $m_0, m_1,
//!   m_2, m_4$, $\sigma_{\text{RMS}}$, $3\sigma_{\text{RMS}}$, upward zero-crossing rate $f_0^+$,
//!   peak rate $f_p$, and irregularity factor $\gamma$.
//! * **Steinberg 3-band Gaussian fatigue** ([`steinberg_3band_fatigue`]) — $1\sigma$ (68.31%),
//!   $2\sigma$ (27.1%), $3\sigma$ (4.33%) damage accumulation (Steinberg 2000).

use num_complex::Complex64;
use std::f64::consts::PI;

/// Standard gravity $g_0 = 9.80665\,\text{m/s}^2$ for converting $g^2/\text{Hz}$ ASD to SI $(\text{m/s}^2)^2/\text{Hz}$.
pub const STANDARD_GRAVITY: f64 = 9.80665;

/// Steinberg 3-band Gaussian stress-level occurrence fractions ($1\sigma$: 68.31%, $2\sigma$: 27.1%, $3\sigma$: 4.33%).
pub const STEINBERG_BAND_FRACTIONS: [f64; 3] = [0.6831, 0.2710, 0.0433];

/// Exact closed-form maximum von Mises equivalent stress [Pa] over harmonic phase $\theta \in [0, 2\pi)$
/// for a 3D complex Cauchy stress tensor $\tilde{\boldsymbol{\sigma}} = \text{re} + i\,\text{im}$ in
/// Voigt order `[sxx, syy, szz, txy, tyz, txz]`, where
/// $\boldsymbol{\sigma}(\theta) = \operatorname{Re}(\tilde{\boldsymbol{\sigma}} e^{i\theta}) = \mathbf{a}\cos\theta - \mathbf{b}\sin\theta$.
///
/// The squared von Mises invariant is the positive-semidefinite quadratic form
/// $\sigma_{\text{vM}}^2(\theta) = A\cos^2\theta + B\sin^2\theta + 2C\cos\theta\sin\theta$,
/// giving the exact global phase maximum without phase-sampling discretization error.
pub fn complex_von_mises_max(re: [f64; 6], im: [f64; 6]) -> f64 {
    complex_von_mises_max_with_phase(re, im).0
}

/// Computes `(vm_max, theta_star)` where `vm_max` is the exact closed-form phase maximum of
/// $\sigma_{\text{vM}}(\operatorname{Re}(\tilde{\boldsymbol{\sigma}} e^{i\theta}))$ and
/// `theta_star` [rad] is a maximizing phase angle $\theta^* \in [-\pi/2, \pi/2]$.
pub fn complex_von_mises_max_with_phase(re: [f64; 6], im: [f64; 6]) -> (f64, f64) {
    let a_sq = von_mises_bilinear(re, re);
    let b_sq = von_mises_bilinear(im, im);
    let c_term = -von_mises_bilinear(re, im);
    complex_von_mises_max_quadratic(a_sq, b_sq, c_term)
}

/// Bilinear von Mises inner product $\mathbf{a}^T \mathbf{Q}_{\text{vM}} \mathbf{b}$ on Voigt
/// stress vectors `[sxx, syy, szz, txy, tyz, txz]`, equal to $\sigma_{\text{vM}}^2(\mathbf{a})$ when $\mathbf{a}=\mathbf{b}$.
#[inline]
pub fn von_mises_bilinear(a: [f64; 6], b: [f64; 6]) -> f64 {
    let d1 = (a[0] - a[1]) * (b[0] - b[1]);
    let d2 = (a[1] - a[2]) * (b[1] - b[2]);
    let d3 = (a[2] - a[0]) * (b[2] - b[0]);
    let sh = 6.0 * (a[3] * b[3] + a[4] * b[4] + a[5] * b[5]);
    0.5 * (d1 + d2 + d3 + sh)
}

/// Closed-form maximum `(vm_max, theta_star)` of $\sqrt{A\cos^2\theta + B\sin^2\theta + 2C\cos\theta\sin\theta}$.
#[inline]
pub fn complex_von_mises_max_quadratic(a_sq: f64, b_sq: f64, c_term: f64) -> (f64, f64) {
    let a = a_sq.max(0.0);
    let b = b_sq.max(0.0);
    let max_c = (a * b).sqrt();
    let c = c_term.clamp(-max_c, max_c);
    let half_sum = 0.5 * (a + b);
    let half_diff = 0.5 * (a - b);
    let rad = half_diff.hypot(c);
    let vm_max = (half_sum + rad).max(0.0).sqrt();
    let theta_star = if rad > 0.0 { 0.5 * c.atan2(half_diff) } else { 0.0 };
    (vm_max, theta_star)
}

/// Reconstructs exact `(vm_max, theta_star)` from scalar von Mises evaluations at the four phases
/// $\theta \in \{0, -\pi/2, +\pi/4, -\pi/4\}$ for an unstressed linear-harmonic state.
#[inline]
pub fn complex_von_mises_max_from_phases(vm_0: f64, vm_m90: f64, vm_p45: f64, vm_m45: f64) -> (f64, f64) {
    let a_sq = vm_0 * vm_0;
    let b_sq = vm_m90 * vm_m90;
    let c_term = 0.5 * (vm_p45 * vm_p45 - vm_m45 * vm_m45);
    complex_von_mises_max_quadratic(a_sq, b_sq, c_term)
}

/// Piecewise power-law (log-log linear) one-sided Auto-Spectral Density (ASD) specification.
#[derive(Clone, Debug, PartialEq)]
pub struct PsdCurve {
    points: Vec<[f64; 2]>,
}

impl PsdCurve {
    /// Validates and constructs a [`PsdCurve`] from `(freq_hz, asd)` breakpoints.
    ///
    /// Breakpoints must have finite `freq_hz > 0.0`, finite `asd >= 0.0`, and strictly increasing
    /// frequencies (unordered input is rejected so accidental duplicates/typos surface cleanly).
    pub fn new(points: &[[f64; 2]]) -> Result<Self, String> {
        if points.is_empty() {
            return Err("PSD table requires at least one breakpoint [freq_hz, asd]".into());
        }
        for (idx, &[f, s]) in points.iter().enumerate() {
            if !f.is_finite() || f <= 0.0 {
                return Err(format!("PSD breakpoint {idx}: frequency ({f}) must be finite and > 0 Hz"));
            }
            if !s.is_finite() || s < 0.0 {
                return Err(format!("PSD breakpoint {idx}: ASD ({s}) must be finite and >= 0"));
            }
            if idx > 0 && f <= points[idx - 1][0] {
                return Err(format!(
                    "PSD frequencies must be strictly increasing (breakpoint {idx}: {f} Hz <= {} Hz)",
                    points[idx - 1][0]
                ));
            }
        }
        Ok(Self { points: points.to_vec() })
    }

    /// Underlying validated breakpoints `[freq_hz, asd]`.
    pub fn points(&self) -> &[[f64; 2]] {
        &self.points
    }

    /// Breakpoint frequencies [Hz].
    pub fn freqs(&self) -> Vec<f64> {
        self.points.iter().map(|p| p[0]).collect()
    }

    /// Evaluates log-log piecewise power-law interpolation on a single segment `(f0, s0)..(f1, s1)`.
    #[inline]
    pub fn eval_loglog(f0: f64, s0: f64, f1: f64, s1: f64, f: f64) -> f64 {
        if f <= f0 {
            return s0;
        }
        if f >= f1 {
            return s1;
        }
        if s0 > 0.0 && s1 > 0.0 {
            let slope = (s1 / s0).ln() / (f1 / f0).ln();
            s0 * (f / f0).powf(slope)
        } else {
            let t = (f - f0) / (f1 - f0);
            s0 + t * (s1 - s0)
        }
    }

    /// Evaluates the ASD at frequency `f_hz` [Hz].
    ///
    /// A single-breakpoint curve represents flat white noise of constant density `S_0`.
    /// Multi-breakpoint curves use exact log-log power-law interpolation within `[f_first, f_last]`
    /// and return `0.0` outside that frequency support.
    pub fn eval(&self, f_hz: f64) -> f64 {
        if !f_hz.is_finite() || f_hz <= 0.0 {
            return 0.0;
        }
        if self.points.len() == 1 {
            return self.points[0][1];
        }
        let first = self.points[0];
        let last = self.points[self.points.len() - 1];
        if f_hz < first[0] || f_hz > last[0] {
            return 0.0;
        }
        if (f_hz - first[0]).abs() <= 1e-15 * first[0] {
            return first[1];
        }
        if (f_hz - last[0]).abs() <= 1e-15 * last[0] {
            return last[1];
        }
        let idx = self.points.partition_point(|p| p[0] <= f_hz);
        let i0 = idx.saturating_sub(1).min(self.points.len() - 2);
        let [f0, s0] = self.points[i0];
        let [f1, s1] = self.points[i0 + 1];
        Self::eval_loglog(f0, s0, f1, s1, f_hz)
    }

    /// Exact analytical integral $\sqrt{\int_{f_{\text{lo}}}^{f_{\text{hi}}} S_{\text{in}}(f)\,df}$
    /// over `[f_lo, f_hi]` [Hz] (overall RMS level of the input PSD curve).
    pub fn integral_rms(&self, f_lo: f64, f_hi: f64) -> f64 {
        if !(f_hi > f_lo && f_lo > 0.0) {
            return 0.0;
        }
        if self.points.len() == 1 {
            return (self.points[0][1] * (f_hi - f_lo)).max(0.0).sqrt();
        }
        let mut m0 = 0.0;
        for w in self.points.windows(2) {
            let [f0, s0] = w[0];
            let [f1, s1] = w[1];
            let a = f0.max(f_lo);
            let b = f1.min(f_hi);
            if b <= a {
                continue;
            }
            if s0 > 0.0 && s1 > 0.0 {
                let m = (s1 / s0).ln() / (f1 / f0).ln();
                let sa = Self::eval_loglog(f0, s0, f1, s1, a);
                let sb = Self::eval_loglog(f0, s0, f1, s1, b);
                if (m + 1.0).abs() < 1e-10 {
                    m0 += a * sa * (b / a).ln();
                } else {
                    m0 += (b * sb - a * sa) / (m + 1.0);
                }
            } else {
                let sa = Self::eval_loglog(f0, s0, f1, s1, a);
                let sb = Self::eval_loglog(f0, s0, f1, s1, b);
                m0 += 0.5 * (sa + sb) * (b - a);
            }
        }
        m0.max(0.0).sqrt()
    }
}

/// Builds a frequency grid `[f_min, f_max]` [Hz] with geometric baseline spacing, exact PSD
/// breakpoint inclusion, and two-zone resonance clustering around every natural frequency `(fn, zeta)`:
/// 1. 65-point Lorentzian tangent-mapped core in $|f - f_n| \le 6 \zeta_{\text{eff}} f_n$
///    ($f = f_n (1 + \zeta_{\text{eff}} \tan\theta)$ uniformly spaced in $\theta$);
/// 2. 48-point geometric wings on each side in $[6 \zeta_{\text{eff}} f_n, 0.8 f_n]$.
pub fn build_frequency_grid(
    f_min: f64,
    f_max: f64,
    n_base: usize,
    breakpoints: &[f64],
    modes: &[(f64, f64)],
) -> Vec<f64> {
    let lo = f_min.max(1e-9);
    let hi = f_max.max(lo);
    if (hi - lo).abs() <= 1e-12 * lo {
        return vec![lo];
    }
    let nb = n_base.max(2);
    let mut pts = Vec::with_capacity(nb + breakpoints.len() + modes.len() * 161);
    let ratio = hi / lo;
    for i in 0..nb {
        let s = i as f64 / (nb - 1) as f64;
        pts.push(lo * ratio.powf(s));
    }
    for &fb in breakpoints {
        if fb.is_finite() && fb >= lo && fb <= hi {
            pts.push(fb);
        }
    }
    let n_core = 65usize;
    let th_max = 6.0f64.atan();
    let n_wing = 48usize;
    for &(fn_hz, zeta) in modes {
        if !fn_hz.is_finite() || fn_hz <= 0.0 || fn_hz < 0.7 * lo || fn_hz > 1.4 * hi {
            continue;
        }
        let z_eff = if zeta.is_finite() && zeta > 1e-4 { zeta } else { 1e-4 };
        for k in 0..n_core {
            let s = -1.0 + 2.0 * (k as f64 / (n_core - 1) as f64);
            let f = fn_hz * (1.0 + z_eff * (s * th_max).tan());
            if f >= lo && f <= hi {
                pts.push(f);
            }
        }
        let d0 = 6.0 * z_eff * fn_hz;
        let d1 = 0.8 * fn_hz;
        if d1 > d0 * 1.05 {
            let dr = d1 / d0;
            for k in 0..n_wing {
                let s = k as f64 / (n_wing - 1) as f64;
                let d = d0 * dr.powf(s);
                let fl = fn_hz - d;
                let fr = fn_hz + d;
                if fl >= lo && fl <= hi {
                    pts.push(fl);
                }
                if fr >= lo && fr <= hi {
                    pts.push(fr);
                }
            }
        }
    }
    pts.sort_by(|a, b| a.total_cmp(b));
    let mut dedup: Vec<f64> = Vec::with_capacity(pts.len());
    for f in pts {
        if let Some(&prev) = dedup.last()
            && f - prev <= 1e-9 * prev.max(1.0)
        {
            continue;
        }
        dedup.push(f);
    }
    dedup
}

/// Modal parameters for a single structural mode under directional base excitation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModalMode {
    /// Undamped natural frequency $f_r$ [Hz].
    pub freq_hz: f64,
    /// Viscous modal damping ratio $\zeta_r$ [-].
    pub damping: f64,
    /// Signed modal participation factor $\Gamma_r = \frac{\boldsymbol{\phi}_r^T \mathbf{M} \mathbf{r}}{m_r}$ [-].
    pub gamma: f64,
    /// Directional effective modal mass $M_{\text{eff}, r}$ [kg] along excitation axis.
    pub eff_mass_kg: f64,
    /// Generalized modal mass $m_r = \boldsymbol{\phi}_r^T \mathbf{M} \boldsymbol{\phi}_r$ [kg].
    pub gen_mass_kg: f64,
}

/// Physical response type for modal frequency-response evaluation under base acceleration $\ddot{u}_g(\omega)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ResponseKind {
    /// Displacement, rotation, force, moment, or section resultant linear in relative modal coordinates:
    /// $H(\omega) = \sum_r c_r H_{q,r}(\omega)$.
    Linear,
    /// Velocity or angular velocity response: $H(\omega) = i\omega \sum_r c_r H_{q,r}(\omega)$.
    Velocity,
    /// Absolute acceleration response along projection `rigid_proj` onto base axis $\hat{\mathbf{e}}$:
    /// $H(\omega) = r_{\text{proj}} - \omega^2 \sum_r c_r H_{q,r}(\omega)$.
    AbsAccel { rigid_proj: f64 },
}

/// Modal coordinate transfer function $q_r(\omega) / \ddot{u}_g(\omega)$ [s²]:
/// $$H_{q,r}(\omega) = \frac{-\Gamma_r}{\omega_r^2 - \omega^2 + i \, 2\zeta_r \omega_r \omega}.$$
#[inline]
pub fn modal_coord_frf(freq_hz: f64, fn_hz: f64, zeta: f64, gamma: f64) -> Complex64 {
    if fn_hz <= 0.0 || !freq_hz.is_finite() {
        return Complex64::new(0.0, 0.0);
    }
    let w = 2.0 * PI * freq_hz;
    let wr = 2.0 * PI * fn_hz;
    let denom = Complex64::new(wr * wr - w * w, 2.0 * zeta.max(0.0) * wr * w);
    if denom.norm_sqr() <= 1e-300 { Complex64::new(0.0, 0.0) } else { Complex64::new(-gamma, 0.0) / denom }
}

/// Dimensionless SDOF absolute-acceleration transmissibility FRF $a_{\text{abs}} / \ddot{u}_g$:
/// $$H_{\text{abs}}(f) = \frac{1 + i \, 2\zeta r}{(1 - r^2) + i \, 2\zeta r}, \qquad r = \frac{f}{f_n}.$$
#[inline]
pub fn sdof_abs_accel_frf(freq_hz: f64, fn_hz: f64, zeta: f64) -> Complex64 {
    if fn_hz <= 0.0 || !freq_hz.is_finite() {
        return Complex64::new(0.0, 0.0);
    }
    let r = freq_hz / fn_hz;
    let z2r = 2.0 * zeta.max(0.0) * r;
    let num = Complex64::new(1.0, z2r);
    let den = Complex64::new(1.0 - r * r, z2r);
    if den.norm_sqr() <= 1e-300 { Complex64::new(0.0, 0.0) } else { num / den }
}

/// Complex multi-mode response transfer function $H_y(f)$ (preserving coherent cross-modal phase):
/// * [`ResponseKind::Linear`]: $\sum_r c_r H_{q,r}(f)$
/// * [`ResponseKind::Velocity`]: $i\omega \sum_r c_r H_{q,r}(f)$
/// * [`ResponseKind::AbsAccel`]: $r_{\text{proj}} - \omega^2 \sum_r c_r H_{q,r}(f)$
pub fn modal_response_frf(freq_hz: f64, h_q: &[Complex64], coeffs: &[f64], kind: ResponseKind) -> Complex64 {
    let mut sum = Complex64::new(0.0, 0.0);
    for (&hq, &c) in h_q.iter().zip(coeffs.iter()) {
        sum += hq * c;
    }
    let w = 2.0 * PI * freq_hz;
    match kind {
        ResponseKind::Linear => sum,
        ResponseKind::Velocity => Complex64::new(0.0, w) * sum,
        ResponseKind::AbsAccel { rigid_proj } => Complex64::new(rigid_proj, 0.0) - (w * w) * sum,
    }
}

/// Evaluates the modal-coordinate FRF matrix `h_q[k][r]` at each frequency `freqs[k]` and mode `modes[r]`.
pub fn eval_modal_frf_table(freqs: &[f64], modes: &[ModalMode]) -> Vec<Vec<Complex64>> {
    freqs
        .iter()
        .map(|&f| modes.iter().map(|m| modal_coord_frf(f, m.freq_hz, m.damping, m.gamma)).collect())
        .collect()
}

/// Integrates the symmetric $m \times m$ modal-coordinate cross-covariance matrix
/// $C_{q, ij} = \int \operatorname{Re}\big(H_{q,i}^*(f) H_{q,j}(f)\big) S_{\text{in}}(f)\, df$
/// across `freqs` via trapezoidal quadrature (includes full CQC cross-modal correlation for closely spaced modes).
pub fn cross_modal_cov_matrix(freqs: &[f64], h_q: &[Vec<Complex64>], input_psd: &[f64]) -> Vec<Vec<f64>> {
    let nf = freqs.len().min(h_q.len()).min(input_psd.len());
    if nf == 0 {
        return Vec::new();
    }
    let nm = h_q[0].len();
    let mut cov = vec![vec![0.0; nm]; nm];
    if nf < 2 || nm == 0 {
        return cov;
    }
    for k in 1..nf {
        let df = freqs[k] - freqs[k - 1];
        if df <= 0.0 {
            continue;
        }
        let s0 = input_psd[k - 1];
        let s1 = input_psd[k];
        for i in 0..nm {
            for j in i..nm {
                let c0 = (h_q[k - 1][i].conj() * h_q[k - 1][j]).re * s0;
                let c1 = (h_q[k][i].conj() * h_q[k][j]).re * s1;
                let val = 0.5 * (c0 + c1) * df;
                cov[i][j] += val;
                if j != i {
                    cov[j][i] += val;
                }
            }
        }
    }
    cov
}

/// Exact Segalman–Fulcher (2000) / Preumont (1994) von Mises stress PSD at a single frequency
/// from modal 6-component Cauchy stress tensors `modal_stress[r]` (`[sxx, syy, szz, txy, tyz, txz]`):
/// $$S_{\text{vM}}(f) = \sum_{i,j} \operatorname{Re}\!\big(H_{q,i}^*(f) H_{q,j}(f)\big)\,(\mathbf{s}_i^T \mathbf{Q}_{\text{vM}} \mathbf{s}_j)\, S_{\text{in}}(f).$$
pub fn random_von_mises_psd_at(h_q_at_f: &[Complex64], s_in: f64, modal_stress: &[[f64; 6]]) -> f64 {
    let nm = h_q_at_f.len().min(modal_stress.len());
    let mut sum = 0.0;
    for i in 0..nm {
        for j in i..nm {
            let re_hij = (h_q_at_f[i].conj() * h_q_at_f[j]).re;
            let qij = von_mises_bilinear(modal_stress[i], modal_stress[j]);
            let term = re_hij * qij * s_in;
            sum += if i == j { term } else { 2.0 * term };
        }
    }
    sum.max(0.0)
}

/// Exact Segalman–Fulcher RMS von Mises stress $\sigma_{\text{vM,RMS}} = \sqrt{\sum_{i,j} C_{q,ij}(\mathbf{s}_i^T \mathbf{Q}_{\text{vM}} \mathbf{s}_j)}$
/// from modal 6-component stress tensors and the integrated modal cross-covariance matrix `cov_q`.
pub fn random_von_mises_rms(modal_stress: &[[f64; 6]], cov_q: &[Vec<f64>]) -> f64 {
    let nm = modal_stress.len().min(cov_q.len());
    let mut sum = 0.0;
    for i in 0..nm {
        for j in i..nm {
            let cij = cov_q[i].get(j).copied().unwrap_or(0.0);
            let qij = von_mises_bilinear(modal_stress[i], modal_stress[j]);
            sum += if i == j { cij * qij } else { 2.0 * cij * qij };
        }
    }
    sum.max(0.0).sqrt()
}

/// Spectral moments and stationary Gaussian response statistics of a one-sided PSD $S_y(f)$.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpectralStats {
    /// Zeroth spectral moment $m_0 = \int S_y(f)\,df$ [unit²].
    pub m0: f64,
    /// First spectral moment $m_1 = \int f\,S_y(f)\,df$ [unit²·Hz].
    pub m1: f64,
    /// Second spectral moment $m_2 = \int f^2 S_y(f)\,df$ [unit²·Hz²].
    pub m2: f64,
    /// Fourth spectral moment $m_4 = \int f^4 S_y(f)\,df$ [unit²·Hz⁴].
    pub m4: f64,
    /// Root-mean-square ($1\sigma$) response $\sigma_{\text{RMS}} = \sqrt{m_0}$ [unit].
    pub rms: f64,
    /// $3\sigma$ design peak $3\,\sigma_{\text{RMS}}$ [unit].
    pub peak_3sigma: f64,
    /// Rice upward zero-crossing rate $f_0^+ = \sqrt{m_2 / m_0}$ [Hz].
    pub zero_crossing_hz: f64,
    /// Expected peak rate $f_p = \sqrt{m_4 / m_2}$ [Hz].
    pub peak_rate_hz: f64,
    /// Bandwidth irregularity factor $\gamma = m_2 / \sqrt{m_0 m_4} \in [0, 1]$ [-].
    pub irregularity: f64,
}

/// Integrates spectral moments $m_0, m_1, m_2, m_4$ and computes Rice / Gaussian response metrics
/// on frequency grid `freqs` [Hz] and one-sided PSD `psd` [unit²/Hz].
pub fn spectral_stats(freqs: &[f64], psd: &[f64]) -> SpectralStats {
    let n = freqs.len().min(psd.len());
    if n < 2 {
        return SpectralStats::default();
    }
    let mut m0 = 0.0;
    let mut m1 = 0.0;
    let mut m2 = 0.0;
    let mut m4 = 0.0;
    for i in 1..n {
        let f0 = freqs[i - 1];
        let f1 = freqs[i];
        let df = f1 - f0;
        if df <= 0.0 || !f0.is_finite() || !f1.is_finite() {
            continue;
        }
        let s0 = psd[i - 1].max(0.0);
        let s1 = psd[i].max(0.0);
        let f0_2 = f0 * f0;
        let f1_2 = f1 * f1;
        m0 += 0.5 * (s0 + s1) * df;
        m1 += 0.5 * (f0 * s0 + f1 * s1) * df;
        m2 += 0.5 * (f0_2 * s0 + f1_2 * s1) * df;
        m4 += 0.5 * (f0_2 * f0_2 * s0 + f1_2 * f1_2 * s1) * df;
    }
    let rms = m0.max(0.0).sqrt();
    let zero_crossing_hz = if m0 > 0.0 && m2 > 0.0 { (m2 / m0).sqrt() } else { 0.0 };
    let peak_rate_hz = if m2 > 0.0 && m4 > 0.0 { (m4 / m2).sqrt() } else { 0.0 };
    let irregularity = if m0 > 0.0 && m2 > 0.0 && m4 > 0.0 { (m2 / (m0 * m4).sqrt()).clamp(0.0, 1.0) } else { 0.0 };
    SpectralStats { m0, m1, m2, m4, rms, peak_3sigma: 3.0 * rms, zero_crossing_hz, peak_rate_hz, irregularity }
}

/// Evaluates output response PSD $S_y(f) = |H_y(f)|^2 S_{\text{in}}(f)$ and spectral statistics for
/// one linear/velocity/absolute-acceleration response channel, preserving cross-modal correlation.
pub fn eval_channel_psd_and_metrics(
    freqs: &[f64],
    input_psd: &[f64],
    h_q: &[Vec<Complex64>],
    coeffs: &[f64],
    kind: ResponseKind,
) -> (Vec<f64>, SpectralStats) {
    let nf = freqs.len().min(input_psd.len()).min(h_q.len());
    let mut s_out = Vec::with_capacity(nf);
    for k in 0..nf {
        let h = modal_response_frf(freqs[k], &h_q[k], coeffs, kind);
        s_out.push(h.norm_sqr() * input_psd[k].max(0.0));
    }
    let stats = spectral_stats(&freqs[..nf], &s_out);
    (s_out, stats)
}

/// Evaluates scalar modal-energy sum $S_{\text{vM}}(f) = \sum_r c_r^2 |H_{q,r}(f)|^2 S_{\text{in}}(f)$
/// and spectral statistics when only unsigned scalar modal von Mises amplitudes are available.
pub fn eval_scalar_vm_psd_and_metrics(
    freqs: &[f64],
    input_psd: &[f64],
    h_q: &[Vec<Complex64>],
    modal_vm: &[f64],
) -> (Vec<f64>, SpectralStats) {
    let nf = freqs.len().min(input_psd.len()).min(h_q.len());
    let mut s_out = Vec::with_capacity(nf);
    for k in 0..nf {
        let mut h2 = 0.0;
        for (&hq, &vm) in h_q[k].iter().zip(modal_vm.iter()) {
            h2 += vm * vm * hq.norm_sqr();
        }
        s_out.push(h2 * input_psd[k].max(0.0));
    }
    let stats = spectral_stats(&freqs[..nf], &s_out);
    (s_out, stats)
}

/// Miles' single-degree-of-freedom white-noise approximation (Miles 1954):
/// $$a_{\text{RMS}} = \sqrt{\frac{\pi}{2} f_n Q S_0}, \qquad Q = \frac{1}{2\zeta}.$$
#[inline]
pub fn miles_sdof_rms(fn_hz: f64, q_factor: f64, s0: f64) -> f64 {
    if fn_hz <= 0.0 || q_factor <= 0.0 || s0 <= 0.0 {
        return 0.0;
    }
    (0.5 * PI * fn_hz * q_factor * s0).sqrt()
}

/// Steinberg 3-band Gaussian random vibration fatigue damage estimate (Steinberg 2000).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SteinbergEstimate {
    /// Applied $1\sigma, 2\sigma, 3\sigma$ stress amplitudes [Pa] (or consistent S–N unit).
    pub band_levels: [f64; 3],
    /// Accumulated cycle counts at $1\sigma$ (68.31%), $2\sigma$ (27.1%), and $3\sigma$ (4.33%).
    pub band_cycles: [f64; 3],
    /// Total expected zero-upcrossing cycles $N_{\text{tot}} = f_0^+ T_{\text{exp}}$.
    pub total_cycles: f64,
    /// Palmgren–Miner cumulative fatigue damage ratio $D = \sum_k n_k / N_k$ ($D \ge 1$ indicates predicted failure).
    pub damage: f64,
    /// Mean damage accumulation rate $dD/dt$ [1/s].
    pub damage_rate_per_s: f64,
    /// Predicted fatigue life $T_{\text{exp}} / D$ [s] (`f64::INFINITY` when `damage == 0`).
    pub life_seconds: f64,
}

/// Computes Steinberg's 3-band Gaussian fatigue damage estimate ($1\sigma$: 68.31%, $2\sigma$: 27.1%,
/// $3\sigma$: 4.33%) over exposure duration `duration_s` [s] using a Basquin S–N law
/// $N(S) = N_{\text{ref}} (S_{\text{ref}} / S)^b$ and Rice zero-upcrossing rate `zero_crossing_hz` [Hz].
pub fn steinberg_3band_fatigue(
    sigma_rms: f64,
    zero_crossing_hz: f64,
    duration_s: f64,
    sn_s_ref: f64,
    sn_n_ref: f64,
    sn_b: f64,
) -> Result<SteinbergEstimate, String> {
    if !sigma_rms.is_finite() || sigma_rms < 0.0 {
        return Err(format!("Steinberg fatigue: sigma_rms ({sigma_rms}) must be finite and >= 0"));
    }
    if !zero_crossing_hz.is_finite() || zero_crossing_hz < 0.0 {
        return Err(format!("Steinberg fatigue: zero_crossing_hz ({zero_crossing_hz}) must be finite and >= 0"));
    }
    if !duration_s.is_finite() || duration_s < 0.0 {
        return Err(format!("Steinberg fatigue: duration_s ({duration_s}) must be finite and >= 0"));
    }
    if !sn_s_ref.is_finite() || sn_s_ref <= 0.0 || !sn_n_ref.is_finite() || sn_n_ref <= 0.0 || !sn_b.is_finite() || sn_b <= 0.0 {
        return Err("Steinberg fatigue: S-N parameters (S_ref, N_ref, b) must be finite and > 0".into());
    }
    let band_levels = [sigma_rms, 2.0 * sigma_rms, 3.0 * sigma_rms];
    let total_cycles = zero_crossing_hz * duration_s;
    let band_cycles = [
        STEINBERG_BAND_FRACTIONS[0] * total_cycles,
        STEINBERG_BAND_FRACTIONS[1] * total_cycles,
        STEINBERG_BAND_FRACTIONS[2] * total_cycles,
    ];
    let mut damage_rate_per_s = 0.0;
    if sigma_rms > 0.0 && zero_crossing_hz > 0.0 {
        for j in 0..3 {
            let n_fail = sn_n_ref * (sn_s_ref / band_levels[j]).powf(sn_b);
            damage_rate_per_s += STEINBERG_BAND_FRACTIONS[j] * zero_crossing_hz / n_fail;
        }
    }
    let damage = damage_rate_per_s * duration_s;
    let life_seconds = if damage_rate_per_s > 0.0 { 1.0 / damage_rate_per_s } else { f64::INFINITY };
    Ok(SteinbergEstimate { band_levels, band_cycles, total_cycles, damage, damage_rate_per_s, life_seconds })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_von_mises_max_exact_biaxial_90deg_and_uniaxial() {
        // 1. 90 deg out-of-phase biaxial stress: s_xx = 1, s_yy = i => exact sqrt(3/2)
        let vm_bi = complex_von_mises_max([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        let exact_bi = 1.5_f64.sqrt();
        assert!(
            (vm_bi - exact_bi).abs() < 1e-14,
            "biaxial 90deg: got {vm_bi:.15}, expected sqrt(3/2) = {exact_bi:.15}"
        );
        // Naive hypot(vm(Re), vm(Im)) = sqrt(2) would be off by 15.5%
        assert!((2.0_f64.sqrt() - vm_bi) / vm_bi > 0.15);

        // 2. Uniaxial complex stress: s_xx = 3 - 4i => exact |s_xx| = 5
        let vm_uni = complex_von_mises_max([3.0, 0.0, 0.0, 0.0, 0.0, 0.0], [-4.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert!((vm_uni - 5.0).abs() < 1e-13);

        // 3. 90 deg out-of-phase normal + shear: s_xx = 1, s_xy = i / sqrt(3) => constant vm = 1
        let vm_ns = complex_von_mises_max([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / 3.0_f64.sqrt(), 0.0, 0.0]);
        assert!((vm_ns - 1.0).abs() < 1e-14);

        // 4. Verify 4-phase reconstruction matches 6-component closed form on arbitrary 3D tensor
        let re = [120e6, -45e6, 30e6, 55e6, -20e6, 35e6];
        let im = [-40e6, 95e6, -15e6, -30e6, 60e6, 25e6];
        let (vm_cf, th_cf) = complex_von_mises_max_with_phase(re, im);
        let vm_at = |th: f64| -> f64 {
            let s: [f64; 6] = std::array::from_fn(|k| re[k] * th.cos() - im[k] * th.sin());
            von_mises_bilinear(s, s).sqrt()
        };
        let (vm_4p, th_4p) = complex_von_mises_max_from_phases(
            vm_at(0.0),
            vm_at(-std::f64::consts::FRAC_PI_2),
            vm_at(std::f64::consts::FRAC_PI_4),
            vm_at(-std::f64::consts::FRAC_PI_4),
        );
        assert!((vm_4p - vm_cf).abs() / vm_cf < 1e-13);
        assert!((vm_at(th_cf) - vm_cf).abs() / vm_cf < 1e-13);
        assert!((vm_at(th_4p) - vm_cf).abs() / vm_cf < 1e-13);
    }

    #[test]
    fn sdof_white_noise_matches_miles_equation_within_half_percent() {
        let fn_hz = 100.0;
        let s0 = 0.05; // g^2/Hz (or (m/s^2)^2/Hz)
        let f_min = 1.0;
        let f_max = 2000.0;
        let psd = PsdCurve::new(&[[f_min, s0], [f_max, s0]]).unwrap();

        for zeta in [0.02, 0.005, 0.002] {
            let q = 1.0 / (2.0 * zeta);
            let freqs = build_frequency_grid(f_min, f_max, 200, &psd.freqs(), &[(fn_hz, zeta)]);
            let s_in: Vec<f64> = freqs.iter().map(|&f| psd.eval(f)).collect();

            // 1. Absolute acceleration RMS via SDOF transmissibility
            let s_abs: Vec<f64> =
                freqs.iter().zip(&s_in).map(|(&f, &si)| sdof_abs_accel_frf(f, fn_hz, zeta).norm_sqr() * si).collect();
            let stats_abs = spectral_stats(&freqs, &s_abs);
            let miles = miles_sdof_rms(fn_hz, q, s0);
            let rel_err = (stats_abs.rms - miles).abs() / miles;
            assert!(
                rel_err < 0.005,
                "zeta={zeta}, Q={q}: numeric a_RMS={:.6} vs Miles={miles:.6} (err={:.4}%)",
                stats_abs.rms,
                rel_err * 100.0
            );

            // 2. Relative displacement RMS via modal FRF pipeline (gamma=1, psi=1)
            let modes = [ModalMode { freq_hz: fn_hz, damping: zeta, gamma: 1.0, eff_mass_kg: 1.0, gen_mass_kg: 1.0 }];
            let h_q = eval_modal_frf_table(&freqs, &modes);
            let (_, stats_u) = eval_channel_psd_and_metrics(&freqs, &s_in, &h_q, &[1.0], ResponseKind::Linear);
            let wn = 2.0 * PI * fn_hz;
            let u_miles = miles / (wn * wn);
            let u_err = (stats_u.rms - u_miles).abs() / u_miles;
            assert!(u_err < 0.005, "zeta={zeta}: rel disp err {:.4}% >= 0.5%", u_err * 100.0);

            // 3. Absolute acceleration via modal FRF pipeline matches SDOF formula
            let (_, stats_a_modal) =
                eval_channel_psd_and_metrics(&freqs, &s_in, &h_q, &[1.0], ResponseKind::AbsAccel { rigid_proj: 1.0 });
            assert!((stats_a_modal.rms - stats_abs.rms).abs() / stats_abs.rms < 1e-12);
        }
    }

    #[test]
    fn psd_loglog_interpolation_and_band_limited_moments() {
        // +6 dB/oct => slope m = +2 (S(f) = 0.01 * (f/10)^2 from 10 to 100 Hz)
        let curve = PsdCurve::new(&[[10.0, 0.01], [100.0, 1.0]]).unwrap();
        assert!((curve.eval(50.0) - 0.01 * 25.0).abs() < 1e-12);
        assert_eq!(curve.eval(5.0), 0.0);
        assert_eq!(curve.eval(150.0), 0.0);
        // Exact integral: (100*1 - 10*0.01) / (2 + 1) = 99.9 / 3 = 33.3 => RMS = sqrt(33.3)
        let rms = curve.integral_rms(1.0, 200.0);
        assert!((rms - 33.3_f64.sqrt()).abs() < 1e-12);

        // Band-limited flat white noise over [20, 2000] Hz: Bendat & Piersol exact moments
        let f1 = 20.0;
        let f2 = 2000.0;
        let s0 = 0.04;
        let freqs = build_frequency_grid(f1, f2, 400, &[], &[]);
        let s = vec![s0; freqs.len()];
        let st = spectral_stats(&freqs, &s);
        let m0_ex = s0 * (f2 - f1);
        let m2_ex = s0 * (f2.powi(3) - f1.powi(3)) / 3.0;
        let m4_ex = s0 * (f2.powi(5) - f1.powi(5)) / 5.0;
        assert!((st.m0 - m0_ex).abs() / m0_ex < 1e-6);
        assert!((st.m2 - m2_ex).abs() / m2_ex < 1e-4);
        assert!((st.m4 - m4_ex).abs() / m4_ex < 2e-4);
        assert!((st.zero_crossing_hz - (m2_ex / m0_ex).sqrt()).abs() < 0.2);
        assert!((st.peak_rate_hz - (m4_ex / m2_ex).sqrt()).abs() < 0.2);
        assert!((st.irregularity - (m2_ex / (m0_ex * m4_ex).sqrt())).abs() < 1e-4);
    }

    #[test]
    fn steinberg_three_band_fatigue_matches_closed_form() {
        let sigma_rms = 30.0e6; // 30 MPa RMS
        let f0 = 125.0; // Hz
        let t_exp = 3600.0; // 1 hour
        let s_ref = 200.0e6;
        let n_ref = 1.0e6;
        let b = 5.0;

        let est = steinberg_3band_fatigue(sigma_rms, f0, t_exp, s_ref, n_ref, b).unwrap();
        let n_tot = f0 * t_exp;
        let d1 = 0.6831 * n_tot / (n_ref * (s_ref / sigma_rms).powf(b));
        let d2 = 0.2710 * n_tot / (n_ref * (s_ref / (2.0 * sigma_rms)).powf(b));
        let d3 = 0.0433 * n_tot / (n_ref * (s_ref / (3.0 * sigma_rms)).powf(b));
        let d_exact = d1 + d2 + d3;

        assert!((est.total_cycles - n_tot).abs() < 1e-9);
        assert!((est.band_levels[0] - sigma_rms).abs() < 1e-9);
        assert!((est.band_levels[1] - 2.0 * sigma_rms).abs() < 1e-9);
        assert!((est.band_levels[2] - 3.0 * sigma_rms).abs() < 1e-9);
        assert!((est.damage - d_exact).abs() / d_exact < 1e-14);
        assert!((est.life_seconds - t_exp / d_exact).abs() / (t_exp / d_exact) < 1e-14);
    }

    #[test]
    fn cross_modal_correlation_and_segalman_fulcher_stress() {
        let modes = [
            ModalMode { freq_hz: 100.0, damping: 0.02, gamma: 1.0, eff_mass_kg: 1.0, gen_mass_kg: 1.0 },
            ModalMode { freq_hz: 102.0, damping: 0.02, gamma: 1.0, eff_mass_kg: 1.0, gen_mass_kg: 1.0 },
        ];
        let freqs = build_frequency_grid(10.0, 500.0, 200, &[], &[(100.0, 0.02), (102.0, 0.02)]);
        let s_in = vec![0.05; freqs.len()];
        let h_q = eval_modal_frf_table(&freqs, &modes);

        // Coherent same-sign vs opposite-sign vs uncorrelated SRSS
        let (_, st_plus) = eval_channel_psd_and_metrics(&freqs, &s_in, &h_q, &[1.0, 1.0], ResponseKind::Linear);
        let (_, st_minus) = eval_channel_psd_and_metrics(&freqs, &s_in, &h_q, &[1.0, -1.0], ResponseKind::Linear);
        let (_, st_m1) = eval_channel_psd_and_metrics(&freqs, &s_in, &h_q, &[1.0, 0.0], ResponseKind::Linear);
        let (_, st_m2) = eval_channel_psd_and_metrics(&freqs, &s_in, &h_q, &[0.0, 1.0], ResponseKind::Linear);
        let srss = st_m1.rms.hypot(st_m2.rms);
        assert!(st_plus.rms > 1.2 * srss, "in-phase closely spaced modes must interfere constructively");
        assert!(st_minus.rms < 0.6 * srss, "out-of-phase closely spaced modes must interfere destructively");

        // Segalman-Fulcher covariance trace matches direct frequency integration of S_vm(f)
        let modal_stress = [
            [100.0e6, 20.0e6, 0.0, 15.0e6, 0.0, 0.0],
            [-30.0e6, 90.0e6, 0.0, -25.0e6, 0.0, 0.0],
        ];
        let cov_q = cross_modal_cov_matrix(&freqs, &h_q, &s_in);
        let vm_cov = random_von_mises_rms(&modal_stress, &cov_q);
        let s_vm_f: Vec<f64> =
            (0..freqs.len()).map(|k| random_von_mises_psd_at(&h_q[k], s_in[k], &modal_stress)).collect();
        let vm_freq = spectral_stats(&freqs, &s_vm_f).rms;
        assert!((vm_cov - vm_freq).abs() / vm_freq < 1e-12);
    }
}

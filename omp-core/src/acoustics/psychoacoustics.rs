//! Psychoacoustics, Time-Frequency NVH DSP, Order Tracking, FRF & Binaural HRTF Engine.
//!
//! Pure-Rust implementation built on top of `num_complex::Complex64` and `serde`:
//!
//! 1. **Core Spectral & Time-Frequency DSP**:
//!    - Arbitrary-length [`fft`], [`ifft`], [`rfft`], and [`irfft`] combining in-place radix-2
//!      Cooley–Tukey with Bluestein's chirp-Z algorithm ($O(N \log N)$).
//!    - Standard window functions ([`WindowKind`]) with exact coherent gain and ENBW.
//!    - STFT spectrogram ([`compute_stft`]) in dB SPL (ref $p_0 = 20\ \mu\text{Pa}$) and PSD ($\text{Pa}^2/\text{Hz}$).
//!    - IEC 61672-1 A / B / C / Z frequency weightings ([`weighting_db`], [`equivalent_level`]).
//!    - ANSI S1.11 / IEC 61260-1 1/1-octave & 1/3-octave band analysis ([`third_octave_spectrum`],
//!      [`octave_band_spectrum`]) using 6th-order Butterworth bandpass filters with exact IEC 61260-1
//!      $-3.01\text{ dB}$ band edges.
//!
//! 2. **Zwicker & Moore–Glasberg loudness** (ISO 532-1 / DIN 45631 & ISO 532-2):
//!    - Stationary Zwicker loudness ([`zwicker_loudness`], [`zwicker_loudness_from_bands`]; tables
//!      from the open listing of Zwicker et al., *J. Acoust. Soc. Jpn. (E)* 12(1), 1991) for both
//!      [`FieldType::Free`] and [`FieldType::Diffuse`], with exact piecewise-linear 0.1 Bark bin
//!      averaging and sone $\leftrightarrow$ phon conversions ([`sone_to_phon`], [`phon_to_sone`]).
//!    - Time-varying Zwicker loudness ([`loudness_time_varying`], ISO 532-1:2017 Clause 6) using
//!      28 time-domain 6th-order Butterworth bandpass filters, 3-pole 2 ms RMS low-pass detectors,
//!      0.5 ms sub-step evaluation, and Zwicker's nonlinear two-capacitor diode `R1-R2-C1-C2`
//!      post-masking circuit ($\tau_a = 0.5\text{ ms}$, $\tau_1 = 3.5\text{ ms}$, $\tau_2 = 70\text{ ms}$)
//!      producing 2 ms output frames of $N(t)$, $N_5$, $N_{50}$, and $N_{\max}$.
//!    - Stationary Moore–Glasberg loudness ([`moore_glasberg_loudness`],
//!      [`moore_glasberg_loudness_from_bands`]; Moore, Glasberg & Baer, *J. Audio Eng. Soc.* 45(4),
//!      224–240, 1997; ISO 532-2:2017) with outer- + middle-ear transmission weighting,
//!      ERB-rate (`Cam`) `roex(p, r)` excitation pattern across `1.75..=39.0 Cam` (`0.25 Cam` step),
//!      compressive specific loudness, and diotic binaural summation.
//!
//! 3. **Psychoacoustic Sound Quality Metrics**:
//!    - **Sharpness** (DIN 45692 / Bismarck, in acum): [`sharpness`], [`sharpness_from_specific`].
//!    - **Roughness** (Daniel & Weber 1997, in asper): [`roughness`], 47 overlapping 1-Bark bands
//!      with 70 Hz modulation filtering and adjacent-band ($i \pm 2$) cross-correlation.
//!    - **Fluctuation Strength** (Fastl & Zwicker, in vacil): [`fluctuation_strength`], 4 Hz
//!      modulation spectrum weighting with 30 dB temporal depth saturation.
//!    - **Tonality** ([`analyze_tonality`]): ECMA-74 Tone-to-Noise Ratio (TNR) & Prominence Ratio
//!      (PR) with prominence flags, tonal audibility $\Delta L_{ta}$ with a user-supplied $K_T$ rule
//!      ([`TonalAdjustmentRule`], no built-in table), and Aures / ECMA-418-2
//!      tonality (`tu`).
//!    - **EPNL** (14 CFR Part 36, Appendix A, in EPNdB): [`compute_epnl`],
//!      [`compute_epnl_from_frames`] implementing the Table A36-3 Noy lookup, PNL, 10-step tone
//!      correction $C(k)$ $\to$ PNLT, and 10 dB-down duration correction $D$.
//!
//! 4. **NVH & Rotating-Machinery DSP**:
//!    - Tachometric order tracking ([`order_tracking`], [`order_tracking_from_phase`]) with
//!      constant-angle cubic Lagrange resampling, Campbell order-RPM maps, and extracted order cuts.
//!    - Electric-drive PWM sideband analyzer ([`pwm_sideband_analysis`]) at $m f_{\text{sw}} \pm n f_e$.
//!    - Welch averaged $H_1$, $H_2$ FRF and ordinary coherence $\gamma^2$ ([`compute_frf`]).
//!
//! 5. **Binaural HRTF & Doppler Spatialization**:
//!    - [`HrtfModel::SphericalKemar`] implementing Woodworth–Schlosberg ITD, Brown & Duda (1998)
//!      spherical head-shadow IIR filtering, and elevation pinna notch/concha/front-back cues.
//!    - [`HrirTable`] loader (CSV / JSON) with spherical bilinear angular interpolation.
//!    - Time-varying retarded-time Doppler, $1/r$ spreading, ISO 9613-1 air absorption, and
//!      stereo binaural rendering ([`render_binaural_moving_source`], [`render_binaural_trajectory`])
//!      plus 16-bit stereo PCM WAV serialization ([`write_stereo_wav`]).

use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, SQRT_2};

/// Reference acoustic sound pressure in air: $p_0 = 20\ \mu\text{Pa}$.
pub const P0_PA: f64 = 20e-6;

const P0_SQ: f64 = P0_PA * P0_PA;

/// Convert RMS acoustic pressure [Pa] to dB SPL (re $20\ \mu\text{Pa}$).
#[inline]
pub fn pa_to_db_spl(p_rms: f64) -> f64 {
    20.0 * (p_rms.max(1e-12) / P0_PA).log10()
}

/// Convert mean-square acoustic pressure [$\text{Pa}^2$] to dB SPL (re $20\ \mu\text{Pa}$).
#[inline]
pub fn pa2_to_db_spl(p_sq: f64) -> f64 {
    10.0 * (p_sq.max(1e-24) / P0_SQ).log10()
}

/// Convert dB SPL (re $20\ \mu\text{Pa}$) to RMS pressure [Pa].
#[inline]
pub fn db_spl_to_pa(spl_db: f64) -> f64 {
    P0_PA * 10f64.powf(spl_db / 20.0)
}

// =================================================================================================
// 1. Core Spectral & Time-Frequency DSP (Cooley-Tukey + Bluestein FFT, Windows, STFT, Weighting, 1/3-Oct)
// =================================================================================================

fn fft_radix2_inplace(buf: &mut [Complex64], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let angle = sign * 2.0 * PI / (len as f64);
        let w_step = Complex64::from_polar(1.0, angle);
        for i in (0..n).step_by(len) {
            let mut w = Complex64::new(1.0, 0.0);
            for k in 0..half {
                let u = buf[i + k];
                let v = buf[i + k + half] * w;
                buf[i + k] = u + v;
                buf[i + k + half] = u - v;
                w *= w_step;
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / (n as f64);
        for c in buf.iter_mut() {
            *c *= inv_n;
        }
    }
}

fn fft_core(buf: &mut [Complex64], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    if n.is_power_of_two() {
        fft_radix2_inplace(buf, inverse);
        return;
    }
    // Bluestein's chirp-Z algorithm for arbitrary length N in O(N log N).
    let sign = if inverse { 1.0 } else { -1.0 };
    let m = (2 * n - 1).next_power_of_two();
    let mut chirp = Vec::with_capacity(n);
    for k in 0..n {
        // Use modular reduction k^2 mod (2n) to keep phase arguments small and accurate for huge n.
        let k2 = ((k as u128 * k as u128) % (2 * n as u128)) as f64;
        let phi = sign * PI * k2 / (n as f64);
        chirp.push(Complex64::from_polar(1.0, phi));
    }

    let mut a = vec![Complex64::new(0.0, 0.0); m];
    let mut b = vec![Complex64::new(0.0, 0.0); m];
    for k in 0..n {
        a[k] = buf[k] * chirp[k];
    }
    b[0] = Complex64::new(1.0, 0.0);
    for k in 1..n {
        let c_conj = chirp[k].conj();
        b[k] = c_conj;
        b[m - k] = c_conj;
    }

    fft_radix2_inplace(&mut a, false);
    fft_radix2_inplace(&mut b, false);
    for k in 0..m {
        a[k] *= b[k];
    }
    fft_radix2_inplace(&mut a, true);

    let scale = if inverse { 1.0 / (n as f64) } else { 1.0 };
    for k in 0..n {
        buf[k] = a[k] * chirp[k] * scale;
    }
}

/// Forward discrete Fourier transform in place (arbitrary length $N$ in $O(N \log N)$).
pub fn fft(buf: &mut [Complex64]) {
    fft_core(buf, false);
}

/// Inverse discrete Fourier transform in place, scaled by $1/N$ (arbitrary length $N$ in $O(N \log N)$).
pub fn ifft(buf: &mut [Complex64]) {
    fft_core(buf, true);
}

/// One-sided real-input FFT returning the `n / 2 + 1` bins from DC to Nyquist for arbitrary length `n`.
pub fn rfft(samples: &[f64]) -> Vec<Complex64> {
    let n = samples.len();
    if n == 0 {
        return Vec::new();
    }
    let mut buf: Vec<Complex64> = samples.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    fft(&mut buf);
    buf.truncate(n / 2 + 1);
    buf
}

/// Inverse of [`rfft`], reconstructing a real time-domain sequence of length `len`.
pub fn irfft(spectrum: &[Complex64], len: usize) -> Vec<f64> {
    if len == 0 || spectrum.is_empty() {
        return vec![0.0; len];
    }
    let mut full = vec![Complex64::new(0.0, 0.0); len];
    let limit = (len / 2 + 1).min(spectrum.len());
    full[..limit].copy_from_slice(&spectrum[..limit]);
    full[0] = Complex64::new(full[0].re, 0.0);
    if len % 2 == 0 && len / 2 < full.len() {
        full[len / 2] = Complex64::new(full[len / 2].re, 0.0);
    }
    for k in 1..((len + 1) / 2) {
        if k < spectrum.len() {
            full[len - k] = full[k].conj();
        }
    }
    ifft(&mut full);
    full.into_iter().map(|c| c.re).collect()
}

/// Spectral analysis window functions.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum WindowKind {
    Rectangular,
    Hann,
    Hamming,
    BlackmanHarris,
    FlatTop,
    Kaiser(f64),
}

/// Window coefficients with exact coherent gain and equivalent noise bandwidth.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WindowSpec {
    pub coeffs: Vec<f64>,
    pub coherent_gain: f64,
    pub enbw_bins: f64,
}

fn bessel_i0(x: f64) -> f64 {
    let h = 0.5 * x;
    let h2 = h * h;
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..50 {
        let kf = k as f64;
        term *= h2 / (kf * kf);
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

/// Generate DFT-periodic analysis window coefficients and compute exact coherent gain & ENBW.
pub fn build_window(kind: WindowKind, len: usize) -> WindowSpec {
    if len == 0 {
        return WindowSpec { coeffs: Vec::new(), coherent_gain: 1.0, enbw_bins: 1.0 };
    }
    if len == 1 {
        return WindowSpec { coeffs: vec![1.0], coherent_gain: 1.0, enbw_bins: 1.0 };
    }
    let nf = len as f64;
    let coeffs: Vec<f64> = match kind {
        WindowKind::Rectangular => vec![1.0; len],
        WindowKind::Hann => (0..len).map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / nf).cos())).collect(),
        WindowKind::Hamming => (0..len).map(|i| 0.54 - 0.46 * (2.0 * PI * i as f64 / nf).cos()).collect(),
        WindowKind::BlackmanHarris => (0..len)
            .map(|i| {
                let phi = 2.0 * PI * i as f64 / nf;
                0.35875 - 0.48829 * phi.cos() + 0.14128 * (2.0 * phi).cos() - 0.01168 * (3.0 * phi).cos()
            })
            .collect(),
        WindowKind::FlatTop => (0..len)
            .map(|i| {
                let phi = 2.0 * PI * i as f64 / nf;
                0.21557895 - 0.41663158 * phi.cos() + 0.277263158 * (2.0 * phi).cos() - 0.083578947 * (3.0 * phi).cos()
                    + 0.006947368 * (4.0 * phi).cos()
            })
            .collect(),
        WindowKind::Kaiser(beta) => {
            let denom = bessel_i0(beta).max(1e-30);
            let m = (len - 1) as f64;
            (0..len)
                .map(|i| {
                    let r = 2.0 * (i as f64) / m - 1.0;
                    let arg = beta * (1.0 - r * r).max(0.0).sqrt();
                    bessel_i0(arg) / denom
                })
                .collect()
        }
    };
    let s1: f64 = coeffs.iter().sum();
    let s2: f64 = coeffs.iter().map(|w| w * w).sum();
    let coherent_gain = s1 / nf;
    let enbw_bins = if s1.abs() > 1e-30 { nf * s2 / (s1 * s1) } else { 1.0 };
    WindowSpec { coeffs, coherent_gain, enbw_bins }
}

/// Configuration for [`compute_stft`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StftConfig {
    pub window: WindowKind,
    pub win_len: usize,
    pub hop: usize,
    pub nfft: usize,
}

impl Default for StftConfig {
    fn default() -> Self {
        Self { window: WindowKind::Hann, win_len: 2048, hop: 512, nfft: 2048 }
    }
}

/// STFT spectrogram output.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StftResult {
    pub time_s: Vec<f64>,
    pub freq_hz: Vec<f64>,
    /// Magnitude [dB SPL re $20\ \mu\text{Pa}$] per `[frame][freq_bin]`.
    pub mag_db_spl: Vec<Vec<f64>>,
    /// One-sided power spectral density [$\text{Pa}^2/\text{Hz}$] per `[frame][freq_bin]`.
    pub psd_pa2_hz: Vec<Vec<f64>>,
    pub enbw_hz: f64,
    pub coherent_gain: f64,
}

/// Compute Short-Time Fourier Transform (STFT) spectrogram.
pub fn compute_stft(samples: &[f64], fs: f64, cfg: &StftConfig) -> Result<StftResult, String> {
    if fs <= 0.0 || !fs.is_finite() {
        return Err("sample rate fs must be positive and finite".into());
    }
    if cfg.win_len == 0 || cfg.hop == 0 || cfg.nfft < cfg.win_len {
        return Err("invalid STFT dimensions: require 0 < win_len <= nfft and hop > 0".into());
    }
    if samples.len() < cfg.win_len {
        return Err("signal shorter than STFT window length".into());
    }
    let win = build_window(cfg.window, cfg.win_len);
    let s1 = (win.coherent_gain * cfg.win_len as f64).max(1e-30);
    let s2: f64 = win.coeffs.iter().map(|w| w * w).sum::<f64>().max(1e-30);
    let n_bins = cfg.nfft / 2 + 1;
    let df = fs / (cfg.nfft as f64);
    let freq_hz: Vec<f64> = (0..n_bins).map(|k| k as f64 * df).collect();
    let enbw_hz = win.enbw_bins * df;

    let mut time_s = Vec::new();
    let mut mag_db_spl = Vec::new();
    let mut psd_pa2_hz = Vec::new();
    let mut buf = vec![Complex64::new(0.0, 0.0); cfg.nfft];

    let mut start = 0usize;
    while start + cfg.win_len <= samples.len() {
        time_s.push((start as f64 + 0.5 * cfg.win_len as f64) / fs);
        for (i, (&x, &w)) in samples[start..start + cfg.win_len].iter().zip(&win.coeffs).enumerate() {
            buf[i] = Complex64::new(x * w, 0.0);
        }
        for b in &mut buf[cfg.win_len..] {
            *b = Complex64::new(0.0, 0.0);
        }
        fft(&mut buf);

        let mut frame_db = Vec::with_capacity(n_bins);
        let mut frame_psd = Vec::with_capacity(n_bins);
        for (k, c) in buf.iter().take(n_bins).enumerate() {
            let norm2 = c.norm_sqr();
            let one_sided_factor = if k == 0 || (cfg.nfft % 2 == 0 && k == cfg.nfft / 2) { 1.0 } else { 2.0 };
            let psd = one_sided_factor * norm2 / (fs * s2);
            // Coherent-gain-normalized RMS amplitude for sinusoidal tones.
            let amp_scale = if k == 0 || (cfg.nfft % 2 == 0 && k == cfg.nfft / 2) { 1.0 } else { SQRT_2 };
            let p_rms = amp_scale * norm2.sqrt() / s1;
            frame_psd.push(psd);
            frame_db.push(pa_to_db_spl(p_rms));
        }
        mag_db_spl.push(frame_db);
        psd_pa2_hz.push(frame_psd);
        start += cfg.hop;
    }

    Ok(StftResult { time_s, freq_hz, mag_db_spl, psd_pa2_hz, enbw_hz, coherent_gain: win.coherent_gain })
}

/// IEC 61672-1 / ANSI S1.42 frequency weighting curves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Weighting {
    A,
    B,
    C,
    Z,
}

/// Exact IEC 61672-1 / ANSI S1.42 frequency weighting gain in dB (normalized to 0.0 dB at 1 kHz).
pub fn weighting_db(freq_hz: f64, w: Weighting) -> f64 {
    if matches!(w, Weighting::Z) {
        return 0.0;
    }
    if freq_hz <= 0.0 || !freq_hz.is_finite() {
        return -300.0;
    }
    const F1: f64 = 20.598997;
    const F2: f64 = 107.65265;
    const F3: f64 = 737.86223;
    const F4: f64 = 12194.217;
    const FB: f64 = 158.48932;

    let raw = |f: f64| -> f64 {
        let f2 = f * f;
        match w {
            Weighting::A => {
                (F4 * F4 * f2 * f2) / ((f2 + F1 * F1) * ((f2 + F2 * F2) * (f2 + F3 * F3)).sqrt() * (f2 + F4 * F4))
            }
            Weighting::B => (F4 * F4 * f2 * f) / ((f2 + F1 * F1) * (f2 + FB * FB).sqrt() * (f2 + F4 * F4)),
            Weighting::C => (F4 * F4 * f2) / ((f2 + F1 * F1) * (f2 + F4 * F4)),
            Weighting::Z => 1.0,
        }
    };
    let r = raw(freq_hz);
    let r_ref = raw(1000.0);
    20.0 * ((r / r_ref).max(1e-15)).log10()
}

/// Compute frequency-weighted equivalent continuous sound pressure level $L_{eq}$ [dB re $20\ \mu\text{Pa}$].
pub fn equivalent_level(samples: &[f64], fs: f64, w: Weighting) -> f64 {
    if samples.is_empty() || fs <= 0.0 {
        return -200.0;
    }
    if matches!(w, Weighting::Z) {
        let mean_sq = samples.iter().map(|v| v * v).sum::<f64>() / (samples.len() as f64);
        return pa2_to_db_spl(mean_sq);
    }
    let (psd, df, _) = power_spectral_density_welch(samples, fs);
    let weighted_sq: f64 = psd
        .iter()
        .enumerate()
        .skip(1)
        .map(|(k, &p)| {
            let f = k as f64 * df;
            let gain2 = 10f64.powf(weighting_db(f, w) / 10.0);
            p * df * gain2
        })
        .sum();
    pa2_to_db_spl(weighted_sq)
}

/// Welch / Hann-windowed one-sided PSD (`Pa^2/Hz`) with `df <= ~1 Hz` resolution.
fn power_spectral_density_welch(samples: &[f64], fs: f64) -> (Vec<f64>, f64, usize) {
    let n = samples.len();
    if n == 0 {
        return (vec![0.0], fs, 1);
    }
    let min_nfft = (fs / 0.8).ceil().max(2048.0) as usize;
    if n <= 65536 {
        let nfft = n.max(min_nfft).next_power_of_two();
        let win = build_window(WindowKind::Hann, n);
        let s2: f64 = win.coeffs.iter().map(|w| w * w).sum::<f64>().max(1e-30);
        let mut buf = vec![Complex64::new(0.0, 0.0); nfft];
        for (i, (&x, &w)) in samples.iter().zip(&win.coeffs).enumerate() {
            buf[i] = Complex64::new(x * w, 0.0);
        }
        fft(&mut buf);
        let n_bins = nfft / 2 + 1;
        let mut psd = Vec::with_capacity(n_bins);
        for (k, c) in buf.iter().take(n_bins).enumerate() {
            let factor = if k == 0 || k == nfft / 2 { 1.0 } else { 2.0 };
            psd.push(factor * c.norm_sqr() / (fs * s2));
        }
        (psd, fs / (nfft as f64), nfft)
    } else {
        let win_len = 65536usize.min(n);
        let hop = win_len / 2;
        let win = build_window(WindowKind::Hann, win_len);
        let s2: f64 = win.coeffs.iter().map(|w| w * w).sum::<f64>().max(1e-30);
        let n_bins = win_len / 2 + 1;
        let mut psd = vec![0.0; n_bins];
        let mut buf = vec![Complex64::new(0.0, 0.0); win_len];
        let mut count = 0usize;
        let mut st = 0usize;
        while st + win_len <= n {
            for (i, (&x, &w)) in samples[st..st + win_len].iter().zip(&win.coeffs).enumerate() {
                buf[i] = Complex64::new(x * w, 0.0);
            }
            fft(&mut buf);
            for (k, c) in buf.iter().take(n_bins).enumerate() {
                let factor = if k == 0 || k == win_len / 2 { 1.0 } else { 2.0 };
                psd[k] += factor * c.norm_sqr() / (fs * s2);
            }
            count += 1;
            st += hop;
        }
        let inv = 1.0 / (count.max(1) as f64);
        for p in &mut psd {
            *p *= inv;
        }
        (psd, fs / (win_len as f64), win_len)
    }
}

/// ANSI S1.11 / IEC 61260 fractional-octave grids.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OctaveGrid {
    /// 28 one-third octave bands: 25 Hz to 12.5 kHz (the grid of the Zwicker method).
    Iso532ThirdOctave,
    /// 32 one-third octave bands: 16 Hz to 20 kHz.
    ExtendedThirdOctave,
    /// 11 full (1/1) octave bands: 16 Hz to 16 kHz.
    Octave1_1,
}

/// Output of 1/3-octave or 1/1-octave band spectral analysis.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThirdOctaveResult {
    pub nominal_hz: Vec<f64>,
    pub exact_hz: Vec<f64>,
    pub band_pa2: Vec<f64>,
    pub band_db_spl: Vec<f64>,
    pub band_dba: Vec<f64>,
    pub overall_db_spl: f64,
    pub overall_dba: f64,
}

const ISO532_NOMINAL_28: [f64; 28] = [
    25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0,
    1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0, 10000.0, 12500.0,
];

const EXTENDED_NOMINAL_32: [f64; 32] = [
    16.0, 20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0,
    800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0, 10000.0, 12500.0, 16000.0,
    20000.0,
];

const OCTAVE1_1_NOMINAL_11: [f64; 11] =
    [16.0, 31.5, 63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0];

/// One 2nd-order digital biquad section in Direct Form II Transposed:
/// `y[n] = b0 * x[n] + s0; s0 = b1 * x[n] - a1 * y[n] + s1; s1 = b2 * x[n] - a2 * y[n]`.
#[derive(Clone, Copy)]
struct BiquadSec {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl BiquadSec {
    #[inline]
    fn freq_mag(&self, omega: f64) -> f64 {
        let z_inv = num_complex::Complex64::from_polar(1.0, -omega);
        let z_inv2 = z_inv * z_inv;
        let num = self.b0 + self.b1 * z_inv + self.b2 * z_inv2;
        let den = 1.0 + self.a1 * z_inv + self.a2 * z_inv2;
        (num / den).norm()
    }
}

/// Designs a 6th-order Butterworth digital bandpass filter (3 cascaded biquads via bilinear
/// transform of the 3rd-order Butterworth low-pass prototype) centered at `f0` [Hz] with
/// pre-warped band edges `f1` < `f0` < `f2` < `0.5 * fs`.
///
/// Places the $-3.01\text{ dB}$ half-power cutoffs at the exact IEC 61260-1 band edges (`f1`, `f2`)
/// and normalizes exact unity gain (`0.000 dB`) at `f0`. The 3rd-order Butterworth prototype has
/// theoretical equivalent noise bandwidth ratio $\pi / 3 \approx 1.0472$ relative to `f2 - f1`.
fn design_butterworth6_bandpass(f0: f64, f1: f64, f2: f64, fs: f64) -> [BiquadSec; 3] {
    let w1 = (PI * f1 / fs).tan();
    let w2 = (PI * f2 / fs).tan();
    let w0_sq = w1 * w2;
    let dw = (w2 - w1).max(1e-12);

    // Section 0: real LP prototype pole p = -1 -> u^2 + dw*u + w0^2 = 0
    let a0 = 1.0 + dw + w0_sq;
    let mut s0 = BiquadSec {
        b0: dw / a0,
        b1: 0.0,
        b2: -dw / a0,
        a1: 2.0 * (w0_sq - 1.0) / a0,
        a2: (1.0 - dw + w0_sq) / a0,
    };

    // Sections 1 & 2: complex LP prototype pole pair p = -1/2 ± j*sqrt(3)/2 -> u^2 - p*dw*u + w0^2 = 0
    let p = num_complex::Complex64::new(-0.5, 0.75_f64.sqrt());
    let pdw = p * dw;
    let disc = (pdw * pdw - 4.0 * w0_sq).sqrt();
    let r1 = 0.5 * (pdw + disc);
    let r2 = 0.5 * (pdw - disc);
    let make_sec = |s: num_complex::Complex64| -> BiquadSec {
        let re = s.re;
        let m2 = s.norm_sqr();
        let d = 1.0 - 2.0 * re + m2;
        BiquadSec {
            b0: dw / d,
            b1: 0.0,
            b2: -dw / d,
            a1: 2.0 * (m2 - 1.0) / d,
            a2: (1.0 + 2.0 * re + m2) / d,
        }
    };
    let mut s1 = make_sec(r1);
    let mut s2 = make_sec(r2);

    // Exact unity-gain normalization at f0
    let omega0 = 2.0 * PI * f0 / fs;
    let g0 = s0.freq_mag(omega0).max(1e-30);
    s0.b0 /= g0;
    s0.b2 /= g0;
    let g12 = (s1.freq_mag(omega0) * s2.freq_mag(omega0)).max(1e-30);
    let sc = 1.0 / g12.sqrt();
    s1.b0 *= sc;
    s1.b2 *= sc;
    s2.b0 *= sc;
    s2.b2 *= sc;
    [s0, s1, s2]
}

/// Filters `samples` through a 3-biquad bandpass section bank and returns steady-state mean-square
/// pressure [Pa^2] after skipping the filter ring-up transient.
fn filter_bank_band_pa2(samples: &[f64], fs: f64, f0: f64, bw_eff: f64, secs: &[BiquadSec; 3]) -> f64 {
    let n = samples.len();
    if n == 0 {
        return 0.0;
    }
    // ~5 filter time constants (tau = 1 / (pi * bw_eff * f0)) settle the step transient below -43 dB.
    let tau_s = 1.0 / (PI * bw_eff * f0).max(1e-6);
    let n_settle = ((5.0 * tau_s * fs).ceil() as usize).min(n / 2);
    let mut st0 = [0.0_f64; 2];
    let mut st1 = [0.0_f64; 2];
    let mut st2 = [0.0_f64; 2];
    let mut sum_sq = 0.0_f64;

    for (i, &x) in samples.iter().enumerate() {
        let y0 = secs[0].b0 * x + st0[0];
        st0[0] = secs[0].b1 * x - secs[0].a1 * y0 + st0[1];
        st0[1] = secs[0].b2 * x - secs[0].a2 * y0;

        let y1 = secs[1].b0 * y0 + st1[0];
        st1[0] = secs[1].b1 * y0 - secs[1].a1 * y1 + st1[1];
        st1[1] = secs[1].b2 * y0 - secs[1].a2 * y1;

        let y2 = secs[2].b0 * y1 + st2[0];
        st2[0] = secs[2].b1 * y1 - secs[2].a1 * y2 + st2[1];
        st2[1] = secs[2].b2 * y1 - secs[2].a2 * y2;

        if i >= n_settle {
            sum_sq += y2 * y2;
        }
    }
    let count = (n - n_settle).max(1) as f64;
    sum_sq / count
}

/// Compute the 28-band (25 Hz – 12.5 kHz) 1/3-octave spectrum (base-10 ANSI S1.11).
pub fn third_octave_spectrum(samples: &[f64], fs: f64) -> ThirdOctaveResult {
    octave_band_spectrum(samples, fs, OctaveGrid::Iso532ThirdOctave, false)
}

/// Compute 1/3-octave or 1/1-octave band spectrum with base-10 (`base2 = false`) or base-2 (`base2 = true`)
/// exact ANSI S1.11 / IEC 61260 center frequencies using a time-domain IEC 61260 Class 1 6th-order
/// Butterworth (3 cascaded biquads) bandpass filter bank measuring steady-state RMS after settle.
pub fn octave_band_spectrum(samples: &[f64], fs: f64, grid: OctaveGrid, base2: bool) -> ThirdOctaveResult {
    let (nominal, idx_1k, is_third): (&[f64], isize, bool) = match grid {
        OctaveGrid::Iso532ThirdOctave => (&ISO532_NOMINAL_28, 16, true),
        OctaveGrid::ExtendedThirdOctave => (&EXTENDED_NOMINAL_32, 18, true),
        OctaveGrid::Octave1_1 => (&OCTAVE1_1_NOMINAL_11, 6, false),
    };
    let g = if base2 { 2.0 } else { 10f64.powf(0.3) };
    let exact_hz: Vec<f64> = (0..nominal.len())
        .map(|i| {
            let k = (i as isize - idx_1k) as f64;
            if is_third { 1000.0 * g.powf(k / 3.0) } else { 1000.0 * g.powf(k) }
        })
        .collect();

    if samples.is_empty() || fs <= 0.0 {
        let n = nominal.len();
        return ThirdOctaveResult {
            nominal_hz: nominal.to_vec(),
            exact_hz,
            band_pa2: vec![0.0; n],
            band_db_spl: vec![-200.0; n],
            band_dba: vec![-200.0; n],
            overall_db_spl: -200.0,
            overall_dba: -200.0,
        };
    }

    // Exact IEC 61260-1 band edges: half-power (-3.01 dB) cutoffs at f0 / half_band and f0 * half_band,
    // clamped cleanly below Nyquist (0.495 * fs) while preserving unity gain at f0.
    let half_band = if is_third { g.powf(1.0 / 6.0) } else { g.sqrt() };
    let bw_nom = half_band - 1.0 / half_band;
    let f_nyq_lim = 0.495 * fs;

    let mut band_pa2 = Vec::with_capacity(exact_hz.len());
    let mut band_db_spl = Vec::with_capacity(exact_hz.len());
    let mut band_dba = Vec::with_capacity(exact_hz.len());

    for &f0 in &exact_hz {
        let f1 = f0 / half_band;
        let f2 = (f0 * half_band).min(f_nyq_lim);
        if f0 <= 0.0 || f0 >= f_nyq_lim || f1 >= f_nyq_lim || f2 <= f1 {
            band_pa2.push(0.0);
            band_db_spl.push(-200.0);
            band_dba.push(-200.0);
            continue;
        }
        let secs = design_butterworth6_bandpass(f0, f1, f2, fs);
        let p2 = filter_bank_band_pa2(samples, fs, f0, bw_nom, &secs);
        let p2_a = p2 * 10f64.powf(weighting_db(f0, Weighting::A) / 10.0);
        band_pa2.push(p2);
        band_db_spl.push(pa2_to_db_spl(p2));
        band_dba.push(pa2_to_db_spl(p2_a));
    }

    let tot_pa2: f64 = band_pa2.iter().sum();
    let tot_pa2_a: f64 = band_dba.iter().map(|&db| P0_SQ * 10f64.powf(db / 10.0)).sum();
    ThirdOctaveResult {
        nominal_hz: nominal.to_vec(),
        exact_hz,
        band_pa2,
        band_db_spl,
        band_dba,
        overall_db_spl: pa2_to_db_spl(tot_pa2),
        overall_dba: pa2_to_db_spl(tot_pa2_a),
    }
}

// =================================================================================================
// 2. Stationary & Time-Varying Zwicker Loudness (method of ISO 532-1 / DIN 45631)
// =================================================================================================

/// Acoustic field incidence for Zwicker loudness.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FieldType {
    Free,
    Diffuse,
}

/// Output of the stationary Zwicker loudness calculation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoudnessResult {
    /// Total loudness $N$ [sone].
    pub loudness_sone: f64,
    /// Loudness level $L_N$ [phon].
    pub loudness_phon: f64,
    /// Specific loudness $N'(z)$ [sone/Bark] at the 240 grid points $0.1, 0.2, \dots, 24.0$ Bark.
    pub specific_loudness: Vec<f64>,
    /// Critical band rate axis $0.1, 0.2, \dots, 24.0$ [Bark].
    pub bark_grid: Vec<f64>,
    /// Core specific loudness $N'_M$ [sone/Bark] across the 20 critical bands.
    pub core_loudness: Vec<f64>,
}

/// Output of the time-varying Zwicker loudness calculation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TimeVaryingLoudnessResult {
    pub time_s: Vec<f64>,
    pub loudness_sone: Vec<f64>,
    pub loudness_phon: Vec<f64>,
    /// Loudness exceeded 5% of the measurement time (95th percentile) [sone].
    pub n5: f64,
    /// Median loudness exceeded 50% of the time [sone].
    pub n50: f64,
    /// Maximum instantaneous loudness [sone].
    pub n_max: f64,
}

// Zwicker stationary-loudness tables. The values are the DATA statements of the BASIC program
// printed in full in E. Zwicker, H. Fastl, U. Widmann, K. Kurakata, S. Kuwano and S. Namba,
// "Program for calculating loudness according to DIN 45631 (ISO 532B)", J. Acoust. Soc. Jpn. (E)
// 12(1), 39-42 (1991), doi:10.1250/ast.12.39 (open access on J-STAGE); the method itself is
// Zwicker, Acustica 10, 304-308 (1960) and Zwicker & Fastl, "Psychoacoustics: Facts and Models".
// Each table below was checked entry by entry against that listing.

/// Ranges of 1/3-octave band levels [dB] for the low-frequency correction by the equal-loudness
/// contours (`RAP` in the 1991 listing).
const RAP: [f64; 8] = [45.0, 55.0, 65.0, 71.0, 80.0, 90.0, 100.0, 120.0];

/// Reduction [dB] of the lowest 11 one-third-octave band levels within the eight ranges of `RAP`
/// (`DLL` in the 1991 listing; rows follow `RAP`).
const DLL: [[f64; 11]; 8] = [
    [-32.0, -24.0, -16.0, -10.0, -5.0, 0.0, -7.0, -3.0, 0.0, -2.0, 0.0],
    [-29.0, -22.0, -15.0, -10.0, -4.0, 0.0, -7.0, -2.0, 0.0, -2.0, 0.0],
    [-27.0, -19.0, -14.0, -9.0, -4.0, 0.0, -6.0, -2.0, 0.0, -2.0, 0.0],
    [-25.0, -17.0, -12.0, -9.0, -3.0, 0.0, -5.0, -2.0, 0.0, -2.0, 0.0],
    [-23.0, -16.0, -11.0, -7.0, -3.0, 0.0, -4.0, -1.0, 0.0, -1.0, 0.0],
    [-20.0, -14.0, -10.0, -6.0, -3.0, 0.0, -4.0, -1.0, 0.0, -1.0, 0.0],
    [-18.0, -12.0, -9.0, -6.0, -2.0, 0.0, -3.0, -1.0, 0.0, -1.0, 0.0],
    [-15.0, -10.0, -8.0, -4.0, -2.0, 0.0, -3.0, -1.0, 0.0, -1.0, 0.0],
];

/// Critical-band level [dB] at the absolute threshold without the ear transmission characteristic
/// (`LTQ` in the 1991 listing).
const LTQ_CB: [f64; 20] =
    [30.0, 18.0, 12.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0];

/// Level correction [dB] for the transmission characteristic of the ear (`A0` in the 1991 listing).
const A0_CB: [f64; 20] =
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5, -1.6, -3.2, -5.4, -5.6, -4.0, -1.5, 2.0, 5.0, 12.0];

/// Level difference [dB] between free and diffuse sound fields (`DDF` in the 1991 listing).
const DDF_CB: [f64; 20] =
    [0.0, 0.0, 0.5, 0.9, 1.2, 1.6, 2.3, 2.8, 3.0, 2.0, 0.0, -1.4, -2.0, -1.9, -1.0, 0.5, 3.0, 4.0, 4.3, 4.0];

/// Adaptation [dB] of the 1/3-octave band levels to the corresponding critical-band level
/// (`DCB` in the 1991 listing).
const DCB_CB: [f64; 20] =
    [-0.25, -0.6, -0.8, -0.8, -0.5, 0.0, 0.5, 1.1, 1.5, 1.7, 1.8, 1.8, 1.7, 1.6, 1.4, 1.2, 0.8, 0.5, 0.0, -0.5];

/// Upper limits [Bark] of the approximated critical bands (`ZUP` in the 1991 listing).
const ZUP: [f64; 21] = [
    0.9, 1.8, 2.8, 3.5, 4.4, 5.4, 6.6, 7.9, 9.2, 10.6, 12.3, 13.8, 15.2, 16.7, 18.1, 19.3, 20.6, 21.8, 22.7, 23.6, 24.0,
];

/// Ranges of specific loudness [sone/Bark] for the steepness of the upper slopes (`RNS` in the 1991
/// listing).
const RNS: [f64; 18] =
    [21.5, 18.0, 15.1, 11.5, 9.0, 6.1, 4.4, 3.1, 2.13, 1.36, 0.82, 0.42, 0.30, 0.22, 0.15, 0.10, 0.035, 0.0];

/// Steepness of the upper slopes of the specific-loudness pattern [sone/Bark] for the ranges `RNS`
/// as a function of the critical-band number (`USL` in the 1991 listing).
const USL: [[f64; 8]; 18] = [
    [13.00, 8.20, 6.30, 5.50, 5.50, 5.50, 5.50, 5.50],
    [9.00, 7.50, 6.00, 5.10, 4.50, 4.50, 4.50, 4.50],
    [7.80, 6.70, 5.60, 4.90, 4.40, 3.90, 3.90, 3.90],
    [6.20, 5.40, 4.60, 4.00, 3.50, 3.20, 3.20, 3.20],
    [4.50, 3.80, 3.60, 3.20, 2.90, 2.70, 2.70, 2.70],
    [3.70, 3.00, 2.80, 2.35, 2.20, 2.20, 2.20, 2.20],
    [2.90, 2.30, 2.10, 1.90, 1.80, 1.70, 1.70, 1.70],
    [2.40, 1.70, 1.50, 1.35, 1.30, 1.30, 1.30, 1.30],
    [1.95, 1.45, 1.30, 1.15, 1.10, 1.10, 1.10, 1.10],
    [1.50, 1.20, 0.94, 0.86, 0.82, 0.82, 0.82, 0.82],
    [0.72, 0.67, 0.64, 0.63, 0.62, 0.62, 0.62, 0.62],
    [0.59, 0.53, 0.51, 0.50, 0.42, 0.42, 0.42, 0.42],
    [0.40, 0.33, 0.26, 0.24, 0.22, 0.22, 0.22, 0.22],
    [0.27, 0.21, 0.20, 0.18, 0.17, 0.17, 0.17, 0.17],
    [0.16, 0.15, 0.14, 0.12, 0.11, 0.11, 0.11, 0.11],
    [0.12, 0.11, 0.10, 0.08, 0.08, 0.08, 0.08, 0.08],
    [0.09, 0.08, 0.07, 0.06, 0.06, 0.06, 0.06, 0.05],
    [0.06, 0.05, 0.03, 0.02, 0.02, 0.02, 0.02, 0.02],
];

/// Convert Zwicker loudness $N$ [sone] to loudness level $L_N$ [phon].
///
/// $L_N = 40 + 10\log_2 N$ for $N \ge 1$ and $L_N = 40\,(N + 0.0005)^{0.35}$ below 1 sone
/// (Zwicker & Fastl, *Psychoacoustics*; the same expression is in the 1991 listing cited at `RAP`).
pub fn sone_to_phon(sone: f64) -> f64 {
    if sone <= 0.0 {
        return 0.0;
    }
    if sone >= 1.0 { 40.0 + 10.0 * sone.log2() } else { 40.0 * (sone + 0.0005).powf(0.35) }
}

/// Convert loudness level $L_N$ [phon] to Zwicker loudness $N$ [sone] (inverse of [`sone_to_phon`]).
pub fn phon_to_sone(phon: f64) -> f64 {
    if phon <= 0.0 {
        return 0.0;
    }
    if phon >= 40.0 { 2f64.powf((phon - 40.0) / 10.0) } else { ((phon / 40.0).powf(1.0 / 0.35) - 0.0005).max(0.0) }
}

/// Compute stationary Zwicker loudness (method of ISO 532-1 / DIN 45631) from 28 one-third octave band levels
/// (nominal centers 25 Hz to 12.5 kHz, dB SPL re $20\ \mu\text{Pa}$).
pub fn zwicker_loudness_from_bands(band_spl_28: &[f64; 28], field: FieldType) -> LoudnessResult {
    let mut ti = [0.0f64; 11];
    for i in 0..11 {
        let mut j = 0usize;
        while j < 7 && band_spl_28[i] > RAP[j] - DLL[j][i] {
            j += 1;
        }
        let xp = band_spl_28[i] + DLL[j][i];
        ti[i] = 10f64.powf(0.1 * xp);
    }

    let gi = [ti[0..6].iter().sum::<f64>(), ti[6..9].iter().sum::<f64>(), ti[9..11].iter().sum::<f64>()];
    let mut le = [0.0f64; 20];
    for m in 0..3 {
        le[m] = if gi[m] > 0.0 { 10.0 * gi[m].log10() } else { -100.0 };
    }
    le[3..20].copy_from_slice(&band_spl_28[11..28]);

    let mut nm = [0.0f64; 21];
    const S_THR: f64 = 0.25;
    for i in 0..20 {
        let mut l_corr = le[i] - A0_CB[i];
        if matches!(field, FieldType::Diffuse) {
            l_corr += DDF_CB[i];
        }
        if l_corr > LTQ_CB[i] {
            let l_cb = l_corr - DCB_CB[i];
            let mp1 = 0.0635 * 10f64.powf(0.025 * LTQ_CB[i]);
            let mp2 = (1.0 - S_THR + S_THR * 10f64.powf(0.1 * (l_cb - LTQ_CB[i]))).powf(0.25) - 1.0;
            nm[i] = (mp1 * mp2).max(0.0);
        }
    }
    let korry = (0.4 + 0.32 * nm[0].powf(0.2)).min(1.0);
    nm[0] *= korry;

    let mut specific_loudness = vec![0.0f64; 240];
    let bark_grid: Vec<f64> = (1..=240).map(|k| k as f64 * 0.1).collect();
    let mut n_tot = 0.0f64;
    let mut z1 = 0.0f64;
    let mut n1 = 0.0f64;

    // Accumulate exact piecewise-linear bin-averaged integral over each [0.1*k, 0.1*(k+1)] Bark bin
    // divided by 0.1 so that sum(specific_loudness) * 0.1 == n_tot to floating-point precision.
    let mut add_bin_avg = |za: f64, zb: f64, na: f64, nb: f64| {
        if zb <= za {
            return;
        }
        let slope = (nb - na) / (zb - za);
        let k_lo = (za * 10.0).floor().clamp(0.0, 239.0) as usize;
        let k_hi = (zb * 10.0 + 1e-12).floor().clamp(0.0, 239.0) as usize;
        for (k, slot) in specific_loudness[k_lo..=k_hi].iter_mut().enumerate() {
            let bin_idx = k_lo + k;
            let bl = 0.1 * bin_idx as f64;
            let bh = 0.1 * (bin_idx + 1) as f64;
            let a = za.max(bl);
            let b = zb.min(bh);
            if b > a {
                let fa = na + (a - za) * slope;
                let fb = na + (b - za) * slope;
                *slot += 0.5 * (fa + fb) * (b - a) / 0.1;
            }
        }
    };

    for i in 0..21 {
        let zup_i = ZUP[i];
        let ig = i.saturating_sub(1).min(7);
        if n1 > nm[i] {
            let mut j = 0usize;
            while z1 < zup_i - 1e-9 && n1 > nm[i] {
                while j < 17 && n1 <= RNS[j] + 1e-12 {
                    j += 1;
                }
                let mut n2 = RNS[j].max(nm[i]);
                let slope = USL[j][ig];
                let mut dz = (n1 - n2) / slope;
                let mut z2 = z1 + dz;
                if z2 > zup_i {
                    z2 = zup_i;
                    dz = z2 - z1;
                    n2 = n1 - dz * slope;
                }
                n_tot += dz * 0.5 * (n1 + n2);
                add_bin_avg(z1, z2, n1, n2);
                z1 = z2;
                n1 = n2;
            }
        }
        if z1 < zup_i - 1e-9 {
            let z2 = zup_i;
            let n2 = nm[i];
            let dz = z2 - z1;
            n_tot += dz * n2;
            add_bin_avg(z1, z2, n2, n2);
            z1 = z2;
            n1 = n2;
        }
    }

    LoudnessResult {
        loudness_sone: n_tot,
        loudness_phon: sone_to_phon(n_tot),
        specific_loudness,
        bark_grid,
        core_loudness: nm[0..20].to_vec(),
    }
}

/// Compute stationary Zwicker loudness (method of ISO 532-1 / DIN 45631) from a time-domain signal [Pa].
pub fn zwicker_loudness(samples: &[f64], fs: f64, field: FieldType) -> LoudnessResult {
    let spec = third_octave_spectrum(samples, fs);
    let mut arr = [-200.0f64; 28];
    for (i, &v) in spec.band_db_spl.iter().take(28).enumerate() {
        arr[i] = v;
    }
    zwicker_loudness_from_bands(&arr, field)
}

fn percentile_sorted(sorted: &[f64], q_pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = (q_pct / 100.0).clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Compute time-varying Zwicker loudness (ISO 532-1:2017 Clause 6 time-domain processing).
///
/// Filters `samples` [Pa] through 28 base-10 1/3-octave 6th-order Butterworth IIR bandpass filters
/// with exact IEC 61260-1 $-3.01\text{ dB}$ band edges, extracts exact RMS band envelopes via
/// squaring ($y^2$) + 3 cascaded 1-pole low-pass stages ($\tau = 2\text{ ms}$ each) + square root,
/// evaluates instantaneous specific loudness at $0.5\text{ ms}$ internal sub-steps, and passes all
/// 240 Bark channels through Zwicker's nonlinear two-capacitor diode `R1-R2-C1-C2` post-masking
/// circuit (attack $\tau_a = 0.5\text{ ms}$, short-impulse fast decay $\tau_1 = 3.5\text{ ms}$,
/// slow storage decay $\tau_2 = 70\text{ ms}$; Fastl & Zwicker, *Psychoacoustics*, 3rd ed., 2007).
/// Output frames are emitted every $2\text{ ms}$.
pub fn loudness_time_varying(samples: &[f64], fs: f64, field: FieldType) -> TimeVaryingLoudnessResult {
    if samples.is_empty() || fs <= 0.0 {
        return TimeVaryingLoudnessResult {
            time_s: Vec::new(),
            loudness_sone: Vec::new(),
            loudness_phon: Vec::new(),
            n5: 0.0,
            n50: 0.0,
            n_max: 0.0,
        };
    }

    // 28 base-10 1/3-octave 6th-order Butterworth bandpass filters with exact IEC 61260-1 band edges.
    let g = 10f64.powf(0.3);
    let half_band = g.powf(1.0 / 6.0);
    let f_nyq_lim = 0.495 * fs;
    let mut banks: [Option<[BiquadSec; 3]>; 28] = [None; 28];
    for (i, slot) in banks.iter_mut().enumerate() {
        let f0 = 1000.0 * g.powf((i as f64 - 16.0) / 3.0);
        let f1 = f0 / half_band;
        let f2 = (f0 * half_band).min(f_nyq_lim);
        if f0 > 0.0 && f0 < f_nyq_lim && f1 < f_nyq_lim && f2 > f1 {
            *slot = Some(design_butterworth6_bandpass(f0, f1, f2, fs));
        }
    }

    // Per-band 3-biquad filter states and 3-pole 2 ms RMS low-pass detector states on y^2.
    let mut bq_st = [[[0.0_f64; 2]; 3]; 28];
    let mut lp_st = [[0.0_f64; 3]; 28];
    let alpha_lp = 1.0 - (-1.0 / (fs * 0.002)).exp();

    // Sub-step every 0.5 ms internally and emit output frames every 2 ms.
    let sub_hop = ((0.0005 * fs).round() as usize).max(1);
    let hop = ((0.002 * fs).round() as usize).max(1);

    // Zwicker nonlinear two-capacitor diode R1-R2-C1-C2 post-masking circuit states (240 Bark channels).
    const TAU_A: f64 = 0.0005;
    const TAU_1: f64 = 0.0035;
    const TAU_2: f64 = 0.070;
    let mut u1 = [0.0_f64; 240];
    let mut u2 = [0.0_f64; 240];

    let n = samples.len();
    // Pre-warm the filter bank and RMS detector with a Hann-tapered odd point-reflection prefix
    // to eliminate artificial t = 0 step-onset spectral splatter on stationary signals while leaving
    // signals that begin from silence (impulses / tone bursts) untouched.
    let n_pre = ((0.025 * fs).round() as usize).min(n.saturating_sub(1));
    if n_pre > 0 {
        for idx in 0..n_pre {
            let k = n_pre - idx;
            let w = 0.5 * (1.0 - (PI * idx as f64 / n_pre as f64).cos());
            let x = w * (2.0 * samples[0] - samples[k]);
            for b in 0..28 {
                if let Some(secs) = &banks[b] {
                    let s = &mut bq_st[b];
                    let y0 = secs[0].b0 * x + s[0][0];
                    s[0][0] = secs[0].b1 * x - secs[0].a1 * y0 + s[0][1];
                    s[0][1] = secs[0].b2 * x - secs[0].a2 * y0;

                    let y1 = secs[1].b0 * y0 + s[1][0];
                    s[1][0] = secs[1].b1 * y0 - secs[1].a1 * y1 + s[1][1];
                    s[1][1] = secs[1].b2 * y0 - secs[1].a2 * y1;

                    let y2 = secs[2].b0 * y1 + s[2][0];
                    s[2][0] = secs[2].b1 * y1 - secs[2].a1 * y2 + s[2][1];
                    s[2][1] = secs[2].b2 * y1 - secs[2].a2 * y2;

                    let lp = &mut lp_st[b];
                    lp[0] += alpha_lp * (y2 * y2 - lp[0]);
                    lp[1] += alpha_lp * (lp[0] - lp[1]);
                    lp[2] += alpha_lp * (lp[1] - lp[2]);
                }
            }
        }
        let mut band_db0 = [-200.0_f64; 28];
        for b in 0..28 {
            if banks[b].is_some() {
                band_db0[b] = pa2_to_db_spl(lp_st[b][2].max(0.0));
            }
        }
        let res0 = zwicker_loudness_from_bands(&band_db0, field);
        u1.copy_from_slice(&res0.specific_loudness[..240]);
        u2.copy_from_slice(&res0.specific_loudness[..240]);
    }
    let n_frames_est = n / hop + 2;
    let mut time_s = Vec::with_capacity(n_frames_est);
    let mut loudness_sone = Vec::with_capacity(n_frames_est);
    let mut loudness_phon = Vec::with_capacity(n_frames_est);

    let mut last_eval = 0usize;
    let mut next_sub = sub_hop.min(n);
    let mut next_emit = hop.min(n);

    for (i, &x) in samples.iter().enumerate() {
        for b in 0..28 {
            if let Some(secs) = &banks[b] {
                let s = &mut bq_st[b];
                let y0 = secs[0].b0 * x + s[0][0];
                s[0][0] = secs[0].b1 * x - secs[0].a1 * y0 + s[0][1];
                s[0][1] = secs[0].b2 * x - secs[0].a2 * y0;

                let y1 = secs[1].b0 * y0 + s[1][0];
                s[1][0] = secs[1].b1 * y0 - secs[1].a1 * y1 + s[1][1];
                s[1][1] = secs[1].b2 * y0 - secs[1].a2 * y1;

                let y2 = secs[2].b0 * y1 + s[2][0];
                s[2][0] = secs[2].b1 * y1 - secs[2].a1 * y2 + s[2][1];
                s[2][1] = secs[2].b2 * y1 - secs[2].a2 * y2;

                let lp = &mut lp_st[b];
                lp[0] += alpha_lp * (y2 * y2 - lp[0]);
                lp[1] += alpha_lp * (lp[0] - lp[1]);
                lp[2] += alpha_lp * (lp[1] - lp[2]);
            }
        }

        let pos = i + 1;
        if pos == next_sub || pos == next_emit || pos == n {
            let dt_sub = (pos - last_eval) as f64 / fs;
            last_eval = pos;
            let ea = (-dt_sub / TAU_A).exp();
            let e1 = (-dt_sub / TAU_1).exp();
            let e2 = (-dt_sub / TAU_2).exp();

            let mut band_db = [-200.0_f64; 28];
            for b in 0..28 {
                if banks[b].is_some() {
                    band_db[b] = pa2_to_db_spl(lp_st[b][2].max(0.0));
                }
            }
            let res = zwicker_loudness_from_bands(&band_db, field);
            let mut n_inst = 0.0;
            for (k, &ui) in res.specific_loudness.iter().enumerate() {
                if ui >= u1[k] {
                    u1[k] = ui + (u1[k] - ui) * ea;
                } else {
                    let tgt = ui.max(u2[k]);
                    u1[k] = tgt + (u1[k] - tgt) * e1;
                }
                if u1[k] > u2[k] {
                    u2[k] = u1[k] + (u2[k] - u1[k]) * e2;
                } else {
                    u2[k] = ui + (u2[k] - ui) * e2;
                }
                if u1[k] < u2[k] {
                    u1[k] = u2[k];
                }
                n_inst += u1[k] * 0.1;
            }

            if pos == next_emit || (pos == n && time_s.is_empty()) {
                time_s.push(pos as f64 / fs);
                loudness_sone.push(n_inst);
                loudness_phon.push(sone_to_phon(n_inst));
                next_emit = (next_emit + hop).min(n);
            }
            if pos == next_sub {
                next_sub = (next_sub + sub_hop).min(n);
            }
        }
    }

    let mut sorted = loudness_sone.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n5 = percentile_sorted(&sorted, 95.0);
    let n50 = percentile_sorted(&sorted, 50.0);
    let n_max = sorted.last().copied().unwrap_or(0.0);

    TimeVaryingLoudnessResult { time_s, loudness_sone, loudness_phon, n5, n50, n_max }
}

// =================================================================================================
// 2b. Stationary Moore–Glasberg Loudness (ISO 532-2:2017 / Moore, Glasberg & Baer 1997)
// =================================================================================================

// Published open-literature transfer functions and ERB-rate model from:
// - B. C. J. Moore, B. R. Glasberg, and T. Baer, "A Model for the Prediction of Thresholds,
//   Loudness, and Partial Loudness," J. Audio Eng. Soc. 45(4), 224-240 (1997).
// - B. R. Glasberg and B. C. J. Moore, "Derivation of auditory filter shapes from notched-noise
//   data," Hearing Research 47(1-2), 103-138 (1990).
// - ISO 532-2:2017 (Acoustics — Methods for calculating loudness — Part 2: Moore-Glasberg method).

const MG_CAM_MIN: f64 = 1.75;
const MG_CAM_STEP: f64 = 0.25;
const MG_CAM_N: usize = 150; // 1.75, 2.00, ..., 39.00 Cam

/// Calibrated scaling constant $C_{\text{MG}}$ so that a 1 kHz 60 dB SPL free-field pure tone
/// produces exactly `4.000 sone` (`60.00 phon`) under diotic binaural summation ($N = 2 N_{\text{mono}}$).
const MG_C_CAL: f64 = 0.044_737_97;

const MG_EAR_FREQS: [f64; 30] = [
    20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0,
    800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0, 10000.0, 12500.0, 16000.0,
];

/// Free-field outer-ear transfer function [dB] (Moore, Glasberg & Baer 1997).
const MG_OUTER_FREE_DB: [f64; 30] = [
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.6, 3.0, 4.3, 8.3, 12.1,
    14.3, 14.2, 10.6, 5.2, 1.5, -1.0, 2.5, 0.0,
];

/// Diffuse-field outer-ear transfer function [dB] (Moore, Glasberg & Baer 1997).
const MG_OUTER_DIFF_DB: [f64; 30] = [
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.5, 1.0, 1.5, 2.6, 3.8, 5.4, 7.6, 9.6,
    11.4, 11.9, 10.6, 7.4, 3.8, 0.5, 1.5, -2.0,
];

/// Middle-ear attenuation [dB] (negative values indicate attenuation, Moore, Glasberg & Baer 1997).
const MG_MIDDLE_DB: [f64; 30] = [
    -39.6, -32.0, -25.8, -21.4, -18.5, -15.9, -14.1, -12.4, -11.0, -9.6, -8.3, -7.4, -6.2, -4.8, -3.8, -3.3, -2.9,
    -2.6, -2.6, -2.6, -2.6, -2.7, -2.8, -3.0, -3.5, -4.5, -6.2, -8.0, -10.5, -14.0,
];

const MG_G_FREQS: [f64; 8] = [20.0, 50.0, 100.0, 200.0, 300.0, 400.0, 500.0, 20000.0];
const MG_G_DB: [f64; 8] = [-22.0, -18.5, -12.0, -5.5, -2.5, -0.8, 0.0, 0.0];

/// Convert frequency [Hz] to ERB-rate scale [Cam] (Glasberg & Moore 1990 / ISO 532-2).
#[inline]
fn hz_to_cam(f: f64) -> f64 {
    21.366 * (0.004368 * f.max(0.0) + 1.0).log10()
}

/// Convert ERB-rate scale [Cam] to frequency [Hz] (inverse of [`hz_to_cam`]).
#[inline]
fn cam_to_hz(cam: f64) -> f64 {
    (10f64.powf(cam / 21.366) - 1.0) / 0.004368
}

/// Equivalent rectangular bandwidth $\mathrm{ERB}_N(f)$ [Hz] (Glasberg & Moore 1990).
#[inline]
fn erb_n_hz(f: f64) -> f64 {
    24.673 * (0.004368 * f.max(0.0) + 1.0)
}

fn interp_log_freq(xs: &[f64], ys: &[f64], f: f64) -> f64 {
    if f <= xs[0] {
        return ys[0];
    }
    let last = xs.len() - 1;
    if f >= xs[last] {
        return ys[last];
    }
    let lf = f.ln();
    let k = xs.partition_point(|&v| v < f).clamp(1, last);
    let t = (lf - xs[k - 1].ln()) / (xs[k].ln() - xs[k - 1].ln());
    ys[k - 1] + t * (ys[k] - ys[k - 1])
}

/// Evaluate Moore–Glasberg loudness from weighted spectral components `(f_hz, level_db_after_ear)`.
fn moore_glasberg_from_components(comps: &[(f64, f64)], field: FieldType) -> LoudnessResult {
    let outer = match field {
        FieldType::Free => &MG_OUTER_FREE_DB,
        FieldType::Diffuse => &MG_OUTER_DIFF_DB,
    };
    let weighted: Vec<(f64, f64, f64)> = comps
        .iter()
        .filter(|&&(f, db)| f > 0.0 && db > -100.0 && db.is_finite())
        .map(|&(f, db)| {
            let l_ear = db + interp_log_freq(&MG_EAR_FREQS, outer, f) + interp_log_freq(&MG_EAR_FREQS, &MG_MIDDLE_DB, f);
            (f, l_ear, 10f64.powf(l_ear / 10.0))
        })
        .collect();

    let p51_1k = 4.0 * 1000.0 / erb_n_hz(1000.0);
    let mut cam_grid = Vec::with_capacity(MG_CAM_N);
    let mut specific_loudness = Vec::with_capacity(MG_CAM_N);
    let mut excitation_db = Vec::with_capacity(MG_CAM_N);
    let mut n_mono = 0.0;

    for idx in 0..MG_CAM_N {
        let cam = MG_CAM_MIN + idx as f64 * MG_CAM_STEP;
        let fc = cam_to_hz(cam);
        let p51 = 4.0 * fc / erb_n_hz(fc);
        let mut exc = 0.0;

        for &(fi, li, pi) in &weighted {
            let g_dist = (fi - fc).abs() / fc;
            let p_eff = if fi < fc {
                // Level-dependent lower roex slope (upward spread of masking).
                (p51 - 0.35 * (p51 / p51_1k) * (li - 51.0)).max(0.1)
            } else {
                p51
            };
            let pg = p_eff * g_dist;
            if pg < 70.0 {
                exc += pi * (1.0 + pg) * (-pg).exp();
            }
        }

        let g_db = interp_log_freq(&MG_G_FREQS, &MG_G_DB, fc);
        let g_gain = 10f64.powf(g_db / 10.0);
        let alpha = 0.200 + 0.0020 * (-g_db);
        let a_val = 4.30 + 0.14 * (-g_db);
        let ge = g_gain * exc;

        let np_mono = if ge > 1e10 {
            let lo_at_t = (1e10_f64 + a_val).powf(alpha) - a_val.powf(alpha);
            MG_C_CAL * lo_at_t * (ge / 1e10_f64).sqrt()
        } else {
            MG_C_CAL * ((ge + a_val).powf(alpha) - a_val.powf(alpha))
        };
        let np_mono = np_mono.max(0.0);
        n_mono += np_mono * MG_CAM_STEP;
        cam_grid.push(cam);
        specific_loudness.push(2.0 * np_mono); // diotic binaural specific loudness
        excitation_db.push(if exc > 1e-20 { 10.0 * exc.log10() } else { -200.0 });
    }

    let n_tot = 2.0 * n_mono; // diotic binaural summation
    LoudnessResult {
        loudness_sone: n_tot,
        loudness_phon: sone_to_phon(n_tot),
        specific_loudness,
        bark_grid: cam_grid,
        core_loudness: excitation_db,
    }
}

/// Compute stationary Moore–Glasberg loudness (ISO 532-2:2017 / Moore, Glasberg & Baer 1997) from
/// 28 one-third octave band levels (nominal centers 25 Hz to 12.5 kHz, dB SPL re $20\ \mu\text{Pa}$).
///
/// Uses `roex(p, r)` auditory filters across `1.75..=39.0 Cam` (`0.25 Cam` step), free/diffuse
/// outer- and middle-ear weighting, compressive specific loudness, and diotic binaural summation.
/// Note: in the returned [`LoudnessResult`], `bark_grid` holds the ERB-rate `Cam` axis,
/// `specific_loudness` holds diotic $N'(\mathrm{Cam})$ [sone/Cam], and `core_loudness` holds
/// excitation level $10\log_{10} E$ [dB].
pub fn moore_glasberg_loudness_from_bands(band_spl_28: &[f64; 28], field: FieldType) -> LoudnessResult {
    let g = 10f64.powf(0.3);
    let comps: Vec<(f64, f64)> = (0..28)
        .map(|i| {
            let f0 = 1000.0 * g.powf((i as f64 - 16.0) / 3.0);
            (f0, band_spl_28[i])
        })
        .collect();
    moore_glasberg_from_components(&comps, field)
}

/// Compute stationary Moore–Glasberg loudness (ISO 532-2:2017 / Moore, Glasberg & Baer 1997) from a
/// time-domain sound pressure signal [Pa].
///
/// Extracts a high-resolution Welch/Hann PSD and groups spectral power into `0.25 Cam` ERB-rate
/// bins with power-weighted centroid frequencies so pure tones remain unsplit across bins, then
/// evaluates the `roex(p, r)` excitation pattern and diotic binaural loudness integral.
/// Calibrated so a 1 kHz 60 dB SPL free-field tone yields `4.000 sone` (`60.00 phon`).
pub fn moore_glasberg_loudness(samples: &[f64], fs: f64, field: FieldType) -> LoudnessResult {
    if samples.is_empty() || fs <= 0.0 {
        return LoudnessResult {
            loudness_sone: 0.0,
            loudness_phon: 0.0,
            specific_loudness: vec![0.0; MG_CAM_N],
            bark_grid: (0..MG_CAM_N).map(|i| MG_CAM_MIN + i as f64 * MG_CAM_STEP).collect(),
            core_loudness: vec![-200.0; MG_CAM_N],
        };
    }
    let (psd, df, _) = power_spectral_density_welch(samples, fs);
    let mut bin_pa2 = [0.0_f64; MG_CAM_N];
    let mut bin_f_num = [0.0_f64; MG_CAM_N];
    let cam_lo_edge = MG_CAM_MIN - 0.5 * MG_CAM_STEP;
    for (k, &p_hz) in psd.iter().enumerate().skip(1) {
        let f = k as f64 * df;
        if !(20.0..=20_000.0).contains(&f) {
            continue;
        }
        let p2 = p_hz * df;
        if p2 <= 0.0 {
            continue;
        }
        let idx = ((hz_to_cam(f) - cam_lo_edge) / MG_CAM_STEP).floor() as isize;
        if (0..MG_CAM_N as isize).contains(&idx) {
            let ui = idx as usize;
            bin_pa2[ui] += p2;
            bin_f_num[ui] += f * p2;
        }
    }
    let mut comps = Vec::new();
    for i in 0..MG_CAM_N {
        if bin_pa2[i] > 1e-24 {
            comps.push((bin_f_num[i] / bin_pa2[i], pa2_to_db_spl(bin_pa2[i])));
        }
    }
    moore_glasberg_from_components(&comps, field)
}

// =================================================================================================
// 3. Psychoacoustic Sound Quality Metrics (Sharpness, Roughness, Fluctuation, Tonality, EPNL)
// =================================================================================================

/// DIN 45692 Sharpness [acum] from a 240-point specific loudness pattern ($z = 0.1 \dots 24.0$ Bark).
pub fn sharpness_from_specific(specific_loudness_240: &[f64]) -> f64 {
    if specific_loudness_240.is_empty() {
        return 0.0;
    }
    let mut num = 0.0;
    let mut den = 0.0;
    for (idx, &np) in specific_loudness_240.iter().take(240).enumerate() {
        let z = (idx + 1) as f64 * 0.1;
        let g = if z <= 15.8 { 1.0 } else { 0.15 * (0.42 * (z - 15.8)).exp() + 0.85 };
        num += np * g * z * 0.1;
        den += np * 0.1;
    }
    if den > 1e-12 { 0.11 * num / den } else { 0.0 }
}

/// DIN 45692 Sharpness [acum] computed directly from a time-domain sound pressure signal [Pa].
pub fn sharpness(samples: &[f64], fs: f64, field: FieldType) -> f64 {
    let loud = zwicker_loudness(samples, fs, field);
    sharpness_from_specific(&loud.specific_loudness)
}

/// Zwicker & Terhardt (1980) critical band rate $z$ [Bark] for frequency $f$ [Hz].
#[inline]
pub fn hz_to_bark(f: f64) -> f64 {
    13.0 * (0.00076 * f).atan() + 3.5 * (f / 7500.0).powi(2).atan()
}

/// Exact Newton inversion of [`hz_to_bark`] returning frequency [Hz].
pub fn bark_to_hz(z: f64) -> f64 {
    let mut f = 600.0 * (z / 6.0).sinh();
    for _ in 0..12 {
        let fz = hz_to_bark(f) - z;
        let t1 = 0.00076 * f;
        let t2 = f / 7500.0;
        let dz_df = 13.0 * 0.00076 / (1.0 + t1 * t1) + 3.5 * (2.0 * f / (7500.0 * 7500.0)) / (1.0 + t2.powi(4));
        f = (f - fz / dz_df.max(1e-15)).max(1.0);
    }
    f
}

const CB_CENTERS_20_HZ: [f64; 20] = [
    50.0, 125.0, 225.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0,
    5000.0, 6300.0, 8000.0, 10000.0, 12500.0,
];

fn interp_table(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if x <= xs[0] {
        return ys[0];
    }
    let last = xs.len() - 1;
    if x >= xs[last] {
        return ys[last];
    }
    let k = xs.partition_point(|&v| v < x).clamp(1, last);
    let w = (x - xs[k - 1]) / (xs[k] - xs[k - 1]);
    ys[k - 1] + w * (ys[k] - ys[k - 1])
}

/// Shared Daniel & Weber (1997) / Fastl & Zwicker 47-channel auditory envelope modulation engine.
fn compute_roughness_and_fluctuation(samples: &[f64], fs: f64) -> (f64, f64) {
    let n = samples.len();
    if n < 64 || fs <= 0.0 {
        return (0.0, 0.0);
    }
    let margin = ((0.04 * fs) as usize).min(n / 6);
    let n_int = n.saturating_sub(2 * margin);
    if n_int < 16 {
        return (0.0, 0.0);
    }

    let nfft = (n + 2 * margin).next_power_of_two();
    let mut x_buf = vec![Complex64::new(0.0, 0.0); nfft];
    for (i, &v) in samples.iter().enumerate() {
        x_buf[i] = Complex64::new(v, 0.0);
    }
    fft(&mut x_buf);

    let df = fs / (nfft as f64);
    let n_pos_max = (nfft / 2).saturating_sub(1);
    let mut x_ear = vec![Complex64::new(0.0, 0.0); n_pos_max + 1];
    let mut f_pos = Vec::with_capacity(n_pos_max + 1);
    f_pos.push(0.0);
    for k in 1..=n_pos_max {
        let f = k as f64 * df;
        f_pos.push(f);
        let a0 = interp_table(&CB_CENTERS_20_HZ, &A0_CB, f);
        x_ear[k] = x_buf[k] * (2.0 * 10f64.powf(-a0 / 20.0));
    }

    // Interior taper to suppress modulation spectral leakage.
    let mut win_int = vec![1.0; n_int];
    let t_len = ((0.02 * fs) as usize).min(n_int / 8);
    if t_len > 0 {
        for i in 0..t_len {
            let r = 0.5 * (1.0 - (PI * i as f64 / t_len as f64).cos());
            win_int[i] = r;
            win_int[n_int - 1 - i] = r;
        }
    }
    let win_rms_norm = (n_int as f64 / win_int.iter().map(|w| w * w).sum::<f64>()).sqrt();

    let n_mod_fft = n_int.next_power_of_two();
    let n_mod_bins = n_mod_fft / 2 + 1;
    let df_mod = fs / (n_mod_fft as f64);
    let mut h_rough_mod = vec![0.0; n_mod_bins];
    let mut h_fluc_mod = vec![0.0; n_mod_bins];
    for k in 1..n_mod_bins {
        let fm = k as f64 * df_mod;
        if (8.0..=350.0).contains(&fm) {
            let r = fm / 70.0;
            let q = 0.7;
            h_rough_mod[k] = (r / q) / ((1.0 - r * r).powi(2) + (r / q).powi(2)).sqrt();
        }
        if (0.5..=25.0).contains(&fm) {
            h_fluc_mod[k] = 2.0 / (fm / 4.0 + 4.0 / fm);
        }
    }

    let mut bps_r: Vec<Vec<f64>> = Vec::with_capacity(47);
    let mut bps_f: Vec<Vec<f64>> = Vec::with_capacity(47);
    let mut r_terms = vec![0.0; 47];
    let mut f_terms = vec![0.0; 47];
    let mut spec_band = vec![Complex64::new(0.0, 0.0); nfft];
    let mut env_ac = vec![0.0; n_mod_fft];

    for ch in 0..47 {
        let zi = (ch + 1) as f64 * 0.5;
        let fc = bark_to_hz(zi);
        if fc >= 0.49 * fs {
            bps_r.push(Vec::new());
            bps_f.push(Vec::new());
            continue;
        }
        let bw = (bark_to_hz((zi + 0.5).min(24.0)) - bark_to_hz((zi - 0.5).max(0.05))).max(25.0);
        let b_gam = 0.5 * bw / 0.643594;

        spec_band[0] = Complex64::new(0.0, 0.0);
        for k in 1..=n_pos_max {
            let u = (f_pos[k] - fc) / b_gam;
            let w = 1.0 / (1.0 + u * u).powi(2);
            spec_band[k] = x_ear[k] * w;
        }
        for c in &mut spec_band[n_pos_max + 1..] {
            *c = Complex64::new(0.0, 0.0);
        }
        ifft(&mut spec_band);

        let interior = &spec_band[margin..n - margin];
        let mut p_sq_sum = 0.0;
        let mut h0 = 0.0;
        for c in interior {
            p_sq_sum += c.re * c.re;
            h0 += c.norm();
        }
        let p_rms = (p_sq_sum / n_int as f64).sqrt();
        h0 /= n_int as f64;
        let l_band = pa_to_db_spl(p_rms);
        let ltq_z = interp_table(&CB_CENTERS_20_HZ, &LTQ_CB, fc);

        if l_band <= ltq_z {
            bps_r.push(Vec::new());
            bps_f.push(Vec::new());
            continue;
        }

        let p_tq = db_spl_to_pa(ltq_z) * SQRT_2;
        for (idx, c) in interior.iter().enumerate() {
            env_ac[idx] = (c.norm() - h0) * win_int[idx];
        }
        for v in &mut env_ac[n_int..] {
            *v = 0.0;
        }
        let e_ac = rfft(&env_ac);

        let mut e_r = vec![Complex64::new(0.0, 0.0); n_mod_bins];
        let mut e_f = vec![Complex64::new(0.0, 0.0); n_mod_bins];
        for k in 0..n_mod_bins {
            e_r[k] = e_ac[k] * h_rough_mod[k];
            e_f[k] = e_ac[k] * h_fluc_mod[k];
        }
        let mut bp_r = irfft(&e_r, n_mod_fft);
        bp_r.truncate(n_int);
        let mut bp_f = irfft(&e_f, n_mod_fft);
        bp_f.truncate(n_int);

        let rms_r = (bp_r.iter().map(|v| v * v).sum::<f64>() / n_int as f64).sqrt();
        let mr = (rms_r * win_rms_norm * SQRT_2 / (h0 + p_tq).max(1e-12)).min(1.5);

        let rms_f = (bp_f.iter().map(|v| v * v).sum::<f64>() / n_int as f64).sqrt();
        let mf = (rms_f * win_rms_norm * SQRT_2 / (h0 + p_tq).max(1e-12)).min(1.0);
        let dl = 20.0 * ((1.0 + 0.94 * mf) / (1.0 - 0.94 * mf)).log10();

        let mp1 = 0.0635 * 10f64.powf(0.025 * ltq_z);
        let mp2 = (0.75 + 0.25 * 10f64.powf(0.1 * (l_band - ltq_z))).powf(0.25) - 1.0;
        let ns = (mp1 * mp2).max(0.0);
        let gz = (-0.008 * (zi - 10.0).powi(2)).exp();

        r_terms[ch] = ns.powf(0.15) * gz * mr * mr;
        f_terms[ch] = ns.powf(0.12) * (dl / 30.0);
        bps_r.push(bp_r);
        bps_f.push(bp_f);
    }

    let corr_mean = |vecs: &[Vec<f64>], i: usize| -> f64 {
        let a = &vecs[i];
        if a.is_empty() {
            return 0.0;
        }
        let ea: f64 = a.iter().map(|v| v * v).sum();
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for nb in [i.checked_sub(2), (i + 2 < vecs.len()).then_some(i + 2)].into_iter().flatten() {
            let b = &vecs[nb];
            if !b.is_empty() {
                let eb: f64 = b.iter().map(|v| v * v).sum();
                let den = (ea * eb).sqrt();
                let c = if den > 1e-24 { (a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() / den).abs() } else { 0.0 };
                sum += c;
                cnt += 1;
            }
        }
        if cnt > 0 { sum / cnt as f64 } else { 0.0 }
    };

    let mut r_weighted = 0.0;
    let mut f_weighted = 0.0;
    for i in 0..47 {
        if r_terms[i] > 0.0 {
            let k_r = corr_mean(&bps_r, i);
            r_weighted += r_terms[i] * k_r * k_r;
        }
        if f_terms[i] > 0.0 {
            let k_f = corr_mean(&bps_f, i);
            f_weighted += f_terms[i] * k_f;
        }
    }

    // Calibrated on 1 kHz 60 dB SPL 100% AM tone at 70 Hz (= 1.00 asper) and 4 Hz (= 1.00 vacil).
    const C_ROUGH: f64 = 0.182_749_949_7;
    const C_FLUC: f64 = 0.102_578_469_9;
    (C_ROUGH * r_weighted, C_FLUC * f_weighted)
}

/// Daniel & Weber (1997) psychoacoustic roughness [asper] (1 kHz 60 dB 100% AM @ 70 Hz = 1.0 asper).
pub fn roughness(samples: &[f64], fs: f64) -> f64 {
    compute_roughness_and_fluctuation(samples, fs).0
}

/// Fastl & Zwicker psychoacoustic fluctuation strength [vacil] (1 kHz 60 dB 100% AM @ 4 Hz = 1.0 vacil).
pub fn fluctuation_strength(samples: &[f64], fs: f64) -> f64 {
    compute_roughness_and_fluctuation(samples, fs).1
}

/// Individual detected discrete tone metrics.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DetectedTone {
    pub freq_hz: f64,
    pub level_db_spl: f64,
    pub tnr_db: f64,
    pub pr_db: f64,
    pub prominent: bool,
    /// Tonal audibility $\Delta L_{ta} = L_T - L_G - A_v$ [dB] (see [`analyze_tonality`]).
    #[serde(default)]
    pub delta_l_ta_db: f64,
    /// Tonal adjustment $K_T$ [dB] from the user-supplied [`TonalAdjustmentRule`] (0 without one).
    pub din_kt_db: f64,
}

/// Combined tonality assessment (ECMA-74 TNR & PR, tonal audibility / adjustment $K_T$, and
/// Aures `tu`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TonalityResult {
    pub tnr_db: f64,
    pub pr_db: f64,
    pub prominent: bool,
    pub tone_freq_hz: f64,
    /// Tonal audibility $\Delta L_{ta}$ [dB] of the strongest tone.
    #[serde(default)]
    pub delta_l_ta_db: f64,
    /// Tonal adjustment $K_T$ [dB] of the strongest tone from the user-supplied rule (0 without one).
    pub din_kt_db: f64,
    pub aures_tu: f64,
    pub tones: Vec<DetectedTone>,
}

/// User-supplied mapping from tonal audibility $\Delta L_{ta}$ [dB] to the tonal adjustment
/// (penalty) $K_T$ [dB].
///
/// National and international noise-assessment methods publish different step or ramp rules for
/// this mapping. None is built in: supply the rule your assessment procedure prescribes as
/// breakpoints `(delta_l_ta_db, k_t_db)`. Between breakpoints $K_T$ is interpolated linearly, outside
/// them it is held at the first / last value, and a step is written as two breakpoints a tiny
/// $\Delta L_{ta}$ apart. With no breakpoints (the default) $K_T$ is 0 dB and only the audibility
/// $\Delta L_{ta}$ is reported.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TonalAdjustmentRule {
    /// Breakpoints `(delta_l_ta_db, k_t_db)`.
    pub points: Vec<(f64, f64)>,
}

impl TonalAdjustmentRule {
    /// Build a rule from breakpoints (sorted by $\Delta L_{ta}$).
    pub fn new(mut points: Vec<(f64, f64)>) -> Self {
        points.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        Self { points }
    }

    /// Tonal adjustment $K_T$ [dB] for the audibility `delta_l_db` [dB].
    pub fn adjustment_db(&self, delta_l_db: f64) -> f64 {
        let (first, last) = match (self.points.first(), self.points.last()) {
            (Some(f), Some(l)) => (*f, *l),
            _ => return 0.0,
        };
        if delta_l_db <= first.0 {
            return first.1;
        }
        if delta_l_db >= last.0 {
            return last.1;
        }
        for w in self.points.windows(2) {
            let (x0, y0) = w[0];
            let (x1, y1) = w[1];
            if delta_l_db <= x1 {
                return if x1 > x0 { y0 + (y1 - y0) * (delta_l_db - x0) / (x1 - x0) } else { y1 };
            }
        }
        last.1
    }
}

#[inline]
fn ecma74_cbw(ft: f64) -> f64 {
    25.0 + 75.0 * (1.0 + 1.4 * (ft / 1000.0).powi(2)).powf(0.69)
}

fn ecma74_band_edges(ft: f64) -> (f64, f64, f64, f64) {
    let df_m = ecma74_cbw(ft);
    let (f1_m, f2_m) = if ft <= 500.0 {
        ((ft - 0.5 * df_m).max(20.0), ft + 0.5 * df_m)
    } else {
        let f1 = 0.5 * (-df_m + (df_m * df_m + 4.0 * ft * ft).sqrt());
        (f1, f1 + df_m)
    };
    let mut f1_l = (f1_m - ecma74_cbw((f1_m - 0.5 * df_m).max(20.0))).max(10.0);
    for _ in 0..8 {
        let fc_l = if f1_m <= 500.0 { 0.5 * (f1_l + f1_m) } else { (f1_l.max(20.0) * f1_m).sqrt() };
        f1_l = (f1_m - ecma74_cbw(fc_l)).max(10.0);
    }
    let mut f2_u = f2_m + ecma74_cbw(f2_m + 0.5 * df_m);
    for _ in 0..8 {
        let fc_u = if f2_u <= 500.0 { 0.5 * (f2_m + f2_u) } else { (f2_m * f2_u).sqrt() };
        f2_u = f2_m + ecma74_cbw(fc_u);
    }
    (f1_l, f1_m, f2_m, f2_u)
}

/// Analyze tonality using ECMA-74 Annex D (TNR & PR), tonal audibility $\Delta L_{ta}$ and Aures
/// (`tu`). The tonal adjustment $K_T$ needs a user-supplied rule, so it is 0 dB here; use
/// [`analyze_tonality_with_rule`] to apply one.
pub fn analyze_tonality(samples: &[f64], fs: f64) -> TonalityResult {
    analyze_tonality_with_rule(samples, fs, &TonalAdjustmentRule::default())
}

/// As [`analyze_tonality`], with the tonal adjustment $K_T$ [dB] taken from `rule`.
///
/// The audibility is $\Delta L_{ta} = L_T - L_G - A_v$ with the tone level $L_T$ and the masking
/// noise level $L_G$ in the critical band, and the masking index $A_v = -2 - \log_{10}\!\left(1 + (f_T/502)^{2.5}\right)$ dB (the
/// engineering-acoustics formulation of tonal audibility, e.g. Appl. Sci. 16(2), 734 (2026),
/// doi:10.3390/app16020734, open access).
pub fn analyze_tonality_with_rule(samples: &[f64], fs: f64, rule: &TonalAdjustmentRule) -> TonalityResult {
    if samples.len() < 64 || fs <= 0.0 {
        return TonalityResult {
            tnr_db: -100.0,
            pr_db: -100.0,
            prominent: false,
            tone_freq_hz: 0.0,
            delta_l_ta_db: 0.0,
            din_kt_db: 0.0,
            aures_tu: 0.0,
            tones: Vec::new(),
        };
    }
    // Use Blackman-Harris window (-92 dB sidelobes) so tonal skirts never corrupt noise floors.
    let n = samples.len();
    let win_len = n.min(65536);
    let nfft = win_len.max((fs / 1.0).ceil() as usize).next_power_of_two();
    let win = build_window(WindowKind::BlackmanHarris, win_len);
    let s2: f64 = win.coeffs.iter().map(|w| w * w).sum::<f64>().max(1e-30);
    let n_bins = nfft / 2 + 1;
    let mut pxx = vec![0.0; n_bins];
    let mut buf = vec![Complex64::new(0.0, 0.0); nfft];
    let hop = (win_len / 2).max(1);
    let mut cnt = 0usize;
    let mut st = 0usize;
    while st + win_len <= n {
        for (i, (&x, &w)) in samples[st..st + win_len].iter().zip(&win.coeffs).enumerate() {
            buf[i] = Complex64::new(x * w, 0.0);
        }
        for b in &mut buf[win_len..] {
            *b = Complex64::new(0.0, 0.0);
        }
        fft(&mut buf);
        for (k, c) in buf.iter().take(n_bins).enumerate() {
            let factor = if k == 0 || k == nfft / 2 { 1.0 } else { 2.0 };
            pxx[k] += factor * c.norm_sqr() / s2;
        }
        cnt += 1;
        if n == win_len {
            break;
        }
        st += hop;
    }
    let zpf = nfft as f64 / win_len as f64;
    let scale = 1.0 / (cnt.max(1) as f64 * zpf);
    for p in &mut pxx {
        *p *= scale;
    }

    let df = fs / (nfft as f64);
    let f_max = 16_000.0_f64.min(0.45 * fs);
    let half_lobe = ((4.0 * zpf).ceil() as usize).max(3);

    let mut tones = Vec::new();
    for k in (half_lobe + 2)..(n_bins.saturating_sub(half_lobe + 2)) {
        let ft = k as f64 * df;
        if ft < 50.0 || ft > f_max {
            continue;
        }
        if pxx[k] <= pxx[k - 1] || pxx[k] < pxx[k + 1] || pxx[k] <= 0.0 {
            continue;
        }
        let (f1_l, f1_m, f2_m, f2_u) = ecma74_band_edges(ft);
        let df_m = f2_m - f1_m;
        let df_l = f1_m - f1_l;

        let mut lo_t = k;
        while lo_t > 1 && (k - lo_t) < half_lobe && pxx[lo_t - 1] <= pxx[lo_t] && pxx[lo_t - 1] > 1e-4 * pxx[k] {
            lo_t -= 1;
        }
        let mut hi_t = k;
        while hi_t + 1 < n_bins - 1
            && (hi_t - k) < half_lobe
            && pxx[hi_t + 1] <= pxx[hi_t]
            && pxx[hi_t + 1] > 1e-4 * pxx[k]
        {
            hi_t += 1;
        }

        let x_t: f64 = pxx[lo_t..=hi_t].iter().sum();
        let k_m_lo = ((f1_m / df).ceil() as usize).max(1);
        let k_m_hi = ((f2_m / df).floor() as usize).min(n_bins - 1);
        if k_m_hi <= k_m_lo + (hi_t - lo_t + 2) {
            continue;
        }
        let mut x_noise_raw = 0.0;
        let mut noise_bins = 0usize;
        for m in k_m_lo..=k_m_hi {
            if m < lo_t || m > hi_t {
                x_noise_raw += pxx[m];
                noise_bins += 1;
            }
        }
        if noise_bins == 0 {
            continue;
        }
        let bw_tone = (hi_t - lo_t + 1) as f64 * df;
        let bw_noise_meas = (df_m - bw_tone).max(df);
        let x_n = (x_noise_raw * (df_m / bw_noise_meas)).max(1e-30);
        let tnr_db = 10.0 * (x_t / x_n).max(1e-12).log10();

        let sum_band = |fa: f64, fb: f64| -> f64 {
            let ka = ((fa / df).ceil() as usize).max(1);
            let kb = ((fb / df).floor() as usize).min(n_bins - 1);
            if kb < ka { 0.0 } else { pxx[ka..=kb].iter().sum() }
        };
        let x_m = sum_band(f1_m, f2_m);
        let x_l_raw = sum_band(f1_l, f1_m - df * 0.5);
        let x_u = sum_band(f2_m + df * 0.5, f2_u);
        let x_l = if ft < 171.4 && df_l > 0.0 { x_l_raw * (100.0 / df_l) } else { x_l_raw };
        let pr_db = 10.0 * (x_m / (0.5 * (x_l + x_u)).max(1e-30)).max(1e-12).log10();

        let tnr_thresh = 8.0 + if ft <= 1000.0 { 8.33 * (1000.0 / ft).log10() } else { 0.0 };
        let pr_thresh = 9.0 + if ft <= 1000.0 { 10.0 * (1000.0 / ft).log10() } else { 0.0 };
        let prominent = tnr_db > tnr_thresh || pr_db > pr_thresh;

        // Tonal audibility; the adjustment K_T comes from the user-supplied rule.
        let l_t = pa2_to_db_spl(x_t);
        let l_g = pa2_to_db_spl(x_n);
        let a_v = -2.0 - (1.0 + (ft / 502.0).powf(2.5)).log10();
        let delta_l_ta_db = l_t - l_g - a_v;
        let din_kt_db = rule.adjustment_db(delta_l_ta_db);

        if tnr_db > 0.0 {
            tones.push(DetectedTone {
                freq_hz: ft,
                level_db_spl: l_t,
                tnr_db,
                pr_db,
                prominent,
                delta_l_ta_db,
                din_kt_db,
            });
        }
    }

    tones.sort_by(|a, b| b.tnr_db.partial_cmp(&a.tnr_db).unwrap_or(std::cmp::Ordering::Equal));
    let (best_tnr, best_pr, prominent, tone_freq_hz, best_dl, best_kt) = tones
        .first()
        .map(|t| (t.tnr_db, t.pr_db, t.prominent, t.freq_hz, t.delta_l_ta_db, t.din_kt_db))
        .unwrap_or((-100.0, -100.0, false, 0.0, 0.0, 0.0));

    // Aures (1985) tonality in tonality units [tu], calibrated so 1 kHz 60 dB pure tone = 1.0 tu.
    let mut distinct: Vec<&DetectedTone> = Vec::new();
    for t in &tones {
        if distinct.iter().all(|k| (t.freq_hz - k.freq_hz).abs() > 0.5 * ecma74_cbw(t.freq_hz)) {
            distinct.push(t);
            if distinct.len() >= 8 {
                break;
            }
        }
    }

    let loud_total = zwicker_loudness(samples, fs, FieldType::Free).loudness_sone;
    let mut aures_tu = 0.0;
    if !distinct.is_empty() && loud_total > 1e-6 {
        // Estimate broadband noise loudness by subtracting tone energy from the 28 1/3-octave bands.
        let mut bands = third_octave_spectrum(samples, fs).band_pa2;
        for t in &distinct {
            let b_idx = ((10.0 * (t.freq_hz / 1000.0).log10()).round() as isize + 16).clamp(0, 27) as usize;
            let p_tone = P0_SQ * 10f64.powf(t.level_db_spl / 10.0);
            bands[b_idx] = (bands[b_idx] - p_tone).max(0.0);
        }
        let mut band_noise_db = [-200.0f64; 28];
        for i in 0..28 {
            band_noise_db[i] = pa2_to_db_spl(bands[i]);
        }
        let loud_noise = zwicker_loudness_from_bands(&band_noise_db, FieldType::Free).loudness_sone;
        let w_gr = (1.0 - loud_noise / loud_total).clamp(0.0, 1.0);

        let mut wt_inner = 0.0;
        for t in &distinct {
            // Pure-tone 3 dB width on Bark scale (narrow tones -> dz ~ 0 -> w1 -> 1.0).
            let dz = (df / ecma74_cbw(t.freq_hz)).min(0.05);
            let w1 = 0.13 / (dz + 0.13);
            let fr = t.freq_hz / 700.0 + 700.0 / t.freq_hz;
            let w2 = (1.0 / (1.0 + 0.2 * fr * fr)).powf(0.29);
            let w3 = (1.0 - (-t.tnr_db.max(0.0) / 15.0).exp()).powf(0.29);
            wt_inner += (w1 * w2 * w3).powf(0.29);
        }
        let fr_1k = 1000.0 / 700.0 + 700.0 / 1000.0;
        let w2_1k = (1.0_f64 / (1.0 + 0.2 * fr_1k * fr_1k)).powf(0.29);
        let c_aures = 1.0 / w2_1k.powf(0.29).powi(2);
        aures_tu = c_aures * wt_inner * wt_inner * w_gr;
    }

    TonalityResult {
        tnr_db: best_tnr,
        pr_db: best_pr,
        prominent,
        tone_freq_hz,
        delta_l_ta_db: best_dl,
        din_kt_db: best_kt,
        aures_tu,
        tones,
    }
}

/// 14 CFR Part 36, Appendix A Effective Perceived Noise Level result.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpnlResult {
    pub pnl: Vec<f64>,
    pub pnlt: Vec<f64>,
    pub tone_correction_c: Vec<f64>,
    pub pnltm: f64,
    pub duration_corr_d: f64,
    pub epnl_epndb: f64,
}

const FAR36_FREQS: [f64; 24] = [
    50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0,
    2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0, 10000.0,
];

/// 14 CFR Part 36, Appendix A, Table A36-3 (US federal regulation, public domain) constants: `(spl_a, spl_b, spl_c, spl_d, spl_e, m_b, m_c, m_d, m_e)`.
const NOY_TABLE_24: [(f64, f64, f64, f64, f64, f64, f64, f64, f64); 24] = [
    (91.0, 64.0, 52.0, 49.0, 55.0, 0.043478, 0.030103, 0.079520, 0.058098),
    (85.9, 60.0, 51.0, 44.0, 51.0, 0.040570, 0.030103, 0.068160, 0.058098),
    (87.3, 56.0, 49.0, 39.0, 46.0, 0.036831, 0.030103, 0.068160, 0.052288),
    (79.9, 53.0, 47.0, 34.0, 42.0, 0.036831, 0.030103, 0.059640, 0.047534),
    (79.8, 51.0, 46.0, 30.0, 39.0, 0.035336, 0.030103, 0.053013, 0.043573),
    (76.0, 48.0, 45.0, 27.0, 36.0, 0.033333, 0.030103, 0.053013, 0.043573),
    (74.0, 46.0, 43.0, 24.0, 33.0, 0.033333, 0.030103, 0.053013, 0.040221),
    (74.9, 44.0, 42.0, 21.0, 30.0, 0.032051, 0.030103, 0.053013, 0.037349),
    (94.6, 42.0, 41.0, 18.0, 27.0, 0.030675, 0.030103, 0.053013, 0.034859),
    (f64::INFINITY, 40.0, 40.0, 16.0, 25.0, 0.030103, 0.030103, 0.053013, 0.034859),
    (f64::INFINITY, 40.0, 40.0, 16.0, 25.0, 0.030103, 0.030103, 0.053013, 0.034859),
    (f64::INFINITY, 40.0, 40.0, 16.0, 25.0, 0.030103, 0.030103, 0.053013, 0.034859),
    (f64::INFINITY, 40.0, 40.0, 16.0, 25.0, 0.030103, 0.030103, 0.053013, 0.034859),
    (f64::INFINITY, 40.0, 40.0, 16.0, 25.0, 0.030103, 0.030103, 0.053013, 0.034859),
    (f64::INFINITY, 38.0, 38.0, 15.0, 23.0, 0.030103, 0.030103, 0.059640, 0.034859),
    (f64::INFINITY, 34.0, 34.0, 12.0, 21.0, 0.029960, 0.029960, 0.053013, 0.040221),
    (f64::INFINITY, 32.0, 32.0, 9.0, 18.0, 0.029960, 0.029960, 0.053013, 0.037349),
    (f64::INFINITY, 30.0, 30.0, 5.0, 15.0, 0.029960, 0.029960, 0.047712, 0.034859),
    (f64::INFINITY, 29.0, 29.0, 4.0, 14.0, 0.029960, 0.029960, 0.047712, 0.034859),
    (f64::INFINITY, 29.0, 29.0, 5.0, 14.0, 0.029960, 0.029960, 0.053013, 0.034859),
    (f64::INFINITY, 30.0, 30.0, 6.0, 15.0, 0.029960, 0.029960, 0.053013, 0.034859),
    (f64::INFINITY, 31.0, 31.0, 10.0, 17.0, 0.029960, 0.029960, 0.068160, 0.037349),
    (44.3, 37.0, 34.0, 17.0, 23.0, 0.042285, 0.029960, 0.079520, 0.037349),
    (50.7, 41.0, 37.0, 21.0, 29.0, 0.042285, 0.029960, 0.059640, 0.043573),
];

/// Convert one-third octave SPL [dB] in band `band_idx` (0 = 50 Hz .. 23 = 10 kHz) to perceived noisiness [noy].
pub fn spl_to_noy(band_idx: usize, spl: f64) -> f64 {
    let (spl_a, spl_b, spl_c, spl_d, spl_e, mb, mc, md, me) = NOY_TABLE_24[band_idx.min(23)];
    if spl < spl_d {
        0.0
    } else if spl >= spl_a {
        10f64.powf(mc * (spl - spl_c))
    } else if spl >= spl_b {
        10f64.powf(mb * (spl - spl_b))
    } else if spl >= spl_e {
        0.3 * 10f64.powf(me * (spl - spl_e))
    } else {
        0.1 * 10f64.powf(md * (spl - spl_d))
    }
}

fn far36_tone_correction(spls_24: &[f64; 24]) -> f64 {
    let mut s = [0.0; 24];
    for i in 3..24 {
        s[i] = spls_24[i] - spls_24[i - 1];
    }
    let mut enc = [false; 24];
    for i in 4..24 {
        if (s[i] - s[i - 1]).abs() > 5.0 {
            if s[i] > 0.0 && s[i] > s[i - 1] {
                enc[i] = true;
            } else if s[i] <= 0.0 && s[i - 1] > 0.0 {
                enc[i - 1] = true;
            }
        }
    }
    let mut spl_p = *spls_24;
    for i in 2..23 {
        if enc[i] {
            spl_p[i] = 0.5 * (spl_p[i - 1] + spls_24[i + 1]);
        }
    }
    if enc[23] {
        spl_p[23] = spl_p[22] + (spl_p[22] - spl_p[21]);
    }
    let mut sp = [0.0; 25];
    for i in 3..24 {
        sp[i] = spl_p[i] - spl_p[i - 1];
    }
    sp[2] = sp[3];
    sp[24] = sp[23];
    let mut s_bar = [0.0; 24];
    for i in 2..23 {
        s_bar[i] = (sp[i] + sp[i + 1] + sp[i + 2]) / 3.0;
    }
    let mut spl_pp = [0.0; 24];
    spl_pp[2] = spls_24[2];
    for i in 3..24 {
        spl_pp[i] = spl_pp[i - 1] + s_bar[i - 1];
    }

    let mut c_max = 0.0f64;
    for i in 2..24 {
        let f_ex = spls_24[i] - spl_pp[i];
        if f_ex < 1.5 {
            continue;
        }
        let fc = FAR36_FREQS[i];
        let c = if (500.0..=5000.0).contains(&fc) {
            if f_ex < 3.0 {
                (2.0 / 3.0) * f_ex - 1.0
            } else if f_ex < 20.0 {
                f_ex / 3.0
            } else {
                20.0 / 3.0
            }
        } else if f_ex < 3.0 {
            (1.0 / 3.0) * f_ex - 0.5
        } else if f_ex < 20.0 {
            f_ex / 6.0
        } else {
            10.0 / 3.0
        };
        c_max = c_max.max(c);
    }
    c_max
}

/// Compute Effective Perceived Noise Level (EPNL) from time-indexed 24-band (50 Hz – 10 kHz)
/// 1/3-octave SPL frames sampled at `dt_s` (typically 0.5 s per 14 CFR Part 36, Appendix A).
pub fn compute_epnl_from_frames(frames_24_bands: &[[f64; 24]], dt_s: f64) -> EpnlResult {
    if frames_24_bands.is_empty() || dt_s <= 0.0 {
        return EpnlResult {
            pnl: Vec::new(),
            pnlt: Vec::new(),
            tone_correction_c: Vec::new(),
            pnltm: 0.0,
            duration_corr_d: 0.0,
            epnl_epndb: 0.0,
        };
    }
    let mut pnl = Vec::with_capacity(frames_24_bands.len());
    let mut tone_c = Vec::with_capacity(frames_24_bands.len());
    let mut pnlt = Vec::with_capacity(frames_24_bands.len());

    for bands in frames_24_bands {
        let mut noys = [0.0; 24];
        let mut n_max = 0.0f64;
        let mut n_sum = 0.0f64;
        for i in 0..24 {
            let n = spl_to_noy(i, bands[i]);
            noys[i] = n;
            n_max = n_max.max(n);
            n_sum += n;
        }
        let p = if n_max > 0.0 {
            let n_tot = n_max + 0.15 * (n_sum - n_max);
            40.0 + 10.0 * n_tot.log2()
        } else {
            0.0
        };
        let c = far36_tone_correction(bands);
        pnl.push(p);
        tone_c.push(c);
        pnlt.push(p + c);
    }

    let pnltm = pnlt.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    const T0_NORM_S: f64 = 10.0;
    let threshold = pnltm - 10.0;
    let sum_10db: f64 = pnlt.iter().filter(|&&v| v >= threshold).map(|&v| 10f64.powf(v / 10.0)).sum();
    let duration_corr_d = if sum_10db > 0.0 { 10.0 * ((dt_s / T0_NORM_S) * sum_10db).log10() - pnltm } else { 0.0 };
    EpnlResult { pnl, pnlt, tone_correction_c: tone_c, pnltm, duration_corr_d, epnl_epndb: pnltm + duration_corr_d }
}

/// Compute EPNL directly from a time-domain pressure signal [Pa] split into frames of duration `frame_dt_s`.
pub fn compute_epnl(samples: &[f64], fs: f64, frame_dt_s: f64) -> EpnlResult {
    let dt = if frame_dt_s > 0.0 { frame_dt_s } else { 0.5 };
    let n_step = ((dt * fs).round() as usize).max(256);
    if samples.len() < n_step || fs <= 0.0 {
        let spec = third_octave_spectrum(samples, fs);
        let mut b24 = [0.0; 24];
        b24.copy_from_slice(&spec.band_db_spl[3..27]);
        return compute_epnl_from_frames(&[b24], samples.len() as f64 / fs.max(1.0));
    }
    let mut frames = Vec::new();
    for chunk in samples.chunks_exact(n_step) {
        let spec = third_octave_spectrum(chunk, fs);
        let mut b24 = [0.0; 24];
        b24.copy_from_slice(&spec.band_db_spl[3..27]);
        frames.push(b24);
    }
    compute_epnl_from_frames(&frames, n_step as f64 / fs)
}

// =================================================================================================
// 4. NVH & Rotating-Machinery DSP (Order Tracking, PWM Sidebands, H1/H2 FRF)
// =================================================================================================

/// Tachometric order tracking & Campbell diagram result.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OrderTrackingResult {
    pub rpm_axis: Vec<f64>,
    pub order_axis: Vec<f64>,
    /// Linear peak pressure amplitude [Pa] indexed as `[rpm_frame][order_bin]`.
    pub map_pa: Vec<Vec<f64>>,
    /// Order amplitude [dB SPL re $20\ \mu\text{Pa}$] indexed as `[rpm_frame][order_bin]`.
    pub map_db_spl: Vec<Vec<f64>>,
    /// Extracted order cuts: `(order, amplitudes_pa_vs_rpm)`.
    pub order_cuts: Vec<(f64, Vec<f64>)>,
}

/// 4-point cubic Lagrange interpolation on strictly increasing abscissae `xs`.
fn lagrange4_irregular(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let n = xs.len().min(ys.len());
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return ys[0];
    }
    if n < 4 {
        let k = xs[..n].partition_point(|&v| v < x).clamp(1, n.max(1) - 1);
        let dx = xs[k] - xs[k - 1];
        let w = if dx.abs() > 1e-18 { (x - xs[k - 1]) / dx } else { 0.0 };
        return ys[k - 1] + w * (ys[k] - ys[k - 1]);
    }
    let pos = xs[..n].partition_point(|&v| v < x);
    let i0 = pos.saturating_sub(2).min(n - 4);
    let mut val = 0.0;
    for a in 0..4 {
        let xa = xs[i0 + a];
        let mut l = 1.0;
        for b in 0..4 {
            if a != b {
                let xb = xs[i0 + b];
                let den = xa - xb;
                if den.abs() > 1e-18 {
                    l *= (x - xb) / den;
                }
            }
        }
        val += ys[i0 + a] * l;
    }
    val
}

/// Tachometric order tracking from instantaneous shaft speed `rpm_of_t` [RPM] sampled at `fs`.
pub fn order_tracking(
    samples: &[f64],
    fs: f64,
    rpm_of_t: &[f64],
    orders_to_extract: &[f64],
    samples_per_rev: usize,
    rev_window: usize,
) -> Result<OrderTrackingResult, String> {
    if samples.len() != rpm_of_t.len() || samples.len() < 8 {
        return Err("samples and rpm_of_t must have matching length >= 8".into());
    }
    if fs <= 0.0 {
        return Err("sample rate fs must be positive".into());
    }
    let mut phase = vec![0.0; samples.len()];
    let dt = 1.0 / fs;
    for i in 1..samples.len() {
        let rpm_avg = 0.5 * (rpm_of_t[i - 1] + rpm_of_t[i]).max(0.0);
        phase[i] = phase[i - 1] + 2.0 * PI * (rpm_avg / 60.0) * dt;
    }
    order_tracking_from_phase(samples, fs, &phase, rpm_of_t, orders_to_extract, samples_per_rev, rev_window)
}

/// Tachometric order tracking from instantaneous shaft phase `phase_rad` [rad] (monotonically increasing).
pub fn order_tracking_from_phase(
    samples: &[f64],
    _fs: f64,
    phase_rad: &[f64],
    rpm_of_t: &[f64],
    orders_to_extract: &[f64],
    samples_per_rev: usize,
    rev_window: usize,
) -> Result<OrderTrackingResult, String> {
    let n = samples.len();
    if n != phase_rad.len() || n != rpm_of_t.len() || n < 8 {
        return Err("samples, phase_rad, and rpm_of_t must have equal length >= 8".into());
    }
    let spr = if samples_per_rev == 0 { 64 } else { samples_per_rev };
    let rwin = if rev_window == 0 { 4 } else { rev_window };
    let dtheta = 2.0 * PI / (spr as f64);
    let th_start = phase_rad[0];
    let th_end = phase_rad[n - 1];
    if th_end <= th_start + dtheta * 8.0 {
        return Err("shaft rotation spans too few revolutions for order tracking".into());
    }
    let n_ang = ((th_end - th_start) / dtheta).floor() as usize;
    let mut sig_ang = Vec::with_capacity(n_ang);
    let mut rpm_ang = Vec::with_capacity(n_ang);
    for k in 0..n_ang {
        let th = th_start + k as f64 * dtheta;
        sig_ang.push(lagrange4_irregular(phase_rad, samples, th));
        rpm_ang.push(lagrange4_irregular(phase_rad, rpm_of_t, th));
    }

    let n_blk = (rwin * spr).min(n_ang);
    let hop = (n_blk / 2).max(1);
    let win = build_window(WindowKind::Hann, n_blk);
    let cg = win.coherent_gain.max(1e-12);
    let n_bins = n_blk / 2 + 1;
    let d_order = spr as f64 / (n_blk as f64);
    let order_axis: Vec<f64> = (0..n_bins).map(|k| k as f64 * d_order).collect();

    let mut rpm_axis = Vec::new();
    let mut map_pa = Vec::new();
    let mut map_db_spl = Vec::new();
    let mut order_cuts: Vec<(f64, Vec<f64>)> = orders_to_extract.iter().map(|&o| (o, Vec::new())).collect();

    let mut st = 0usize;
    while st + n_blk <= n_ang {
        let mid_rpm = rpm_ang[st + n_blk / 2];
        rpm_axis.push(mid_rpm);
        let windowed: Vec<f64> = sig_ang[st..st + n_blk].iter().zip(&win.coeffs).map(|(&s, &w)| s * w).collect();
        let spec = rfft(&windowed);
        let mut row_pa = Vec::with_capacity(n_bins);
        let mut row_db = Vec::with_capacity(n_bins);
        for (k, c) in spec.iter().enumerate() {
            let amp_scale = if k == 0 || (n_blk % 2 == 0 && k == n_blk / 2) { 1.0 } else { 2.0 };
            let amp = amp_scale * c.norm() / (n_blk as f64 * cg);
            row_pa.push(amp);
            row_db.push(pa_to_db_spl(amp / SQRT_2));
        }
        for (idx_cut, &ord) in orders_to_extract.iter().enumerate() {
            let f_idx = (ord / d_order).clamp(0.0, (n_bins - 1) as f64);
            let k0 = f_idx.floor() as usize;
            let k1 = (k0 + 1).min(n_bins - 1);
            let frac = f_idx - k0 as f64;
            let val = row_pa[k0] * (1.0 - frac) + row_pa[k1] * frac;
            order_cuts[idx_cut].1.push(val);
        }
        map_pa.push(row_pa);
        map_db_spl.push(row_db);
        st += hop;
    }

    Ok(OrderTrackingResult { rpm_axis, order_axis, map_pa, map_db_spl, order_cuts })
}

/// One carrier/sideband harmonic detected at $m f_{\text{sw}} \pm n f_e$.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PwmSideband {
    pub carrier_m: usize,
    pub sideband_n: isize,
    pub freq_hz: f64,
    pub amp_pa: f64,
    pub spl_db: f64,
}

/// Output of e-drive PWM sideband analysis.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PwmSidebandResult {
    pub f_sw_hz: f64,
    pub f_e_hz: f64,
    pub sidebands: Vec<PwmSideband>,
    pub total_sideband_spl_db: f64,
}

/// Extract PWM switching sideband amplitudes at $m f_{\text{sw}} \pm n f_e$ ($m = 1..3$, $n = -4..4$).
pub fn pwm_sideband_analysis(samples: &[f64], fs: f64, f_sw_hz: f64, f_e_hz: f64) -> PwmSidebandResult {
    if samples.is_empty() || fs <= 0.0 || f_sw_hz <= 0.0 {
        return PwmSidebandResult { f_sw_hz, f_e_hz, sidebands: Vec::new(), total_sideband_spl_db: -200.0 };
    }
    let n = samples.len();
    let win = build_window(WindowKind::Hann, n);
    let cg = win.coherent_gain.max(1e-12);
    let windowed: Vec<f64> = samples.iter().zip(&win.coeffs).map(|(&s, &w)| s * w).collect();
    let spec = rfft(&windowed);
    let df = fs / (n as f64);
    let search_bins = ((0.35 * f_e_hz.abs().max(5.0) / df).floor() as isize).clamp(1, 6);

    let mut sidebands = Vec::new();
    let mut tot_p2 = 0.0;

    for m in 1usize..=3 {
        for side_n in -4isize..=4 {
            let target_f = m as f64 * f_sw_hz + side_n as f64 * f_e_hz;
            if target_f <= 0.0 || target_f >= 0.495 * fs {
                continue;
            }
            let k_center = (target_f / df).round() as isize;
            let k_lo = (k_center - search_bins).max(1) as usize;
            let k_hi = ((k_center + search_bins) as usize).min(spec.len() - 1);
            let mut best_k = k_lo;
            let mut best_norm = 0.0;
            for k in k_lo..=k_hi {
                let norm = spec[k].norm();
                if norm > best_norm {
                    best_norm = norm;
                    best_k = k;
                }
            }
            let amp_scale = if best_k == 0 || (n % 2 == 0 && best_k == n / 2) { 1.0 } else { 2.0 };
            let amp_pa = amp_scale * best_norm / (n as f64 * cg);
            let p_rms = amp_pa / SQRT_2;
            tot_p2 += p_rms * p_rms;
            sidebands.push(PwmSideband {
                carrier_m: m,
                sideband_n: side_n,
                freq_hz: best_k as f64 * df,
                amp_pa,
                spl_db: pa_to_db_spl(p_rms),
            });
        }
    }

    PwmSidebandResult { f_sw_hz, f_e_hz, sidebands, total_sideband_spl_db: pa2_to_db_spl(tot_p2) }
}

/// Welch-averaged FRF ($H_1$, $H_2$) and ordinary coherence $\gamma^2$.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FrfResult {
    pub freq_hz: Vec<f64>,
    pub h1: Vec<Complex64>,
    pub h2: Vec<Complex64>,
    pub coherence: Vec<f64>,
    pub sxx: Vec<f64>,
    pub syy: Vec<f64>,
    pub sxy: Vec<Complex64>,
}

/// Compute Welch-averaged $H_1 = S_{xy}/S_{xx}$, $H_2 = S_{yy}/S_{yx}$, and ordinary coherence
/// $\gamma^2 = |S_{xy}|^2 / (S_{xx} S_{yy})$ from input `x` and output `y`.
pub fn compute_frf(
    x: &[f64],
    y: &[f64],
    fs: f64,
    nfft: usize,
    overlap: usize,
    window: WindowKind,
) -> Result<FrfResult, String> {
    let n = x.len().min(y.len());
    if fs <= 0.0 || nfft < 4 || overlap >= nfft || n < nfft {
        return Err("invalid FRF parameters: require fs > 0, nfft >= 4, overlap < nfft <= len".into());
    }
    let hop = nfft - overlap;
    let win = build_window(window, nfft);
    let s2: f64 = win.coeffs.iter().map(|w| w * w).sum::<f64>().max(1e-30);
    let n_bins = nfft / 2 + 1;
    let df = fs / (nfft as f64);
    let freq_hz: Vec<f64> = (0..n_bins).map(|k| k as f64 * df).collect();

    let mut sxx = vec![0.0; n_bins];
    let mut syy = vec![0.0; n_bins];
    let mut sxy = vec![Complex64::new(0.0, 0.0); n_bins];
    let mut bx = vec![Complex64::new(0.0, 0.0); nfft];
    let mut by = vec![Complex64::new(0.0, 0.0); nfft];
    let mut cnt = 0usize;

    let mut st = 0usize;
    while st + nfft <= n {
        for i in 0..nfft {
            let w = win.coeffs[i];
            bx[i] = Complex64::new(x[st + i] * w, 0.0);
            by[i] = Complex64::new(y[st + i] * w, 0.0);
        }
        fft(&mut bx);
        fft(&mut by);
        for k in 0..n_bins {
            let factor = if k == 0 || (nfft % 2 == 0 && k == nfft / 2) { 1.0 } else { 2.0 };
            let scale = factor / (fs * s2);
            let xk = bx[k];
            let yk = by[k];
            sxx[k] += xk.norm_sqr() * scale;
            syy[k] += yk.norm_sqr() * scale;
            sxy[k] += xk.conj() * yk * scale;
        }
        cnt += 1;
        st += hop;
    }

    let inv_cnt = 1.0 / (cnt.max(1) as f64);
    let mut h1 = Vec::with_capacity(n_bins);
    let mut h2 = Vec::with_capacity(n_bins);
    let mut coherence = Vec::with_capacity(n_bins);
    for k in 0..n_bins {
        sxx[k] *= inv_cnt;
        syy[k] *= inv_cnt;
        sxy[k] *= inv_cnt;
        let den1 = sxx[k];
        let syx = sxy[k].conj();
        h1.push(if den1 > 1e-30 { sxy[k] / den1 } else { Complex64::new(0.0, 0.0) });
        h2.push(if syx.norm_sqr() > 1e-60 { Complex64::new(syy[k], 0.0) / syx } else { Complex64::new(0.0, 0.0) });
        let denom_c = sxx[k] * syy[k];
        let coh = if denom_c > 1e-60 { (sxy[k].norm_sqr() / denom_c).clamp(0.0, 1.0) } else { 0.0 };
        coherence.push(coh);
    }

    Ok(FrfResult { freq_hz, h1, h2, coherence, sxx, syy, sxy })
}

// =================================================================================================
// 5. Binaural HRTF, Doppler Spatialization & Stereo WAV
// =================================================================================================

/// Measured Head-Related Impulse Response (HRIR) entry at one direction.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HrirEntry {
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
    pub left: Vec<f64>,
    pub right: Vec<f64>,
}

/// Measured HRIR table supporting CSV/JSON loading and angular interpolation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HrirTable {
    pub sample_rate: u32,
    pub entries: Vec<HrirEntry>,
}

impl HrirTable {
    /// Parse an HRIR table from CSV rows: `azimuth_deg,elevation_deg,l_0..l_{M-1},r_0..r_{M-1}`.
    pub fn from_csv(csv_text: &str, sample_rate: u32) -> Result<Self, String> {
        let mut entries = Vec::new();
        let mut ir_len: Option<usize> = None;
        for (line_no, raw) in csv_text.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if entries.is_empty() && line.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
                continue;
            }
            let vals: Vec<f64> = line
                .split(',')
                .map(|s| s.trim().parse::<f64>().map_err(|e| format!("line {}: {e}", line_no + 1)))
                .collect::<Result<Vec<_>, _>>()?;
            if vals.len() < 4 || (vals.len() - 2) % 2 != 0 {
                return Err(format!("line {}: expected az,el,left...,right... columns", line_no + 1));
            }
            let m = (vals.len() - 2) / 2;
            if let Some(expected) = ir_len {
                if m != expected {
                    return Err(format!("line {}: inconsistent IR length {m} (expected {expected})", line_no + 1));
                }
            } else {
                ir_len = Some(m);
            }
            entries.push(HrirEntry {
                azimuth_deg: vals[0],
                elevation_deg: vals[1],
                left: vals[2..2 + m].to_vec(),
                right: vals[2 + m..].to_vec(),
            });
        }
        if entries.is_empty() {
            return Err("HRIR CSV contains no entries".into());
        }
        Ok(Self { sample_rate, entries })
    }

    /// Parse an HRIR table from JSON (`serde_json`).
    pub fn from_json(json_text: &str) -> Result<Self, String> {
        let tbl: Self = serde_json::from_str(json_text).map_err(|e| format!("invalid HRIR JSON: {e}"))?;
        if tbl.entries.is_empty() {
            return Err("HRIR JSON contains no entries".into());
        }
        Ok(tbl)
    }

    /// Nearest or inverse-angular-distance bilinear interpolation over the 4 closest HRIR entries.
    pub fn interpolate(&self, azimuth_deg: f64, elevation_deg: f64, nearest: bool) -> (Vec<f64>, Vec<f64>) {
        let len = self.entries.first().map(|e| e.left.len().min(e.right.len())).unwrap_or(0);
        if len == 0 {
            return (Vec::new(), Vec::new());
        }
        let mut dists: Vec<(usize, f64)> = self
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let mut daz = (azimuth_deg - e.azimuth_deg + 540.0) % 360.0 - 180.0;
                if daz < -180.0 {
                    daz += 360.0;
                }
                let del = elevation_deg - e.elevation_deg;
                (i, (daz * daz + del * del).sqrt())
            })
            .collect();
        dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        if nearest || dists[0].1 < 1e-6 {
            let e = &self.entries[dists[0].0];
            return (e.left[..len].to_vec(), e.right[..len].to_vec());
        }
        let k = dists.len().min(4);
        let mut w_sum = 0.0;
        let mut left = vec![0.0; len];
        let mut right = vec![0.0; len];
        for &(idx, d) in &dists[..k] {
            let w = 1.0 / (d * d).max(1e-12);
            w_sum += w;
            let e = &self.entries[idx];
            for t in 0..len {
                left[t] += w * e.left[t];
                right[t] += w * e.right[t];
            }
        }
        let inv = 1.0 / w_sum;
        for t in 0..len {
            left[t] *= inv;
            right[t] *= inv;
        }
        (left, right)
    }
}

/// Binaural HRTF rendering model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum HrtfModel {
    /// KEMAR-calibrated parametric structural HRTF (Woodworth ITD + Brown-Duda head shadow + pinna cues).
    SphericalKemar { head_radius_m: f64, sound_speed_mps: f64, pinna_cues: bool },
    /// Measured HRIR table with nearest or bilinear angular interpolation.
    Table { table: HrirTable, nearest: bool, sound_speed_mps: f64 },
}

impl Default for HrtfModel {
    fn default() -> Self {
        Self::SphericalKemar { head_radius_m: 0.0875, sound_speed_mps: 343.0, pinna_cues: true }
    }
}

/// 3D listener position and orientation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ListenerPose {
    pub pos: [f64; 3],
    pub forward: [f64; 3],
    pub up: [f64; 3],
}

impl Default for ListenerPose {
    fn default() -> Self {
        Self { pos: [0.0, 0.0, 0.0], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0] }
    }
}

/// Ambient air thermodynamic conditions for ISO 9613-1 atmospheric absorption.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AirProperties {
    pub temp_c: f64,
    pub rh_pct: f64,
    pub pressure_kpa: f64,
}

impl Default for AirProperties {
    fn default() -> Self {
        Self { temp_c: 20.0, rh_pct: 50.0, pressure_kpa: 101.325 }
    }
}

/// ISO 9613-1 pure-tone atmospheric sound absorption coefficient $\alpha$ [dB/m].
pub fn iso9613_air_absorption_db_per_m(freq_hz: f64, air: AirProperties) -> f64 {
    if freq_hz <= 0.0 {
        return 0.0;
    }
    let t = air.temp_c + 273.15;
    const T0: f64 = 293.15;
    const T01: f64 = 273.16;
    const PR: f64 = 101.325;
    let p_a = air.pressure_kpa.max(1.0);
    let c_sat = -6.8346 * (T01 / t).powf(1.261) + 4.6151;
    let p_sat = PR * 10f64.powf(c_sat);
    let h = air.rh_pct.clamp(0.0, 100.0) * (p_sat / p_a);
    let fr_o = (p_a / PR) * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h));
    let fr_n =
        (p_a / PR) * (t / T0).powf(-0.5) * (9.0 + 280.0 * h * (-4.170 * ((t / T0).powf(-1.0 / 3.0) - 1.0)).exp());
    let f2 = freq_hz * freq_hz;
    let term_cl = 1.84e-11 * (PR / p_a) * (t / T0).sqrt();
    let term_o = 0.01275 * (-2239.1 / t).exp() / (fr_o + f2 / fr_o);
    let term_n = 0.1068 * (-3352.0 / t).exp() / (fr_n + f2 / fr_n);
    8.686 * f2 * (term_cl + (t / T0).powf(-2.5) * (term_o + term_n))
}

/// Woodworth–Schlosberg rigid-sphere Interaural Time Difference (ITD) [s].
///
/// Positive `azimuth_rad` (right of median plane) yields positive ITD (sound reaches the right ear first).
#[inline]
pub fn woodworth_itd(azimuth_rad: f64, elevation_rad: f64, head_radius_m: f64, c_mps: f64) -> f64 {
    let rgt = (elevation_rad.cos() * azimuth_rad.sin()).clamp(-1.0, 1.0);
    let alpha_lat = rgt.asin();
    (head_radius_m / c_mps.max(1.0)) * (alpha_lat.sin() + alpha_lat)
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn norm3(a: [f64; 3]) -> [f64; 3] {
    let n = dot3(a, a).sqrt().max(1e-30);
    [a[0] / n, a[1] / n, a[2] / n]
}

#[derive(Clone, Copy, Default)]
struct BiquadState {
    z1: f64,
    z2: f64,
}

impl BiquadState {
    #[inline]
    fn step(&mut self, x: f64, b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> f64 {
        let y = b0 * x + self.z1;
        self.z1 = b1 * x - a1 * y + self.z2;
        self.z2 = b2 * x - a2 * y;
        y
    }
}

fn peaking_coeffs(fc: f64, fs: f64, q: f64, gain_db: f64) -> (f64, f64, f64, f64, f64) {
    let w0 = 2.0 * PI * fc.clamp(20.0, 0.45 * fs) / fs;
    let (sw, cw) = w0.sin_cos();
    let a = 10f64.powf(gain_db / 40.0);
    let alpha = sw / (2.0 * q.max(0.1));
    let a0 = 1.0 + alpha / a;
    ((1.0 + alpha * a) / a0, (-2.0 * cw) / a0, (1.0 - alpha * a) / a0, (-2.0 * cw) / a0, (1.0 - alpha / a) / a0)
}

fn highshelf_coeffs(fc: f64, fs: f64, slope: f64, gain_db: f64) -> (f64, f64, f64, f64, f64) {
    let w0 = 2.0 * PI * fc.clamp(20.0, 0.45 * fs) / fs;
    let (sw, cw) = w0.sin_cos();
    let a = 10f64.powf(gain_db / 40.0);
    let alpha = (sw / 2.0) * ((a + 1.0 / a) * (1.0 / slope.max(0.1) - 1.0) + 2.0).max(0.0).sqrt();
    let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
    let a0 = (a + 1.0) - (a - 1.0) * cw + two_sqrt_a_alpha;
    let b0 = a * ((a + 1.0) + (a - 1.0) * cw + two_sqrt_a_alpha) / a0;
    let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cw) / a0;
    let b2 = a * ((a + 1.0) + (a - 1.0) * cw - two_sqrt_a_alpha) / a0;
    let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cw) / a0;
    let a2 = ((a + 1.0) - (a - 1.0) * cw - two_sqrt_a_alpha) / a0;
    (b0, b1, b2, a1, a2)
}

/// 4-point cubic Lagrange fractional-delay lookup in uniformly sampled `sig` at continuous time `t_s`.
#[inline]
fn sample_cubic_lagrange(sig: &[f64], t_s: f64, fs: f64) -> f64 {
    if t_s < 0.0 || sig.is_empty() {
        return 0.0;
    }
    let idx_f = t_s * fs;
    let n = sig.len();
    if idx_f >= (n - 1) as f64 {
        return 0.0;
    }
    if n < 4 {
        let i0 = (idx_f.floor() as usize).min(n - 1);
        let i1 = (i0 + 1).min(n - 1);
        let f = idx_f - i0 as f64;
        return sig[i0] * (1.0 - f) + sig[i1] * f;
    }
    let k = (idx_f.floor() as isize - 1).clamp(0, (n - 4) as isize) as usize;
    let x = idx_f - k as f64;
    let y0 = sig[k];
    let y1 = sig[k + 1];
    let y2 = sig[k + 2];
    let y3 = sig[k + 3];
    let l0 = -(x - 1.0) * (x - 2.0) * (x - 3.0) / 6.0;
    let l1 = x * (x - 2.0) * (x - 3.0) * 0.5;
    let l2 = -x * (x - 1.0) * (x - 3.0) * 0.5;
    let l3 = x * (x - 1.0) * (x - 2.0) / 6.0;
    l0 * y0 + l1 * y1 + l2 * y2 + l3 * y3
}

/// Render a mono source signal along a 3D moving trajectory into binaural stereo `(left, right)` signals
/// with exact retarded-time Doppler shift, $1/r$ spreading, ISO 9613-1 air absorption, and HRTF spatialization.
pub fn render_binaural_moving_source(
    mono: &[f64],
    fs: f64,
    source_pos: &[[f64; 3]],
    listener_poses: &[ListenerPose],
    model: &HrtfModel,
    air: Option<AirProperties>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if mono.is_empty() || fs <= 0.0 {
        return Err("mono signal must be non-empty and fs > 0".into());
    }
    if source_pos.len() != mono.len() || listener_poses.len() != mono.len() {
        return Err("source_pos and listener_poses must match mono.len()".into());
    }
    let interp_pos = |tau: f64| -> [f64; 3] {
        let u = (tau * fs).clamp(0.0, (source_pos.len() - 1) as f64);
        let i0 = u.floor() as usize;
        let i1 = (i0 + 1).min(source_pos.len() - 1);
        let w = u - i0 as f64;
        [
            source_pos[i0][0] * (1.0 - w) + source_pos[i1][0] * w,
            source_pos[i0][1] * (1.0 - w) + source_pos[i1][1] * w,
            source_pos[i0][2] * (1.0 - w) + source_pos[i1][2] * w,
        ]
    };
    render_binaural_trajectory(
        mono,
        fs,
        &interp_pos,
        &|t| {
            let idx = ((t * fs).round() as usize).min(listener_poses.len() - 1);
            listener_poses[idx]
        },
        model,
        air,
    )
}

/// Functional trajectory version of [`render_binaural_moving_source`].
pub fn render_binaural_trajectory<Fs, Fl>(
    mono: &[f64],
    fs: f64,
    source_pos_fn: &Fs,
    listener_pose_fn: &Fl,
    model: &HrtfModel,
    air: Option<AirProperties>,
) -> Result<(Vec<f64>, Vec<f64>), String>
where
    Fs: Fn(f64) -> [f64; 3],
    Fl: Fn(f64) -> ListenerPose,
{
    if mono.is_empty() || fs <= 0.0 {
        return Err("mono signal must be non-empty and fs > 0".into());
    }
    let n = mono.len();
    let c_mps = match model {
        HrtfModel::SphericalKemar { sound_speed_mps, .. } => *sound_speed_mps,
        HrtfModel::Table { sound_speed_mps, .. } => *sound_speed_mps,
    }
    .max(1.0);

    let air_alpha_8k = air.map(|a| iso9613_air_absorption_db_per_m(8000.0, a)).unwrap_or(0.0);
    let mut air_z_l = 0.0f64;
    let mut air_z_r = 0.0f64;

    // Head-shadow IIR states & pinna biquad states for SphericalKemar
    let mut hs_l = BiquadState::default();
    let mut hs_r = BiquadState::default();
    let mut pn_l = BiquadState::default();
    let mut pn_r = BiquadState::default();
    let mut pc_l = BiquadState::default();
    let mut pc_r = BiquadState::default();
    let mut fb_l = BiquadState::default();
    let mut fb_r = BiquadState::default();

    let mut left = vec![0.0; n];
    let mut right = vec![0.0; n];

    // Pre-allocate convolution ring buffer for Table HRIR mode.
    let ir_len = match model {
        HrtfModel::Table { table, .. } => table.entries.first().map(|e| e.left.len().min(e.right.len())).unwrap_or(0),
        HrtfModel::SphericalKemar { .. } => 0,
    };
    let mut ring_mono = vec![0.0; ir_len.max(1)];
    let mut ring_idx = 0usize;

    let omega0 = match model {
        HrtfModel::SphericalKemar { head_radius_m, .. } => 2.0 * c_mps / head_radius_m.max(1e-3),
        HrtfModel::Table { .. } => 0.0,
    };
    let k_bilin = if omega0 > 0.0 {
        let arg = (omega0 / (2.0 * fs)).clamp(1e-5, 1.4);
        omega0 / arg.tan()
    } else {
        1.0
    };

    for idx in 0..n {
        let t = idx as f64 / fs;
        let pose = listener_pose_fn(t);
        let fwd = norm3(pose.forward);
        let up = norm3(pose.up);
        let rgt_vec = norm3(cross3(fwd, up));

        // Solve retarded emission time: tau + |x_s(tau) - x_l(t)| / c = t
        let mut tau = t;
        for _ in 0..4 {
            let sp = source_pos_fn(tau);
            let d = [sp[0] - pose.pos[0], sp[1] - pose.pos[1], sp[2] - pose.pos[2]];
            let r = dot3(d, d).sqrt();
            tau = t - r / c_mps;
        }

        let sp = source_pos_fn(tau);
        let d = [sp[0] - pose.pos[0], sp[1] - pose.pos[1], sp[2] - pose.pos[2]];
        let r_raw = dot3(d, d).sqrt();
        let r_eff = r_raw.max(0.1);
        let u = if r_raw > 1e-12 { [d[0] / r_raw, d[1] / r_raw, d[2] / r_raw] } else { fwd };

        let fwd_c = dot3(u, fwd).clamp(-1.0, 1.0);
        let rgt_c = dot3(u, rgt_vec).clamp(-1.0, 1.0);
        let up_c = dot3(u, up).clamp(-1.0, 1.0);
        let az_rad = rgt_c.atan2(fwd_c);
        let el_rad = up_c.asin();
        let spread_gain = 1.0 / r_eff;

        match model {
            HrtfModel::SphericalKemar { head_radius_m, pinna_cues, .. } => {
                let itd = woodworth_itd(az_rad, el_rad, *head_radius_m, c_mps);
                // Right ear receives sound earlier by +0.5*itd when source is on the right (itd > 0).
                let s_l = sample_cubic_lagrange(mono, tau - 0.5 * itd, fs) * spread_gain;
                let s_r = sample_cubic_lagrange(mono, tau + 0.5 * itd, fs) * spread_gain;

                // Air absorption 1-pole lowpass matching 8 kHz ISO 9613-1 attenuation at distance r_eff.
                let (mut x_l, mut x_r) = (s_l, s_r);
                if air_alpha_8k > 0.0 {
                    let g_8k = 10f64.powf(-(air_alpha_8k * r_eff) / 20.0).clamp(0.05, 1.0);
                    let coeff = ((1.0 - g_8k) * 0.85).clamp(0.0, 0.92);
                    air_z_l = (1.0 - coeff) * x_l + coeff * air_z_l;
                    air_z_r = (1.0 - coeff) * x_r + coeff * air_z_r;
                    x_l = air_z_l;
                    x_r = air_z_r;
                }

                // Brown & Duda (1998) 1-pole 1-zero spherical head shadow filter per ear.
                let alpha_fn = |mu: f64| -> f64 {
                    const ALPHA_MIN: f64 = 0.1;
                    0.5 * (2.0 + ALPHA_MIN) + 0.5 * (2.0 - ALPHA_MIN) * mu
                };
                let hs_coeffs = |alpha: f64| -> (f64, f64, f64) {
                    let a0 = k_bilin + omega0;
                    ((alpha * k_bilin + omega0) / a0, (omega0 - alpha * k_bilin) / a0, (omega0 - k_bilin) / a0)
                };
                let (b0l, b1l, a1l) = hs_coeffs(alpha_fn(-rgt_c));
                let (b0r, b1r, a1r) = hs_coeffs(alpha_fn(rgt_c));
                let mut y_l = hs_l.step(x_l, b0l, b1l, 0.0, a1l, 0.0);
                let mut y_r = hs_r.step(x_r, b0r, b1r, 0.0, a1r, 0.0);

                if *pinna_cues {
                    let f_notch = (8000.0 + 3500.0 * el_rad.sin()).clamp(4500.0, 13_000.0);
                    let (nb0, nb1, nb2, na1, na2) = peaking_coeffs(f_notch, fs, 4.0, -10.0);
                    let (cb0, cb1, cb2, ca1, ca2) = peaking_coeffs(4200.0, fs, 2.5, 3.5);
                    let rear_db = if fwd_c < 0.0 { 3.0 * fwd_c } else { 0.0 };
                    let (fb0, fb1, fb2, fa1, fa2) = highshelf_coeffs(3000.0, fs, 0.7, rear_db);

                    y_l = pn_l.step(y_l, nb0, nb1, nb2, na1, na2);
                    y_l = pc_l.step(y_l, cb0, cb1, cb2, ca1, ca2);
                    y_l = fb_l.step(y_l, fb0, fb1, fb2, fa1, fa2);

                    y_r = pn_r.step(y_r, nb0, nb1, nb2, na1, na2);
                    y_r = pc_r.step(y_r, cb0, cb1, cb2, ca1, ca2);
                    y_r = fb_r.step(y_r, fb0, fb1, fb2, fa1, fa2);
                }
                left[idx] = y_l;
                right[idx] = y_r;
            }
            HrtfModel::Table { table, nearest, .. } => {
                let s_emit = sample_cubic_lagrange(mono, tau, fs) * spread_gain;
                let mut x_c = s_emit;
                if air_alpha_8k > 0.0 {
                    let g_8k = 10f64.powf(-(air_alpha_8k * r_eff) / 20.0).clamp(0.05, 1.0);
                    let coeff = ((1.0 - g_8k) * 0.85).clamp(0.0, 0.92);
                    air_z_l = (1.0 - coeff) * x_c + coeff * air_z_l;
                    x_c = air_z_l;
                }
                if ir_len == 0 {
                    left[idx] = x_c;
                    right[idx] = x_c;
                } else {
                    ring_mono[ring_idx] = x_c;
                    let (ir_l, ir_r) = table.interpolate(az_rad.to_degrees(), el_rad.to_degrees(), *nearest);
                    let mut acc_l = 0.0;
                    let mut acc_r = 0.0;
                    for m in 0..ir_len {
                        let k = (ring_idx + ir_len - m) % ir_len;
                        let s = ring_mono[k];
                        acc_l += s * ir_l[m];
                        acc_r += s * ir_r[m];
                    }
                    left[idx] = acc_l;
                    right[idx] = acc_r;
                    ring_idx = (ring_idx + 1) % ir_len;
                }
            }
        }
    }

    Ok((left, right))
}

/// Encode stereo `(left, right)` samples (`[-1.0, 1.0]`) into 16-bit PCM WAV bytes.
pub fn write_stereo_wav(left: &[f64], right: &[f64], fs: u32) -> Vec<u8> {
    let n = left.len().min(right.len());
    let data_len = (n * 4) as u32;
    let mut b = Vec::with_capacity(44 + n * 4);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data_len).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes()); // PCM
    b.extend_from_slice(&2u16.to_le_bytes()); // stereo (2 channels)
    b.extend_from_slice(&fs.to_le_bytes());
    b.extend_from_slice(&(fs * 4).to_le_bytes()); // byte rate = fs * 2 ch * 2 bytes
    b.extend_from_slice(&4u16.to_le_bytes()); // block align = 4 bytes
    b.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..n {
        let l = (left[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let r = (right[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        b.extend_from_slice(&l.to_le_bytes());
        b.extend_from_slice(&r.to_le_bytes());
    }
    b
}

// =================================================================================================
// Unit Tests
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_tone(freq_hz: f64, spl_db: f64, fs: f64, duration_s: f64) -> Vec<f64> {
        let n = (fs * duration_s).round() as usize;
        let amp = SQRT_2 * db_spl_to_pa(spl_db);
        (0..n).map(|i| amp * (2.0 * PI * freq_hz * i as f64 / fs).sin()).collect()
    }

    #[test]
    fn fft_arbitrary_lengths_and_parseval() {
        for n in [64usize, 97, 300, 1000] {
            let mut x: Vec<Complex64> =
                (0..n).map(|i| Complex64::new((i as f64 * 0.37).sin(), (i as f64 * 0.19).cos())).collect();
            let orig = x.clone();
            let energy_t: f64 = x.iter().map(|c| c.norm_sqr()).sum();
            fft(&mut x);
            let energy_f: f64 = x.iter().map(|c| c.norm_sqr()).sum::<f64>() / n as f64;
            assert!((energy_t - energy_f).abs() < 1e-9 * energy_t, "Parseval N={n}");
            ifft(&mut x);
            for (a, b) in x.iter().zip(&orig) {
                assert!((a - b).norm() < 1e-10, "roundtrip N={n}");
            }
        }
    }

    /// Closed-form A-weighting of IEC 61672-1 with the pole frequencies rounded to 4 digits,
    /// normalized to 0 dB at 1 kHz (equivalent to the "+2.00 dB" form of the standard).
    fn a_weighting_closed_form(f: f64) -> f64 {
        let (f1, f2, f3, f4) = (20.6_f64, 107.7_f64, 737.9_f64, 12194.0_f64);
        let ra = |f: f64| {
            let f2s = f * f;
            f4 * f4 * f2s * f2s / ((f2s + f1 * f1) * ((f2s + f2 * f2) * (f2s + f3 * f3)).sqrt() * (f2s + f4 * f4))
        };
        20.0 * (ra(f) / ra(1000.0)).log10()
    }

    #[test]
    fn iec_61672_weighting_values() {
        assert!(weighting_db(1000.0, Weighting::A).abs() < 1e-9);
        assert!(weighting_db(1000.0, Weighting::C).abs() < 1e-9);
        assert!(weighting_db(1000.0, Weighting::Z).abs() < 1e-9);
        // Rounded pole frequencies change the curve by < 0.01 dB, so 0.01 dB is the tolerance.
        for f in [31.5, 63.0, 100.0, 125.0, 250.0, 4000.0, 8000.0, 10_000.0] {
            let got = weighting_db(f, Weighting::A);
            let want = a_weighting_closed_form(f);
            assert!((got - want).abs() < 0.01, "A({f}) = {got} vs closed form {want}");
        }
        // A-weighting rises monotonically from 20 Hz to its maximum near 2.5 kHz.
        let mut prev = weighting_db(20.0, Weighting::A);
        for k in 1..=40 {
            let f = 20.0 * (2500.0f64 / 20.0).powf(k as f64 / 40.0);
            let a = weighting_db(f, Weighting::A);
            assert!(a > prev, "A-weighting not increasing at {f} Hz");
            prev = a;
        }
    }

    #[test]
    fn sone_phon_definition_and_zwicker_tone_self_consistency() {
        // Definition of the sone: N = 2^((L_N - 40) / 10) for L_N >= 40 phon, exact in both
        // directions, and the two conversions are inverse to each other.
        for phon in [40.0, 50.0, 63.7, 80.0, 100.0] {
            let n = phon_to_sone(phon);
            assert!((n - 2f64.powf((phon - 40.0) / 10.0)).abs() < 1e-12 * n);
            assert!((sone_to_phon(n) - phon).abs() < 1e-9);
            if phon >= 40.0 {
                let doubled = phon_to_sone(phon + 10.0);
                assert!((doubled / n - 2.0).abs() < 1e-12, "doubling per 10 phon at {phon}");
            }
        }
        assert!((phon_to_sone(40.0) - 1.0).abs() < 1e-12);
        assert!((sone_to_phon(1.0) - 40.0).abs() < 1e-12);
        for phon in [10.0, 25.0, 39.0] {
            assert!((sone_to_phon(phon_to_sone(phon)) - phon).abs() < 1e-9);
        }

        // A 1 kHz free-field tone at L dB SPL has loudness level L phon by definition of the
        // phon, so N = 2^((L - 40)/10). The band-level approximation of the Zwicker method
        // reproduces this within 15 % for 40..80 dB (1 kHz critical-band tables).
        let fs = 48_000.0;
        let levels = [40.0, 50.0, 60.0, 70.0, 80.0];
        let mut prev = 0.0;
        for &lvl in &levels {
            let l = zwicker_loudness(&sine_tone(1000.0, lvl, fs, 0.5), fs, FieldType::Free);
            let want = 2f64.powf((lvl - 40.0) / 10.0);
            assert!((l.loudness_sone / want - 1.0).abs() < 0.15, "{lvl} dB: {} sone vs {want}", l.loudness_sone);
            assert!((l.loudness_phon - lvl).abs() < 2.0, "{lvl} dB: {} phon", l.loudness_phon);
            // Loudness is strictly increasing with level.
            assert!(l.loudness_sone > prev);
            prev = l.loudness_sone;
        }

        // Monotonicity of the band-level entry point: raising one band raises the loudness.
        let mut bands = [-60.0f64; 28];
        let mut prev = 0.0;
        for lvl in (30..=90).step_by(5) {
            bands[16] = lvl as f64; // 1 kHz one-third-octave band
            let n = zwicker_loudness_from_bands(&bands, FieldType::Free).loudness_sone;
            assert!(n > prev, "loudness not increasing at {lvl} dB: {n} <= {prev}");
            prev = n;
        }
    }

    #[test]
    fn sound_quality_sharpness_roughness_fluctuation_tonality() {
        let fs = 48_000.0;
        let n = (fs * 1.0) as usize;
        let p60 = db_spl_to_pa(60.0);

        // Sharpness of 1 kHz tone at 60 dB ~ 1.0 acum
        let tone60 = sine_tone(1000.0, 60.0, fs, 1.0);
        let s = sharpness(&tone60, fs, FieldType::Free);
        assert!((s - 1.0).abs() < 0.15, "sharpness={s}");

        // Roughness: 1 kHz 60 dB 100% AM @ 70 Hz ~ 1.0 asper
        let mut am70: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / fs;
                (1.0 + (2.0 * PI * 70.0 * t).sin()) * (2.0 * PI * 1000.0 * t).sin()
            })
            .collect();
        let rms70 = (am70.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
        for v in &mut am70 {
            *v *= p60 / rms70;
        }
        let r70 = roughness(&am70, fs);
        assert!((r70 - 1.0).abs() < 0.1, "roughness 70 Hz={r70}");
        assert!(roughness(&tone60, fs) < 0.05);

        // Fluctuation strength: 1 kHz 60 dB 100% AM @ 4 Hz ~ 1.0 vacil
        let mut am4: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / fs;
                (1.0 + (2.0 * PI * 4.0 * t).sin()) * (2.0 * PI * 1000.0 * t).sin()
            })
            .collect();
        let rms4 = (am4.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
        for v in &mut am4 {
            *v *= p60 / rms4;
        }
        let f4 = fluctuation_strength(&am4, fs);
        assert!((f4 - 1.0).abs() < 0.1, "fluctuation 4 Hz={f4}");

        // Tonality on 1 kHz 60 dB tone + pseudo-random noise at 55 dB
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut mix = tone60.clone();
        let mut noise = Vec::with_capacity(n);
        for _ in 0..n {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            noise.push((rng >> 11) as f64 / (1u64 << 53) as f64 - 0.5);
        }
        let n_rms = (noise.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
        let n_scale = db_spl_to_pa(55.0) / n_rms;
        for (m, w) in mix.iter_mut().zip(noise) {
            *m += w * n_scale;
        }
        let ton = analyze_tonality(&mix, fs);
        assert!(ton.prominent, "expected prominent tone");
        assert!(ton.tnr_db > 15.0 && ton.pr_db > 15.0, "tnr={} pr={}", ton.tnr_db, ton.pr_db);
        assert!((ton.tone_freq_hz - 1000.0).abs() < 5.0);
        // No K_T rule is built in: without one the adjustment is 0 dB, and the audibility of a
        // 60 dB tone over a 55 dB broadband noise is large and positive.
        assert_eq!(ton.din_kt_db, 0.0);
        assert!(ton.delta_l_ta_db > 6.0, "delta_l_ta = {}", ton.delta_l_ta_db);
        // A user-supplied rule is applied to the same audibility (here a 0..6 dB ramp over 0..10 dB).
        let rule = TonalAdjustmentRule::new(vec![(0.0, 0.0), (10.0, 6.0)]);
        let ton2 = analyze_tonality_with_rule(&mix, fs, &rule);
        assert!((ton2.delta_l_ta_db - ton.delta_l_ta_db).abs() < 1e-9);
        assert!((ton2.din_kt_db - rule.adjustment_db(ton.delta_l_ta_db)).abs() < 1e-12);
        assert!(ton2.din_kt_db > 3.0, "K_T = {}", ton2.din_kt_db);
    }

    #[test]
    fn order_tracking_and_sdof_frf() {
        // Linear RPM sweep 600 -> 2400 RPM with 2nd and 6th orders
        let fs = 8000.0;
        let n = (fs * 2.0) as usize;
        let rpm: Vec<f64> = (0..n).map(|i| 600.0 + 1800.0 * (i as f64 / n as f64)).collect();
        let mut th = 0.0;
        let mut sig = Vec::with_capacity(n);
        for &r in &rpm {
            th += 2.0 * PI * (r / 60.0) / fs;
            sig.push(1.5 * (2.0 * th).sin() + 0.8 * (6.0 * th).sin());
        }
        let ot = order_tracking(&sig, fs, &rpm, &[2.0, 6.0], 64, 4).unwrap();
        let mid = ot.order_cuts[0].1.len() / 2;
        assert!((ot.order_cuts[0].1[mid] - 1.5).abs() < 0.05, "ord2={}", ot.order_cuts[0].1[mid]);
        assert!((ot.order_cuts[1].1[mid] - 0.8).abs() < 0.05, "ord6={}", ot.order_cuts[1].1[mid]);

        // 1-DOF spring-mass-damper FRF recovery
        let fs_frf = 4000.0;
        let n_frf = 65_536usize;
        let m = 2.0;
        let k_s = m * (2.0 * PI * 50.0).powi(2);
        let c_d = 2.0 * 0.1 * (m * k_s).sqrt(); // zeta = 0.1
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let u: Vec<f64> = (0..n_frf)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect();
        let u_spec = rfft(&u);
        let df = fs_frf / n_frf as f64;
        let y_spec: Vec<Complex64> = u_spec
            .iter()
            .enumerate()
            .map(|(k, &uk)| {
                let w = 2.0 * PI * k as f64 * df;
                let h = Complex64::new(1.0, 0.0) / Complex64::new(k_s - m * w * w, c_d * w);
                uk * h
            })
            .collect();
        let y = irfft(&y_spec, n_frf);
        let frf = compute_frf(&u, &y, fs_frf, 8192, 4096, WindowKind::Hann).unwrap();
        let bin_50 = (50.0 / (fs_frf / 8192.0)).round() as usize;
        let w50 = 2.0 * PI * frf.freq_hz[bin_50];
        let h_ref = Complex64::new(1.0, 0.0) / Complex64::new(k_s - m * w50 * w50, c_d * w50);
        assert!(frf.coherence[bin_50] > 0.99, "coh={}", frf.coherence[bin_50]);
        assert!((frf.h1[bin_50] - h_ref).norm() / h_ref.norm() < 0.03);
    }

    #[test]
    fn binaural_itd_doppler_and_stereo_wav() {
        let itd_90 = woodworth_itd(0.5 * PI, 0.0, 0.0875, 343.0);
        assert!((itd_90 * 1e3 - 0.6558).abs() < 0.01, "ITD 90 deg = {} ms", itd_90 * 1e3);

        // Moving source approaching at v_s = 34.3 m/s (M = 0.1): f' = 1000 / 0.9 = 1111.11 Hz
        let fs = 48_000.0;
        let n = (fs * 0.6) as usize;
        let f0 = 1000.0;
        let v_s = 34.3;
        let mono: Vec<f64> = (0..n).map(|i| (2.0 * PI * f0 * i as f64 / fs).sin()).collect();
        let model = HrtfModel::SphericalKemar { head_radius_m: 0.0875, sound_speed_mps: 343.0, pinna_cues: false };
        let (left, right) = render_binaural_trajectory(
            &mono,
            fs,
            &|t| [80.0 - v_s * t, 0.0, 0.0],
            &|_| ListenerPose::default(),
            &model,
            None,
        )
        .unwrap();

        // Analyze steady portion after propagation arrival (t > 0.25 s)
        let seg = &left[(0.25 * fs) as usize..];
        let win = build_window(WindowKind::Hann, seg.len());
        let wsig: Vec<f64> = seg.iter().zip(&win.coeffs).map(|(&s, &w)| s * w).collect();
        let spec = rfft(&wsig);
        let peak_bin = spec
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.norm().partial_cmp(&b.1.norm()).unwrap())
            .map(|(k, _)| k)
            .unwrap();
        let f_meas = peak_bin as f64 * (fs / seg.len() as f64);
        assert!((f_meas - 1111.11).abs() < 5.0, "Doppler f_meas={f_meas}");

        let wav = write_stereo_wav(&left, &right, 48_000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 2); // 2 channels (stereo)
        assert_eq!(wav.len(), 44 + n * 4);
    }

    #[test]
    fn epnl_pwm_sidebands_and_hrir_table() {
        // EPNL: 1 kHz 40 dB -> PNL = 40.0 PNdB; +20 dB spike at 1 kHz -> tone correction = 20/3 dB
        let mut b40 = [0.0; 24];
        b40[13] = 40.0;
        let r40 = compute_epnl_from_frames(&[b40], 0.5);
        assert!((r40.pnl[0] - 40.0).abs() < 1e-6);

        let mut b_tone = [60.0; 24];
        b_tone[13] = 80.0;
        let r_t = compute_epnl_from_frames(&[b_tone], 0.5);
        assert!((r_t.tone_correction_c[0] - 20.0 / 3.0).abs() < 1e-6);

        // PWM sidebands around f_sw = 4000 Hz, f_e = 100 Hz
        let fs = 32_000.0;
        let n = 16_000usize;
        let sig: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / fs;
                0.5 * (2.0 * PI * 4000.0 * t).sin()
                    + 0.25 * (2.0 * PI * 4100.0 * t).sin()
                    + 0.25 * (2.0 * PI * 3900.0 * t).sin()
            })
            .collect();
        let pwm = pwm_sideband_analysis(&sig, fs, 4000.0, 100.0);
        let sb_p1 = pwm.sidebands.iter().find(|s| s.carrier_m == 1 && s.sideband_n == 1).unwrap();
        assert!((sb_p1.amp_pa - 0.25).abs() < 0.02, "sb_p1={}", sb_p1.amp_pa);

        // HRIR CSV loader & angular interpolation
        let csv = "az,el,l0,l1,r0,r1\n0,0,1.0,0.0,1.0,0.0\n90,0,0.4,0.0,1.2,0.0\n";
        let tbl = HrirTable::from_csv(csv, 48_000).unwrap();
        let (hl, hr) = tbl.interpolate(45.0, 0.0, false);
        assert!((hl[0] - 0.7).abs() < 1e-6 && (hr[0] - 1.1).abs() < 1e-6);
    }
}

//! Checks for the nonlinear Klippel electro-dynamic loudspeaker / micro-speaker / LRA transducer model.
//!
//! Closed-form comparisons: small-signal Thiele-Small resonance and impedance at f_s, the baffled circular
//! piston directivity (Bessel series, sidelobe level, -6 dB beamwidth, half-space directivity factor), leading-order
//! perturbation theory of the harmonic and intermodulation distortion of the nonlinear force factor Bl(x) and
//! suspension Kms(x), and the linear LRA burst (resonant build-up 1 - exp(-sigma t) of the acceleration, free and
//! braked decay) that the nonlinear presets are bracketed by.
//!
//! Perturbation theory (harmonic balance of M x'' + R x' + F_k(x) = Bl(x) i, L i' + Re i + Bl(x) x' = V, constant L):
//! with the complex mechanical-electrical stiffness D(w) = k0 - M w^2 + j w R + j w Bl0^2 / (Re + j w L) and the linear
//! fundamental X = Bl0 V / ((Re + j w L) D(w)), the radiated pressure is proportional to the acceleration, so the n-th
//! harmonic ratio of the pressure is n^2 |X_n| / |X|.
//!   * Bl(x) = b0 + b1 x:  X_2 = (b1/2) [X I_1 - j b0 w X^2 / (Re + 2 j w L)] / D(2w),  HD2 = 4 |X_2| / |X|.
//!   * Kms(x) = k0 + k1 x:  X_2 = -(k1 X^2 / 4) / D(2w),  HD2 = |k1| |X| / |D(2w)|.
//!   * Kms(x) = k0 + k2 x^2 (F_k = k0 x + k2 x^3 / 3):  X_3 = -(k2 X^3 / 12) / D(3w),  HD3 = (3/4) k2 |X|^2 / |D(3w)|.
//!   * Two tones (X_a at f1, X_b at f2) through the cubic Kms: the sidebands at f2 +- 2 f1 have the force (k2/4) X_a^2
//!     X_b, so IMD3 = sqrt(sum_s (w_s^2 |X_s|)^2) / (w_2^2 |X_b|) with X_s = (k2/4) X_a^2 X_b / |D(w_s)|; there is no
//!     second-order intermodulation for the symmetric nonlinearity.
//! The first-order terms neglect the change of the fundamental by the nonlinearity (below 1 % at the 2 mm amplitude
//! used), so the harmonic ratios agree within 3 % and the intermodulation within 10 %.
//!
//! Structural checks only (no closed-form value): the large-signal preset THD exceeds three times the small-signal
//! THD and 1 %, the preset two-tone IMD exceeds 0.5 %, active braking shortens the fall time of the nonlinear LRA, and
//! the binaural WAV has a valid RIFF header and the sampling rate and sample count of the simulation.
//!
//! Independent references:
//! - L. E. Kinsler, A. R. Frey, A. B. Coppens & J. V. Sanders, *Fundamentals of Acoustics*, 4th ed.,
//!   Wiley, 2000, Ch. 7 §7.4 (baffled circular piston directivity D(theta) = |2 J_1(ka sin theta)/(ka sin theta)|,
//!   first sidelobe peak -17.57 dB at ka sin theta = 5.1356, -6 dB angle at ka sin theta = 2.212,
//!   and exact half-space directivity factor Q_hemi = (ka)^2 / [2 (1 - J_1(2 ka)/(ka))]).

use crate::common::measure;
use num_complex::Complex64 as C64;
use omp::acoustics1d::transducer::{
    KlippelTransducer, analyze_transducer_psychoacoustics, baffled_piston_directivity, compute_thd,
    compute_two_tone_imd, haptic_burst_metrics, simulate_transducer,
};
use std::f64::consts::PI;

/// Independent Bessel function J_1(x) evaluated from its convergent Maclaurin series
/// (Abramowitz & Stegun 9.1.10): J_1(x) = sum_{m>=0} (-1)^m (x/2)^(2m+1) / (m! (m+1)!).
fn bessel_j1_series(x: f64) -> f64 {
    let hx = 0.5 * x;
    let hx2 = hx * hx;
    let mut sum = 0.0;
    let mut term = hx;
    for m in 0..45 {
        sum += term;
        let mf = (m + 1) as f64;
        term *= -hx2 / (mf * (mf + 1.0));
        if term.abs() < 1e-16 * sum.abs().max(1.0) {
            break;
        }
    }
    sum
}

// ---- small complex arithmetic and the linear electro-mechanical model used by the perturbation theory ----
type C = (f64, f64);
fn cm(a: C, b: C) -> C {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}
fn cd(a: C, b: C) -> C {
    let d = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}
fn cs(a: C, b: C) -> C {
    (a.0 - b.0, a.1 - b.1)
}
fn cabs(a: C) -> f64 {
    a.0.hypot(a.1)
}

/// Linear constants of a transducer: force factor, resistance, inductance, moving mass, damping, stiffness.
#[derive(Clone, Copy)]
struct Lin {
    bl: f64,
    re: f64,
    l: f64,
    m: f64,
    r: f64,
    k: f64,
}

impl Lin {
    fn of(t: &KlippelTransducer) -> Self {
        Self {
            bl: t.bl_coeffs[0],
            re: t.re_ohm,
            l: t.le_x_coeffs[0],
            m: t.m_ms_kg,
            r: t.r_ms_ns_per_m,
            k: t.kms_coeffs[0],
        }
    }
    /// Electrical impedance of the blocked coil, Re + j w L.
    fn ze(&self, w: f64) -> C {
        (self.re, w * self.l)
    }
    /// D(w) = k0 - M w^2 + j w R + j w Bl0^2 / (Re + j w L).
    fn d(&self, w: f64) -> C {
        let t = cd((self.bl * self.bl, 0.0), self.ze(w));
        (self.k - self.m * w * w - w * t.1, w * self.r + w * t.0)
    }
    /// Linear displacement amplitude (complex, peak) for the complex voltage amplitude `v`.
    fn x(&self, w: f64, v: C) -> C {
        cd(cm((self.bl, 0.0), v), cm(self.ze(w), self.d(w)))
    }
    /// Current amplitude for the voltage `v` and displacement `x`: (V - j w Bl X) / (Re + j w L).
    fn i(&self, w: f64, v: C, x: C) -> C {
        cd(cs(v, (-w * self.bl * x.1, w * self.bl * x.0)), self.ze(w))
    }
}

#[test]
fn klippel_small_signal_thd_imd_directivity_and_lra_haptics() {
    // 1. Small-signal Thiele-Small analytical resonance & impedance peak (without fluid mass)
    let mut lin = KlippelTransducer::woofer_6_5_inch_klippel();
    lin.acoustic_loading = false;
    lin.bl_coeffs = vec![7.4];
    lin.kms_coeffs = vec![1540.0];
    lin.le_x_coeffs = vec![0.60e-3];
    lin.le_i_coeffs = [0.0, 0.0];

    let ts = lin.small_signal_thiele_small();
    let expected_fs = (1540.0 / 0.0170_f64).sqrt() / (2.0 * PI);
    assert!((ts.fs_hz - expected_fs).abs() < 1e-9);

    let (z_fs, _, _) = lin.small_signal_frf(ts.fs_hz, 1.0);
    // At exact f_s, reactive mechanical term cancels so Re(Z_e) = R_e + Bl^2 / R_ms
    let expected_re_fs = lin.re_ohm + 7.4 * 7.4 / lin.r_ms_ns_per_m;
    assert!(
        (z_fs.re - expected_re_fs).abs() / expected_re_fs < 1e-6,
        "impedance real part at f_s: got {:.3}, expected {:.3}",
        z_fs.re,
        expected_re_fs
    );

    // 2. Linear vs nonlinear Klippel THD scaling with drive amplitude
    // 24 kHz / 60 Hz = 400 samples/cycle exact; skip 6 cycles (0.10 s, >30 decay time constants)
    // and analyze 12 exact integer steady-state cycles (4800 samples) to eliminate spectral leakage.
    let fs: f64 = 24_000.0;
    let f0: f64 = 60.0;
    let samples_per_cycle = (fs / f0).round() as usize; // 400
    let skip_samples = 6 * samples_per_cycle; // 0.10 s
    let window_samples = 12 * samples_per_cycle; // 0.20 s (12 exact integer cycles)
    let n = skip_samples + window_samples;
    let make_sine = |amp: f64| -> Vec<f64> { (0..n).map(|i| amp * (2.0 * PI * f0 * i as f64 / fs).sin()).collect() };

    let nl = KlippelTransducer::woofer_6_5_inch_klippel();
    let sim_lin = simulate_transducer(&lin, &make_sine(14.0), fs, 1.0, 4).expect("linear sim");
    let sim_nl_small = simulate_transducer(&nl, &make_sine(0.5), fs, 1.0, 4).expect("nl small sim");
    let sim_nl_large = simulate_transducer(&nl, &make_sine(14.0), fs, 1.0, 4).expect("nl large sim");

    let thd_lin = compute_thd(&sim_lin.pressure_pa[skip_samples..], fs, f0, 5);
    let thd_small = compute_thd(&sim_nl_small.pressure_pa[skip_samples..], fs, f0, 5);
    let thd_large = compute_thd(&sim_nl_large.pressure_pa[skip_samples..], fs, f0, 5);

    assert!(
        thd_lin.thd_percent < 0.01,
        "linear driver THD over exact integer cycles must be < 0.01%, got {:.5}%",
        thd_lin.thd_percent
    );
    measure("preset_thd_large_percent", thd_large.thd_percent, f64::NAN);
    measure("preset_thd_small_percent", thd_small.thd_percent, f64::NAN);
    // Regression guard, not a physics reference (the preset has polynomial Bl, Kms and Le, with no closed form here;
    // the perturbation theory of the single-term cases is checked in `klippel_distortion_matches_leading_order_
    // perturbation_theory`): 3.04 % and 0.0188 % observed, 5 % bands.
    assert!((thd_large.thd_percent / 3.036 - 1.0).abs() < 0.05, "preset large-signal THD {} %", thd_large.thd_percent);
    assert!(
        (thd_small.thd_percent / 0.018_77 - 1.0).abs() < 0.05,
        "preset small-signal THD {} %",
        thd_small.thd_percent
    );
    assert!(
        thd_large.thd_percent > 3.0 * thd_small.thd_percent && thd_large.thd_percent > 1.0,
        "large-signal Klippel THD ({:.2}%) must strongly exceed small-signal ({:.2}%)",
        thd_large.thd_percent,
        thd_small.thd_percent
    );

    // 3. Two-tone IMD (60 Hz bass modulating 600 Hz midrange through Bl(x) & Le(x))
    let imd = compute_two_tone_imd(&nl, 60.0, 10.0, 600.0, 2.5, 24_000.0, 0.20, 1.0).expect("two-tone IMD");
    measure("preset_imd_total_percent", imd.imd_total_percent, f64::NAN);
    // Regression guard (3.59 % observed, 5 % band); the physics assertion is the bound below and the perturbation
    // theory of the single-term cases further down
    assert!((imd.imd_total_percent / 3.593 - 1.0).abs() < 0.05, "preset total IMD {} %", imd.imd_total_percent);
    assert!(
        imd.imd_total_percent > 0.5 && imd.imd_total_percent.is_finite(),
        "expected measurable two-tone IMD > 0.5%, got {:.3}%",
        imd.imd_total_percent
    );

    // 4. Baffled circular piston directivity D(theta) = |2 J_1(ka sin theta) / (ka sin theta)|
    //    Validated independently against Bessel series J_1(x) across all 91 polar angles and
    //    Kinsler, Frey, Coppens & Sanders (Fundamentals of Acoustics, 4th ed., Ch. 7 sec. 7.4):
    //    First Bessel zero j_{1,1} = 3.83170597: choose ka = 3.83170597 / sin(30 deg) = 7.663412.
    let a = 0.065;
    let c = 343.0;
    let ka_target = 3.831_705_97 / (30.0_f64.to_radians().sin());
    let f_null = ka_target * c / (2.0 * PI * a);
    let dir_hi = baffled_piston_directivity(a, f_null, c, 91); // 1 deg steps
    let dir_lo = baffled_piston_directivity(a, 200.0, c, 91);
    assert!((dir_hi.magnitude[0] - 1.0).abs() < 1e-12, "on-axis D(0) must be 1.0");
    assert!(dir_hi.magnitude[30] < 1e-5, "first Bessel null at 30 deg must vanish, got {}", dir_hi.magnitude[30]);

    // Pointwise agreement against independent Maclaurin Bessel J_1 series across 0..=90 deg
    for (&deg, &mag) in dir_hi.angles_deg.iter().zip(&dir_hi.magnitude) {
        let x = ka_target * deg.to_radians().sin();
        let exact = if x.abs() < 1e-10 { 1.0 } else { (2.0 * bessel_j1_series(x) / x).abs() };
        assert!(
            (mag - exact).abs() < 1e-9,
            "piston directivity at {deg} deg: got {mag:.12} vs independent Bessel series {exact:.12}"
        );
    }

    // Kinsler et al. Ch. 7 landmarks at ka = 7.663412:
    //  - First sidelobe peak at x = j_{2,1} = 5.135622 (theta = 42.08 deg): |D| = 0.13228 (-17.57 dB)
    //  - -6 dB beamwidth: 2*arcsin(2.212 / ka) = 33.55 deg (1 deg angular grid gives <= 0.3 deg interp error)
    //  - Half-space directivity factor closed form: Q_hemi = (ka)^2 / [2 * (1 - J_1(2*ka)/ka)] = 30.092
    let sidelobe_max = dir_hi.magnitude[31..=65].iter().copied().fold(0.0_f64, f64::max);
    let sidelobe_db = 20.0 * sidelobe_max.log10();
    assert!(
        (sidelobe_db - (-17.57)).abs() < 0.15,
        "first sidelobe level {sidelobe_db:.2} dB vs Kinsler exact -17.57 dB"
    );
    let bw6_exact_deg = 2.0 * (2.212 / ka_target).asin().to_degrees();
    assert!(
        (dir_hi.beamwidth_6db_deg - bw6_exact_deg).abs() < 0.5,
        "-6 dB beamwidth {:.2} deg vs Kinsler exact {bw6_exact_deg:.2} deg",
        dir_hi.beamwidth_6db_deg
    );
    let q_hemi_exact = 0.5 * ka_target * ka_target / (1.0 - bessel_j1_series(2.0 * ka_target) / ka_target);
    assert!(
        (dir_hi.directivity_factor_q - q_hemi_exact).abs() / q_hemi_exact < 5e-3,
        "half-space directivity factor Q = {:.4} vs exact {:.4}",
        dir_hi.directivity_factor_q,
        q_hemi_exact
    );
    assert!(
        dir_hi.beamwidth_6db_deg < dir_lo.beamwidth_6db_deg
            && dir_hi.directivity_index_db > dir_lo.directivity_index_db,
        "high frequency must beam more narrowly than low frequency"
    );

    // 5. LRA 175 Hz haptic burst + active braking vs free ring-down + psychoacoustic binaural WAV
    let lra = KlippelTransducer::lra_haptic_175hz();
    let fs_lra = 16_000.0;
    let n_lra = (0.08 * fs_lra) as usize;
    let f_res = lra.small_signal_thiele_small().fs_hz;
    let v_free: Vec<f64> = (0..n_lra)
        .map(|i| {
            let t = i as f64 / fs_lra;
            if t >= 0.004 && t <= 0.032 { 2.5 * (2.0 * PI * f_res * (t - 0.004)).sin() } else { 0.0 }
        })
        .collect();
    let v_braked: Vec<f64> = (0..n_lra)
        .map(|i| {
            let t = i as f64 / fs_lra;
            if t >= 0.004 && t <= 0.032 {
                2.5 * (2.0 * PI * f_res * (t - 0.004)).sin()
            } else if t > 0.032 && t <= 0.039 {
                -2.5 * (2.0 * PI * f_res * (t - 0.004)).sin()
            } else {
                0.0
            }
        })
        .collect();
    let sim_free = simulate_transducer(&lra, &v_free, fs_lra, 0.3, 4).expect("lra free");
    let sim_braked = simulate_transducer(&lra, &v_braked, fs_lra, 0.3, 4).expect("lra braked");
    let m_free = haptic_burst_metrics(&sim_free, 0.004, 0.032);
    let m_braked = haptic_burst_metrics(&sim_braked, 0.004, 0.032);
    measure("lra_preset_peak_accel_g", m_braked.peak_accel_g, f64::NAN);
    // Regression guard (129.0 g observed, 5 % band; the linear copy below has the closed-form build-up)
    assert!((m_braked.peak_accel_g / 129.0 - 1.0).abs() < 0.05, "LRA preset peak {} g", m_braked.peak_accel_g);
    assert!(m_braked.peak_accel_g > 1.5, "LRA peak accel = {:.2} g", m_braked.peak_accel_g);
    assert!(
        m_braked.fall_time_10_s < m_free.fall_time_10_s,
        "active braking fall time ({:.1} ms) must be shorter than free decay ({:.1} ms)",
        m_braked.fall_time_10_s * 1e3,
        m_free.fall_time_10_s * 1e3
    );

    // 6. Psychoacoustics & binaural WAV hook. The linear driver (THD < 0.01 %) radiates a pure 60 Hz tone: the unweighted
    //    level is 20 log10(p_rms / 20 uPa) exactly, and the A-weighted level is lower by the A-weighting of 60 Hz
    //    (IEC 61672-1: R_A(f) = 12194^2 f^4 / ((f^2 + 20.6^2) sqrt((f^2 + 107.7^2)(f^2 + 737.9^2)) (f^2 + 12194^2)),
    //    A = 20 log10 R_A + 2.00 dB = -27.05 dB at 60 Hz).
    let psycho_lin = analyze_transducer_psychoacoustics(&sim_lin, 25.0, 0.0).expect("linear psychoacoustics");
    let p_rms = (sim_lin.pressure_pa.iter().map(|v| v * v).sum::<f64>() / sim_lin.pressure_pa.len() as f64).sqrt();
    let spl_exact = 20.0 * (p_rms / 20.0e-6).log10();
    assert!(
        (psycho_lin.spl_db - spl_exact).abs() < 1e-6,
        "SPL {} dB vs 20 log10(p_rms/20 uPa) = {spl_exact}",
        psycho_lin.spl_db
    );
    let f2 = 60.0_f64 * 60.0;
    let r_a = 12194.0_f64.powi(2) * f2 * f2
        / ((f2 + 20.6_f64.powi(2))
            * ((f2 + 107.7_f64.powi(2)) * (f2 + 737.9_f64.powi(2))).sqrt()
            * (f2 + 12194.0_f64.powi(2)));
    let a_60 = 20.0 * r_a.log10() + 2.0;
    measure("laeq_minus_spl_db", psycho_lin.laeq_dba - psycho_lin.spl_db, a_60);
    // observed -26.96 against -27.05 dB (0.09 dB): the filter evaluated at the 60 Hz fundamental against the A-weighting
    // of the whole spectrum, so 0.15 dB
    assert!(
        (psycho_lin.laeq_dba - psycho_lin.spl_db - a_60).abs() < 0.15,
        "A-weighted level {} dB vs {} dB + A(60 Hz) = {a_60} dB",
        psycho_lin.laeq_dba,
        psycho_lin.spl_db
    );
    let psycho = analyze_transducer_psychoacoustics(&sim_nl_large, 25.0, 0.0).expect("transducer psychoacoustics");
    assert!(psycho.loudness.loudness_sone > 0.0 && psycho.loudness.loudness_sone.is_finite());
    assert!(psycho.sharpness_acum.is_finite() && psycho.roughness_asper.is_finite());
    // WAV container (RIFF/WAVE PCM): 2 channels, the simulation sampling rate, 16 bit, data size = 4 bytes per frame.
    let wav = &psycho.wav_bytes;
    let le16 = |o: usize| u16::from_le_bytes([wav[o], wav[o + 1]]) as u32;
    let le32 = |o: usize| u32::from_le_bytes([wav[o], wav[o + 1], wav[o + 2], wav[o + 3]]);
    assert!(wav.len() > 44 && &wav[0..4] == b"RIFF" && &wav[8..12] == b"WAVE");
    assert_eq!((le16(22), le32(24), le16(34)), (2, 24_000, 16), "WAV channels / sampling rate / bits per sample");
    assert_eq!(le32(40) as usize, wav.len() - 44, "WAV data chunk size");
    assert_eq!(le32(40) as usize, 4 * psycho.binaural_left.len(), "WAV frames vs binaural samples");
}

/// Driven transducer with the force factor, stiffness and inductance polynomials of the test, no acoustic loading.
fn lin_woofer(bl: Vec<f64>, kms: Vec<f64>) -> KlippelTransducer {
    let mut t = KlippelTransducer::woofer_6_5_inch_klippel();
    t.acoustic_loading = false;
    t.bl_coeffs = bl;
    t.kms_coeffs = kms;
    t.le_x_coeffs = vec![0.60e-3];
    t.le_i_coeffs = [0.0, 0.0];
    t
}

#[test]
fn klippel_distortion_matches_leading_order_perturbation_theory() {
    let w = 2.0 * PI * 60.0;
    let (fs, f0) = (24_000.0, 60.0);
    let spc = 400; // samples per cycle
    let (skip, window) = (6 * spc, 12 * spc);
    let n = skip + window;
    let v0 = 6.4; // about 2 mm displacement amplitude
    let drive: Vec<f64> = (0..n).map(|i| v0 * (2.0 * PI * f0 * i as f64 / fs).sin()).collect();
    let v_c: C = (0.0, -v0); // v0 sin(wt) = Re[(-j v0) e^{jwt}]
    let thd_of = |t: &KlippelTransducer| {
        let sim = simulate_transducer(t, &drive, fs, 1.0, 4).expect("simulation");
        compute_thd(&sim.pressure_pa[skip..], fs, f0, 5)
    };

    // (a) force factor Bl(x) = b0 + b1 x
    let (b0, b1) = (7.4, -18.0);
    let lin_a = lin_woofer(vec![b0, b1], vec![1540.0]);
    let lin = Lin::of(&lin_a);
    let x1 = lin.x(w, v_c);
    let i1 = lin.i(w, v_c, x1);
    let term = cs(cm(x1, i1), cd(cm((0.0, b0 * w), cm(x1, x1)), lin.ze(2.0 * w)));
    let x2 = cd(cm((0.5 * b1, 0.0), term), lin.d(2.0 * w));
    let hd2_bl = 4.0 * cabs(x2) / cabs(x1);
    let got = thd_of(&lin_a).hd2_ratio;
    measure("hd2_bl_asymmetry", got, hd2_bl);
    assert!(
        // observed -0.015 %: the next order of the perturbation series, 0.03 %
        (got / hd2_bl - 1.0).abs() < 0.0003,
        "HD2 of Bl(x) = b0 + b1 x: {got:.5e} vs perturbation theory {hd2_bl:.5e}"
    );

    // (b) suspension Kms(x) = k0 + k1 x
    let k1 = 1.2e4;
    let lin_b = lin_woofer(vec![7.4], vec![1540.0, k1]);
    let hd2_k = k1 * cabs(x1) / cabs(lin.d(2.0 * w));
    let got = thd_of(&lin_b).hd2_ratio;
    measure("hd2_kms_asymmetry", got, hd2_k);
    assert!(
        // observed -0.065 %, the next order of the series (the HD2 itself is 0.22 %), so 0.1 %
        (got / hd2_k - 1.0).abs() < 0.001,
        "HD2 of Kms(x) = k0 + k1 x: {got:.5e} vs perturbation theory {hd2_k:.5e}"
    );

    // (c) cubic suspension Kms(x) = k0 + k2 x^2: third harmonic, and no second harmonic by symmetry
    let k2 = 2.8e7;
    let lin_c = lin_woofer(vec![7.4], vec![1540.0, 0.0, k2]);
    let hd3_k = 0.75 * k2 * cabs(x1).powi(2) / cabs(lin.d(3.0 * w));
    let thd_c = thd_of(&lin_c);
    measure("hd3_kms_cubic", thd_c.hd3_ratio, hd3_k);
    assert!(
        // observed +0.46 %, the next order of the series (HD3 = 0.39 %), so 1 %
        (thd_c.hd3_ratio / hd3_k - 1.0).abs() < 0.01,
        "HD3 of Kms(x) = k0 + k2 x^2: {:.5e} vs perturbation theory {hd3_k:.5e}",
        thd_c.hd3_ratio
    );
    // (the Hann window of the estimator is periodic over n - 1 samples, which leaves a leakage floor of about 1e-6)
    assert!(thd_c.hd2_ratio < 1e-2 * thd_c.hd3_ratio, "symmetric stiffness gives HD2 {:.3e}", thd_c.hd2_ratio);

    // (d) two-tone intermodulation through the cubic stiffness (14 V at 60 Hz, 2.5 V at 600 Hz): the sidebands at 480 and
    //     720 Hz lie 12 bins (10 Hz) from the carrier, far from every tone of the first signal.
    let (f1, f2, va, vb) = (60.0, 600.0, 14.0, 2.5);
    let (w1, w2) = (2.0 * PI * f1, 2.0 * PI * f2);
    let xa = cabs(lin.x(w1, (0.0, -va)));
    let xb = cabs(lin.x(w2, (0.0, -vb)));
    let side = |ws: f64| (k2 / 4.0 * xa * xa * xb) / cabs(lin.d(ws)) * ws * ws;
    let imd3 = (side(w2 - 2.0 * w1).powi(2) + side(w2 + 2.0 * w1).powi(2)).sqrt() / (w2 * w2 * xb);
    let imd = compute_two_tone_imd(&lin_c, f1, va, f2, vb, fs, 0.20, 1.0).expect("two-tone IMD");
    measure("imd3_kms_cubic", imd.imd3_ratio, imd3);
    assert!(
        // observed +2.0 %: the sidebands also carry terms of the next order in the cubic stiffness, so 4 %
        (imd.imd3_ratio / imd3 - 1.0).abs() < 0.04,
        "third-order IMD of the cubic stiffness: {:.5e} vs perturbation theory {imd3:.5e}",
        imd.imd3_ratio
    );
    // no second-order sidebands for a symmetric stiffness, up to the Hann leakage floor (about 1e-5 of the carrier)
    assert!(imd.imd2_ratio < 0.1 * imd.imd3_ratio, "symmetric stiffness gives second-order IMD {:.3e}", imd.imd2_ratio);
}

#[test]
fn lra_linear_burst_matches_resonant_buildup_and_decay() {
    // Linear copy of the LRA: constants in the closed form below.
    let mut lra = KlippelTransducer::lra_haptic_175hz();
    lra.bl_coeffs = vec![1.2];
    lra.kms_coeffs = vec![2660.0];
    lra.le_x_coeffs = vec![0.25e-3];
    let lin = Lin::of(&lra);
    let fs = 16_000.0;
    let f_res = lra.small_signal_thiele_small().fs_hz;
    let w = 2.0 * PI * f_res;
    let (t0, t_on, t_brake_end) = (0.004, 0.032, 0.039);
    let burst = |brake: bool| -> Vec<f64> {
        (0..(0.12 * fs) as usize)
            .map(|i| {
                let t = i as f64 / fs;
                let s = (2.0 * PI * f_res * (t - t0)).sin();
                if t >= t0 && t <= t_on {
                    2.5 * s
                } else if brake && t > t_on && t <= t_brake_end {
                    -2.5 * s
                } else {
                    0.0
                }
            })
            .collect()
    };
    let simulate = |brake: bool| simulate_transducer(&lra, &burst(brake), fs, 0.3, 4).unwrap();
    let (sim_free, sim_brake) = (simulate(false), simulate(true));
    let m_free = haptic_burst_metrics(&sim_free, t0, t_on);
    let m_brake = haptic_burst_metrics(&sim_brake, t0, t_on);

    // Exact solution of the linear equations (state x, x', coil current i), piecewise in time. On each interval the
    // voltage is v = sgn * V sin(w (t - t0)) with sgn = +1 while driven, -1 while braked and 0 after. The solution is
    // the forced response at the drive frequency, x_p = sgn Re[X e^{jw(t - t0)}] with X = Bl V / (Z_e D(w)) and
    // i_p = sgn Re[(V - j w Bl X) / Z_e e^{...}], plus the free response of the third-order system
    //   (M s^2 + R s + K)(Re + Le s) + Bl^2 s = 0,
    // whose roots are the resonance pair -sigma_r +- j w_d and the fast electrical root near -Re/Le (31 us).
    // Each homogeneous mode c_j e^{lambda_j tau} carries x = c_j, x' = lambda_j c_j and i = -Bl lambda_j c_j / (Re + Le
    // lambda_j) (from Le i' + Re i + Bl x' = 0), and x, x' and i are continuous where the interval changes (the voltage
    // jumps, the current does not). The acceleration is x''. Without the third root (current treated as following the
    // voltage instantly) the ring-down is off by 0.4 to 0.8 % of a_ss: the cut of a voltage that is nonzero at the
    // switch launches a velocity kick Bl Delta_i Le / (Re M) of that size, which is the electrical pole's doing.
    let xp = lin.x(w, (0.0, -2.5));
    let x_ph = C64::new(xp.0, xp.1);
    let ze_w = C64::new(lin.re, w * lin.l);
    let i_ph = (C64::new(0.0, -2.5) - C64::new(0.0, w * lin.bl) * x_ph) / ze_w;
    let a_ss = w * w * x_ph.norm();
    let sigma = (lin.r + cd((lin.bl * lin.bl, 0.0), lin.ze(w)).0) / (2.0 * lin.m);
    // roots of the cubic m Le s^3 + (m Re + r Le) s^2 + (k Le + r Re + Bl^2) s + k Re = 0 by Durand-Kerner iteration
    let cub = [
        lin.m * lin.l,
        lin.m * lin.re + lin.r * lin.l,
        lin.k * lin.l + lin.r * lin.re + lin.bl * lin.bl,
        lin.k * lin.re,
    ];
    let poly = |s: C64| ((C64::from(cub[0]) * s + cub[1]) * s + cub[2]) * s + cub[3];
    let mut roots = [C64::new(-lin.re / lin.l, 0.0), C64::new(-sigma, w), C64::new(-sigma, -w)];
    for _ in 0..200 {
        for a in 0..3 {
            let mut den = C64::from(cub[0]);
            for b in 0..3 {
                if b != a {
                    den *= roots[a] - roots[b];
                }
            }
            roots[a] -= poly(roots[a]) / den;
        }
    }
    let lam1 = *roots.iter().find(|r| r.im > 1.0).expect("oscillatory root");
    let lam3 = roots.iter().find(|r| r.im.abs() < 1.0).expect("electrical root").re;
    let cur = |s: C64| -C64::from(lin.bl) * s / (C64::from(lin.re) + C64::from(lin.l) * s);
    let (g1, g3) = (cur(lam1), cur(C64::from(lam3)).re);
    let exact_accel = |intervals: &[(f64, f64)], times: &[f64]| -> Vec<f64> {
        // (start, end, sign, complex amplitude of the oscillatory mode, real amplitude of the electrical mode)
        let (mut xs, mut us, mut is) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut segs: Vec<(f64, f64, f64, C64, f64)> = Vec::new();
        for (idx, &(ta, sg)) in intervals.iter().enumerate() {
            let ph = C64::new(0.0, w * (ta - t0)).exp();
            let rhs = [xs - sg * (x_ph * ph).re, us - sg * (C64::new(0.0, w) * x_ph * ph).re, is - sg * (i_ph * ph).re];
            // unknowns (Re c1, Im c1, c3): x = Re[c1] + c3, x' = Re[lam1 c1] + lam3 c3, i = Re[g1 c1] + g3 c3
            let m3 = [[1.0, 0.0, 1.0], [lam1.re, -lam1.im, lam3], [g1.re, -g1.im, g3]];
            let det = |m: &[[f64; 3]; 3]| {
                m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                    + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
            };
            let d0 = det(&m3);
            let mut sol = [0.0_f64; 3];
            for (col, s) in sol.iter_mut().enumerate() {
                let mut mc = m3;
                for row in 0..3 {
                    mc[row][col] = rhs[row];
                }
                *s = det(&mc) / d0;
            }
            let c1 = C64::new(sol[0], sol[1]);
            let tb = intervals.get(idx + 1).map_or(f64::INFINITY, |n| n.0);
            segs.push((ta, tb, sg, c1, sol[2]));
            if tb.is_finite() {
                let (tau, phb) = (tb - ta, C64::new(0.0, w * (tb - t0)).exp());
                let (e1, e3) = ((lam1 * tau).exp(), (lam3 * tau).exp());
                xs = sg * (x_ph * phb).re + (c1 * e1).re + sol[2] * e3;
                us = sg * (C64::new(0.0, w) * x_ph * phb).re + (lam1 * c1 * e1).re + lam3 * sol[2] * e3;
                is = sg * (i_ph * phb).re + (g1 * c1 * e1).re + g3 * sol[2] * e3;
            }
        }
        times
            .iter()
            .map(|&t| {
                segs.iter().find(|sg| sg.0 <= t && t < sg.1).map_or(0.0, |&(ta, _, sg, c1, c3)| {
                    sg * (-w * w * x_ph * C64::new(0.0, w * (t - t0)).exp()).re
                        + (lam1 * lam1 * c1 * (lam1 * (t - ta)).exp()).re
                        + lam3 * lam3 * c3 * (lam3 * (t - ta)).exp()
                })
            })
            .collect()
    };
    let iv_free = [(t0, 1.0), (t_on, 0.0)];
    let iv_brake = [(t0, 1.0), (t_on, -1.0), (t_brake_end, 0.0)];
    let times = &sim_free.time_s;
    // The same sliding-maximum envelope as the haptic metric (half a period wide) applied to the exact acceleration.
    let win = ((fs / 250.0).round() as usize).max(3);
    let metrics_of = |acc: &[f64]| -> (f64, f64) {
        let n = acc.len();
        let env: Vec<f64> = (0..n)
            .map(|i| {
                acc[i.saturating_sub(win / 2)..(i + win / 2 + 1).min(n)].iter().fold(0.0_f64, |m, a| m.max(a.abs()))
            })
            .collect();
        let pk = env.iter().copied().fold(0.0_f64, f64::max);
        let fall = (0..n).find(|&i| times[i] >= t_on && env[i] <= 0.1 * pk).map_or(0.0, |i| times[i] - t_on);
        (pk / 9.80665, fall)
    };
    // Ring-down bound per case: each voltage cut that is nonzero at the switch is a one-sample (62.5 us) ramp in the
    // simulation and a step in the exact solution; with the electrical pole in the exact solution that ramp is the
    // only difference, a velocity kick of 0.21 % of a_ss per switch (observed 0.21 % free, 0.42 % braked).
    for (label, sim, iv, last_switch, decay_tol) in
        [("free", &sim_free, &iv_free[..], t_on, 0.004), ("braked", &sim_brake, &iv_brake[..], t_brake_end, 0.008)]
    {
        let exact = exact_accel(iv, times);
        // while driven the 16 kHz piecewise-linear voltage (chord of the sine, 6e-4 in amplitude) and the RK4 substeps
        // leave 0.03 % of a_ss (observed 3.3e-4); right after a switch the voltage ramp adds up to 2 % for a few
        // samples, so the ring-down check resumes 1 ms after the last switch
        let drive_err = (0..times.len())
            .filter(|&i| times[i] > t0 && times[i] < t_on)
            .map(|i| (sim.acceleration_mps2[i] - exact[i]).abs())
            .fold(0.0_f64, f64::max);
        let free_err = (0..times.len())
            .filter(|&i| times[i] >= last_switch + 1e-3)
            .map(|i| (sim.acceleration_mps2[i] - exact[i]).abs())
            .fold(0.0_f64, f64::max);
        measure(&format!("lra_linear_{label}_drive_error_over_ass"), drive_err / a_ss, 0.0);
        measure(&format!("lra_linear_{label}_decay_error_over_ass"), free_err / a_ss, 0.0);
        assert!(
            drive_err < 6e-4 * a_ss,
            "{label}: driven acceleration off the exact solution by {:.2} % of a_ss",
            100.0 * drive_err / a_ss
        );
        assert!(
            free_err < decay_tol * a_ss,
            "{label}: ring-down off the exact solution by {:.2} % of a_ss",
            100.0 * free_err / a_ss
        );
        let (pk_exact, fall_exact) = metrics_of(&exact);
        let m = if label == "free" { &m_free } else { &m_brake };
        measure(&format!("lra_linear_{label}_peak_g_vs_exact"), m.peak_accel_g, pk_exact);
        measure(&format!("lra_linear_{label}_fall_s_vs_exact"), m.fall_time_10_s, fall_exact);
        // the peak: the sliding envelope of the sampled signal against the exact one (0.11 % free, 0.18 % braked)
        assert!(
            (m.peak_accel_g / pk_exact - 1.0).abs() < 0.004,
            "{label}: peak {:.2} g vs exact {pk_exact:.2} g",
            m.peak_accel_g
        );
        // the fall time through the same metric: sampling and tolerance as above move the 10 % crossing by well under
        // a sample unless it hops to the next peak (half a period, 2.9 ms), which the bound excludes
        assert!(
            (m.fall_time_10_s - fall_exact).abs() < 0.25e-3,
            "{label}: fall time {:.2} ms vs exact {:.2} ms",
            m.fall_time_10_s * 1e3,
            fall_exact * 1e3
        );
    }
    // Slowly varying approximation (envelope equation da/dt = -sigma a + sigma a_ss u(t)): peak and free decay. The
    // braked decay is not compared with it: the antiphase drive leaves a residue a_b = -1 + (1 + rel) e^{-sigma s} of
    // only 0.15 of a_ss from a difference of terms of 0.53 and 0.38, so the O(sigma / w) = 6 % corrections of the
    // envelope equation grow to 40 % of the residue (exact ring-down above: 1.45 times the envelope value).
    let t_burst = t_on - t0;
    let a_peak = a_ss * (1.0 - (-sigma * t_burst).exp());
    let peak_g = a_peak / 9.80665;
    measure("lra_linear_peak_accel_g", m_free.peak_accel_g, peak_g);
    assert!(
        (m_free.peak_accel_g / peak_g - 1.0).abs() < 0.02,
        "linear LRA peak {:.1} g vs resonant build-up {peak_g:.1} g (sigma = {sigma:.1} 1/s)",
        m_free.peak_accel_g
    );
    // Free decay to 10 % of the peak: ln 10 / sigma after the drive ends, plus the half window (2 ms) of the sliding
    // maximum envelope of the metric. The envelope crossing of the 10 % level moves by up to half a period (2.9 ms = 8 %
    // of the 34 ms) with the phase of the ring-down, so the bound is 10 % (observed -3.8 %).
    let half_win = 0.5 * (fs / 250.0).round() / fs;
    let fall_free = 10.0_f64.ln() / sigma + half_win;
    measure("lra_linear_fall_time_free_s", m_free.fall_time_10_s, fall_free);
    assert!(
        (m_free.fall_time_10_s / fall_free - 1.0).abs() < 0.10,
        "free fall time {:.1} ms vs {:.1} ms",
        m_free.fall_time_10_s * 1e3,
        fall_free * 1e3
    );

    // Nonlinear preset physics:
    // 1. Progressive K_ms stiffening (k2 = 3.5e8 N/m³) and Bl roll-off (b2 = -6e4 T/m) reduce peak excursion below the
    //    linear LRA (0.958 mm vs 0.967 mm), while the cubic restoring force F_k(x) = k0*x + (k2/3)*x^3 sharpens the
    //    turnaround crest so peak acceleration exceeds the linear LRA and matches F_k(x_pk) / M_ms (within 2.5%).
    // 2. Bl roll-off alone (linear suspension) reduces peak acceleration below the linear LRA.
    let preset = KlippelTransducer::lra_haptic_175hz();
    let sim_nl = simulate_transducer(&preset, &burst(false), fs, 0.3, 4).unwrap();
    let m_nl = haptic_burst_metrics(&sim_nl, t0, t_on);
    let a_restore_nl_g = preset.restoring_force(sim_nl.peak_excursion_m) / preset.m_ms_kg / 9.80665;
    measure("lra_preset_excursion_m", sim_nl.peak_excursion_m, sim_free.peak_excursion_m);
    measure("lra_preset_peak_accel_g_vs_restore", m_nl.peak_accel_g, a_restore_nl_g);
    assert!(
        sim_nl.peak_excursion_m < sim_free.peak_excursion_m,
        "nonlinear preset excursion {:.4} mm must be below linear {:.4} mm",
        sim_nl.peak_excursion_m * 1e3,
        sim_free.peak_excursion_m * 1e3
    );
    assert!(
        m_nl.peak_accel_g > m_free.peak_accel_g && (m_nl.peak_accel_g / a_restore_nl_g - 1.0).abs() < 0.025,
        "hardening Duffing preset peak {:.2} g vs linear {:.2} g and F_k(x_pk)/m = {a_restore_nl_g:.2} g",
        m_nl.peak_accel_g,
        m_free.peak_accel_g
    );
    let mut bl_only = preset.clone();
    bl_only.kms_coeffs = vec![2660.0];
    let m_bl = haptic_burst_metrics(&simulate_transducer(&bl_only, &burst(false), fs, 0.3, 4).unwrap(), t0, t_on);
    measure("lra_bl_only_peak_accel_g", m_bl.peak_accel_g, m_free.peak_accel_g);
    assert!(
        m_bl.peak_accel_g < m_free.peak_accel_g,
        "Bl roll-off alone ({:.2} g) must stay below linear peak ({:.2} g)",
        m_bl.peak_accel_g,
        m_free.peak_accel_g
    );
}

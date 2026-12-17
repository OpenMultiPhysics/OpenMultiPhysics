//! Analytic checks for the nonlinear Klippel electro-dynamic loudspeaker / micro-speaker / LRA
//! transducer model: small-signal Thiele-Small resonance & impedance peak, nonlinear Bl(x) THD &
//! two-tone IMD, baffled circular piston J1(ka sin theta) directivity, LRA active braking, and
//! psychoacoustic / binaural WAV rendering.
//!
//! Independent references:
//! - L. E. Kinsler, A. R. Frey, A. B. Coppens & J. V. Sanders, *Fundamentals of Acoustics*, 4th ed.,
//!   Wiley, 2000, Ch. 7 §7.4 (baffled circular piston directivity D(theta) = |2 J_1(ka sin theta)/(ka sin theta)|,
//!   first sidelobe peak -17.57 dB at ka sin theta = 5.1356, -6 dB angle at ka sin theta = 2.212,
//!   and exact half-space directivity factor Q_hemi = (ka)^2 / [2 (1 - J_1(2 ka)/(ka))]).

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
    assert!(
        thd_large.thd_percent > 3.0 * thd_small.thd_percent && thd_large.thd_percent > 1.0,
        "large-signal Klippel THD ({:.2}%) must strongly exceed small-signal ({:.2}%)",
        thd_large.thd_percent,
        thd_small.thd_percent
    );

    // 3. Two-tone IMD (60 Hz bass modulating 600 Hz midrange through Bl(x) & Le(x))
    let imd = compute_two_tone_imd(&nl, 60.0, 10.0, 600.0, 2.5, 24_000.0, 0.20, 1.0).expect("two-tone IMD");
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
    assert!(m_braked.peak_accel_g > 1.5, "LRA peak accel = {:.2} g", m_braked.peak_accel_g);
    assert!(
        m_braked.fall_time_10_s < m_free.fall_time_10_s,
        "active braking fall time ({:.1} ms) must be shorter than free decay ({:.1} ms)",
        m_braked.fall_time_10_s * 1e3,
        m_free.fall_time_10_s * 1e3
    );

    // 6. Psychoacoustics & binaural WAV hook on the woofer simulation
    let psycho = analyze_transducer_psychoacoustics(&sim_nl_large, 25.0, 0.0).expect("transducer psychoacoustics");
    assert!(psycho.loudness.loudness_sone > 0.0 && psycho.loudness.loudness_sone.is_finite());
    assert!(psycho.sharpness_acum.is_finite() && psycho.roughness_asper.is_finite());
    assert!(psycho.wav_bytes.len() > 44 && &psycho.wav_bytes[0..4] == b"RIFF");
}

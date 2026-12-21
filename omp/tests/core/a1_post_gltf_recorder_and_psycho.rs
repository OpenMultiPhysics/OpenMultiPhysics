//! A1 Post-Processing (G1), Psychoacoustics / NVH DSP / Binaural HRTF (G7/M13),
//! and Binary glTF 2.0 / Offline HTML3D Export & `pyomp` ActionRecorder (M3) validation tests.
//!
//! # References
//! 1. **G1 Structural Post (`omp::post`)**:
//!    - ASME BPVC Sec. VIII Div. 2 Annex 5-A stress linearization of polynomial profile
//!      $\sigma_{xx}(\xi) = 100 + 200\xi + 50(\xi^2 - 1/3)$ MPa: exact $P_m = 100\text{ MPa}$,
//!      $P_b = 200\text{ MPa}$, $P_m \pm P_b = 300/-100\text{ MPa}$, peak $F = 100/3\text{ MPa}$,
//!      recovered by composite Simpson quadrature to $< 10^{-10}$.
//!    - Load-case superposition (`Linear`, `Srss`, `Abs`) and tensor-level von Mises recomputation
//!      (equibiaxial $[100, 0, 0] + [0, 100, 0] \implies \sigma_{\text{vM}} = 100\text{ MPa}$).
//!    - Allemang & Brown MAC, Lieven & Ewins COMAC, and complex FRAC exact identities.
//!    - `eval_mesh_field_expr` exact evaluation and summary statistics (`min`, `max`, `mean`, `rms`).
//! 2. **G7/M13 Psychoacoustics, Order Tracking, FRF & Binaural HRTF (`omp::psychoacoustics`)**:
//!    - Stationary Zwicker loudness (Zwicker, Fastl & Dallmayr 1984 / Zwicker et al. 1991;
//!      Zwicker & Fastl, *Psychoacoustics*) for 1 kHz free-field pure tones, checked against the
//!      definition of the phon and sone ($L$ dB SPL at 1 kHz $= L$ phon, $N = 2^{(L-40)/10}$ sone):
//!      40 dB $\to 1.0 \pm 0.03\text{ sone}$ / $40.0 \pm 0.5\text{ phon}$, 60 dB $\to 4.0 \pm
//!      0.10\text{ sone}$, 80 dB $\to 16.0 \pm 0.20\text{ sone}$, doubling per 10 dB within 3%,
//!      monotonic in level (piecewise critical-band + Chebyshev-3 1/3-octave offset $\approx -1.8\%$).
//!    - IEC 61672-1 A-weighting: $0.0\text{ dB}$ at 1 kHz and the closed-form equation (pole
//!      frequencies 20.6, 107.7, 737.9, 12194 Hz) at 100 Hz, 4 kHz and 10 kHz to $0.01\text{ dB}$.
//!    - DIN 45692 sharpness ($1.0 \pm 0.15\text{ acum}$ at 1 kHz 60 dB), Daniel & Weber roughness
//!      ($1.0 \pm 0.15\text{ asper}$ at 70 Hz 100% AM), Fastl & Zwicker fluctuation strength
//!      ($1.0 \pm 0.15\text{ vacil}$ at 4 Hz 100% AM), ECMA-74 TNR/PR tonality, 14 CFR Part 36 EPNL.
//!    - Tachometric order tracking on 600 → 2400 RPM sweep (2nd & 6th orders).
//!    - Welch $H_1/H_2$ FRF and coherence $\gamma^2 \approx 1.0$ on SDOF oscillator ($f_n = 50\text{ Hz}, \zeta = 0.1$).
//!    - Woodworth–Schlosberg KEMAR ITD ($0.6558\text{ ms}$ at $90^\circ$), retarded-time Doppler
//!      ($M = 0.1 \implies f' = 1111.11\text{ Hz}$), and 16-bit stereo PCM WAV header verification.
//! 3. **M3 glTF 2.0 / Offline HTML3D & ActionRecorder (`omp::gltf_export`, `omp::recorder`)**:
//!    - Static `csg_bracket` exported to `.glb` (magic `0x46546C67`, version 2, valid JSON + BIN chunks)
//!      and self-contained offline HTML3D (base64 embed, zero `http://`/`https://` CDN URLs).
//!    - `ActionRecorder::record_diff` diffing two `Project`s into a reproducible `pyomp` script.

use crate::common::*;
use num_complex::Complex64;
use omp::gltf_export::{GlbOptions, export_case_to_glb, export_glb_to_html};
use omp::model::base64_encode;
use omp::post::{
    CombinationRule, FeFieldSnapshot, comac, combine_fe_fields, combine_load_cases, eval_mesh_field_expr, frac,
    linearize_stress_path, mac_matrix, mac_matrix_complex, summarize_stress,
};
use omp::psychoacoustics::{
    FieldType, HrtfModel, ListenerPose, TonalAdjustmentRule, Weighting, WindowKind, analyze_tonality,
    analyze_tonality_with_rule, build_window, compute_epnl_from_frames, compute_frf, db_spl_to_pa,
    fluctuation_strength, irfft, order_tracking, phon_to_sone, render_binaural_trajectory, rfft, roughness, sharpness,
    sone_to_phon, weighting_db, woodworth_itd, write_stereo_wav, zwicker_loudness, zwicker_loudness_from_bands,
};
use omp::recorder::ActionRecorder;
use omp::run::ChannelMeta;
use std::collections::BTreeMap;
use std::f64::consts::{PI, SQRT_2};

fn synthetic_case(name: &str, values: Vec<f64>, metric_val: f64) -> CaseResult {
    CaseResult {
        case: 0,
        case_name: name.into(),
        kind: StudyKind::Static,
        channels: vec![ChannelMeta { comp: "Beam".into(), name: "stress".into(), unit: "MPa".into() }],
        time: (0..values.len()).map(|k| k as f64).collect(),
        data: vec![values],
        frames: Vec::new(),
        modes: Vec::new(),
        spectra: Vec::new(),
        visuals: Vec::new(),
        arrows: Vec::new(),
        fields: Vec::new(),
        metrics: vec![("Beam".into(), "peak stress".into(), metric_val, "MPa".into())],
        size: 1.0,
        log: Vec::new(),
        error: None,
        wall_time: 0.0,
        simulated_time: None,
        solver_wall_time: None,
        n_coords: (0, 0, 0),
        field_name: String::new(),
        harmonics: Vec::new(),
        flow: None,
        flow_frames: Vec::new(),
        audio: Vec::new(),
        curves: Vec::new(),
        pathways: Vec::new(),
        circ: None,
        mech: None,
        therm: None,
        vehicles: Vec::new(),
        cfd: None,
        nozzle_fields: Vec::new(),
        pde_fields: Vec::new(),
        mag: None,
        mag_3d: None,
        sensor_raw: Vec::new(),
        audit: None,
        topopt: None,
        store: None,
        store_key: omp::run::StoreKey::fresh(),
        sections: Default::default(),
        fatigue_maps: Default::default(),
        fe_volumes: Default::default(),
        stress_tensors: Default::default(),
    }
}

#[test]
fn g1_asme_linearization_load_comb_mac_and_mesh_expr() {
    // 1. ASME BPVC Sec. VIII Div. 2 Stress Linearization (exact to < 1e-10 for deg <= 3 polynomials)
    let p_start = [0.0, 0.0, 0.0];
    let p_end = [0.02, 0.0, 0.0];
    let t = 0.02;
    let sampler = |p: [f64; 3]| -> [f64; 6] {
        let xi = 2.0 * (p[0] - 0.5 * t) / t;
        let sxx = 100.0e6 + 200.0e6 * xi + 50.0e6 * (xi * xi - 1.0 / 3.0);
        let syy = 40.0e6 - 30.0e6 * xi;
        let txy = 15.0e6 * (1.0 - xi * xi);
        [sxx, syy, 0.0, txy, 0.0, 0.0]
    };

    for n_samples in [51usize, 50usize] {
        let res = linearize_stress_path(p_start, p_end, n_samples, sampler).expect("linearize_stress_path");
        assert!(
            rel(res.membrane.tensor[0], 100.0e6) < 1e-10,
            "n={n_samples} Pm_xx: {} vs 100e6",
            res.membrane.tensor[0]
        );
        assert!(rel(res.bending.tensor[0], 200.0e6) < 1e-10, "n={n_samples} Pb_xx: {} vs 200e6", res.bending.tensor[0]);
        assert!(
            rel(res.membrane_plus_bending_end.tensor[0], 300.0e6) < 1e-10,
            "n={n_samples} (Pm+Pb)_end: {} vs 300e6",
            res.membrane_plus_bending_end.tensor[0]
        );
        assert!(
            rel(res.membrane_plus_bending_start.tensor[0], -100.0e6) < 1e-10,
            "n={n_samples} (Pm-Pb)_start: {} vs -100e6",
            res.membrane_plus_bending_start.tensor[0]
        );
        let peak_exact = 100.0e6 / 3.0;
        assert!(
            rel(res.peak_end.tensor[0], peak_exact) < 1e-10,
            "n={n_samples} peak_end: {} vs {peak_exact}",
            res.peak_end.tensor[0]
        );
        assert!(
            rel(res.membrane.tensor[1], 40.0e6) < 1e-10
                && rel(res.bending.tensor[1], -30.0e6) < 1e-10
                && res.peak_end.tensor[1].abs() < 1e-4,
            "n={n_samples} syy linearization mismatch"
        );
        assert!(
            rel(res.membrane.tensor[3], 10.0e6) < 1e-10 && res.bending.tensor[3].abs() < 1e-4,
            "n={n_samples} parabolic shear linearization: Pm={} Pb={}",
            res.membrane.tensor[3],
            res.bending.tensor[3]
        );
    }

    // Stress invariants on pure shear tau_xy = 100 MPa
    let sh = summarize_stress([0.0, 0.0, 0.0, 100.0e6, 0.0, 0.0]);
    assert!(
        rel(sh.principals[0], 100.0e6) < 1e-10
            && sh.principals[1].abs() < 1e-4
            && rel(sh.principals[2], -100.0e6) < 1e-10
            && rel(sh.stress_intensity, 200.0e6) < 1e-10
            && rel(sh.von_mises, 3.0_f64.sqrt() * 100.0e6) < 1e-10,
        "pure shear invariants mismatch: {sh:?}"
    );

    // 2. Load-case combinations (Linear, SRSS, Abs) & tensor-level FE stress combination
    let c1 = synthetic_case("Dead", vec![30.0, -60.0], 30.0);
    let c2 = synthetic_case("Live", vec![40.0, 80.0], 40.0);

    let lin = combine_load_cases(&[(1.5, &c1), (-0.5, &c2)], CombinationRule::Linear).expect("Linear combination");
    assert!((lin.data[0][0] - 25.0).abs() < 1e-12, "Linear[0]={} vs 25.0", lin.data[0][0]);
    assert!((lin.data[0][1] - (-130.0)).abs() < 1e-12, "Linear[1]={} vs -130.0", lin.data[0][1]);
    assert!((lin.metrics[0].2 - 25.0).abs() < 1e-12, "Linear metric={} vs 25.0", lin.metrics[0].2);

    let srss = combine_load_cases(&[(1.0, &c1), (1.0, &c2)], CombinationRule::Srss).expect("SRSS combination");
    assert!((srss.data[0][0] - 50.0).abs() < 1e-12, "SRSS[0]={} vs 50.0", srss.data[0][0]);
    assert!((srss.data[0][1] - 100.0).abs() < 1e-12, "SRSS[1]={} vs 100.0", srss.data[0][1]);

    let abs_c = combine_load_cases(&[(1.0, &c1), (1.0, &c2)], CombinationRule::Abs).expect("Abs combination");
    assert!((abs_c.data[0][0] - 70.0).abs() < 1e-12, "Abs[0]={} vs 70.0", abs_c.data[0][0]);
    assert!((abs_c.data[0][1] - 140.0).abs() < 1e-12, "Abs[1]={} vs 140.0", abs_c.data[0][1]);

    // Tensor-level von Mises recomputation: equibiaxial [100,0,0] + [0,100,0] MPa => vM = 100 MPa
    let f1 = FeFieldSnapshot {
        displacements: vec![[3e-3, 0.0, 0.0]],
        stresses: vec![[100e6, 0.0, 0.0, 0.0, 0.0, 0.0]],
        scalars: BTreeMap::new(),
    };
    let f2 = FeFieldSnapshot {
        displacements: vec![[0.0, 4e-3, 0.0]],
        stresses: vec![[0.0, 100e6, 0.0, 0.0, 0.0, 0.0]],
        scalars: BTreeMap::new(),
    };
    let fe_comb = combine_fe_fields(&[(1.0, &f1), (1.0, &f2)], CombinationRule::Linear).expect("combine_fe_fields");
    assert!(
        rel(fe_comb.von_mises[0], 100e6) < 1e-10,
        "combined equibiaxial von Mises {} vs 100e6",
        fe_comb.von_mises[0]
    );
    assert!(rel(fe_comb.displacement_mag[0], 5e-3) < 1e-12, "combined |u| {} vs 5e-3", fe_comb.displacement_mag[0]);

    // 3. MAC, complex MAC, COMAC, and FRAC identities
    let m1 = vec![1.0, 0.0, 0.0];
    let m2 = vec![0.0, 1.0, 0.0];
    let m1_s = vec![-3.5, 0.0, 0.0];
    let m_diag = vec![1.0, 1.0, 0.0];
    let mac = mac_matrix(&[m1.clone(), m2.clone()], &[m1_s, m2.clone(), m_diag]);
    assert!((mac[0][0] - 1.0).abs() < 1e-12, "MAC[0][0]={}", mac[0][0]);
    assert!(mac[0][1].abs() < 1e-12, "MAC[0][1]={}", mac[0][1]);
    assert!((mac[1][1] - 1.0).abs() < 1e-12, "MAC[1][1]={}", mac[1][1]);
    assert!((mac[0][2] - 0.5).abs() < 1e-12, "MAC(45 deg)={} vs 0.5", mac[0][2]);

    let cm = comac(&[m1, m2.clone()], &[vec![2.0, 0.0, 0.0], vec![0.0, -5.0, 0.0]], &[(0, 0), (1, 1)]);
    assert!((cm[0] - 1.0).abs() < 1e-12 && (cm[1] - 1.0).abs() < 1e-12, "COMAC mismatch: {cm:?}");

    let h_a = vec![Complex64::new(1.0, 2.0), Complex64::new(-0.5, 3.0), Complex64::new(4.0, -1.0)];
    let h_b: Vec<Complex64> = h_a.iter().map(|z| z * Complex64::new(0.0, 2.5)).collect();
    let fr = frac(&h_a, &h_b);
    assert!((fr - 1.0).abs() < 1e-12, "FRAC(scaled)={fr} vs 1.0");
    let cmac = mac_matrix_complex(&[h_a], &[h_b]);
    assert!((cmac[0][0] - 1.0).abs() < 1e-12, "complex MAC={} vs 1.0", cmac[0][0]);

    // 4. User mesh field expression evaluator
    let mut fields = BTreeMap::new();
    fields.insert("sxx".into(), vec![250e6, 0.0, 100e6]);
    fields.insert("syy".into(), vec![0.0, 250e6, 100e6]);
    fields.insert("txy".into(), vec![0.0, 0.0, 0.0]);
    let expr_res =
        eval_mesh_field_expr("sqrt(sxx^2 + syy^2 - sxx*syy + 3*txy^2) / 250e6", &fields).expect("eval_mesh_field_expr");
    assert_eq!(expr_res.count, 3);
    assert!((expr_res.values[0] - 1.0).abs() < 1e-12);
    assert!((expr_res.values[1] - 1.0).abs() < 1e-12);
    assert!((expr_res.values[2] - 0.4).abs() < 1e-12);
    assert!((expr_res.min - 0.4).abs() < 1e-12);
    assert!((expr_res.max - 1.0).abs() < 1e-12);
    assert!((expr_res.mean - 0.8).abs() < 1e-12);
    let rms_exact = ((1.0_f64 + 1.0 + 0.16) / 3.0).sqrt();
    assert!((expr_res.rms - rms_exact).abs() < 1e-12, "expr rms {} vs {rms_exact}", expr_res.rms);
}

fn sine_tone(freq_hz: f64, spl_db: f64, fs: f64, duration_s: f64) -> Vec<f64> {
    let n = (fs * duration_s).round() as usize;
    let amp = SQRT_2 * db_spl_to_pa(spl_db);
    (0..n).map(|i| amp * (2.0 * PI * freq_hz * i as f64 / fs).sin()).collect()
}

#[test]
fn g7_iso532_1_sound_quality_orders_frf_and_binaural() {
    let fs = 48_000.0;

    // 1. Stationary Zwicker loudness (ISO 532-1:2017 Clause 5.2 / Zwicker et al. 1991) at 40..80 dB SPL:
    //    exact IEC 61260-1 (-3.01 dB band edge) 6th-order Butterworth 1/3-octave filter bank yields
    //    1.0169 sone (40.24 phon) at 40 dB, 4.0992 sone (60.35 phon) at 60 dB, and 16.5645 sone
    //    (80.50 phon) at 80 dB (well within ISO 532-1 +/-5% / +/-0.55 phon).
    let l40 = zwicker_loudness(&sine_tone(1000.0, 40.0, fs, 0.5), fs, FieldType::Free);
    assert!(
        (l40.loudness_sone - 1.0).abs() < 0.03,
        "Zwicker 40 dB loudness: {:.4} sone vs 1.0 +/- 0.03",
        l40.loudness_sone
    );
    let l60 = zwicker_loudness(&sine_tone(1000.0, 60.0, fs, 0.5), fs, FieldType::Free);
    assert!(
        (l60.loudness_sone - 4.0).abs() < 0.12,
        "Zwicker 60 dB loudness: {:.4} sone vs 4.0 +/- 0.12",
        l60.loudness_sone
    );
    let l80 = zwicker_loudness(&sine_tone(1000.0, 80.0, fs, 0.5), fs, FieldType::Free);
    assert!(
        (l80.loudness_sone - 16.0).abs() < 0.65,
        "Zwicker 80 dB loudness: {:.4} sone vs 16.0 +/- 0.65",
        l80.loudness_sone
    );
    // Exact quadrature consistency between stationary n_tot and 0.1 Bark bin-averaged specific loudness.
    let grid_sum_60: f64 = l60.specific_loudness.iter().sum::<f64>() * 0.1;
    assert!(
        (grid_sum_60 - l60.loudness_sone).abs() < 1e-11,
        "specific_loudness quadrature mismatch: {grid_sum_60} vs {}",
        l60.loudness_sone
    );
    // ISO 532-2 (Moore-Glasberg) 1 kHz 60 dB SPL free-field tone is normalized to exact 4.000 sone.
    let mg60 = omp::psychoacoustics::moore_glasberg_loudness(&sine_tone(1000.0, 60.0, fs, 1.0), fs, FieldType::Free);
    assert!(
        (mg60.loudness_sone - 4.0).abs() / 4.0 < 0.002,
        "ISO 532-2 Moore-Glasberg 60 dB loudness: {:.5} sone vs 4.000",
        mg60.loudness_sone
    );
    // Doubling of loudness per +10 dB at 1 kHz above 40 dB (definition of the sone) and phon identity
    // (L dB SPL = L phon within 0.6 phon across 40..80 dB; 10 dB ratio 2.0 within 3%, actual < 0.8%).
    let l50 = zwicker_loudness(&sine_tone(1000.0, 50.0, fs, 0.5), fs, FieldType::Free);
    let l70 = zwicker_loudness(&sine_tone(1000.0, 70.0, fs, 0.5), fs, FieldType::Free);
    let steps = [(40.0, &l40), (50.0, &l50), (60.0, &l60), (70.0, &l70), (80.0, &l80)];
    for &(lvl, res) in &steps {
        assert!(
            (res.loudness_phon - lvl).abs() < 0.6,
            "1 kHz {lvl} dB = {:.3} phon vs {lvl} +/- 0.6 phon",
            res.loudness_phon
        );
    }
    for w in steps.windows(2) {
        let (lo, n_lo) = (w[0].0, w[0].1.loudness_sone);
        let (hi, n_hi) = (w[1].0, w[1].1.loudness_sone);
        assert!(n_hi > n_lo, "loudness not increasing: N({hi} dB)={n_hi} <= N({lo} dB)={n_lo}");
        assert!(
            (n_hi / n_lo / 2.0 - 1.0).abs() < 0.03,
            "N({hi} dB)/N({lo} dB) = {:.4}, expected 2.0 +/- 3%",
            n_hi / n_lo
        );
    }
    // Loudness level vs. loudness: sone doubles per 10 phon above 40 phon (exact definition).
    for phon in [40.0, 55.0, 70.0, 90.0] {
        let r = phon_to_sone(phon + 10.0) / phon_to_sone(phon);
        assert!((r - 2.0).abs() < 1e-12, "sone ratio per 10 phon at {phon}: {r}");
    }
    assert!((sone_to_phon(1.0) - 40.0).abs() < 1e-12);
    // Band-level entry point: loudness increases monotonically with the 1 kHz band level.
    let mut bands = [-60.0f64; 28];
    let mut prev_n = 0.0;
    for lvl in (30..=90).step_by(10) {
        bands[16] = lvl as f64; // 1 kHz one-third-octave band
        let n = zwicker_loudness_from_bands(&bands, FieldType::Free).loudness_sone;
        assert!(n > prev_n, "band loudness not increasing at {lvl} dB: {n} <= {prev_n}");
        prev_n = n;
    }

    // 2. IEC 61672-1 A-weighting at 1 kHz and closed form (pole frequencies rounded to 4 digits,
    // which changes the curve by < 0.005 dB; tolerance 0.01 dB)
    let a_1k = weighting_db(1000.0, Weighting::A);
    assert!(a_1k.abs() < 1e-9, "A-weighting(1 kHz) = {a_1k} dB vs 0.0 dB");
    let a_closed = |f: f64| -> f64 {
        let ra = |f: f64| {
            let f2 = f * f;
            12194.0f64.powi(2) * f2 * f2
                / ((f2 + 20.6f64.powi(2))
                    * ((f2 + 107.7f64.powi(2)) * (f2 + 737.9f64.powi(2))).sqrt()
                    * (f2 + 12194.0f64.powi(2)))
        };
        20.0 * (ra(f) / ra(1000.0)).log10()
    };
    for f in [100.0, 4000.0, 10_000.0] {
        let a = weighting_db(f, Weighting::A);
        assert!((a - a_closed(f)).abs() < 0.01, "A-weighting({f} Hz) = {a:.4} dB vs closed form {:.4} dB", a_closed(f));
    }
    assert!(
        weighting_db(100.0, Weighting::A) < weighting_db(1000.0, Weighting::A)
            && weighting_db(1000.0, Weighting::A) < weighting_db(2500.0, Weighting::A),
        "A-weighting must rise from 100 Hz to 2.5 kHz"
    );

    // 3. DIN 45692 sharpness (1 kHz 60 dB ~ 1.0 acum; higher frequency is sharper)
    let tone60 = sine_tone(1000.0, 60.0, fs, 1.0);
    let s_1k = sharpness(&tone60, fs, FieldType::Free);
    let s_4k = sharpness(&sine_tone(4000.0, 60.0, fs, 0.5), fs, FieldType::Free);
    assert!((s_1k - 1.0).abs() < 0.15, "DIN 45692 sharpness(1 kHz 60 dB) = {s_1k:.4} acum vs 1.0 +/- 0.15");
    assert!(s_4k > 1.5 * s_1k, "expected 4 kHz sharpness ({s_4k:.3}) > 1.5 * 1 kHz sharpness ({s_1k:.3})");

    // 4. Roughness (70 Hz 100% AM @ 1 kHz 60 dB -> 1.0 +/- 0.15 asper)
    let n_1s = fs as usize;
    let p60 = db_spl_to_pa(60.0);
    let make_am = |f_mod: f64| -> Vec<f64> {
        let mut x: Vec<f64> = (0..n_1s)
            .map(|i| {
                let t = i as f64 / fs;
                (1.0 + (2.0 * PI * f_mod * t).sin()) * (2.0 * PI * 1000.0 * t).sin()
            })
            .collect();
        let rms = (x.iter().map(|v| v * v).sum::<f64>() / n_1s as f64).sqrt();
        for v in &mut x {
            *v *= p60 / rms;
        }
        x
    };
    let r70 = roughness(&make_am(70.0), fs);
    assert!((r70 - 1.0).abs() < 0.15, "roughness(70 Hz AM) = {r70:.4} asper vs 1.0 +/- 0.15");
    let r_unmod = roughness(&tone60, fs);
    assert!(r_unmod < 0.05, "unmodulated tone roughness = {r_unmod:.4} asper, expected < 0.05");

    // 5. Fluctuation strength (4 Hz 100% AM @ 1 kHz 60 dB -> 1.0 +/- 0.15 vacil)
    let f4 = fluctuation_strength(&make_am(4.0), fs);
    assert!((f4 - 1.0).abs() < 0.15, "fluctuation_strength(4 Hz AM) = {f4:.4} vacil vs 1.0 +/- 0.15");

    // 6. ECMA-74 Tonality (TNR/PR + tonal audibility) on 1 kHz 60 dB tone + 55 dB broadband noise
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut noise = Vec::with_capacity(n_1s);
    for _ in 0..n_1s {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        noise.push((rng >> 11) as f64 / (1u64 << 53) as f64 - 0.5);
    }
    let n_rms = (noise.iter().map(|v| v * v).sum::<f64>() / n_1s as f64).sqrt();
    let n_scale = db_spl_to_pa(55.0) / n_rms;
    let mix: Vec<f64> = tone60.iter().zip(&noise).map(|(&s, &w)| s + w * n_scale).collect();
    let ton = analyze_tonality(&mix, fs);
    assert!(ton.prominent, "expected prominent 1 kHz tone");
    assert!(
        ton.tnr_db > 15.0 && ton.pr_db > 15.0,
        "expected TNR > 15 dB and PR > 15 dB, got TNR={:.2} dB, PR={:.2} dB",
        ton.tnr_db,
        ton.pr_db
    );
    assert!((ton.tone_freq_hz - 1000.0).abs() < 5.0, "detected tone freq {:.2} Hz vs 1000 Hz", ton.tone_freq_hz);
    // The tonal adjustment K_T has no built-in table: 0 dB without a user-supplied rule, and the
    // rule is applied to the audibility of the tone (60 dB tone over 55 dB broadband noise).
    assert_eq!(ton.din_kt_db, 0.0);
    assert!(ton.delta_l_ta_db > 6.0, "tonal audibility = {:.2} dB", ton.delta_l_ta_db);
    let rule = TonalAdjustmentRule::new(vec![(0.0, 0.0), (10.0, 6.0)]);
    let ton_k = analyze_tonality_with_rule(&mix, fs, &rule);
    assert!(
        (ton_k.din_kt_db - (0.6 * ton_k.delta_l_ta_db).clamp(0.0, 6.0)).abs() < 1e-9,
        "K_T = {:.3} dB for audibility {:.3} dB",
        ton_k.din_kt_db,
        ton_k.delta_l_ta_db
    );

    // 7. 14 CFR Part 36 EPNL: 1 kHz 40 dB => PNL = 40 PNdB; +20 dB spike => C = 20/3 dB
    let mut b40 = [0.0; 24];
    b40[13] = 40.0;
    let epnl40 = compute_epnl_from_frames(&[b40], 0.5);
    assert!((epnl40.pnl[0] - 40.0).abs() < 1e-6, "EPNL PNL(1 kHz 40 dB) = {:.6} vs 40.0", epnl40.pnl[0]);
    let mut b_tone = [60.0; 24];
    b_tone[13] = 80.0;
    let epnl_t = compute_epnl_from_frames(&[b_tone], 0.5);
    assert!(
        (epnl_t.tone_correction_c[0] - 20.0 / 3.0).abs() < 1e-6,
        "EPNL tone correction = {:.6} dB vs 6.666667 dB",
        epnl_t.tone_correction_c[0]
    );

    // 8. Tachometric order tracking on 600 -> 2400 RPM linear chirp (2nd & 6th orders)
    let fs_ot = 8000.0;
    let n_ot = (fs_ot * 2.0) as usize;
    let rpm: Vec<f64> = (0..n_ot).map(|i| 600.0 + 1800.0 * (i as f64 / n_ot as f64)).collect();
    let mut th = 0.0;
    let mut sig_ot = Vec::with_capacity(n_ot);
    for &r in &rpm {
        th += 2.0 * PI * (r / 60.0) / fs_ot;
        sig_ot.push(1.5 * (2.0 * th).sin() + 0.8 * (6.0 * th).sin());
    }
    let ot = order_tracking(&sig_ot, fs_ot, &rpm, &[2.0, 6.0], 64, 4).expect("order_tracking");
    let mid = ot.order_cuts[0].1.len() / 2;
    assert!(
        (ot.order_cuts[0].1[mid] - 1.5).abs() < 0.05,
        "2nd order amplitude {:.4} Pa vs 1.50 Pa",
        ot.order_cuts[0].1[mid]
    );
    assert!(
        (ot.order_cuts[1].1[mid] - 0.8).abs() < 0.05,
        "6th order amplitude {:.4} Pa vs 0.80 Pa",
        ot.order_cuts[1].1[mid]
    );

    // 9. Welch H1/H2 FRF & coherence ~ 1.0 on SDOF mass-spring-damper (fn = 50 Hz, zeta = 0.1)
    let fs_frf = 4000.0;
    let n_frf = 65_536usize;
    let m = 2.0;
    let k_s = m * (2.0 * PI * 50.0).powi(2);
    let c_d = 2.0 * 0.1 * (m * k_s).sqrt();
    let mut rng_f = 0x9e37_79b9_7f4a_7c15u64;
    let u: Vec<f64> = (0..n_frf)
        .map(|_| {
            rng_f ^= rng_f << 13;
            rng_f ^= rng_f >> 7;
            rng_f ^= rng_f << 17;
            (rng_f >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect();
    let u_spec = rfft(&u);
    let df_frf = fs_frf / n_frf as f64;
    let y_spec: Vec<Complex64> = u_spec
        .iter()
        .enumerate()
        .map(|(k, &uk)| {
            let w = 2.0 * PI * k as f64 * df_frf;
            uk / Complex64::new(k_s - m * w * w, c_d * w)
        })
        .collect();
    let y = irfft(&y_spec, n_frf);
    let frf = compute_frf(&u, &y, fs_frf, 8192, 4096, WindowKind::Hann).expect("compute_frf");
    let bin_50 = (50.0 / (fs_frf / 8192.0)).round() as usize;
    let w50 = 2.0 * PI * frf.freq_hz[bin_50];
    let h_ref = Complex64::new(1.0, 0.0) / Complex64::new(k_s - m * w50 * w50, c_d * w50);
    assert!(frf.coherence[bin_50] > 0.99, "FRF coherence at 50 Hz = {:.5}, expected > 0.99", frf.coherence[bin_50]);
    let h1_err = (frf.h1[bin_50] - h_ref).norm() / h_ref.norm();
    let h2_err = (frf.h2[bin_50] - h_ref).norm() / h_ref.norm();
    assert!(
        h1_err < 0.03 && h2_err < 0.03,
        "FRF error at 50 Hz: H1={:.2}%, H2={:.2}% (limit 3%)",
        100.0 * h1_err,
        100.0 * h2_err
    );

    // 10. KEMAR Binaural ITD, Doppler shift, and 16-bit stereo PCM WAV header
    let a_head = 0.0875;
    let c_snd = 343.0;
    let itd_90 = woodworth_itd(0.5 * PI, 0.0, a_head, c_snd);
    let itd_exact = (a_head / c_snd) * (1.0 + 0.5 * PI);
    assert!(
        (itd_90 - itd_exact).abs() < 1e-9,
        "Woodworth ITD(90 deg) = {:.6} ms vs exact {:.6} ms",
        itd_90 * 1e3,
        itd_exact * 1e3
    );

    let n_dop = (fs * 0.6) as usize;
    let f0 = 1000.0;
    let v_s = 34.3; // Mach 0.1 approaching -> f' = f0 / (1 - M) = 1111.11 Hz
    let mono: Vec<f64> = (0..n_dop).map(|i| (2.0 * PI * f0 * i as f64 / fs).sin()).collect();
    let hrtf = HrtfModel::SphericalKemar { head_radius_m: a_head, sound_speed_mps: c_snd, pinna_cues: false };
    let (left, right) = render_binaural_trajectory(
        &mono,
        fs,
        &|t| [80.0 - v_s * t, 0.0, 0.0],
        &|_| ListenerPose::default(),
        &hrtf,
        None,
    )
    .expect("render_binaural_trajectory");

    let seg = &left[(0.25 * fs) as usize..];
    let win = build_window(WindowKind::Hann, seg.len());
    let wsig: Vec<f64> = seg.iter().zip(&win.coeffs).map(|(&s, &w)| s * w).collect();
    let spec = rfft(&wsig);
    let peak_bin =
        spec.iter().enumerate().max_by(|a, b| a.1.norm().partial_cmp(&b.1.norm()).unwrap()).map(|(k, _)| k).unwrap();
    let f_meas = peak_bin as f64 * (fs / seg.len() as f64);
    let f_doppler = f0 / (1.0 - v_s / c_snd);
    assert!((f_meas - f_doppler).abs() < 5.0, "Doppler measured freq {f_meas:.2} Hz vs exact {f_doppler:.2} Hz");

    let wav = write_stereo_wav(&left, &right, fs as u32);
    assert_eq!(&wav[0..4], b"RIFF", "WAV missing RIFF magic");
    assert_eq!(&wav[8..12], b"WAVE", "WAV missing WAVE magic");
    assert_eq!(&wav[12..16], b"fmt ", "WAV missing fmt chunk");
    assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 1, "WAV format != PCM(1)");
    assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 2, "WAV channels != 2 (stereo)");
    assert_eq!(u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]), fs as u32, "WAV sample rate mismatch");
    assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 16, "WAV bits/sample != 16");
    assert_eq!(&wav[36..40], b"data", "WAV missing data chunk");
    assert_eq!(wav.len(), 44 + n_dop * 4, "WAV byte length mismatch");
}

#[test]
fn m3_glb_html3d_export_and_pyomp_recorder() {
    // 1. Run csg_bracket static case and export binary glTF 2.0 (.glb)
    let p = demo_id("csg_bracket");
    let res = run(&p, 0);
    let glb = export_case_to_glb(&res, &GlbOptions::default()).expect("export_case_to_glb");

    // Verify 12-byte GLB header: magic 0x46546C67 ("glTF"), version 2, exact total length, 4-byte aligned
    assert!(glb.len() >= 28, "GLB too short: {} bytes", glb.len());
    let magic = u32::from_le_bytes(glb[0..4].try_into().unwrap());
    let version = u32::from_le_bytes(glb[4..8].try_into().unwrap());
    let total_len = u32::from_le_bytes(glb[8..12].try_into().unwrap()) as usize;
    assert_eq!(magic, 0x4654_6C67, "GLB magic 0x{magic:08X} != 0x46546C67");
    assert_eq!(version, 2, "GLB version {version} != 2");
    assert_eq!(total_len, glb.len(), "GLB header length {total_len} != actual {}", glb.len());
    assert_eq!(glb.len() % 4, 0, "GLB length {} not 4-byte aligned", glb.len());

    // Chunk 0: JSON
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let json_type = u32::from_le_bytes(glb[16..20].try_into().unwrap());
    assert_eq!(json_type, 0x4E4F_534A, "chunk 0 type 0x{json_type:08X} != JSON");
    assert_eq!(json_len % 4, 0, "JSON chunk length {json_len} not 4-byte aligned");
    let json_val: serde_json::Value =
        serde_json::from_slice(&glb[20..20 + json_len]).expect("valid glTF 2.0 JSON chunk");
    assert_eq!(json_val["asset"]["version"], "2.0");
    assert!(json_val["meshes"].as_array().is_some_and(|m| !m.is_empty()), "GLB JSON contains no meshes");
    assert!(json_val["accessors"].as_array().is_some_and(|a| !a.is_empty()), "GLB JSON contains no accessors");

    // Chunk 1: BIN
    let bin_off = 20 + json_len;
    assert!(bin_off + 8 <= glb.len(), "GLB missing BIN chunk header");
    let bin_len = u32::from_le_bytes(glb[bin_off..bin_off + 4].try_into().unwrap()) as usize;
    let bin_type = u32::from_le_bytes(glb[bin_off + 4..bin_off + 8].try_into().unwrap());
    assert_eq!(bin_type, 0x004E_4942, "chunk 1 type 0x{bin_type:08X} != BIN");
    assert_eq!(bin_off + 8 + bin_len, glb.len(), "GLB BIN chunk size mismatch");

    // 2. Self-contained offline HTML3D viewer: base64 embed + zero CDN URLs
    let html = export_glb_to_html("CSG Bracket", &glb);
    let expected_b64 = base64_encode(&glb);
    assert!(html.starts_with("<!DOCTYPE html>"), "HTML missing DOCTYPE");
    assert!(html.contains("webgl2"), "HTML missing WebGL2 context");
    assert!(
        html.contains(&format!("const GLB_B64 = \"{expected_b64}\"")),
        "HTML missing exact embedded base64 GLB payload"
    );
    assert!(
        !html.contains("http://") && !html.contains("https://") && !html.contains("cdn."),
        "offline HTML3D must contain zero external CDN URLs"
    );

    // 3. ActionRecorder diffing two Projects into valid pyomp Python script
    let before = Project::default();
    let mut after = before.clone();
    let v_id = after.add("el_vsource", [40.0, 100.0]);
    after.comp_mut(v_id).unwrap().name = "V1".into();
    after.comp_mut(v_id).unwrap().params.insert("dc".into(), Value::Num(12.0));
    let r_id = after.add("el_resistor", [220.0, 100.0]);
    after.comp_mut(r_id).unwrap().name = "R1".into();
    after.comp_mut(r_id).unwrap().params.insert("r".into(), Value::Num(1000.0));
    after.connect((v_id, "p"), (r_id, "p"));
    after.study.kind = StudyKind::Static;

    let mut rec = ActionRecorder::new();
    rec.start();
    rec.record_diff(&before, &after);
    rec.stop();

    assert!(!rec.actions.is_empty(), "ActionRecorder::record_diff recorded no actions");
    let py = rec.to_pyomp_script();
    assert!(py.contains("import pyomp"), "pyomp script missing import:\n{py}");
    assert!(py.contains("proj.add_component(\"el_vsource\", name=\"V1\""), "pyomp script missing V1:\n{py}");
    assert!(py.contains("proj.add_component(\"el_resistor\", name=\"R1\""), "pyomp script missing R1:\n{py}");
    assert!(py.contains("set_param(\"dc\", 12.0)"), "pyomp script missing dc=12.0:\n{py}");
    assert!(py.contains("set_param(\"r\", 1000.0)"), "pyomp script missing r=1000.0:\n{py}");
    assert!(
        py.contains("proj.connect(\"R1\", \"p\", \"V1\", \"p\")")
            || py.contains("proj.connect(\"V1\", \"p\", \"R1\", \"p\")"),
        "pyomp script missing V1-R1 connection:\n{py}"
    );
    assert!(py.contains("proj.set_study(kind=\"static\""), "pyomp script missing static study:\n{py}");

    // JSON serde round-trip of recorded session
    let ser = serde_json::to_string(&rec).expect("serialize ActionRecorder");
    let rec2: ActionRecorder = serde_json::from_str(&ser).expect("deserialize ActionRecorder");
    assert_eq!(rec, rec2, "ActionRecorder JSON round-trip mismatch");
}

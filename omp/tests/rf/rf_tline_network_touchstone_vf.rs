//! Transmission-line cross-section parameter extraction (analytic & 2D FEM), multi-port passive
//! microwave networks (Wilkinson divider, 90° branch-line coupler, quarter-wave transformer,
//! single-stub matcher), Touchstone v2.0 `.s3p` round-trip, Loewner-AAA Adaptive Frequency Sweep,
//! passive Vector Fitting + SPICE `.subckt` export, and transient Bergeron / Telegrapher FDTD
//! bounce-diagram validation.
//!
//! # Independent References
//! - Coaxial line characteristic impedance $Z_0 = \frac{\eta_0}{2\pi\sqrt{\varepsilon_r}}\ln(b/a)$,
//!   microstrip (Hammerstad & Jensen 1980), stripline (Cohn 1954), CPW (Ghione & Naldi 1984),
//!   twin-lead $Z_0 = \frac{\eta_0}{\pi\sqrt{\varepsilon_r}}\operatorname{acosh}(D / 2a)$
//!   (D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley, 2011, Ch. 2–3).
//! - 3-port Wilkinson divider ($S_{11} = S_{23} = 0$, $S_{21} = S_{31} = -j/\sqrt{2}$ = $-3.0103\text{ dB}$),
//!   4-port 90° branch-line hybrid ($S_{11} = S_{41} = 0$, $S_{21} = -j/\sqrt{2}$, $S_{31} = -1/\sqrt{2}$,
//!   $90^\circ$ quadrature), quarter-wave transformer ($Z_T = \sqrt{Z_0 Z_L}$), and single-stub
//!   shunt open-circuit matcher (Pozar 2011, Ch. 5 & 7).
//! - Loewner-AAA rational interpolation: Y. Nakatsukasa, O. Sète & L. N. Trefethen,
//!   *SIAM J. Sci. Comput.* 40(3):A1494–A1522, 2018.
//! - Vector Fitting & passivity enforcement: B. Gustavsen & A. Semlyen, *IEEE Trans. Power Deliv.*
//!   14(3):1052–1061, 1999.
//! - Method-of-characteristics Bergeron & Telegrapher FDTD open-circuit step bounce diagram:
//!   matched source ($R_s = Z_0$) launches $V^+ = V_s/2$, open load ($\Gamma_L = +1$) doubles
//!   voltage to $V_s$ at $t = \tau$ and reflected wave arrives back at source at $t = 2\tau$
//!   (C. R. Paul, *Analysis of Multiconductor Transmission Lines*, 2nd ed., Wiley, 2008).

use crate::common::*;
use num_complex::Complex64 as C64;
use omp_core::rf::materials::{C0, ETA0};
use omp_core::rf::network::{
    AfsConfig, TouchstoneData, TouchstoneFormat, TouchstoneFreqUnit, TouchstoneParamKind,
    TouchstoneVersion, VectorFitConfig, adaptive_frequency_sweep, export_spice_subckt,
    format_touchstone_snp, parse_touchstone_snp, solve_branch_line_coupler,
    solve_quarter_wave_transformer, solve_stub_matcher, solve_wilkinson_divider, vector_fit_1port,
};
use omp_core::rf::tline::{
    BergeronLine, TlineCrossSection, TlineFdtdConfig, TlineTransientLoad, TlineWaveform,
    extract_tline_params, run_bergeron_transient, run_tline_fdtd_transient,
};
use std::f64::consts::PI;

fn mag_db(v: f64) -> f64 {
    20.0 * v.max(1e-15).log10()
}

#[test]
fn tline_coaxial_analytic_fem2d_and_planar_cross_sections() {
    let r_in: f64 = 1.0e-3;
    let r_out: f64 = 3.5e-3;
    let eps_r: f64 = 2.25;
    let z0_exact = (ETA0 / (2.0 * PI * eps_r.sqrt())) * (r_out / r_in).ln();

    // 1. Coaxial analytic formula vs exact closed form.
    let coax_an = extract_tline_params(
        &TlineCrossSection::Coaxial {
            r_inner: r_in,
            r_outer: r_out,
            eps_r,
            tan_d: 0.0,
            sigma_cond: 0.0,
        },
        2.0e9,
    )
    .expect("analytic coaxial extraction");
    assert_rel_below(coax_an.z0.re, z0_exact, 1e-6, "coaxial analytic Z0 vs exact");
    assert_rel_below(coax_an.eps_eff, eps_r, 1e-6, "coaxial analytic eps_eff");

    // 2. Coaxial 2D Laplace FEM cross-section solver vs exact closed form (< 1%).
    let coax_fem = extract_tline_params(
        &TlineCrossSection::CoaxialFem2d {
            r_inner: r_in,
            r_outer: r_out,
            eps_r,
            tan_d: 0.001,
            sigma_cond: 5.8e7,
            n_radial: 24,
            n_theta: 72,
        },
        2.0e9,
    )
    .expect("2D FEM coaxial extraction");
    assert_rel_below(coax_fem.z0.re, z0_exact, 0.01, "coaxial 2D FEM Z0 vs exact");
    assert_rel_below(coax_fem.eps_eff, eps_r, 0.015, "coaxial 2D FEM eps_eff");
    assert!(coax_fem.alpha_db_m > 0.0, "lossy coax must have positive attenuation");

    // 3. Microstrip (50 Ohm on FR-4: eps_r = 4.4, h = 1.6 mm, w = 3.06 mm).
    let ms = extract_tline_params(
        &TlineCrossSection::Microstrip {
            w: 3.06e-3,
            h: 1.6e-3,
            t: 35.0e-6,
            eps_r: 4.4,
            tan_d: 0.02,
            sigma_cond: 5.8e7,
        },
        1.0e9,
    )
    .expect("microstrip extraction");
    assert_abs_below(ms.z0.re, 50.0, 2.0, "50-Ohm FR-4 microstrip Z0");
    assert!(ms.eps_eff > 3.0 && ms.eps_eff < 4.4, "microstrip eps_eff = {}", ms.eps_eff);

    // 4. Stripline (eps_r = 4.0, w/b = 0.5 => ~50.1 Ohm, TEM eps_eff = eps_r).
    let sl = extract_tline_params(
        &TlineCrossSection::Stripline {
            w: 1.0e-3,
            b: 2.0e-3,
            t: 0.0,
            eps_r: 4.0,
            tan_d: 0.0,
            sigma_cond: 0.0,
        },
        1.0e9,
    )
    .expect("stripline extraction");
    assert_abs_below(sl.z0.re, 50.1, 0.5, "stripline w/b=0.5 Z0");
    assert_rel_below(sl.eps_eff, 4.0, 1e-4, "stripline TEM eps_eff");

    // 5. Coplanar waveguide on thick alumina substrate (eps_eff ~ (eps_r + 1) / 2 = 5.4).
    let cpw = extract_tline_params(
        &TlineCrossSection::CoplanarWaveguide {
            w: 1.0e-3,
            gap: 0.4e-3,
            h: 10.0e-3,
            eps_r: 9.8,
            tan_d: 0.0002,
            sigma_cond: 5.8e7,
        },
        2.0e9,
    )
    .expect("CPW extraction");
    assert!(cpw.z0.re > 35.0 && cpw.z0.re < 75.0, "CPW Z0 = {}", cpw.z0.re);
    assert_abs_below(cpw.eps_eff, 5.4, 0.25, "thick-substrate CPW eps_eff ~ (eps_r+1)/2");

    // 6. 300-Ohm air twin-lead (wire_r = 0.5 mm, spacing = 6.132 mm).
    let tl = extract_tline_params(
        &TlineCrossSection::TwinLead {
            wire_r: 0.5e-3,
            spacing: 6.132e-3,
            eps_r: 1.0,
            tan_d: 0.0,
            sigma_cond: 0.0,
        },
        100.0e6,
    )
    .expect("twin-lead extraction");
    assert_abs_below(tl.z0.re, 300.0, 1.0, "300-Ohm twin-lead Z0");
}

#[test]
fn microwave_passive_networks_wilkinson_branch_line_qw_and_stub() {
    let f0 = 2.4e9;
    let z0 = 50.0;

    // 1. 3-port Wilkinson power divider at f0.
    let w = &solve_wilkinson_divider(f0, z0, &[f0], 0.0).expect("Wilkinson")[0];
    let s11_db = mag_db(w.get(0, 0).norm());
    let s21_db = mag_db(w.get(1, 0).norm());
    let s31_db = mag_db(w.get(2, 0).norm());
    let s23_db = mag_db(w.get(1, 2).norm());
    assert!(s11_db < -40.0, "Wilkinson |S11| = {s11_db:.2} dB >= -40 dB");
    assert_abs_below(s21_db, -3.0103, 0.01, "Wilkinson |S21| [dB]");
    assert_abs_below(s31_db, -3.0103, 0.01, "Wilkinson |S31| [dB]");
    assert!(s23_db < -40.0, "Wilkinson isolation |S23| = {s23_db:.2} dB >= -40 dB");
    let sv_max = w.passivity_max_singular_value().expect("Wilkinson SVD");
    assert!(sv_max <= 1.0 + 1e-9, "Wilkinson sigma_max = {sv_max:.12} > 1 + 1e-9");

    // 2. 4-port 90-deg branch-line hybrid coupler at f0.
    let b = &solve_branch_line_coupler(f0, z0, &[f0]).expect("Branch-line")[0];
    assert!(mag_db(b.get(0, 0).norm()) < -40.0, "Branch-line |S11| not matched");
    assert!(mag_db(b.get(3, 0).norm()) < -40.0, "Branch-line port-4 isolation |S41| >= -40 dB");
    assert_abs_below(mag_db(b.get(1, 0).norm()), -3.0103, 0.01, "Branch-line |S21| [dB]");
    assert_abs_below(mag_db(b.get(2, 0).norm()), -3.0103, 0.01, "Branch-line |S31| [dB]");
    // Quadrature phase difference arg(S21 / S31) = +90 deg (-90 - (-180) = +90 deg).
    let dphi_deg = (b.get(1, 0) / b.get(2, 0)).arg().to_degrees().abs();
    close(dphi_deg, 90.0, 1e-6, "Branch-line 90-deg phase quadrature");
    assert!(b.is_passive(1e-9).expect("Branch-line passivity"));

    // 3. Quarter-wave transformer & single-stub shunt matcher (|S11| < -30 dB at f0).
    let qw = solve_quarter_wave_transformer(50.0, 100.0, f0, &[f0]).expect("QW transformer");
    assert!(mag_db(qw.gamma_in[0].norm()) < -30.0, "QW |S11| >= -30 dB");
    assert_rel_close(qw.z_transformer_ohm, (50.0_f64 * 100.0).sqrt(), 1e-12, "QW Z_T = sqrt(Z0*ZL)");

    let sm = solve_stub_matcher(50.0, C64::new(75.0, -50.0), f0, &[f0]).expect("Stub matcher");
    assert!(mag_db(sm.gamma_in[0].norm()) < -30.0, "Stub matcher |S11| >= -30 dB");
}

#[test]
fn touchstone_v2_s3p_roundtrip_and_afs_and_vector_fit_spice() {
    // 1. Touchstone v2.0 .s3p format + parse round-trip (< 1e-6 complex entry error).
    let freqs_ts = vec![1.5e9, 2.4e9, 3.3e9];
    let mats = solve_wilkinson_divider(2.4e9, 50.0, &freqs_ts, 0.02).expect("Wilkinson sweep");
    let ts = TouchstoneData {
        version: TouchstoneVersion::V2_0,
        n_ports: 3,
        param: TouchstoneParamKind::S,
        format: TouchstoneFormat::Ri,
        freq_unit: TouchstoneFreqUnit::Ghz,
        z0: vec![50.0; 3],
        freqs_hz: freqs_ts.clone(),
        matrices: mats.clone(),
        comments: vec!["Wilkinson 3-port v2.0 round-trip".into()],
    };
    let text = format_touchstone_snp(&ts).expect("format Touchstone v2.0");
    assert!(text.contains("[Version] 2.0"), "missing [Version] 2.0 header");
    let parsed = parse_touchstone_snp(&text, None).expect("parse Touchstone v2.0");
    assert_eq!(parsed.n_ports, 3);
    assert_eq!(parsed.freqs_hz.len(), freqs_ts.len());
    for (m_orig, m_read) in mats.iter().zip(&parsed.matrices) {
        for r in 0..3 {
            for c in 0..3 {
                let err = (m_orig.get(r, c) - m_read.get(r, c)).norm();
                assert!(err < 1e-6, "Touchstone .s3p round-trip err at ({r},{c}) = {err:.3e}");
            }
        }
    }

    // 2. Loewner-AAA Adaptive Frequency Sweep on a resonant 2-pole filter: err < 1e-3, speedup > 3x.
    let eval_filter = |f: f64| -> Result<Vec<C64>, String> {
        let s = C64::new(0.0, 2.0 * PI * f);
        let w0 = 2.0 * PI * 3.0e9;
        let bw = 2.0 * PI * 0.25e9;
        let s21 = (s * bw) / (s * s + s * bw + C64::new(w0 * w0, 0.0));
        let s11 = C64::new(1.0, 0.0) - s21;
        Ok(vec![s11, s21])
    };
    let afs = adaptive_frequency_sweep(
        &AfsConfig {
            f_start_hz: 1.0e9,
            f_stop_hz: 5.0e9,
            n_dense: 301,
            log_spacing: false,
            min_samples: 7,
            max_samples: 30,
            tol: 1e-4,
            max_order: 20,
        },
        eval_filter,
    )
    .expect("Loewner-AAA AFS");
    assert!(afs.converged, "AFS did not converge within budget");
    assert!(afs.speedup > 3.0, "AFS speedup {:.2}x <= 3x", afs.speedup);
    let mut max_err = 0.0_f64;
    for (&f, resp) in afs.freqs_hz.iter().zip(&afs.responses) {
        let truth = eval_filter(f).unwrap();
        for (a, b) in resp.iter().zip(&truth) {
            max_err = max_err.max((a - b).norm());
        }
    }
    assert!(max_err < 1e-3, "Loewner-AAA max error {max_err:.3e} >= 1e-3");

    // 3. Vector Fitting 1-port passive rational fit + SPICE .subckt syntax verification.
    let vf_freqs: Vec<f64> = (1..=60).map(|k| 0.1e9 * k as f64).collect();
    let y_samples: Vec<C64> = vf_freqs
        .iter()
        .map(|&f| {
            let s = C64::new(0.0, 2.0 * PI * f);
            C64::new(1.0 / 100.0, 0.0) + s * 1.2e-12 + C64::new(1.0, 0.0) / (C64::new(12.0, 0.0) + s * 4.5e-9)
        })
        .collect();
    let vf = vector_fit_1port(
        &vf_freqs,
        &y_samples,
        &VectorFitConfig {
            n_poles: 4,
            n_iters: 8,
            fit_proportional: true,
            enforce_passivity: true,
        },
    )
    .expect("Vector Fitting 1-port");
    assert!(vf.is_passive, "Vector Fit model must be strictly passive (min Re Y = {:.3e})", vf.min_real_y);
    assert!(vf.rms_rel_error < 1e-3, "Vector Fit RMS rel error {:.3e} >= 1e-3", vf.rms_rel_error);
    let spice = export_spice_subckt(&vf, "RF_PORT_MODEL");
    assert!(spice.contains(".SUBCKT RF_PORT_MODEL p1 p2"), "missing .SUBCKT header");
    assert!(spice.contains(".ENDS RF_PORT_MODEL"), "missing .ENDS footer");
}

#[test]
fn transient_bergeron_and_telegrapher_fdtd_open_circuit_bounce_doubling() {
    // 50-Ohm lossless air line of length 0.30 m => one-way delay tau = 1.0007 ns.
    // Matched source (R_s = 50 Ohm) drives a 2.0 V step => incident wave = 1.0 V;
    // open-circuit far end (Gamma_L = +1) doubles load voltage to 2.0 V at t = tau,
    // and near-end V_in steps from 1.0 V to 2.0 V at t = 2*tau.
    let z0 = 50.0;
    let len = 0.30;
    let tau = len / C0;
    let l_m = z0 / C0;
    let c_m = 1.0 / (C0 * z0);
    let wf = TlineWaveform::Step {
        amplitude_v: 2.0,
        t_delay_s: 0.05e-9,
        t_rise_s: 0.10e-9,
    };
    let t_end = 3.2 * tau;

    let mut berg = BergeronLine::new(z0, tau, 0.0).expect("Bergeron line");
    let rb = run_bergeron_transient(&mut berg, &wf, z0, &TlineTransientLoad::Open, t_end, 0.01 * tau)
        .expect("Bergeron open-circuit step");

    let fdtd_cfg = TlineFdtdConfig::uniform(
        len,
        100,
        0.0,
        l_m,
        0.0,
        c_m,
        wf,
        z0,
        TlineTransientLoad::Open,
        t_end,
    );
    let rf = run_tline_fdtd_transient(&fdtd_cfg).expect("Telegrapher FDTD open-circuit step");

    // Sample midpoint between incident launch and reflected return (t = 1.5*tau):
    // V_in must sit at the voltage-divider plateau 1.0 V, while V_load has already doubled to 2.0 V!
    let sample_at = |times: &[f64], vals: &[f64], t_q: f64| -> f64 {
        let idx = times.iter().position(|&t| t >= t_q).unwrap_or(times.len() - 1);
        vals[idx]
    };
    let t_mid = 1.5 * tau;
    close(sample_at(&rb.times_s, &rb.v_in_v, t_mid), 1.0, 0.02, "Bergeron V_in plateau at 1.5*tau");
    close(sample_at(&rb.times_s, &rb.v_load_v, t_mid), 2.0, 0.02, "Bergeron V_load 2x doubling at 1.5*tau");
    close(*rb.v_in_v.last().unwrap(), 2.0, 0.01, "Bergeron V_in settled after 2*tau");

    close(sample_at(&rf.times_s, &rf.v_in_v, t_mid), 1.0, 0.03, "FDTD V_in plateau at 1.5*tau");
    close(sample_at(&rf.times_s, &rf.v_load_v, t_mid), 2.0, 0.03, "FDTD V_load 2x doubling at 1.5*tau");
    close(*rf.v_in_v.last().unwrap(), 2.0, 0.02, "FDTD V_in settled after 2*tau");
}

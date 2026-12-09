//! Steinberg three-band technique for random-vibration PCB fatigue: Gaussian response, 1 sigma / 2 sigma / 3 sigma
//! levels for 68.3 % / 27.1 % / 4.33 % of the time, N_j = N_ref (Z_allow / (j sigma))^b with b = 6.4, N_ref = 2e7,
//! Miner damage D = f_n T sum_j p_j / N_j.
//! * 3 sigma = Z_allow = 1 mm (sigma = 0.3333 mm): N_3 = 2e7 exactly, N_2 = 2e7 1.5^6.4 = 2.679255e8, N_1 = 2e7 3^6.4 = 2.262591e10;
//!   damage rate at f_n = 100 Hz: 100 (0.0433/2e7 + 0.271/2.679255e8 + 0.683/2.262591e10) = 3.206662e-7 /s (life 3.1185e6 s).
//! * sigma = 0.3 mm: N_1 = 4.440726e10, N_2 = 5.258501e8, N_3 = 3.925346e7, rate 1.633824e-7 /s.
//! * Steinberg's allowable deflection 0.00022 B / (C h r sqrt(L)) for B = 200 mm, h = 1.6 mm, L = 20 mm, C = r = 1:
//!   0.0309909 in = 0.78717 mm.

use crate::common::*;
use omp::life::spectral::*;

#[test]
fn three_band_damage_rate() {
    let st = Steinberg { z_allow: 1e-3, n_ref: 2e7, b: 6.4 };
    assert!((STEINBERG_FRACTIONS.iter().sum::<f64>() - 0.9973).abs() < 1e-9);
    let s3 = 1e-3 / 3.0;
    assert!(rel(st.cycles(3.0 * s3), 2e7) < 1e-12);
    assert!(rel(st.cycles(2.0 * s3), 267925502.31890225) < 1e-9);
    assert!(rel(st.cycles(s3), 22625908467.685955) < 1e-9);
    let rate = st.damage_rate(100.0, s3);
    assert!(rel(rate, 3.206661829318606e-07) < 1e-9, "{rate}");
    assert!(rel(st.damage(100.0, s3, 1000.0), 1000.0 * rate) < 1e-12);
    assert!(rel(1.0 / rate, 3118507.8228610507) < 1e-9);
    let rate2 = st.damage_rate(100.0, 0.3e-3);
    assert!(rel(rate2, 1.633823816638457e-07) < 1e-9, "{rate2}");
    // the response exponent: the damage rate scales with sigma^b
    let r = st.damage_rate(100.0, 0.6e-3) / st.damage_rate(100.0, 0.3e-3);
    assert!(rel(r, 2f64.powf(6.4)) < 1e-9);
}

#[test]
fn allowable_deflection_of_a_pcb() {
    let z = steinberg_z_allow(0.2, 1.0, 1.6e-3, 1.0, 0.02);
    assert!(rel(z, 0.0007871695227204876) < 1e-9, "{z}");
    // a thicker board allows less relative deflection: Z ~ 1/h
    assert!(rel(steinberg_z_allow(0.2, 1.0, 3.2e-3, 1.0, 0.02), 0.5 * z) < 1e-9);
}

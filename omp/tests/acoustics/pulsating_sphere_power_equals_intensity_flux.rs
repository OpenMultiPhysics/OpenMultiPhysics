//! Energy balance of the radiated sound: the sound power of the pulsating sphere (a = 0.2 m, v = 1 mm/s, c = 340 m/s,
//! ρ = 1.225 kg/m³) reported by the Acoustics (WBM) analysis equals the power through any closed surface around it, the
//! surface integral of the intensity of the sound pressure at the microphones. A monopole's field has p = A e^(−ikr)/r
//! and a radial particle velocity v_r = (p/ρc)(1 − i/(kr)), so the time-averaged radial intensity ½ Re(p v_r*) =
//! |p|²/(2ρc) holds at every r and the sphere of radius r carries
//!     W = 4π r² · |p|² / (2 ρ c) = 4π r² · p_rms² / (ρ c)        (p_rms from the SPL, p_ref = 20 µPa)
//! independent of r. The test compares this flux, from the SPL at r = 0.5, 1, 2 and 4 m, with the 'radiated power'
//! spectrum (and 'sound power level' with its own 10 log10(W / 1 pW)) at 20 … 1000 Hz.
//! Tolerance 0.5 % on the power: the power is a quadrature over the truncation sphere, the SPL is evaluated at points;
//! in the scratch run of this model the two agree to 0.02 % (sound power level 79.892 dB, power from the SPL at 1 m
//! 79.89 dB at 1000 Hz), the rest of the margin covers the quadrature of the lowest frequency.

use crate::common::*;
use crate::pulsating_sphere_spl_spreading::{C0, RHO0, pulsating_sphere};

#[test]
fn pulsating_sphere_power_equals_intensity_flux() {
    let radii = [0.5f64, 1.0, 2.0, 4.0];
    let res = run(&pulsating_sphere(0.2, "0.5 0 0; 1 0 0; 2 0 0; 4 0 0"), 0);
    let pw = res.spectra.iter().find(|s| s.name == "radiated power").expect("radiated power spectrum");
    let lw = res.spectra.iter().find(|s| s.name == "sound power level").expect("sound power level spectrum");
    let spectra: Vec<_> = res.spectra.iter().filter(|s| s.name.starts_with("SPL at (")).collect();
    assert_eq!(spectra.len(), radii.len());
    for (s, r) in spectra.iter().zip(radii) {
        for (k, (fr, spl)) in s.freq.iter().zip(&s.data).enumerate() {
            let p_rms = 2e-5 * 10f64.powf(spl / 20.0);
            let flux = 4.0 * std::f64::consts::PI * r * r * p_rms * p_rms / (RHO0 * C0);
            assert!(
                rel(pw.data[k], flux) < 0.005,
                "r = {r} m, {fr} Hz: radiated power {:.4e} W vs intensity flux {flux:.4e} W",
                pw.data[k]
            );
        }
    }
    for (w, l) in pw.data.iter().zip(&lw.data) {
        let l_exact = 10.0 * (w / 1e-12).log10();
        assert!((l - l_exact).abs() < 1e-3, "sound power level {l} dB vs 10 log10(W/1 pW) = {l_exact} dB");
    }
}

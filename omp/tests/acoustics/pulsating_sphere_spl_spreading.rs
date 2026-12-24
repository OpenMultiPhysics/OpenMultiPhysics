//! Sound pressure of a pulsating sphere (radius a, normal surface velocity amplitude v, unbounded Acoustic Fluid Domain
//! with c = 340 m/s, ρ = 1.225 kg/m³, Acoustics (WBM) on the map) against the exact monopole solution
//!     p(r) = ρ c v · (i ka / (1 + i ka)) · (a / r) · e^(−ik(r − a)),   |p(r)| = ρ c v · ka / √(1 + (ka)²) · a / r,
//! (Pierce, Acoustics, ch. 4; Kinsler et al., Fundamentals of Acoustics, §8.4) with k = 2π f / c, for three radii
//! (0.1, 0.2, 0.4 m) over 20 … 1000 Hz (ka from 0.04 to 7.4: the compact and the geometric limit) and microphones at
//! r = 0.5, 1, 2 and 4 m on the x axis. SPL = 20 log10(|p| / √2 / 20 µPa).
//! This tests the frequency and radius scaling (p ∝ ka/√(1 + ka²)·a, ∝ f for compact spheres, flat for ka ≫ 1) and
//! the spherical spreading: at every frequency the level falls by 20 log10(2) = 6.0206 dB per doubling of r, in the near
//! field as well (|p| ∝ 1/r holds at all r ≥ a for a monopole).
//! Tolerance 0.01 dB: the sphere is an exact spherical-wave boundary of the wave based model (the n = 0 wave function
//! alone represents the field), so the run agrees with the closed form to the printed precision (< 0.001 dB in the
//! scratch run of the 'Pulsating sphere' example); 0.01 dB is a 0.1 % margin on the pressure.

use crate::common::*;

pub(crate) const C0: f64 = 340.0;
pub(crate) const RHO0: f64 = 1.225;
pub(crate) const VN: f64 = 1e-3;

/// Pulsating sphere of radius `a` at the origin, microphones `mics` ("x y z; …"), 20 … 1000 Hz in 6 lines.
pub(crate) fn pulsating_sphere(a: f64, mics: &str) -> Project {
    let mut b = B::new("pulsating sphere", "");
    let dom = b.add(
        "ac_domain",
        "Fluid",
        380.0,
        320.0,
        &[
            ("adim", ch("3D")),
            ("region", ch("Unbounded (radiation / scattering)")),
            ("radius", n(0.0)),
            ("c", n(C0)),
            ("rho", n(RHO0)),
        ],
    );
    let sph = b.add("ac_obstacle", "Sphere", 80.0, 130.0, &[("bc", ch("Normal velocity (vibrating)")), ("vn", n(VN))]);
    b.set_geom(sph, sphere_asset("Sphere", [0.0; 3], a));
    let mic = b.add(
        "ac_mic",
        "Microphones",
        380.0,
        130.0,
        &[("layout", ch("Point list")), ("points", Value::Text(mics.into()))],
    );
    let ac = b.add(
        "wbm_acoustics",
        "Acoustics",
        640.0,
        320.0,
        &[("mode", ch("Acoustic model built on the map")), ("n_trunc", n(1.0)), ("store_fields", Value::Bool(false))],
    );
    b.con(sph, "domain", dom, "boundaries");
    b.con(mic, "domain", dom, "boundaries");
    b.con(ac, "model", dom, "boundaries");
    let mut p = b.p;
    p.study.kind = StudyKind::Frequency;
    p.study.gravity = [0.0; 3];
    p.study.f_min = 20.0;
    p.study.f_max = 1000.0;
    p.study.n_freq = 6;
    p.study.freq_log = false;
    p
}

/// Exact |p| [Pa] of the pulsating sphere (radius a) at distance r and frequency f.
pub(crate) fn pulsating_sphere_pressure(a: f64, r: f64, f: f64) -> f64 {
    let ka = 2.0 * std::f64::consts::PI * f / C0 * a;
    RHO0 * C0 * VN * ka / (1.0 + ka * ka).sqrt() * a / r
}

/// SPL [dB re 20 µPa] of a pressure amplitude.
pub(crate) fn spl(p_amp: f64) -> f64 {
    20.0 * (p_amp / 2f64.sqrt() / 2e-5).log10()
}

#[test]
fn pulsating_sphere_spl_spreading() {
    let radii = [0.5f64, 1.0, 2.0, 4.0];
    for a in [0.1f64, 0.2, 0.4] {
        let res = run(&pulsating_sphere(a, "0.5 0 0; 1 0 0; 2 0 0; 4 0 0"), 0);
        let spectra: Vec<_> = res.spectra.iter().filter(|s| s.name.starts_with("SPL at (")).collect();
        assert_eq!(
            spectra.len(),
            radii.len(),
            "a = {a}: spectra {:?}",
            res.spectra.iter().map(|s| s.name.clone()).collect::<Vec<_>>()
        );
        for (s, r) in spectra.iter().zip(radii) {
            for (fr, got) in s.freq.iter().zip(&s.data) {
                let exact = spl(pulsating_sphere_pressure(a, r, *fr));
                assert_abs_below(*got, exact, 0.01, &format!("a = {a} m, r = {r} m, {fr} Hz: SPL [dB]"));
            }
        }
        // spherical spreading: 6.0206 dB per doubling of the distance, at every frequency
        for k in 0..spectra[0].data.len() {
            for j in 1..spectra.len() {
                let drop = spectra[j - 1].data[k] - spectra[j].data[k];
                let expect = 20.0 * (radii[j] / radii[j - 1]).log10();
                assert_abs_below(
                    drop,
                    expect,
                    0.01,
                    &format!(
                        "a = {a} m, {} Hz, r {} → {} m: level drop [dB]",
                        spectra[0].freq[k],
                        radii[j - 1],
                        radii[j]
                    ),
                );
            }
        }
    }
}

//! Point-source strength of the Acoustic Point Source component (hybrid FE–WB domain, the 'Monopole inside the FE
//! region' model: unbounded fluid with a finite element core around the source; c = 340 m/s, ρ = 1.225 kg/m³): the
//! free-field monopole at distance d from the source has
//!     |p| = A / d                              (strength given as amplitude A in Pa at 1 m),
//!     |p| = ρ ω Q / (4π d)                     (strength given as volume velocity Q in m³/s, ω = 2π f),
//! (Pierce, Acoustics, §4-3; Kinsler et al., Fundamentals of Acoustics, §8.2), SPL = 20 log10(|p| / √2 / 20 µPa). The
//! source (A = 1 Pa, or Q = 1e-3 m³/s) sits at (0.08, 0.05, −0.03) m, microphones at (1, 0, 0), (2, 0, 0), (4, 0, 0) m,
//! 50 … 500 Hz in 6 lines. The two strength conventions check the 'skind' attribute (amplitude is frequency independent,
//! a volume-velocity source rises 6 dB per octave) and the 1/d spreading from the true source distance.
//! Tolerance 0.1 dB (1.2 % of the pressure): the hybrid method discretises the core with hexahedra (h = 30 mm, 20 or
//! more elements per wavelength up to 500 Hz) and its own accuracy test (wbm crate, 'hybrid_fe_wb_matches_exact') accepts
//! 1 % relative error; the scratch run of this model gives deviations of 0.003 … 0.053 dB, largest at 4 m and 500 Hz.

use crate::common::*;

const C0: f64 = 340.0;
const RHO0: f64 = 1.225;
const SRC: [f64; 3] = [0.08, 0.05, -0.03];

fn monopole(volume_velocity: bool, strength: f64) -> Project {
    let mut b = B::new("monopole strength", "");
    let dom = b.add(
        "ac_domain",
        "Fluid",
        380.0,
        320.0,
        &[
            ("adim", ch("3D")),
            ("region", ch("Unbounded with FE near field (3D, hybrid FE–WB)")),
            ("radius", n(0.6)),
            ("fe_core", v3(0.3, 0.3, 0.3)),
            ("fe_h", n(0.03)),
            ("fe_layers", i(5)),
            ("c", n(C0)),
            ("rho", n(RHO0)),
        ],
    );
    let kind = if volume_velocity { "Volume velocity (m³/s)" } else { "Amplitude (Pa at 1 m)" };
    let s = b.add(
        "ac_source",
        "Monopole",
        230.0,
        130.0,
        &[("pos", v3(SRC[0], SRC[1], SRC[2])), ("skind", ch(kind)), ("strength", n(strength))],
    );
    let m = b.add(
        "ac_mic",
        "Microphones",
        380.0,
        130.0,
        &[("layout", ch("Point list")), ("points", Value::Text("1 0 0; 2 0 0; 4 0 0".into()))],
    );
    let ac = b.add(
        "wbm_acoustics",
        "Acoustics",
        640.0,
        320.0,
        &[("mode", ch("Acoustic model built on the map")), ("n_trunc", n(1.5)), ("store_fields", Value::Bool(false))],
    );
    b.con(s, "domain", dom, "boundaries");
    b.con(m, "domain", dom, "boundaries");
    b.con(ac, "model", dom, "boundaries");
    let mut p = b.p;
    p.study.kind = StudyKind::Frequency;
    p.study.gravity = [0.0; 3];
    p.study.f_min = 50.0;
    p.study.f_max = 500.0;
    p.study.n_freq = 6;
    p.study.freq_log = false;
    p
}

fn check(volume_velocity: bool, strength: f64) {
    let res = run(&monopole(volume_velocity, strength), 0);
    let spectra: Vec<_> = res.spectra.iter().filter(|s| s.name.starts_with("SPL at (")).collect();
    let mics = [1.0f64, 2.0, 4.0];
    assert_eq!(
        spectra.len(),
        mics.len(),
        "spectra {:?}",
        res.spectra.iter().map(|s| s.name.clone()).collect::<Vec<_>>()
    );
    for (s, x) in spectra.iter().zip(mics) {
        let dist = ((x - SRC[0]).powi(2) + SRC[1].powi(2) + SRC[2].powi(2)).sqrt();
        for (fr, got) in s.freq.iter().zip(&s.data) {
            let p_amp = if volume_velocity {
                RHO0 * 2.0 * std::f64::consts::PI * fr * strength / (4.0 * std::f64::consts::PI * dist)
            } else {
                strength / dist
            };
            let exact = 20.0 * (p_amp / 2f64.sqrt() / 2e-5).log10();
            assert_abs_below(
                *got,
                exact,
                0.1,
                &format!(
                    "{} source, mic at x = {x} m, {fr} Hz: SPL [dB]",
                    if volume_velocity { "volume velocity" } else { "amplitude" }
                ),
            );
        }
    }
}

#[test]
fn wbm_monopole_amplitude_strength() {
    check(false, 1.0);
}

#[test]
fn wbm_monopole_volume_velocity_strength() {
    check(true, 1e-3);
}

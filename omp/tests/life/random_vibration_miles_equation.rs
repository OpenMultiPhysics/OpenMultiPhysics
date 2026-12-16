//! Random vibration of a single-degree-of-freedom system on a base with a flat acceleration spectrum: the frequency response of the model
//! integrated against the spectrum reproduces Miles' equation.
//!
//! Miles (1954, J. Aeronaut. Sci. 21:3, 183-184): a lightly damped oscillator of natural frequency f_n and quality factor Q = 1/(2ζ), on a base with
//! constant acceleration spectral density G (m²/s⁴/Hz), responds with the rms (absolute) acceleration
//!     a_rms = sqrt(π/2 · f_n · Q · G),
//! exactly sqrt((π/2) f_n Q G (1 + 4ζ²)); and the rms relative displacement is a_rms/ω_n² (for the relative coordinate the formula is exact).
//! The model is a 10 kg mass on a spring (k = m ω_n², f_n = 10 Hz) and damper (c = sqrt(k m)/Q) guided along z, excited by a harmonic force
//! m·1 m/s² (the inertial load of a unit base acceleration, so |H(f)| = |z|/(1 m/s²) is the displacement per unit base acceleration). The Frequency
//! study runs 0.5 … 50 Hz (0.05 f_n … 5 f_n) in steps of f_n/200. The test
//!   * compares the swept amplitude with |z| = (F/k)/sqrt((1 − r²)² + (2ζr)²) at every line (1e-4, the linearized model is exact for a linear spring),
//!   * integrates G |H|² (relative displacement) and G |T|² (absolute acceleration, |T| = |k + iωc|/m · |H| m = ω_n² sqrt(1 + (2ζr)²) |H|) by the
//!     trapezoid rule with G = 0.04 g²/Hz (g = 9.80665 m/s²), and compares both with Miles for Q = 10 and Q = 25.
//! Tolerance 2 %: the truncated band misses the quasi-static part below 0.05 f_n (0.3 % of the mean square at Q = 10) and the tail above 5 f_n (0.1 %), and
//! the factor (1 + 4ζ²) of the absolute acceleration is 1 % of the mean square at Q = 10 (0.5 % of the rms); the Lorentzian peak is resolved by 4 … 10
//! lines per half width, so the quadrature error is negligible.

use crate::common::*;

const M: f64 = 10.0;
const FN: f64 = 10.0;
const G: f64 = 9.80665;

fn sdof(q: f64) -> Project {
    let wn = 2.0 * std::f64::consts::PI * FN;
    let (k, c) = (M * wn * wn, (M * M * wn * wn).sqrt() / q);
    let mut b = B::new("SDOF base excitation", "");
    let gnd = b.add("ground", "Ground", 120.0, 420.0, &[]);
    let m1 = b.add("body", "Mass", 320.0, 260.0, &[("mass", n(M)), ("pos", v3(0.0, 0.0, 0.5))]);
    b.set_geom(m1, box_asset("Mass", [0.0; 3], [0.6, 0.4, 0.3], [0.0; 3]));
    let k1 = b.add(
        "tsda",
        "Mount",
        220.0,
        340.0,
        &[("pa", v3(0.0, 0.0, 0.35)), ("pb", v3(0.0, 0.0, 0.0)), ("k", n(k)), ("c", n(c)), ("l0", n(0.35))],
    );
    b.con(k1, "A", m1, "frame");
    b.con(k1, "B", gnd, "frame");
    let g =
        b.add("prismatic", "Guide", 470.0, 300.0, &[("axis", v3(0.0, 0.0, 1.0)), ("loc_mode", ch("Relative to A"))]);
    b.con(g, "A", m1, "frame");
    b.con(g, "B", gnd, "frame");
    let f = b.add("force", "Inertial load", 470.0, 400.0, &[("dir", v3(0.0, 0.0, M * 1.0))]);
    b.con(f, "to", m1, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    s.f_min = 0.05 * FN;
    s.f_max = 5.0 * FN;
    s.n_freq = 991;
    s.loss_factor = 0.0;
    b.p
}

#[test]
fn miles_equation_follows_from_the_frequency_response_of_an_oscillator() {
    let asd = 0.04 * G * G;
    for q in [10.0, 25.0] {
        let r = run(&sdof(q), 0);
        let amp =
            r.spectra.iter().find(|s| s.comp == "Mass" && s.name == "position z amplitude").expect("position spectrum");
        assert_eq!(amp.freq.len(), 991);
        let wn = 2.0 * std::f64::consts::PI * FN;
        let zeta = 0.5 / q;
        // swept response against the closed form (unit base acceleration: |H| = 1/|wn² − w² + 2 i zeta wn w|)
        let mut ms_z = 0.0;
        let mut ms_a = 0.0;
        for i in 0..amp.freq.len() {
            let rr = amp.freq[i] / FN;
            let h = 1.0 / (wn * wn * (((1.0 - rr * rr).powi(2) + (2.0 * zeta * rr).powi(2)).sqrt()));
            assert!((amp.data[i] - h).abs() < 1e-4 * h, "Q = {q}, {} Hz: |z| = {} vs {h}", amp.freq[i], amp.data[i]);
            // measured response integrated against the flat spectrum
            let t2 = (1.0 + (2.0 * zeta * rr).powi(2)) * (wn * wn * amp.data[i]).powi(2);
            if i > 0 {
                let df = amp.freq[i] - amp.freq[i - 1];
                let (h0, t0) = (
                    amp.data[i - 1],
                    (1.0 + (2.0 * zeta * amp.freq[i - 1] / FN).powi(2)) * (wn * wn * amp.data[i - 1]).powi(2),
                );
                ms_z += 0.5 * (h0 * h0 + amp.data[i] * amp.data[i]) * df * asd;
                ms_a += 0.5 * (t0 + t2) * df * asd;
            }
        }
        let miles = (0.5 * std::f64::consts::PI * FN * q * asd).sqrt();
        let a_rms = ms_a.sqrt();
        let z_rms = ms_z.sqrt();
        assert!((a_rms / miles - 1.0).abs() < 0.02, "Q = {q}: absolute acceleration rms {a_rms} vs Miles {miles}");
        assert!(
            (z_rms * wn * wn / miles - 1.0).abs() < 0.02,
            "Q = {q}: relative displacement rms {z_rms} m vs Miles {}",
            miles / (wn * wn)
        );
    }
}

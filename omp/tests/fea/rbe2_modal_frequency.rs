//! A rigid (RBE2) tie in the Modal and Frequency studies: a tip mass on the tied face of a cantilever.
//!
//! Steel cantilever 1 x 0.05 x 0.05 m (E = 210 GPa, 7800 kg/m3, 19.5 kg, Hexa 8 corotational) with a body of mass
//! m at the centroid of its tip face tied by an RBE2. The first bending frequency follows the Rayleigh
//! single-degree-of-freedom model (Euler-Bernoulli beam, distributed mass reduced to the tip by 33/140):
//!     f1 = sqrt(3 E I / (M L^3)) / (2 pi),   M = m + (33/140) m_beam,   I = h^4/12
//! = 18.38 Hz for m = 20 kg and 29.4 Hz for m = 5 kg. The square cross-section gives a degenerate pair (y and z).
//! * Modal: f1 within 3 % for both masses (the Hexa 8 mesh is 3 to 4 % too stiff in bending, 1.5 to 2 % in frequency; the
//!   tip body's rotary inertia and the 33/140 reduction change it by under 0.5 %), the pair equal within 1e-3, and the
//!   ratio f1(5 kg) / f1(20 kg) = sqrt(M20 / M5) within 1 % (the mass reaches the beam through the tie).
//! * Frequency (the example's 1 N shaker on the tip body, loss factor 0.02): below 0.4 f1 the response of
//!   the body is the static compliance with the dynamic amplification, x = F / (k - M w^2), k = 3 E I / L^3, within 6 %
//!   (mesh stiffness, 3.7 % and the rigid face); the amplitude peaks at the modal frequency of the same model
//!   within the frequency step of 0.5 Hz.

use crate::common::*;

const L: f64 = 1.0;
const H: f64 = 0.05;
const E: f64 = 2.1e11;
const RHO: f64 = 7800.0;

fn f1_beam(m_tip: f64) -> f64 {
    let (i, m_beam) = (H.powi(4) / 12.0, RHO * H * H * L);
    let m_eff = m_tip + 33.0 / 140.0 * m_beam;
    (3.0 * E * i / (m_eff * L.powi(3))).sqrt() / (2.0 * std::f64::consts::PI)
}

fn with_tip_mass(m_tip: f64) -> Project {
    let mut p = demo_id("tie_rbe2_tip_mass_modal");
    let id = p.components.iter().find(|c| c.name == "Reference").expect("tip body").id;
    p.set(id, "mass", n(m_tip));
    p
}

#[test]
fn rbe2_tip_mass_modal_frequency() {
    let mut f = vec![];
    for m in [20.0, 5.0] {
        let r = run(&with_tip_mass(m), 0);
        assert!(r.modes.len() >= 2, "modes {}", r.modes.len());
        let (f1, f2) = (r.modes[0].freq, r.modes[1].freq);
        let exact = f1_beam(m);
        assert!(rel(f1, exact) < 0.03, "m = {m} kg: first mode {f1} Hz vs Rayleigh beam {exact} Hz");
        assert!(rel(f2, f1) < 1e-3, "m = {m} kg: the bending pair is not degenerate: {f1} Hz, {f2} Hz");
        f.push(f1);
    }
    let m_eff = |m: f64| m + 33.0 / 140.0 * RHO * H * H * L;
    let ratio = (m_eff(20.0) / m_eff(5.0)).sqrt();
    assert!(rel(f[1] / f[0], ratio) < 0.01, "frequency ratio {} vs sqrt(M20 / M5) = {ratio}", f[1] / f[0]);
}

#[test]
fn rbe2_tip_mass_frequency_response() {
    let mut p = demo_id("tie_rbe2_tip_mass_modal");
    let f_modal = run(&p, 0).modes[0].freq;
    p.study.kind = StudyKind::Frequency;
    let r = run(&p, 0);
    let amp = r
        .spectra
        .iter()
        .find(|s| s.comp == "Reference" && s.name == "position z amplitude")
        .expect("tip body spectrum");
    let df = (p.study.f_max - p.study.f_min) / (p.study.n_freq - 1) as f64;
    // quasi-static range: 1-DOF with the stiffness of the beam and the effective mass
    let (i, m) = (H.powi(4) / 12.0, 20.0 + 33.0 / 140.0 * RHO * H * H * L);
    let k = 3.0 * E * i / L.powi(3);
    for (fr, a) in amp.freq.iter().zip(&amp.data) {
        if *fr > 0.4 * f_modal {
            break;
        }
        let w = 2.0 * std::f64::consts::PI * fr;
        let exact = 1.0 / (k - m * w * w);
        assert!(rel(*a, exact) < 0.06, "{fr} Hz: amplitude {a} m/N vs {exact}");
    }
    let (kmax, _) = amp.data.iter().enumerate().fold((0, 0.0), |acc, (k, v)| if *v > acc.1 { (k, *v) } else { acc });
    assert!((amp.freq[kmax] - f_modal).abs() <= df, "peak at {} Hz, first mode at {f_modal} Hz", amp.freq[kmax]);
}

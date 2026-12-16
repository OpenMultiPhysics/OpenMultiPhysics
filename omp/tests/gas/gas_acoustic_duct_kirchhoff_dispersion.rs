//! Viscothermal losses of a narrow air duct (Kirchhoff / Zwikker–Kosten wide-tube limit, e^{jωt} convention): the
//! wavenumber is k = ω/c + α(1 − j) with the attenuation
//!     α = 1/(r c) · sqrt(ν ω / 2) · (1 + (γ − 1)/sqrt(Pr)),
//! so the wave is attenuated AND slowed down: phase speed ω/Re(k) = c/(1 + α c/ω) < c (Kinsler et al., Fundamentals of
//! Acoustics, §9.5; Zwikker & Kosten 1949). Before the fix the model attenuated the wave but kept Re(k) = ω/c.
//!
//! Duct: radius 10 mm, air (ρ = 1.2 kg/m³, c = 343 m/s, ν = 1.5e-5 m²/s, γ = 1.4, Pr = 0.71).
//! * Attenuation: a 10 m duct fed by an ideal volume-velocity source and terminated with its own characteristic
//!   impedance Z_c = ρω/(k A) (no reflection) transmits |p_b|/|p_a| = exp(−α L) at 171.5 Hz (α = 0.0387 1/m, αL = 0.387).
//!   Tolerance 1e-4 (round-off of the complex solution).
//! * Dispersion: a 1 m duct closed at the far end and driven by an ideal volume-velocity source has its first pressure
//!   resonance where Re(k) L = π (a closed–open tube would use π/2: here the source end is a velocity node of the
//!   drive, so the input pressure |Z_in| = |Z_c cot(kL)| peaks at kL ≈ π). The lossless value is c/(2L) = 171.50 Hz;
//!   solving ω/c + α(ω) = π/L gives 169.40 Hz (the exact maximum of |Z_c cot(kL)| with complex k is at 169.39 Hz, a
//!   second-order difference). The peak of the computed input pressure on a 0.02 Hz grid must lie within 0.1 Hz of it,
//!   and 1.5 Hz or more below the lossless resonance.

use crate::common::*;
use num_complex::Complex64;
use omp::gas::acoustic::{AcElem, AcNet, Medium, TermKind, solve};

const R: f64 = 0.01;
const RHO: f64 = 1.2;
const C0: f64 = 343.0;

fn medium() -> Medium {
    Medium { rho: RHO, c: C0, nu: 1.5e-5, gamma: 1.4, pr: 0.71 }
}

fn alpha(w: f64) -> f64 {
    let m = medium();
    1.0 / (R * m.c) * (m.nu * w / 2.0).sqrt() * (1.0 + (m.gamma - 1.0) / m.pr.sqrt())
}

fn spec<'a>(s: &'a [(String, String, String, Vec<f64>)], comp: &str, ch: &str) -> &'a Vec<f64> {
    &s.iter().find(|x| x.0 == comp && x.1 == ch).unwrap_or_else(|| panic!("{comp}:{ch}")).3
}

#[test]
fn duct_attenuates_and_slows_the_wave_like_zwikker_kosten() {
    let a = std::f64::consts::PI * R * R;
    let src = |q: f64| AcElem::Source { comp: "src".into(), node: 0, q, area: a, m: medium(), anechoic: false };

    // attenuation of a matched duct: |p_b| / |p_a| = exp(−α L)
    let (l, f) = (10.0, 171.5);
    let w = 2.0 * std::f64::consts::PI * f;
    let k = Complex64::new(w / C0 + alpha(w), -alpha(w));
    let zc = Complex64::new(RHO * w, 0.0) / (k * a);
    let net = AcNet {
        n_nodes: 2,
        elems: vec![
            src(1e-3),
            AcElem::Duct { comp: "duct".into(), a: 0, b: 1, segs: vec![(a, l)], m: medium(), losses: true },
            AcElem::Term { comp: "end".into(), node: 1, kind: TermKind::Impedance(zc), area: a, m: medium() },
        ],
        mics: vec![],
    };
    let s = solve(&net, &[f]).unwrap();
    let ratio = spec(&s, "duct", "pressure b amplitude")[0] / spec(&s, "duct", "pressure a amplitude")[0];
    let exact = (-alpha(w) * l).exp();
    assert!(
        rel(ratio, exact) < 1e-4,
        "matched duct: |p_b/p_a| = {ratio} vs exp(−αL) = {exact} (αL = {})",
        alpha(w) * l
    );

    // dispersion: first resonance of a closed duct below c/(2L)
    let l = 1.0;
    let net = AcNet {
        n_nodes: 2,
        elems: vec![
            src(1e-3),
            AcElem::Duct { comp: "duct".into(), a: 0, b: 1, segs: vec![(a, l)], m: medium(), losses: true },
            AcElem::Term { comp: "end".into(), node: 1, kind: TermKind::Closed, area: a, m: medium() },
        ],
        mics: vec![],
    };
    let freqs: Vec<f64> = (0..1500).map(|i| 160.0 + 0.02 * i as f64).collect();
    let s = solve(&net, &freqs).unwrap();
    let p = spec(&s, "src", "pressure amplitude");
    let kmax = (0..p.len()).max_by(|i, j| p[*i].total_cmp(&p[*j])).unwrap();
    let f_peak = freqs[kmax];
    // Re(k) L = π: ω/c + α(ω) = π/L
    let (mut lo, mut hi) = (100.0, 250.0);
    for _ in 0..100 {
        let m = 0.5 * (lo + hi);
        let wm = 2.0 * std::f64::consts::PI * m;
        if wm / C0 + alpha(wm) - std::f64::consts::PI / l > 0.0 {
            hi = m;
        } else {
            lo = m;
        }
    }
    let f_ref = 0.5 * (lo + hi);
    let f_lossless = C0 / (2.0 * l);
    assert!(
        (f_peak - f_ref).abs() < 0.1,
        "resonance at {f_peak} Hz vs Zwikker–Kosten {f_ref} Hz (lossless {f_lossless} Hz)"
    );
    assert!(f_lossless - f_peak > 1.5, "resonance {f_peak} Hz is not shifted below the lossless {f_lossless} Hz");
}

//! Expansion chamber muffler: TL = 10·log10(1 + ¼(m − 1/m)²·sin²(kL)) with the area ratio m
//! (plane-wave range, below the cut-on of the chamber).

use crate::common::*;

#[test]
fn muffler_transmission_loss_matches_expansion_chamber_formula() {
    let p = demo_id("gas_muffler_tl");
    let r = run(&p, 0);
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let y = mech.y_of_x("O2:1, N2:3.76").unwrap();
    let c = mech.mix(&y).sound(298.15);
    let (m, l) = (9.0f64, 0.3);
    let sp = r
        .spectra
        .iter()
        .find(|s| s.comp == "Source" && s.name == "transmission loss")
        .expect("TL spectrum of the Acoustic Source");
    let mut worst: f64 = 0.0;
    let mut tl_max: f64 = 0.0;
    for (f, tl) in sp.freq.iter().zip(&sp.data) {
        let th = 10.0
            * (1.0 + 0.25 * (m - 1.0 / m).powi(2) * (2.0 * std::f64::consts::PI * f / c * l).sin().powi(2)).log10();
        if *f <= 450.0 {
            worst = worst.max((tl - th).abs());
            tl_max = tl_max.max(*tl);
        }
    }
    // the viscothermal losses of the pipes (always on in the solver) add ≈ 0.1–0.3 dB
    assert!(worst < 0.5, "largest deviation from the formula below 450 Hz: {worst} dB");
    // first passband: TL peaks at 10·log10(1 + ¼(m − 1/m)²) ≈ 13.17 dB around f = c/(4L) ≈ 290 Hz
    let tl_peak_exact = 10.0 * (1.0 + 0.25 * (m - 1.0 / m).powi(2)).log10();
    assert!((tl_max - tl_peak_exact).abs() < 0.6, "peak TL {tl_max} dB vs analytic {tl_peak_exact:.2} dB");
    // chamber half-wave resonance (c/(2L) ≈ 578 Hz): TL close to zero
    let (fmin, tlmin) = sp
        .freq
        .iter()
        .zip(&sp.data)
        .filter(|(f, _)| **f > 500.0 && **f < 650.0)
        .fold((0.0, f64::MAX), |a, (f, t)| if *t < a.1 { (*f, *t) } else { a });
    assert!(tlmin < 1.0 && (fmin - c / (2.0 * l)).abs() < 12.0, "TL minimum {tlmin} dB at {fmin} Hz");
}

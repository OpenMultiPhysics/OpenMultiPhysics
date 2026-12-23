//! Frequency-domain study of an Euler-beam cantilever with a harmonic tip force: far below
//! resonance the tip moves by the static deflection P·L³/(3EI) (reduced by the loss factor,
//! |1 + iη|), and the response peaks at the first bending frequency (1.875²/2πL²)·√(EI/ρA).

use crate::common::*;

#[test]
fn frequency_response_cantilever() {
    let (l, w, e, rho, p0, eta) = (1.0f64, 0.02f64, 2e11f64, 7800.0f64, 1.0f64, 0.01f64);
    let mut p = beam_cantilever("Euler beam", l, w, e, p0, 0.05);
    p.comp_mut(p.components.iter().find(|c| c.name == "Beam").unwrap().id)
        .unwrap()
        .params
        .insert("rho".into(), Value::Num(rho));
    let ei = e * w.powi(4) / 12.0;
    let f1 = 1.875104f64.powi(2) / (2.0 * std::f64::consts::PI * l * l) * (ei / (rho * w * w)).sqrt();
    p.study.kind = StudyKind::Frequency;
    p.study.f_min = 0.05 * f1;
    p.study.f_max = 1.5 * f1;
    p.study.n_freq = 400;
    p.study.loss_factor = eta;
    let r = run(&p, 0);
    let amp = r
        .spectra
        .iter()
        .find(|s| s.comp == "Beam" && s.name == "end B displacement z amplitude")
        .expect("tip spectrum");
    let stat = p0 * l.powi(3) / (3.0 * ei) / (1.0 + eta * eta).sqrt();
    // quasi-static at 5 % of f1: dynamic amplification 1/(1 − 0.05²) ≈ 1.0025
    assert_rel_below(amp.data[0], stat, 0.01, "quasi-static response amplitude");
    let (kmax, _) = amp.data.iter().enumerate().fold((0, 0.0), |a, (i, v)| if *v > a.1 { (i, *v) } else { a });
    let df = (p.study.f_max - p.study.f_min) / (p.study.n_freq - 1) as f64;
    assert!((amp.freq[kmax] - f1).abs() < 0.01 * f1 + df, "peak at {} Hz, f1 = {f1}", amp.freq[kmax]);
}

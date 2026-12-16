//! End-to-end runs of the duct acoustics examples (model -> chain -> transfer matrices -> curves) against the closed
//! forms they state.
//!   * Expansion chamber (m = 9, L = 0.3 m): TL = 10 log10(1 + ¼(m − 1/m)² sin²(kL)) at all 297 frequencies to 1e-6 dB,
//!     peak 13.17 dB, zero TL at c/(2L) = 572 Hz; insertion loss equals transmission loss (anechoic ends).
//!   * Side branches: the Helmholtz resonator peak (>= 25 dB) is within 2 Hz of f0 = c/(2π)·sqrt(S_n/(V l_eff)) = 141.2 Hz and
//!     the quarter-wave tube peak (>= 30 dB) within 2 Hz of c/(4L) = 343.2 Hz.
//!   * Silencers: both chains passive (TL >= 0), the extended-tube chamber has a peak above 15 dB.
//!   * LNS tube: the example matches the Muffler built directly from the same element (1e-9 dB), and the LNS tube at 100 Hz
//!     is lossier than the Kirchhoff one (3.24 dB against 2.09 dB).

use crate::common::*;
use omp::acoustics1d::tmm::*;
use std::f64::consts::PI;

fn curve<'a>(r: &'a CaseResult, comp: &str, name: &str) -> &'a omp::run::Curve {
    r.curves.iter().find(|c| c.name == name && c.comp.contains(comp)).unwrap_or_else(|| {
        panic!("no curve '{name}' of '{comp}': {:?}", r.curves.iter().map(|c| (&c.comp, &c.name)).collect::<Vec<_>>())
    })
}

fn peak_in(c: &omp::run::Curve, lo: f64, hi: f64) -> (f64, f64) {
    c.x.iter()
        .zip(&c.y)
        .filter(|(x, _)| **x >= lo && **x <= hi)
        .fold((0.0, f64::NEG_INFINITY), |a, (x, y)| if *y > a.1 { (*x, *y) } else { a })
}

#[test]
fn expansion_chamber_example_matches_closed_form() {
    let r = run(&demo_id("ac1d_expansion_chamber_tl"), 0);
    let tl = curve(&r, "", "transmission loss");
    let il = curve(&r, "", "insertion loss");
    assert_eq!(tl.x.len(), 297);
    let gas = Gas::air(293.15, 101325.0);
    let (m, l) = (9.0f64, 0.3);
    for (f, y) in tl.x.iter().zip(&tl.y) {
        let k = 2.0 * PI * f / gas.c;
        let exact = 10.0 * (1.0 + 0.25 * (m - 1.0 / m).powi(2) * (k * l).sin().powi(2)).log10();
        assert!((y - exact).abs() < 1e-6, "{f} Hz: TL {y} vs {exact}");
    }
    for (a, b) in tl.y.iter().zip(&il.y) {
        assert!((a - b).abs() < 1e-6);
    }
    let (fp, tp) = peak_in(tl, 200.0, 400.0);
    assert!((tp - 13.17).abs() < 0.02 && (fp - gas.c / (4.0 * l)).abs() < 6.0, "peak {tp} dB at {fp} Hz");
}

#[test]
fn side_branch_example_peaks_at_the_resonances() {
    let r = run(&demo_id("ac1d_side_branch_resonators"), 0);
    let tl = curve(&r, "", "transmission loss");
    let (fh, th) = peak_in(tl, 100.0, 200.0);
    let f0 = helmholtz_f0(&Gas::air(293.15, 101325.0), 0.02, 0.03, 1.0e-3, 1.7);
    assert!((fh - f0).abs() < 2.0 && th >= 25.0, "Helmholtz peak {th} dB at {fh} Hz, f0 = {f0}");
    let (fq, tq) = peak_in(tl, 300.0, 400.0);
    let c = Gas::air(293.15, 101325.0).c;
    assert!((fq - c / (4.0 * 0.25)).abs() < 2.0 && tq >= 30.0, "quarter-wave peak {tq} dB at {fq} Hz");
}

#[test]
fn silencer_example_chains_are_passive_and_resonant() {
    let r = run(&demo_id("ac1d_extended_tube_perforated_silencers"), 0);
    let tls: Vec<_> = r.curves.iter().filter(|c| c.name == "transmission loss").collect();
    assert_eq!(tls.len(), 2, "one curve per chain");
    for c in &tls {
        assert!(c.y.iter().all(|y| y.is_finite() && *y >= -1e-6), "{}: TL < 0 or not finite", c.comp);
    }
    let a = tls.iter().find(|c| c.comp.contains('A')).unwrap();
    assert!(peak_in(a, 20.0, 1000.0).1 > 15.0, "extended chamber peak");
}

#[test]
fn lns_example_matches_direct_matrix_chain_and_is_lossier_than_kirchhoff() {
    let r = run(&demo_id("ac1d_narrow_tube_lns_losses"), 0);
    let lns = curve(&r, "LNS tube", "transmission loss");
    let kir = curve(&r, "Kirchhoff tube", "transmission loss");
    let m = Muffler {
        gas: Gas::air(293.15, 101325.0),
        mach_in: 0.0,
        elems: vec![Element::Pipe { sec: Section::Circle { d: 0.0004 }, len: 0.1, loss: Loss::Lns }],
        source: Source::Anechoic,
        end: EndKind::Anechoic,
    };
    for (f, y) in lns.x.iter().zip(&lns.y) {
        let d = m.response(*f).unwrap().tl;
        assert!((y - d).abs() < 1e-9, "{f} Hz: example {y} vs direct {d}");
    }
    assert!(lns.y[0] > 1.3 * kir.y[0], "100 Hz: LNS {} dB vs Kirchhoff {} dB", lns.y[0], kir.y[0]);
}

#[test]
fn radiation_example_gives_piston_closed_form_spectra() {
    let r = run(&demo_id("ac1d_baffled_radiation"), 0);
    let s = |comp: &str, name: &str| {
        r.spectra
            .iter()
            .find(|s| s.comp.contains(comp) && s.name == name)
            .unwrap_or_else(|| panic!("no spectrum {name} of {comp}"))
            .clone()
    };
    let sigma = s("Piston", "radiation efficiency");
    let exact = s("Piston", "radiation efficiency (closed form)");
    for ((f, a), b) in sigma.freq.iter().zip(&sigma.data).zip(&exact.data) {
        assert!((a / b - 1.0).abs() < 1e-2, "{f} Hz: σ {a} vs {b}");
    }
    let (lo, hi) = (s("Piston", "SPL at point 1"), s("Piston", "on-axis SPL (closed form) at point 1"));
    for ((f, a), b) in lo.freq.iter().zip(&lo.data).zip(&hi.data) {
        assert!((a - b).abs() < 0.1, "{f} Hz: SPL {a} vs {b}");
    }
    let w = s("Plate", "radiated power");
    assert!(w.data.iter().all(|x| x.is_finite() && *x > 0.0));
}

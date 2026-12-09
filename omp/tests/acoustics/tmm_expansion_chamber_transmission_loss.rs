//! Transmission loss of a simple expansion chamber against the classical closed form (Munjal §4; Beranek & Vér
//! §14): an anechoic source and termination, inlet and outlet tubes of area S1 and a chamber of area S2 = m S1 and
//! length L give
//!     TL = 10·log10(1 + ¼ (m − 1/m)² sin²(kL)),     k = ω/c.
//! The transfer-matrix chain (duct, area jump, chamber duct, area jump, duct) must reproduce it to round-off at every
//! frequency: 40 mm tubes, 120 mm chamber of 0.3 m (m = 9), air at 20 °C. The maxima are 10·log10(1 + ¼(m − 1/m)²) =
//! 13.171 dB at kL = π/2 (f = c/(4L) = 286.0 Hz) and the zeros are at kL = π (f = c/(2L) = 572.0 Hz); with anechoic
//! source and termination the insertion loss equals the transmission loss, and the chamber is the same whether it is
//! a `Chamber` element or a duct between two area changes.

use omp::acoustics1d::tmm::*;
use std::f64::consts::PI;

#[test]
fn expansion_chamber_tl_matches_closed_form() {
    let gas = Gas::air(293.15, 101325.0);
    let (d1, d2, l) = (0.04, 0.12, 0.3);
    let m = (d2 / d1) * (d2 / d1);
    let pipe = |d: f64, len: f64| Element::Pipe { sec: Section::Circle { d }, len, loss: Loss::None };
    let chamber = Muffler { gas, mach_in: 0.0, elems: vec![pipe(d1, 0.5), Element::Chamber { d_in: d1, d_c: d2, d_out: d1, len: l, ext_in: 0.0, ext_out: 0.0, loss: Loss::None }, pipe(d1, 0.5)], source: Source::Anechoic, end: EndKind::Anechoic };
    // the same from separate ducts: the area jumps are implicit between ducts of different diameter
    let stepped = Muffler { gas, mach_in: 0.0, elems: vec![pipe(d1, 0.5), pipe(d2, l), pipe(d1, 0.5)], source: Source::Anechoic, end: EndKind::Anechoic };
    let mut worst = 0.0f64;
    for i in 1..=300 {
        let f = 5.0 * i as f64 + 0.123;
        let k = 2.0 * PI * f / gas.c;
        let exact = 10.0 * (1.0 + 0.25 * (m - 1.0 / m).powi(2) * (k * l).sin().powi(2)).log10();
        let r = chamber.response(f).unwrap();
        worst = worst.max((r.tl - exact).abs());
        assert!((stepped.response(f).unwrap().tl - exact).abs() < 1e-9, "{f} Hz: stepped ducts {} vs {exact}", stepped.response(f).unwrap().tl);
        assert!((r.il - r.tl).abs() < 1e-9, "{f} Hz: IL = {} TL = {}", r.il, r.tl);
    }
    assert!(worst < 1e-9, "max |TL − closed form| = {worst:e} dB");
    let peak = 10.0 * (1.0 + 0.25 * (m - 1.0 / m).powi(2)).log10();
    assert!((peak - 13.1708).abs() < 1e-3);
    let f1 = gas.c / (4.0 * l);
    assert!((chamber.response(f1).unwrap().tl - peak).abs() < 1e-9, "TL at c/4L = {}", chamber.response(f1).unwrap().tl);
    let f2 = gas.c / (2.0 * l);
    assert!(chamber.response(f2).unwrap().tl < 1e-6, "TL at c/2L = {}", chamber.response(f2).unwrap().tl);
}

#[test]
fn small_mean_flow_leaves_the_chamber_tl_nearly_unchanged() {
    // M = 0 limit: continuity of the flow model (the junction conserves mass and stagnation enthalpy), and the
    // Myers energy flux through it
    let gas = Gas::air(293.15, 101325.0);
    let pipe = |d: f64, len: f64| Element::Pipe { sec: Section::Circle { d }, len, loss: Loss::None };
    let make = |mach: f64| Muffler { gas, mach_in: mach, elems: vec![pipe(0.04, 0.5), Element::Chamber { d_in: 0.04, d_c: 0.12, d_out: 0.04, len: 0.3, ext_in: 0.0, ext_out: 0.0, loss: Loss::None }, pipe(0.04, 0.5)], source: Source::Anechoic, end: EndKind::Anechoic };
    for f in [100.0, 286.0, 400.0, 700.0] {
        let tl0 = make(0.0).response(f).unwrap().tl;
        let tl_eps = make(1e-7).response(f).unwrap().tl;
        let tl_flow = make(0.1).response(f).unwrap().tl;
        assert!((tl_eps - tl0).abs() < 1e-5, "{f} Hz: M = 1e-7: {tl_eps} vs {tl0}");
        assert!((tl_flow - tl0).abs() < 0.05, "{f} Hz: M = 0.1 changes the TL by {} dB", (tl_flow - tl0).abs());
    }
    // a straight duct transmits everything whatever the mean flow
    for mach in [0.0, 0.1, 0.3] {
        let m = Muffler { gas, mach_in: mach, elems: vec![pipe(0.05, 1.3)], source: Source::Anechoic, end: EndKind::Anechoic };
        assert!(m.response(517.0).unwrap().tl.abs() < 1e-9, "M = {mach}: TL of a straight duct = {}", m.response(517.0).unwrap().tl);
    }
}

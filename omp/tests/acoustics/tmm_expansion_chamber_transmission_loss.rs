//! Transmission loss of a simple expansion chamber against the classical closed form (Munjal §4; Beranek & Vér
//! §14): an anechoic source and termination, inlet and outlet tubes of area S1 and a chamber of area S2 = m S1 and
//! length L give
//!     TL = 10·log10(1 + ¼ (m − 1/m)² sin²(kL)),     k = ω/c.
//! The transfer-matrix chain (duct, area jump, chamber duct, area jump, duct) must reproduce it to round-off at every
//! frequency: 40 mm tubes, 120 mm chamber of 0.3 m (m = 9), air at 20 °C. The maxima are 10·log10(1 + ¼(m − 1/m)²) =
//! 13.171 dB at kL = π/2 (f = c/(4L) = 286.0 Hz) and the zeros are at kL = π (f = c/(2L) = 572.0 Hz); with anechoic
//! source and termination the insertion loss equals the transmission loss, and the chamber is the same whether it is
//! a `Chamber` element or a duct between two area changes.

use num_complex::Complex64 as C;
use omp::acoustics1d::tmm::*;
use std::f64::consts::PI;

#[test]
fn expansion_chamber_tl_matches_closed_form() {
    let gas = Gas::air(293.15, 101325.0);
    let (d1, d2, l) = (0.04, 0.12, 0.3);
    let m = (d2 / d1) * (d2 / d1);
    let pipe = |d: f64, len: f64| Element::Pipe { sec: Section::Circle { d }, len, loss: Loss::None };
    let chamber = Muffler {
        gas,
        mach_in: 0.0,
        elems: vec![
            pipe(d1, 0.5),
            Element::Chamber { d_in: d1, d_c: d2, d_out: d1, len: l, ext_in: 0.0, ext_out: 0.0, loss: Loss::None },
            pipe(d1, 0.5),
        ],
        source: Source::Anechoic,
        end: EndKind::Anechoic,
    };
    // the same from separate ducts: the area jumps are implicit between ducts of different diameter
    let stepped = Muffler {
        gas,
        mach_in: 0.0,
        elems: vec![pipe(d1, 0.5), pipe(d2, l), pipe(d1, 0.5)],
        source: Source::Anechoic,
        end: EndKind::Anechoic,
    };
    let mut worst = 0.0f64;
    for i in 1..=300 {
        let f = 5.0 * i as f64 + 0.123;
        let k = 2.0 * PI * f / gas.c;
        let exact = 10.0 * (1.0 + 0.25 * (m - 1.0 / m).powi(2) * (k * l).sin().powi(2)).log10();
        let r = chamber.response(f).unwrap();
        worst = worst.max((r.tl - exact).abs());
        assert!(
            (stepped.response(f).unwrap().tl - exact).abs() < 1e-9,
            "{f} Hz: stepped ducts {} vs {exact}",
            stepped.response(f).unwrap().tl
        );
        assert!((r.il - r.tl).abs() < 1e-9, "{f} Hz: IL = {} TL = {}", r.il, r.tl);
    }
    assert!(worst < 1e-9, "max |TL − closed form| = {worst:e} dB");
    let peak = 10.0 * (1.0 + 0.25 * (m - 1.0 / m).powi(2)).log10();
    assert!((peak - 13.1708).abs() < 1e-3);
    let f1 = gas.c / (4.0 * l);
    assert!(
        (chamber.response(f1).unwrap().tl - peak).abs() < 1e-9,
        "TL at c/4L = {}",
        chamber.response(f1).unwrap().tl
    );
    let f2 = gas.c / (2.0 * l);
    assert!(chamber.response(f2).unwrap().tl < 1e-6, "TL at c/2L = {}", chamber.response(f2).unwrap().tl);
}

#[test]
fn mean_flow_convected_chamber_tl_and_pipe_phase_match_myers_theory() {
    // Isentropic Myers / Munjal mean-flow model: continuity of stagnation enthalpy (1 ± M) p± and
    // acoustic mass flux S/(ρc) [(1+M)p+ − (1−M)p−] across abrupt area changes preserves the zero-flow
    // junction scattering in the convected wave variables a± = (1 ± M) p±, while propagation through the
    // chamber shifts the effective wavenumber to k_c = k / (1 − M_c²) with M_c = M_in / m:
    //   TL(f, M_in) = 10·log10(1 + ¼ (m − 1/m)² sin²(k L / (1 − M_c²))).
    let gas = Gas::air(293.15, 101325.0);
    let make_pipe = |d: f64, len: f64| Element::Pipe { sec: Section::Circle { d }, len, loss: Loss::None };
    let make_chamber = |d1: f64, d2: f64, len: f64, mach: f64| Muffler {
        gas,
        mach_in: mach,
        elems: vec![
            make_pipe(d1, 0.5),
            Element::Chamber { d_in: d1, d_c: d2, d_out: d1, len, ext_in: 0.0, ext_out: 0.0, loss: Loss::None },
            make_pipe(d1, 0.5),
        ],
        source: Source::Anechoic,
        end: EndKind::Anechoic,
    };

    // 1. Exact signed Myers convected expansion-chamber TL (< 1e-9 dB) on both m = 9 and m = 2.25 chambers
    for (d1, d2, len, mach) in [(0.04f64, 0.12f64, 0.3f64, 0.1f64), (0.04, 0.12, 0.3, 0.25), (0.04, 0.06, 0.3, 0.35)] {
        let m = (d2 / d1).powi(2);
        let mc = mach / m;
        let m0 = make_chamber(d1, d2, len, 0.0);
        let mf = make_chamber(d1, d2, len, mach);
        let mut max_shift = 0.0f64;
        for f in [100.0, 286.0, 400.0, 572.0, 700.0] {
            let k = 2.0 * PI * f / gas.c;
            let kc = k / (1.0 - mc * mc);
            let tl_exact = 10.0 * (1.0 + 0.25 * (m - 1.0 / m).powi(2) * (kc * len).sin().powi(2)).log10();
            let tl0 = m0.response(f).unwrap().tl;
            let tl_flow = mf.response(f).unwrap().tl;
            assert!(
                (tl_flow - tl_exact).abs() < 1e-9,
                "m={m}, M={mach}, {f} Hz: got {tl_flow} dB vs exact {tl_exact} dB"
            );
            // signed shift relative to M = 0 must match theory
            let shift_got = tl_flow - tl0;
            let shift_exact = tl_exact - tl0;
            assert!(
                (shift_got - shift_exact).abs() < 1e-9,
                "m={m}, M={mach}, {f} Hz: signed shift {shift_got} vs {shift_exact} dB"
            );
            max_shift = max_shift.max(shift_got.abs());
        }
        // ignoring mach_in would produce zero shift and fail immediately
        assert!(max_shift > 1e-3, "m={m}, M={mach}: expected measurable convected TL shift, got {max_shift} dB");
    }

    // 2. Directly verify convected phase exp(-j k M L / (1 - M^2)) and k_c = k / (1 - M^2) in pipe()
    let d = 0.05;
    let s = PI * d * d / 4.0;
    let len = 1.3;
    let f = 517.0;
    let w = 2.0 * PI * f;
    let k = w / gas.c;
    let z = gas.rho * gas.c / s;
    let wv = wave(&gas, &Section::Circle { d }, Loss::None, w);
    let t0 = pipe(&wv, s, len, 0.0);
    for mach in [0.1, 0.3] {
        let b = 1.0 - mach * mach;
        let kc_l = k * len / b;
        let ph = C::from_polar(1.0, -k * mach * len / b);
        let j = C::new(0.0, 1.0);
        let expect = [ph * kc_l.cos(), ph * j * z * kc_l.sin(), ph * j * kc_l.sin() / z, ph * kc_l.cos()];
        let got = pipe(&wv, s, len, mach);
        for idx in 0..4 {
            assert!(
                (got[idx] - expect[idx]).norm() <= 1e-12 * expect[idx].norm().max(1.0),
                "M={mach} entry {idx}: {:?} vs {:?}",
                got[idx],
                expect[idx]
            );
        }
        // convected phase and wavenumber shift clearly separate T(M) from T(0)
        assert!(
            (got[0] - t0[0]).norm() > 0.1,
            "M={mach}: pipe() entry A too close to M=0 ({:?} vs {:?})",
            got[0],
            t0[0]
        );
    }

    // 3. A straight duct with matched terminations transmits everything at any subsonic Mach number
    for mach in [0.0, 0.1, 0.3] {
        let m = Muffler {
            gas,
            mach_in: mach,
            elems: vec![make_pipe(0.05, 1.3)],
            source: Source::Anechoic,
            end: EndKind::Anechoic,
        };
        assert!(
            m.response(517.0).unwrap().tl.abs() < 1e-9,
            "M = {mach}: TL of a straight duct = {}",
            m.response(517.0).unwrap().tl
        );
    }
}

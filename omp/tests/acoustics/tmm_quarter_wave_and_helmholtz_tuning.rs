//! Tuning of the side-branch silencers of the 1D duct acoustics against their closed-form resonances (air, 20 °C,
//! c = 343.24 m/s, anechoic ends, 50 mm duct):
//! * closed side tube (quarter-wave resonator): the branch admittance Y = j tan(kL) S/(ρc) is infinite at
//!   kL = π/2, so the transmission loss peaks at f = c/(4 L_eff), L_eff = L + ε a; the third harmonic is at 3 c/(4 L_eff);
//! * Helmholtz resonator: f0 = c/(2π) sqrt(S_n/(V l_eff)), l_eff = l + ε a; the TL maximum on a 0.05 Hz grid lies within
//!   0.1 % of it (the viscous neck resistance only limits the peak height; the resonance of Y = 1/Z is exact);
//! * extended inlet tube: the annulus of length L_e around it is a closed quarter-wave branch at the tube end, so
//!   the chamber has a transmission-loss peak (> 80 dB when lossless) at c/(4 L_e);
//! * the peak of the Helmholtz TL with the viscous resistance is lower than without it.

use crate::common::{assert_abs_below, assert_rel_below};
use omp::acoustics1d::tmm::*;

const D_DUCT: f64 = 0.05;

fn gas() -> Gas {
    Gas::air(293.15, 101325.0)
}

fn duct(len: f64) -> Element {
    Element::Pipe { sec: Section::Circle { d: D_DUCT }, len, loss: Loss::None }
}

/// Frequency of the largest TL between `f0` and `f1` on a grid of step `df`, and that TL.
fn tl_peak(m: &Muffler, f0: f64, f1: f64, df: f64) -> (f64, f64) {
    let n = ((f1 - f0) / df).round() as usize;
    (0..=n)
        .map(|i| f0 + df * i as f64)
        .map(|f| (f, m.response(f).unwrap().tl))
        .fold((0.0, f64::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a })
}

#[test]
fn quarter_wave_tube_peaks_at_c_over_4l() {
    let g = gas();
    for (len, ec) in [(0.25, 0.0), (0.12, 0.0), (0.25, 0.6)] {
        let d = 0.02;
        let m = Muffler {
            gas: g,
            mach_in: 0.0,
            elems: vec![duct(0.2), Element::Stub { d, len, end_corr: ec, open: false, loss: Loss::None }, duct(0.2)],
            source: Source::Anechoic,
            end: EndKind::Anechoic,
        };
        let l_eff = len + ec * d / 2.0;
        let f_q = g.c / (4.0 * l_eff);
        let (f, tl) = tl_peak(&m, 0.8 * f_q, 1.2 * f_q, 0.05);
        assert_rel_below(f, f_q, 1e-3, &format!("L = {len}, ε = {ec}: peak frequency vs c/(4 L_eff)"));
        assert!(tl > 35.0, "L = {len}: peak TL {tl} dB");
        // third harmonic of the closed tube
        let f3 = 3.0 * f_q;
        let (fp, _) = tl_peak(&m, 0.95 * f3, 1.05 * f3, 0.05);
        assert_rel_below(fp, f3, 2e-3, "third harmonic peak frequency");
    }
}

#[test]
fn helmholtz_resonator_peaks_at_its_resonance_frequency() {
    let g = gas();
    for (nd, nl, v) in [(0.02, 0.03, 1.0e-3), (0.015, 0.02, 2.5e-3), (0.03, 0.01, 0.5e-3)] {
        let f0 = helmholtz_f0(&g, nd, nl, v, 1.7);
        let make = |visc: bool| Muffler {
            gas: g,
            mach_in: 0.0,
            elems: vec![
                duct(0.2),
                Element::Helmholtz { neck_d: nd, neck_len: nl, volume: v, end_corr: 1.7, visc },
                duct(0.2),
            ],
            source: Source::Anechoic,
            end: EndKind::Anechoic,
        };
        let (f, tl) = tl_peak(&make(true), 0.7 * f0, 1.3 * f0, 0.05);
        assert_rel_below(f, f0, 1e-3, &format!("neck {nd}×{nl}, V = {v}: peak frequency vs Helmholtz f0"));
        let (_, tl_lossless) = tl_peak(&make(false), 0.7 * f0, 1.3 * f0, 0.05);
        assert!(tl > 15.0, "peak TL {tl} dB");
        assert!(tl_lossless > tl, "viscous resistance lowers the peak: {tl_lossless} dB lossless vs {tl} dB");
    }
    // closed form of f0
    let g = gas();
    let (sn, v, leff) = (std::f64::consts::PI * 0.01f64.powi(2), 1.0e-3, 0.03 + 1.7 * 0.01);
    let f0 = g.c / (2.0 * std::f64::consts::PI) * (sn / (v * leff)).sqrt();
    assert_abs_below(
        helmholtz_f0(&g, 0.02, 0.03, 1.0e-3, 1.7),
        f0,
        1e-9,
        "helmholtz_f0(&g, 0.02, 0.03, 1.0e-3, 1.7) vs f0",
    );
    assert_abs_below(f0, 141.2, 0.1, "f0");
}

#[test]
fn extended_inlet_tube_gives_a_quarter_wave_peak_at_c_over_4_le() {
    let g = gas();
    let le = 0.1;
    let m = Muffler {
        gas: g,
        mach_in: 0.0,
        elems: vec![Element::Chamber {
            d_in: 0.05,
            d_c: 0.2,
            d_out: 0.05,
            len: 0.4,
            ext_in: le,
            ext_out: 0.0,
            loss: Loss::None,
        }],
        source: Source::Anechoic,
        end: EndKind::Anechoic,
    };
    let f_q = g.c / (4.0 * le);
    let at = |f: f64| m.response(f).unwrap().tl;
    assert!(at(f_q) > 80.0, "TL at c/(4 Le) = {f_q} Hz: {} dB", at(f_q));
    // narrow peak: well away from it the TL is moderate
    assert!(at(0.8 * f_q) < 30.0 && at(1.2 * f_q) < 30.0, "{} {}", at(0.8 * f_q), at(1.2 * f_q));
    // no extension: the plain chamber has no such peak
    let plain = Muffler {
        elems: vec![Element::Chamber {
            d_in: 0.05,
            d_c: 0.2,
            d_out: 0.05,
            len: 0.4,
            ext_in: 0.0,
            ext_out: 0.0,
            loss: Loss::None,
        }],
        ..m.clone()
    };
    assert!(plain.response(f_q).unwrap().tl < 20.0);
}

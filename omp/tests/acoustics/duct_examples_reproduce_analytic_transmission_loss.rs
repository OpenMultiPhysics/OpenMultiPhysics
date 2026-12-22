//! End-to-end runs of the duct acoustics examples (model -> chain -> transfer matrices -> curves) against the closed
//! forms they state.
//!   * Expansion chamber (m = 9, L = 0.3 m): TL = 10 log10(1 + ¼(m − 1/m)² sin²(kL)) at all 297 frequencies to 1e-6 dB,
//!     peak 13.17 dB, zero TL at c/(2L) = 572 Hz; insertion loss equals transmission loss (anechoic ends).
//!   * Side branches: the Helmholtz resonator peak (>= 25 dB) is within 2 Hz of f0 = c/(2π)·sqrt(S_n/(V l_eff)) = 141.2 Hz and
//!     the quarter-wave tube peak (>= 30 dB) within 2 Hz of c/(4L) = 343.2 Hz.
//!   * Silencers: both chains passive (TL >= 0). The extended inlet / outlet tubes (0.1 m into the chamber) leave closed
//!     annular quarter-wave branches of length 0.1 m around them, a short circuit of the duct at f = c/(4 x 0.1 m) =
//!     858.1 Hz, so the lossless chain A has its unbounded peak there (within 2 Hz, TL >= 60 dB on the 1 Hz grid, which
//!     samples at 0.1 Hz from the singularity).
//!   * Plate (1,1) of the radiation example: at the lowest frequency (50 Hz, k L = 0.31) it radiates as a monopole of
//!     volume velocity Q = 4 Lx Ly v0 / pi^2, W = w^2 rho Q^2 / (4 pi c) (rho = 1.204 kg/m3, c = 343.2 m/s), to 0.5 %
//!     (the Rayleigh-integral test of the same plate gives 0.14 % at 50 Hz, plus 0.1 % from the air constants).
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
    let c = Gas::air(293.15, 101325.0).c;
    let (fq, tq) = peak_in(a, 800.0, 900.0);
    // The depth of the notch of a lossless short circuit is set by how close the grid point lies to the exact
    // resonance (104.7 dB observed at 0.09 Hz from it), so there is no reference for it: only a floor of 60 dB.
    measure("extended_chamber_peak_db", tq, f64::NAN);
    // observed 858.0 Hz against 858.09 Hz: the grid point nearest the resonance, 2 Hz is the grid-scale bound
    measure("extended_chamber_peak_hz", fq, c / (4.0 * 0.1));
    assert!(
        (fq - c / (4.0 * 0.1)).abs() < 2.0 && tq >= 60.0,
        "extended chamber peak {tq} dB at {fq} Hz, expected the annulus quarter-wave short circuit near {} Hz",
        c / 0.4
    );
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
    let (rho, c, q) = (1.204, 343.2, 4.0 * 0.3 * 0.2 / (PI * PI));
    let om = 2.0 * PI * w.freq[0];
    let mono = om * om * rho * q * q / (4.0 * PI * c);
    // observed +0.14 % (the radiation of a 0.3 x 0.2 m plate in the example against the point source: the finite size
    // and the discretisation), so a 0.3 % bound
    measure("plate_power_over_monopole_50hz", w.data[0], mono);
    assert!(
        (w.data[0] / mono - 1.0).abs() < 0.003,
        "plate (1,1) power at {} Hz: {} W vs monopole {mono} W",
        w.freq[0],
        w.data[0]
    );
}

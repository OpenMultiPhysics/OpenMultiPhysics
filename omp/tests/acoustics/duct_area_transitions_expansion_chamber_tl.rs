//! Duct Transition components (`duct_transition`) of the example `ac1d_area_change_chamber_source_impedances`: a 40 mm duct expands abruptly
//! into an 80 mm, 0.4 m chamber and contracts again (two zero-length transitions with continuity of plane-wave pressure and volume flow).
//! This is a single expansion chamber of area ratio m = S2/S1 = 4 whose transmission loss is (Munjal, Acoustics of Ducts and Mufflers, 1987, eq. 4.6)
//!     TL = 10 log10(1 + ¼ (m − 1/m)² sin²(kL)),   L = 0.4 m,   maxima 10 log10(1 + ¼ (3.75)²) = 6.547 dB at kL = (2n − 1)π/2.
//! The transmission loss is a property of the muffler and does not depend on the source, so it must be the same in all four cases (anechoic,
//! constant pressure, constant velocity, impedance source); with the matched source and the anechoic outlet the insertion loss equals it.
//! The sweep has 781 lines from 20 to 800 Hz; the speed of sound is that of air at 293.15 K and 101 325 Pa. Tolerance 1e-5 dB against the closed
//! form (the matrices are exact for plane waves, only roundoff remains), 1e-6 dB between the cases.

use crate::common::*;
use omp::acoustics1d::tmm::Gas;
use std::f64::consts::PI;

fn curve<'a>(r: &'a CaseResult, name: &str) -> &'a omp::run::Curve {
    r.curves.iter().find(|c| c.name == name).unwrap_or_else(|| {
        panic!("no curve '{name}': {:?}", r.curves.iter().map(|c| (&c.comp, &c.name)).collect::<Vec<_>>())
    })
}

#[test]
fn area_transitions_give_the_expansion_chamber_transmission_loss_in_every_case() {
    let p = demo_id("ac1d_area_change_chamber_source_impedances");
    assert_eq!(p.cases.cases.len(), 4, "four source cases");
    assert!(p.components.iter().filter(|c| c.kind == "duct_transition").count() == 2, "two transitions");
    let gas = Gas::air(293.15, 101325.0);
    let (m, l) = (4.0f64, 0.4);
    let mut first: Option<Vec<f64>> = None;
    for case in 0..4 {
        let r = run(&p, case);
        let tl = curve(&r, "transmission loss");
        assert_eq!(tl.x.len(), 781, "case {case}: 781 sweep lines");
        let mut peak = f64::MIN;
        for (f, y) in tl.x.iter().zip(&tl.y) {
            let k = 2.0 * PI * f / gas.c;
            let exact = 10.0 * (1.0 + 0.25 * (m - 1.0 / m).powi(2) * (k * l).sin().powi(2)).log10();
            assert!((y - exact).abs() < 1e-5, "case {case}, {f} Hz: TL {y} vs {exact}");
            peak = peak.max(*y);
        }
        assert!((peak - 6.547).abs() < 0.01, "case {case}: peak TL {peak} dB");
        match &first {
            None => first = Some(tl.y.clone()),
            Some(a) => {
                assert!(a.iter().zip(&tl.y).all(|(x, y)| (x - y).abs() < 1e-6), "case {case}: TL depends on the source")
            }
        }
        if case == 0 {
            let il = curve(&r, "insertion loss");
            assert!(tl.y.iter().zip(&il.y).all(|(a, b)| (a - b).abs() < 1e-6), "matched source: IL = TL");
        }
    }
}

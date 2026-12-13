//! Mean stress corrections for sigma_a = 100 MPa, sigma_m = 200 MPa, S_u = 500 MPa, S_y = 400 MPa,
//! sigma_f' = 900 MPa (fully reversed equivalent amplitude):
//! Goodman 100/(1 - 200/500) = 166.667, Gerber 100/(1 - 0.4^2) = 119.048, Soderberg 100/(1 - 200/400) = 200,
//! Morrow 100/(1 - 200/900) = 128.571, Walker (gamma = 0.5) sqrt(300 * 100) = 173.205. A compressive mean
//! stress gets no credit (Goodman, Gerber), a mean at S_u fails at the first cycle, and the life follows
//! the Basquin law of the equivalent amplitude.

use crate::common::*;
use omp::life::sn::*;

fn curve(rule: MeanStress) -> SnCurve {
    let mut c = SnCurve::basquin(900e6, -0.09);
    c.su = 500e6;
    c.sy = 400e6;
    c.mean = rule;
    c
}

#[test]
fn equivalent_amplitudes() {
    let (sa, sm) = (100e6, 200e6);
    let cases = [
        (MeanStress::None, 100e6),
        (MeanStress::Goodman, 166.66666666666669e6),
        (MeanStress::Gerber, 119.04761904761905e6),
        (MeanStress::Soderberg, 200e6),
        (MeanStress::Morrow, 128.57142857142856e6),
        (MeanStress::Walker(0.5), 173.20508075688775e6),
    ];
    for (rule, expect) in cases {
        let got = curve(rule).equivalent_amplitude(sa, sm);
        assert!(rel(got, expect) < 1e-12, "{rule:?}: {got} vs {expect}");
    }
    // ordering: Gerber < Goodman < Soderberg for a tensile mean stress
    let g = |r| curve(r).equivalent_amplitude(sa, sm);
    assert!(g(MeanStress::Gerber) < g(MeanStress::Goodman) && g(MeanStress::Goodman) < g(MeanStress::Soderberg));
}

#[test]
fn compressive_and_limit_mean_stress() {
    let (g, ge) = (curve(MeanStress::Goodman), curve(MeanStress::Gerber));
    assert_eq!(g.equivalent_amplitude(100e6, -150e6), 100e6);
    assert_eq!(ge.equivalent_amplitude(100e6, -150e6), 100e6);
    assert!(g.equivalent_amplitude(100e6, 500e6).is_infinite());
    assert!((g.life(100e6, 600e6) - 0.5).abs() < 1e-12);
    // the Walker form with a negative maximum stress does no damage
    assert_eq!(curve(MeanStress::Walker(0.5)).equivalent_amplitude(100e6, -300e6), 0.0);
}

#[test]
fn life_follows_the_equivalent_amplitude() {
    let c = curve(MeanStress::Goodman);
    let n = c.life(100e6, 200e6);
    assert!(rel(n, 0.5 * (166.66666666666669e6_f64 / 900e6).powf(-1.0 / 0.09)) < 1e-9);
    // Marin derating divides the equivalent amplitude
    let mut d = curve(MeanStress::Goodman);
    d.k_marin = 0.8;
    assert!(rel(d.equivalent_amplitude(100e6, 200e6), 166.66666666666669e6 / 0.8) < 1e-12);
}

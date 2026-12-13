//! Rolling bearing life (basic rating life, Weibull reliability factor). L10 = (C/P)^p million revolutions with p = 3 (ball) or 10/3 (roller):
//! C = 30 kN, P = 10 kN gives 27 Mrev = 450 h at 1000 rpm (ball) and 3^(10/3) = 38.9407 Mrev (roller).
//! Varying load with equal time at 8 kN and 12 kN at constant speed: P_m = ((8^3 + 12^3) / 2)^(1/3) = 10.38499 kN.
//! The reliability factor a1 follows the two-parameter Weibull law; the arithmetic of each value is shown at the test.

use crate::common::*;
use omp::life::bearing::*;

#[test]
fn basic_rating_life_ball_and_roller() {
    assert!(rel(l10_mrev(30000.0, 10000.0, BearingKind::Ball), 27.0) < 1e-12);
    assert!(rel(mrev_to_hours(27.0, 1000.0), 450.0) < 1e-12);
    assert!(rel(l10_mrev(30000.0, 10000.0, BearingKind::Roller), 38.940738398300034) < 1e-12);
    // double the load: life / 8 (ball)
    assert!(rel(l10_mrev(30000.0, 20000.0, BearingKind::Ball), 27.0 / 8.0) < 1e-12);
    assert!(rel(equivalent_load(1000.0, -500.0, 0.56, 1.6), 0.56 * 1000.0 + 1.6 * 500.0) < 1e-12);
}

#[test]
fn varying_load_equivalent_load_and_mean_speed() {
    let t: Vec<f64> = (0..=200).map(|i| 0.01 * i as f64).collect();
    let load: Vec<f64> = t.iter().map(|&t| if t < 1.0 { 8000.0 } else { 12000.0 }).collect();
    let rpm = vec![1500.0; t.len()];
    let (pm, nm, revs, cum) = varying_load(&t, &load, &rpm, BearingKind::Ball);
    // the step between two samples is a trapezoid: a few 1e-3 of error at most
    assert!(rel(pm, 10384.988203702203) < 5e-3, "{pm}");
    assert!(rel(nm, 1500.0) < 1e-12);
    assert!(rel(revs, 1500.0 * 2.0 / 60.0) < 1e-12);
    assert!(cum.windows(2).all(|w| w[1] >= w[0]));
    // the sign of the load does not matter
    let neg: Vec<f64> = load.iter().map(|l| -l).collect();
    assert!(rel(varying_load(&t, &neg, &rpm, BearingKind::Ball).0, pm) < 1e-12);
    // constant load: P_m is the load
    let (p1, _, _, _) = varying_load(&t, &vec![5000.0; t.len()], &rpm, BearingKind::Roller);
    assert!(rel(p1, 5000.0) < 1e-12);
}

#[test]
fn reliability_factors() {
    // Weibull reliability factor a1 = [ln(1/R) / ln(1/0.9)]^(1/e), ln(1/0.9) = 0.1053605, default slope e = 1.5:
    // R = 95 %: ln(1/0.95) = 0.0512933, ratio 0.486836, ^(2/3) = 0.618854; R = 99 %: 0.0100503 / 0.1053605 = 0.095394, ^(2/3) = 0.208770;
    // R = 97.5 %: 0.0253178 / 0.1053605 = 0.240296, ^(2/3) = 0.386514; R = 50 %: 0.693147 / 0.1053605 = 6.57881, ^(2/3) = 3.51101
    assert!((a1_reliability(90.0) - 1.0).abs() < 1e-12);
    assert!((a1_reliability(95.0) - 0.618854381995179).abs() < 1e-9);
    assert!((a1_reliability(99.0) - 0.20877017644159113).abs() < 1e-9);
    assert!((a1_reliability(97.5) - 0.3865142198002).abs() < 1e-9);
    assert!((a1_reliability(50.0) - 3.5110071646740746).abs() < 1e-9);
    // slope e = 1: a1 = ln(1/R) / ln(1/0.9) = 0.486836 at 95 %; e = 2: sqrt(0.095394) = 0.308853 at 99 %
    assert!((a1_weibull(95.0, 1.0) - 0.4868360226532389).abs() < 1e-9);
    assert!((a1_weibull(99.0, 2.0) - 0.3088526583167968).abs() < 1e-9);
}

//! Palmgren-Miner damage with a Basquin S-N curve sigma_a = 900 MPa (2N)^-0.09 (no endurance limit):
//! N(280 MPa) = 0.5 (280/900)^(-1/0.09) = 215398.157, N(300 MPa) = 100073.083, N(200 MPa) = 9054966.0.
//! * Constant-amplitude sine of 20 periods: D = 19.5 / N (19.5 cycles of range 560 MPa plus two half cycles of
//!   range 280 MPa, 2.3e-5 relative).
//! * Block loading: 1000 cycles at 300 MPa and 5000 cycles at 200 MPa: D = 1000/100073.083 + 5000/9054966.0 = 0.0105449.
//! * Endurance limit S_e = 250 MPa: cycles below are ignored (D = 0), continued with the Haibach slope 2k-1
//!   (k = 1/0.09): N(200 MPa) = N(250 MPa) (200/250)^-(2k-1) = 8.64479568e7, or by the elementary rule on the
//!   Basquin line (9.054966e6).

use crate::common::*;
use omp::life::rainflow::{Cycle, rainflow};
use omp::life::sn::{BelowLimit, SnCurve};

fn curve() -> SnCurve {
    SnCurve::basquin(900e6, -0.09)
}

#[test]
fn constant_amplitude_sine_damage_is_n_over_cycles_to_failure() {
    let c = curve();
    assert!(rel(c.cycles_to_failure(280e6), 215398.1570724514) < 1e-9);
    let x: Vec<f64> = (0..=400).map(|i| 280e6 * (2.0 * std::f64::consts::PI * i as f64 / 20.0).sin()).collect();
    let cyc = rainflow(&x, 0.0);
    let d = c.miner(&cyc);
    let expect = 19.5 / 215398.1570724514;
    assert!(rel(d, expect) < 1e-4, "D = {d}, 19.5/N = {expect}");
    // pure full cycles: D = n / N exactly
    let full = [Cycle { range: 560e6, mean: 0.0, count: 20.0, end: 0 }];
    assert!(rel(c.miner(&full), 20.0 / 215398.1570724514) < 1e-9);
}

#[test]
fn block_loading_miner_sum() {
    let c = curve();
    assert!(rel(c.cycles_to_failure(300e6), 100073.08288186052) < 1e-9);
    assert!(rel(c.cycles_to_failure(200e6), 9054966.002453644) < 1e-9);
    let blocks = [
        Cycle { range: 600e6, mean: 0.0, count: 1000.0, end: 0 },
        Cycle { range: 400e6, mean: 0.0, count: 5000.0, end: 1 },
    ];
    let d = c.miner(&blocks);
    assert!(rel(d, 0.010544880237632087) < 1e-9, "D = {d}");
}

#[test]
fn endurance_limit_variants() {
    let mut c = curve();
    c.se = 250e6;
    let low = [Cycle { range: 400e6, mean: 0.0, count: 1.0, end: 0 }];
    c.below = BelowLimit::Ignore;
    assert_eq!(c.miner(&low), 0.0);
    assert!(c.cycles_to_failure(200e6).is_infinite());
    c.below = BelowLimit::Haibach;
    assert!(rel(c.cycles_to_failure(200e6), 86447956.83928216) < 1e-9);
    assert!(rel(c.miner(&low), 1.0 / 86447956.83928216) < 1e-9);
    c.below = BelowLimit::Elementary;
    assert!(rel(c.cycles_to_failure(200e6), 9054966.002453644) < 1e-9);
    // above the limit the three agree: Basquin
    assert!(rel(c.cycles_to_failure(300e6), 100073.08288186052) < 1e-9);
    // a stress at the Basquin intercept fails at once: N = 1/2
    assert!((c.cycles_to_failure(900e6) - 0.5).abs() < 1e-12);
    assert!((c.cycles_to_failure(2000e6) - 0.5).abs() < 1e-12);
}

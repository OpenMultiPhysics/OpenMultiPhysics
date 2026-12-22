//! AHRI 540 ten-coefficient compressor map: X = C1 + C2·Ts + C3·Td + C4·Ts² + C5·Ts·Td + C6·Td² + C7·Ts³ + C8·Td·Ts² +
//! C9·Ts·Td² + C10·Td³ (Ts, Td: saturated suction and discharge dew-point temperatures).
//!
//! * the polynomial against an independent hand expansion with a set of coefficients chosen so that each term of the
//!   expansion is distinct (1e-12 relative);
//! * the shipped default (synthetic R-134a, 10 cm³ at 3000 rpm) at the two points quoted in the component help:
//!   ṁ(0 °C, 45 °C) = 5.677 g/s and 301.7 W; ṁ(-10 °C, 50 °C) = 3.586 g/s and 257.8 W (0.01 % rounding);
//! * the imperial set (T in °F, flow in lb/h): the map evaluated at SI temperatures equals the polynomial at the °F values
//!   times 0.45359237/3600 kg/s per lb/h;
//! * the capacity scale multiplies both polynomials and negative polynomial values are cut to zero;
//! * the coefficient text parser: ten numbers separated by commas / spaces, an error otherwise.

use omp::refrig::ahri::{DEFAULT_MDOT, DEFAULT_POWER, Map, NC, parse_coeffs, poly};

fn hand(c: &[f64; NC], s: f64, d: f64) -> f64 {
    c[0] + c[1] * s
        + c[2] * d
        + c[3] * s.powi(2)
        + c[4] * s * d
        + c[5] * d.powi(2)
        + c[6] * s.powi(3)
        + c[7] * d * s.powi(2)
        + c[8] * s * d.powi(2)
        + c[9] * d.powi(3)
}

#[test]
fn polynomial_and_map_units() {
    let c = [1.0, 2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0, 23.0];
    for (s, d) in [(0.0, 0.0), (1.0, 1.0), (-10.0, 50.0), (7.5, 42.0)] {
        let (a, b) = (poly(&c, s, d), hand(&c, s, d));
        assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "poly({s}, {d}) = {a} vs {b}");
    }
    // the defaults at the quoted points: regression pins of the shipped synthetic default map (no independent
    // reference exists for it; the polynomial evaluation itself is checked against `hand` above)
    for (s, d, m, p) in [(0.0, 45.0, 5.677e-3, 301.7), (-10.0, 50.0, 3.586e-3, 257.8)] {
        let (a, b) = (poly(&DEFAULT_MDOT, s, d), poly(&DEFAULT_POWER, s, d));
        assert!(
            (a - m).abs() < 2e-4 * m && (b - p).abs() < 2e-4 * p,
            "defaults at ({s}, {d}): {a} kg/s and {b} W vs {m} kg/s and {p} W"
        );
    }
    // imperial units and scale
    let imp = Map {
        mdot: c,
        power: c,
        imperial: true,
        n_rated: 3000.0,
        superheat: 11.1,
        correct: false,
        f_corr: 0.75,
        scale: 1.0,
    };
    let (ts, td) = (273.15 + 5.0, 273.15 + 45.0);
    let (m, p) = imp.rated(ts, td);
    let (fs, fd) = (5.0 * 1.8 + 32.0, 45.0 * 1.8 + 32.0);
    let x = hand(&c, fs, fd);
    assert!(
        (m - x * 0.45359237 / 3600.0).abs() < 1e-12 * x && (p - x).abs() < 1e-9 * x,
        "imperial: {m} kg/s and {p} W vs {} kg/s and {x} W",
        x * 0.45359237 / 3600.0
    );
    let si = Map { imperial: false, scale: 2.5, ..imp.clone() };
    let (m2, p2) = si.rated(ts, td);
    let y = hand(&c, 5.0, 45.0);
    assert!(
        (m2 - 2.5 * y).abs() < 1e-9 * y && (p2 - 2.5 * y).abs() < 1e-9 * y,
        "scale 2.5 at SI: {m2} / {p2} vs {}",
        2.5 * y
    );
    // a negative polynomial value is cut to zero
    let neg = Map { mdot: [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], ..si.clone() };
    assert_eq!(neg.rated(ts, td).0, 0.0);
    // parser
    let v = parse_coeffs("1, 2; 3 4,5,6,7,8,9,10").expect("ten numbers");
    assert_eq!(v, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]);
    assert!(parse_coeffs("1, 2, 3").is_err() && parse_coeffs("1,2,3,4,5,6,7,8,9,x").is_err());
}

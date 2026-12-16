//! Bessel and Struve functions behind the closed forms of the baffled piston. Reference values (Abramowitz & Stegun
//! tables 9.1 and 12.1): J1(1) = 0.4400505857, J1(5) = −0.3275791376, J1(20) = 0.0668331242, H1(1) = 0.1984573362,
//! H1(2) = 0.6467637283. The piston radiation impedance (R1, X1)(x) = (1 − 2J1(x)/x, 2H1(x)/x) at x = 2ka = 2 is
//! (0.4232751922, 0.6467637283); R1 → 1 and X1 → 4/(πx)·(1 + O(1/√x)) for large x; the Struve function must be
//! continuous across the switch between the power series and the integral representation (x = 4), and the
//! small-argument limits are R1 ≈ x²/8 and X1 ≈ 4x/(3π).

use omp::acoustics1d::special::*;
use std::f64::consts::PI;

#[test]
fn bessel_struve_and_piston_impedance_match_tables() {
    for (x, exact) in [(1.0, 0.4400505857449335), (5.0, -0.3275791375914652), (20.0, 0.0668331241758498)] {
        assert!((j1(x) - exact).abs() < 1e-9, "J1({x}) = {} vs {exact}", j1(x));
    }
    for (x, exact) in [(1.0, 0.1984573362019444), (2.0, 0.6467637282835622)] {
        assert!((struve_h1(x) - exact).abs() < 1e-8, "H1({x}) = {} vs {exact}", struve_h1(x));
    }
    let (r, x) = piston_impedance(2.0);
    assert!((r - 0.4232751922431264).abs() < 1e-9 && (x - 0.6467637282835622).abs() < 1e-8, "({r}, {x})");
    // continuity across the switch of the representation
    assert!(
        (struve_h1(3.999) - struve_h1(4.001)).abs() < 1e-3,
        "H1 jumps at 4: {} vs {}",
        struve_h1(3.999),
        struve_h1(4.001)
    );
    // small argument
    let (r, x) = piston_impedance(0.05);
    assert!(
        (r / (0.05f64.powi(2) / 8.0) - 1.0).abs() < 2e-3 && (x / (4.0 * 0.05 / (3.0 * PI)) - 1.0).abs() < 2e-3,
        "({r}, {x})"
    );
    // large argument: |2 J1(200) / 200| ~ 5.4e-4
    let (r, x) = piston_impedance(200.0);
    assert!((r - 1.0).abs() < 2e-3, "R1(200) = {r}");
    assert!((x / (4.0 / (PI * 200.0)) - 1.0).abs() < 0.1, "X1(200) = {x}");
}

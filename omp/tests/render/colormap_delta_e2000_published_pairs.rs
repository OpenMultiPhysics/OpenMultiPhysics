//! The CIEDE2000 color difference used by the colormap-fidelity check (`pt_check::delta_e2000`; the check requires data-faithful colors
//! within DE00 < 2 of the colormap) against reference values.
//!
//! Reference: an independent implementation of the formula of Sharma, Wu and Dalal (2005, Color Res. Appl. 30:21) that
//! reproduces four of their published test pairs to 5e-4: 2.0425, 2.8615, 4.3065 and 27.1492 (computed 2.04246, 2.86151,
//! 4.30648 and 27.14923). With sRGB (D65, IEC 61966-2-1 matrix, white point 0.95047, 1.0, 1.08883)
//! converted to L*a*b* (red = 53.2408, 80.0925, 67.2032) the same implementation gives:
//! black / white 100.0000 (neutral axis: DE00 = delta L* / S_L with S_L = 1 at L* = 50), gray 128 / 129 = 0.37785,
//! red / green 86.6082, red / (250, 5, 5) 1.05328, (50, 100, 200) / (60, 100, 200) 1.22097.
//! Tolerance 2e-3 absolute: the code linearizes in `f32` (round-off 1e-7), which moves DE00 by < 1e-4; the remainder is margin.
//! Identical colors give 0 and the difference is symmetric to 1e-9.

use omp::render::pt_check::delta_e2000;

#[test]
fn delta_e2000_matches_independent_reference() {
    let cases: [([u8; 3], [u8; 3], f64); 5] = [
        ([0, 0, 0], [255, 255, 255], 100.000_004),
        ([128, 128, 128], [129, 129, 129], 0.377_849),
        ([255, 0, 0], [0, 255, 0], 86.608_237),
        ([255, 0, 0], [250, 5, 5], 1.053_277),
        ([50, 100, 200], [60, 100, 200], 1.220_965),
    ];
    for (a, b, want) in cases {
        let got = delta_e2000(a, b);
        assert!((got - want).abs() < 2e-3, "DE00 of {a:?} and {b:?} = {got} vs {want}");
        assert!((got - delta_e2000(b, a)).abs() < 1e-9, "DE00 of {a:?} and {b:?} is not symmetric");
    }
    for c in [[0, 0, 0], [12, 200, 90], [255, 255, 255]] {
        assert!(delta_e2000(c, c).abs() < 1e-12, "DE00 of identical colors {c:?}");
    }
}

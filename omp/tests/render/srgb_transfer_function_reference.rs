//! sRGB transfer function (IEC 61966-2-1) of the renderer's color pipeline. Reference: the standard's piecewise definition,
//! `linear = c / 12.92` for `c <= 0.04045`, else `((c + 0.055) / 1.055)^2.4`, evaluated in `f64`:
//! 0.5 -> 0.21404114, 128/255 -> 0.21586050, 200/255 -> 0.57758044, 0.25 -> 0.05087609, the knee 0.04045 -> 0.00313080, and
//! 0 and 1 map to themselves. The functions work in `f32` (unit round-off 6e-8, `powf` a few ulp), so the values agree to 1e-6
//! relative. The inverse reproduces every 8-bit code through the round trip, and the transfer function is monotonic.

use omp::render::pt_scene::{linear_to_srgb, rgb8_to_linear, srgb_to_linear};

#[test]
fn srgb_transfer_matches_the_standard() {
    let table: [(f32, f64); 8] = [
        (0.0, 0.0),
        (0.04045, 0.003_130_804_953_560_36),
        (0.25, 0.050_876_088_171_550_79),
        (0.5, 0.214_041_140_482_232_55),
        (128.0 / 255.0, 0.215_860_500_113_899_26),
        (200.0 / 255.0, 0.577_580_440_429_650_6),
        (0.9, 0.787_412_289_395_617_4),
        (1.0, 1.0),
    ];
    for (c, want) in table {
        let got = srgb_to_linear(c) as f64;
        let err = if want == 0.0 { got.abs() } else { ((got - want) / want).abs() };
        assert!(err < 1e-6, "srgb_to_linear({c}) = {got} vs {want}");
    }
    let lin = rgb8_to_linear([255, 128, 0]);
    assert!(
        (lin[0] - 1.0).abs() < 1e-6 && (lin[1] as f64 - 0.215_860_500_113_899_26).abs() < 1e-6 && lin[2] == 0.0,
        "rgb8_to_linear {lin:?}"
    );

    let mut prev = -1.0f32;
    for code in 0..=255u32 {
        let c = code as f32 / 255.0;
        let l = srgb_to_linear(c);
        assert!(l > prev, "not monotonic at code {code}");
        prev = l;
        let back = (linear_to_srgb(l) * 255.0).round() as u32;
        assert_eq!(back, code, "round trip of code {code}");
    }
    assert!((linear_to_srgb(0.214_041_14) - 0.5).abs() < 1e-6, "inverse at 0.2140");
    assert_eq!(linear_to_srgb(-1.0), 0.0, "negative input is clamped");
    assert!((linear_to_srgb(2.0) - 1.0).abs() < 1e-6, "input above 1 is clamped");
}

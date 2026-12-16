//! Emission (path tracer): a surface with emission E and no incident light returns radiance E from both sides, to float rounding.
//! Reference: the rendering equation, L_o = L_e + integral of f_r L_i cos: with no incident light (black environment, no sun)
//! the second term vanishes and L_o = L_e, whatever the BSDF and the view direction. The emitter is a plane (roughness 0.5)
//! with E = (1.6, 0.8, 0.4) seen from the front and from the back, 16 x 16 pixels, 4 samples. The renderer multiplies by
//! one exposure constant k for all channels, so the image radiance is k E: this test checks that each mean equals the
//! `expected` k E of the report to 1e-4 and, independent of k, that the channel ratios are 4 : 2 : 1 (the ratios of E) to 1e-4.
//! The tolerance 1e-4 is about 1000 times the single precision rounding of accumulating 4 equal samples (6e-8 each; the
//! observed error is 0 on Apple M4 Max), and far below the 1 % that a missing or doubled emission factor would cause. Skips without a graphics adapter.

use crate::util::*;

#[test]
fn emitting_plane_returns_its_emission_from_both_sides() {
    let Some(c) = gpu_check_cached("materials") else { return };
    let e = &c["emission"];
    let cases = arr(&e["cases"]);
    assert_eq!(cases.len(), 2, "front and back: {e}");
    for case in cases {
        let side = case["side"].as_str().unwrap_or("?");
        let (mean, expect) = (arr(&case["mean"]), arr(&case["expected"]));
        assert_eq!((mean.len(), expect.len()), (3, 3), "{side}");
        for k in 0..3 {
            let err = rel(num(&mean[k]), num(&expect[k]));
            assert!(err < 1e-4, "{side}, channel {k}: radiance {} vs expected {} ({err:e} off)", mean[k], expect[k]);
        }
        let (r, g, b) = (num(&mean[0]), num(&mean[1]), num(&mean[2]));
        assert!(
            rel(r / b, 4.0) < 1e-4 && rel(g / b, 2.0) < 1e-4,
            "{side}: channel ratios {} : {} : 1, expected 4 : 2 : 1",
            r / b,
            g / b
        );
    }
}

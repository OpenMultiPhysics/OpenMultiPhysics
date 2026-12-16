//! Index-matched sphere (path tracer): a smooth transmissive sphere whose index of refraction is 1 is invisible in front of a
//! visible environment, and one with index 1.5 is not. Reference: Snell's law n1 sin(a) = n2 sin(b) with n1 = n2 = 1 gives
//! b = a (the ray is not deviated), and the Fresnel reflectance of equal indices is ((n1 - n2) / (n1 + n2))^2 = 0, so the
//! image of the sphere equals the image of the environment without it. Setup: 64 x 64 pixels, perspective camera 4 m from a
//! sphere of radius 1 (half angle asin(1 / 4.0112)), a procedural environment map, 4 samples per pixel in `--quick`.
//!
//! The same seed is used with and without the sphere, so the comparison is pixel by pixel and the Monte Carlo noise cancels.
//! In the pixels well inside the disc (angle below 0.9 of the silhouette) the index-1 image must agree with the empty scene
//! to 1e-4 relative (relative to the radiance with a floor of 1e-3): the interface does nothing, so only single-precision
//! rounding where the ray crosses and re-crosses the surface is left (6e-7 observed on Apple M4 Max / Metal). Pixels
//! outside 1.1 times the silhouette must be identical bit for bit (no surface touches those rays), and the index-1.5 sphere
//! must change the disc by more than 2 % on average (the control: a lens that bends the background is visible; observed
//! 190 %). Skips without a graphics adapter.

use crate::util::*;

#[test]
fn index_one_sphere_is_invisible_and_index_one_and_a_half_is_not() {
    let Some(c) = gpu_check_cached("materials") else { return };
    let r = &c["ior1_invisible"];
    assert!(num(&r["disc_pixels"]) >= 500.0, "too few pixels inside the disc to test anything: {r}");
    let max1 = num(&r["ior1_max_rel_diff"]);
    assert!(max1 < 1e-4, "index 1: the sphere changes the image by up to {max1:e} (relative), it must be invisible");
    let visible = num(&r["ior1_5_mean_rel_diff (must be visible)"]);
    assert!(visible > 2e-2, "index 1.5: mean change {visible:e}, a glass sphere must bend the background visibly");
    assert_eq!(
        r["outside_pixels_bit_identical"].as_bool(),
        Some(true),
        "pixels that miss the sphere must be bit-identical: {r}"
    );
}

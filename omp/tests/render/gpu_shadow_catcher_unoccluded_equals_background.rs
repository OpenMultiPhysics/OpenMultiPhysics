//! Shadow catcher ground (path tracer): a ground plane that only shows the shadow the scene casts on it. Where nothing blocks
//! the light the image must be exactly the background, and in the shadow it must be opaque.
//! Reference (definition of the mode): the camera sees the background darkened by the ratio of the
//! light the plane receives with and without the scene, and that ratio is exactly 1 where no ray to the light meets the scene;
//! the image alpha is 1 - ratio. Scene: a Lambert sphere of radius 0.5 above the plane, lit by one sun of angular radius 0.05
//! rad at 45 degrees elevation and nothing else (black environment, so the plane is lit by the sun only), so the umbra
//! behind the sphere gets no light at all: ratio 0, alpha 1.
//!
//! Checks, on 64 x 64 pixels at 8 samples: every pixel whose ground point lies outside the shadow ellipse grown by the
//! penumbra and a pixel (at least a quarter of the image) is the caller's background color and has zero alpha and zero
//! accumulated color; with a visible environment map, the same pixels are bit-identical to the render of the environment
//! without the catcher; and the core of the shadow (the ellipse shrunk by 0.45 m: 20 pixels on Apple M4 Max, at least 10
//! required so that the shadow is tested at all) has alpha above 0.9 (the umbra is opaque, the margin covers the penumbra
//! of the 0.05 rad sun at the 0.5 m height of the sphere; observed minimum 0.976). No statistics are involved in the first two checks: they are
//! exact. Skips without a graphics adapter.

use crate::util::*;

#[test]
fn shadow_catcher_shows_the_background_where_nothing_is_shadowed() {
    let Some(c) = gpu_check_cached("materials") else { return };
    let s = &c["shadow_catcher"];
    assert!(num(&s["unoccluded_pixels"]) >= 1024.0, "too few unshadowed ground pixels: {s}");
    assert_eq!(
        s["unoccluded_equal_background"].as_bool(),
        Some(true),
        "unshadowed ground must be the background exactly (alpha 0): {s}"
    );
    assert_eq!(
        s["unoccluded_equal_environment_bits"].as_bool(),
        Some(true),
        "with a visible environment the unshadowed ground must be the environment bit for bit: {s}"
    );
    assert!(num(&s["shadow_core_pixels"]) >= 10.0, "no shadow core was tested: {s}");
    let alpha = num(&s["shadow_core_min_alpha"]);
    assert!(alpha > 0.9, "the core of the shadow must be opaque, minimum alpha {alpha}");
}

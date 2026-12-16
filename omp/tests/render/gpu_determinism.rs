//! Determinism of the path tracer (same seed, same adapter -> same image, bit-identical).
//! The random numbers are a stateless hash of (pixel, sample, dimension, seed), so the image must not depend on the run, on
//! the tile size that the dispatcher uses, or on whether the scene was rebuilt (the BVH build is deterministic); a different
//! seed must give a different image (otherwise the identity above would prove nothing).
//!
//! Calls the `determinism` check of `omp-cli render-check --quick`: 192 x 108 pixels, 16 samples, a scene with every
//! material kind, a sun and an environment map. The image buffers are compared bitwise, no tolerance. Skips without a
//! graphics adapter.

use crate::util::*;

#[test]
fn gpu_images_are_bit_identical_for_equal_seeds() {
    let Some(c) = gpu_check("determinism") else { return };
    for key in [
        "run_vs_run_bit_identical",
        "tile_256_vs_32_bit_identical",
        "rebuilt_scene_bit_identical",
        "other_seed_differs",
    ] {
        assert_eq!(c[key].as_bool(), Some(true), "{key}: {c}");
    }
    assert_eq!(num(&c["bad_samples"]), 0.0, "NaN or infinite samples in the demo scene");
    assert!(c["pass"].as_bool().unwrap_or(false), "the determinism check reports a failure: {c}");
}

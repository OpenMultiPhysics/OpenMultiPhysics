//! Default environment (path tracer): `EnvSettings::default()` lights a scene exactly as the key light the path tracer had before
//! environments existed, so images made without an environment do not change.
//! Reference: the contract documented on `EnvSettings::default` and `render::env::lighting`: "bit for bit". The check renders a
//! demo scene (96 x 54 pixels, 8 samples, 6 path vertices, seed 7) once with `PtLighting::key_light(dir)` and once with
//! `env::lighting(&EnvSettings::default(), dir, None)` and compares the accumulation buffers as bits, and checks that a
//! `MaterialAppearance::default()` converts to the plain GGX material (no transmission, emission or texture path is taken).
//! No tolerance: the random numbers are a stateless hash of pixel, sample and seed, so equal inputs give equal bits.
//! Skips without a graphics adapter.

use crate::util::*;

#[test]
fn default_environment_renders_bit_for_bit_like_the_key_light() {
    let Some(c) = gpu_check_cached("materials") else { return };
    let d = &c["default_env_identical"];
    assert_eq!(d["render_bits_equal"].as_bool(), Some(true), "the default environment changed the image: {d}");
    assert_eq!(
        d["plain_appearance_is_pbr"].as_bool(),
        Some(true),
        "the default appearance is not the plain GGX material: {d}"
    );
}

//! Tier agreement check: tier T1 (compute-shader BVH path tracer) vs tier T2 (hardware ray queries,
//! `EXPERIMENTAL_RAY_QUERY`).
//!
//! Runs `omp::render::pt_rq::check_g3` (quick mode) on a deterministic set of scenes:
//! 1. **Closest-hit ray agreement** across 4 primitive layouts (`triangles`, `spheres`, `capsules`,
//!    `mixed`, 20,000 rays each) for both procedural-box and BVH sphere/capsule placements.
//! 2. **Full path-traced image convergence** on `demo` (Lambert, GGX metal, glass, dielectric,
//!    emissive, capsule, sun + procedural HDRI) and `mesh` (colormapped refined octasphere,
//!    translucent occluder, capsule, sphere): compares linear accumulation buffers across two seeds
//!    of T1 and two seeds of T2, requiring same-seed RMS below T1 noise RMS, cross-seed L1/RMS
//!    consistent with Monte Carlo noise, mean bias within `5 * sigma`, and equal coverage (`< 1e-4`).
//!
//! Skips cleanly without a usable GPU adapter or hardware ray-query support unless
//! `OMP_RENDER_REQUIRE_GPU=1` is set.

use crate::util::*;
use omp::render::pt_rq::check_g3;

#[test]
fn tiers_t1_and_t2_converge_to_the_same_image() {
    let Some(g) = gpu() else { return };
    let require_gpu = std::env::var("OMP_RENDER_REQUIRE_GPU").is_ok_and(|v| v != "0" && !v.is_empty());

    let report = check_g3(&out_dir("g3_tier_agreement"), true);
    if report["skipped"].as_bool() == Some(true) {
        let reason = report["reason"].as_str().unwrap_or("ray queries unavailable");
        if require_gpu {
            panic!(
                "T1 vs T2 agreement skipped on {} with OMP_RENDER_REQUIRE_GPU=1: {reason}",
                g.adapter
            );
        }
        eprintln!(
            "SKIPPED: T2 hardware ray queries unavailable on {} ({reason}); set OMP_RENDER_REQUIRE_GPU=1 to fail instead",
            g.adapter
        );
        return;
    }

    assert_eq!(
        report["pass"].as_bool(),
        Some(true),
        "T1 vs T2 tier agreement failed on {}: {report}",
        g.adapter
    );
    assert_eq!(
        report["rays"]["pass"].as_bool(),
        Some(true),
        "T1 vs T2 procedural-box ray check failed: {}",
        report["rays"]
    );
    assert_eq!(
        report["rays_bvh_spheres"]["pass"].as_bool(),
        Some(true),
        "T1 vs T2 BVH-sphere ray check failed: {}",
        report["rays_bvh_spheres"]
    );

    let images = &report["images"];
    assert_eq!(images["pass"].as_bool(), Some(true), "T1 vs T2 image agreement failed: {images}");
    let cases = arr(&images["cases"]);
    assert_eq!(cases.len(), 2, "expected 2 reference scenes (demo, mesh), got {}", cases.len());
    for case in cases {
        let name = case["scene"].as_str().unwrap_or("?");
        let crit = &case["criteria"];
        assert_eq!(case["pass"].as_bool(), Some(true), "scene '{name}' failed: {case}");
        assert_eq!(crit["same_seed_rms_below_noise"].as_bool(), Some(true), "scene '{name}': {crit}");
        assert_eq!(crit["cross_seed_consistent_with_noise"].as_bool(), Some(true), "scene '{name}': {crit}");
        assert_eq!(crit["no_bias"].as_bool(), Some(true), "scene '{name}': {crit}");
        assert_eq!(crit["coverage_equal"].as_bool(), Some(true), "scene '{name}': {crit}");
        assert_eq!(case["t1"]["bad_samples"].as_u64(), Some(0), "scene '{name}' T1 bad samples");
        assert_eq!(case["t2"]["bad_samples"].as_u64(), Some(0), "scene '{name}' T2 bad samples");
    }
}

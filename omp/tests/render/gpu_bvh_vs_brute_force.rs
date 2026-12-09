//! BVH traversal on the GPU against the CPU reference closest hits of the compute-shader
//! traversal for random triangles, spheres, capsules and a mixed scene against the brute-force CPU intersection and an `f64`
//! truth. The check (`bvh` of `omp-cli render-check --quick`: 20 000 rays per scene, 1000 triangles / 400 spheres / 300
//! capsules) compares ids, hit / miss and distances.
//!
//! Required, on every scene: no hit / miss disagreement, no id mismatch other than ties of two primitives at one `f64`
//! distance, and no GPU distance beyond the conditioned tolerance (1e-5 relative to the f64 truth plus the f32 rounding of the
//! hit point divided by the incidence cosine, or at most twice the error of the CPU f32 reference; a sphere or cylinder root
//! at grazing incidence is ill-conditioned in f32). Triangles are well conditioned: the GPU distance must be within 2e-5 of the
//! f64 truth (a 1e-5 bound with a factor 2 for adapters that contract multiply-adds differently; observed 4.2e-6 on
//! Apple M4 Max). More than 40 % of the rays must hit, otherwise the scene is too sparse to test anything. Skips without a
//! graphics adapter.

use crate::util::*;

#[test]
fn gpu_bvh_matches_cpu_reference() {
    let Some(c) = gpu_check("bvh") else { return };
    let cases = arr(&c["cases"]);
    assert_eq!(cases.len(), 4, "triangles, spheres, capsules, mixed");
    for case in cases {
        let scene = case["scene"].as_str().unwrap_or("?");
        let rays = num(&case["rays"]);
        assert!(num(&case["hits"]) > 0.4 * rays, "{scene}: only {} of {rays} rays hit", case["hits"]);
        assert_eq!(num(&case["hit_miss_mismatch"]), 0.0, "{scene}: hit / miss disagreement with the CPU reference");
        assert_eq!(num(&case["id_mismatch_not_a_tie"]), 0.0, "{scene}: primitive id differs from the CPU reference");
        assert_eq!(num(&case["gpu_beyond_cond_tol"]), 0.0, "{scene}: GPU distances beyond the conditioned tolerance");
        if scene == "triangles" {
            let e = num(&case["max_rel_err_gpu_vs_f64"]);
            assert!(e < 2e-5, "triangles: GPU distance error {e:e} vs the f64 truth");
        }
    }
    assert!(c["pass"].as_bool().unwrap_or(false), "the bvh check reports a failure: {c}");
}

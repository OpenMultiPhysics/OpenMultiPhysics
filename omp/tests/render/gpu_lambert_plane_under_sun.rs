//! Direct lighting: a Lambert plane under a sun. Reference: a plane of albedo rho lit by a directional source of
//! irradiance E (on a surface normal to the light) at angle theta from the normal has outgoing radiance
//! `L = rho / pi * E cos(theta)`. The renderer reports radiance times its exposure scale `k_exp` (read from the report),
//! so the expected pixel value is `k_exp * rho / pi * E * cos(theta)`; here rho is the IEC 61966-2-1 linearization of the
//! 8-bit albedo 200 (0.577580), E = 5, theta = 0, 30, 60, 80 degrees, for a delta-function sun and for the sun's 4.65 mrad
//! cone (whose cosine-weighted mean differs from cos(theta) by 6e-5 at 80 degrees).
//!
//! Calls the `lambert` check of `omp-cli render-check --quick` (32 x 32 pixels, 32 samples; the direct light has no
//! variance on a plane, the sun-cone samples contribute < 1e-4). Tolerance 1 %; observed 2e-7 for the delta
//! sun and 6e-5 for the cone. Skips without a graphics adapter.

use crate::util::*;
use std::f64::consts::PI;

#[test]
fn lambert_plane_radiance_follows_cosine_law() {
    let Some(c) = gpu_check("lambert") else { return };
    let rho = {
        let x = 200.0f64 / 255.0;
        ((x + 0.055) / 1.055).powf(2.4)
    };
    assert!(
        (num(&c["albedo_linear"]) - rho).abs() < 1e-6,
        "the check lights an albedo of {}, expected {rho}",
        c["albedo_linear"]
    );
    let e = num(&c["irradiance"]);
    assert!((e - 5.0).abs() < 1e-12, "irradiance of the check is {e}, expected 5");
    let cases = arr(&c["cases"]);
    assert_eq!(cases.len(), 9, "two sun models x four angles, then sun and uniform environment together");
    for case in cases {
        let theta = num(&case["theta_deg"]).to_radians();
        let k = num(&case["k_exp"]);
        // a uniform environment L adds the irradiance pi L of the open plane
        let l_env = case.get("env_radiance").map(num).unwrap_or(0.0);
        let want = k * rho / PI * (e * theta.cos() + PI * l_env);
        let mean = num(&arr(&case["mean"])[1]);
        let err = rel(mean, want);
        assert!(
            err < 0.01,
            "{} sun at {} deg: radiance {mean} vs {want} ({:.3} % off)",
            case["sun"],
            case["theta_deg"],
            100.0 * err
        );
    }
    assert!(c["pass"].as_bool().unwrap_or(false), "the lambert check reports a failure: {c}");
}

//! Environment-map lighting on the GPU: a white Lambert plane lit only by an equirectangular environment returns
//! `k_exp * rho / pi * E_z` per channel, with `rho = 1` and E_z the exact irradiance of the map on the +z plane
//! (`E_z = int L max(cos theta, 0) d omega`, summed texel by texel in closed form; the CPU estimators are tested in
//! `hdri_importance_sampling_cpu`). The check renders 32 x 32 pixels at 64 samples with next-event estimation by
//! importance sampling of the map and MIS against the cosine lobe. The tolerance is 1 % per channel; the
//! variance is small because the plane is diffuse and the Sun-like spot of the procedural map is importance sampled
//! (observed 7e-4, 4e-4 and 1e-4 on Apple M4 Max). Skips without a graphics adapter.

use crate::util::*;

#[test]
fn gpu_plane_under_an_environment_map_matches_the_irradiance() {
    let Some(c) = gpu_check("hdri") else { return };
    let g = &c["gpu_plane"];
    let (mean, expect, errs) = (arr(&g["mean"]), arr(&g["expected"]), arr(&g["rel_error"]));
    assert_eq!((mean.len(), expect.len(), errs.len()), (3, 3, 3));
    for k in 0..3 {
        let e = rel(num(&mean[k]), num(&expect[k]));
        assert!(e < 0.01, "channel {k}: radiance {} vs expected {} ({:.3} % off)", mean[k], expect[k], 100.0 * e);
    }
    assert!(c["pass"].as_bool().unwrap_or(false), "the hdri check reports a failure: {c}");
}

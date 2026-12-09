//! TODO tier agreement: tier T1 (compute-shader path tracer) and tier T2
//! (hardware ray queries) converge to the same image. Not written yet: the T2 check is being added by another work item, and
//! this file must not call an API that does not exist.
//!
//! Plan. Render the scene of `pt_check::demo` (every material kind, a sun, an environment) with both tiers at 4096 samples per
//! pixel and the same camera.
//! * Noise level: render T1 twice with different seeds; the per-pixel difference of two independent images has variance
//!   2 sigma^2, so `sigma_rms = RMS(T1a - T1b) / sqrt(2)` is the noise of one image (a biased tonemap must not enter: compare
//!   the linear accumulation buffers).
//! * Agreement: the difference between the mean of both seeds of T1 and the T2 image has variance
//!   `sigma^2 / 2 + sigma_T2^2`; require `RMS(T1 - T2) <= sqrt(1.5) sigma_rms * (1 + 4 / sqrt(2 N_pixels))` where `N_pixels` is
//!   the number of pixels, which is the 4 sigma bound of the statistic. A bias (a wrong BSDF, a lost light path) shows as a
//!   difference that stays when the samples are doubled; check that too on one tile.
//! * Skips like the other GPU tests without an adapter, and also without `EXPERIMENTAL_RAY_QUERY`.

#[test]
#[ignore = "TODO: tier agreement check of T1 against T2"]
fn tiers_t1_and_t2_converge_to_the_same_image() {
    unimplemented!("see the plan in the module documentation");
}

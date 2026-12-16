//! Participating media: delta (Woodcock) tracking through the brick majorants reproduces analytic transmittance, emission and
//! single scattering to Monte Carlo accuracy.
//!
//! Reference values.
//! * Homogeneous slab of extinction sigma along a chord of length L: `T = exp(-sigma L)` (Beer-Lambert); the emission of a
//!   medium of color C seen against nothing is `C (1 - T)`.
//! * Gaussian blob `sigma(x) = sigma_0 exp(-|x|^2 / (2 s^2))`: a ray at impact parameter b from the center has optical depth
//!   `tau(b) = sigma_0 s sqrt(2 pi) exp(-b^2 / (2 s^2))` and `T(b) = exp(-tau(b))` when the box is large enough (>= 6 s) that
//!   the Gaussian is cut off below 1e-8. The check uses tau(0) = 1 and a 64^3 voxelization (interpolation error of T about
//!   2e-3).
//! * Single scattering in a slab lit by a sun: `L_ss = albedo E / (4 pi) sigma (1 - exp(-k d)) / k`,
//!   `k = sigma (1 + 1 / mu_s)`.
//!
//! Calls the `volume` check of `omp-cli render-check --quick`. Each pixel sample of the tracker is binary: transmittance 1 with
//! probability T and 0 otherwise (variance `T (1 - T)`), so the check sets its tolerance to the larger of 1 % and four
//! standard errors of that estimator for the pixels and samples it renders (the tolerances are in its report). Also checked
//! on the CPU side of the check: the brick majorant bounds the interpolated extinction at 200 000 random points (an
//! unbounded majorant would bias the estimator). Skips without a graphics adapter.

use crate::util::*;

#[test]
fn volume_delta_tracking_matches_the_analytic_integrals() {
    let Some(c) = gpu_check("volume") else { return };
    assert_eq!(
        num(&c["majorant_bound"]["violations"]),
        0.0,
        "a brick majorant is below the extinction: {}",
        c["majorant_bound"]
    );
    for name in ["gaussian_blob", "slab", "color_ramp", "single_scattering"] {
        let r = &c[name];
        assert!(r["pass"] == true, "{name}: {r}");
    }
    assert!(num(&c["gaussian_blob"]["bad_samples"]) == 0.0, "non-finite samples in the blob render");
}

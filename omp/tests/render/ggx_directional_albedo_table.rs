//! Directional albedo of the GGX reflection lobe with Fresnel F = 1 (white metal) against tabulated values from a direct
//! quadrature (Heitz 2014, "Understanding the masking-shadowing function in microfacet-based BRDFs"), which
//! the compensation of the path tracer and the furnace check rely on. `E(mu, alpha) = int f cos(theta_i) d omega_i` with the
//! Smooth height-correlated G2; `E-bar = 2 int E mu dmu` is the mean over a convex surface seen from one direction.
//!
//! Reference values (alpha, E(1), E(0.5), E(0.1), E-bar):
//! 0.1: 0.9885 0.9692 0.8838 0.9718; 0.2: 0.9479 0.8959 0.8912 0.9159; 0.3: 0.8774 0.8214 0.8885 0.8466;
//! 0.5: 0.6882 0.6992 0.8594 0.7002; 0.7: 0.5033 0.5894 0.8215 0.5661; 1.0: 0.3068 0.4505 0.7597 0.4096.
//! A direct quadrature of D G2 / (4 mu_o) over the hemisphere (1200 x 1200 midpoint cells, written separately in Python)
//! reproduces the alpha = 0.1, 0.5, 1.0 rows to 8e-4 (its own quadrature error at the sharp alpha = 0.1 peak).
//! Tolerance 2e-3 absolute for E (table rounding 5e-5, quadrature of either side below 1e-3), 1.5e-3 for E-bar (the code's
//! 96-step midpoint rule in mu; `omp-cli render-check` finds 5e-4 at alpha = 0.1). Energy conservation: with F = 1 a
//! single-scattering lobe cannot return more than it receives, E <= 1 (+1e-3 of quadrature noise) for every mu and alpha.

use omp::render::pt_scene::{directional_albedo, mean_albedo};

#[test]
fn ggx_single_scattering_albedo_matches_the_table() {
    let rows: [(f64, [f64; 3], f64); 6] = [
        (0.1, [0.9885, 0.9692, 0.8838], 0.9718),
        (0.2, [0.9479, 0.8959, 0.8912], 0.9159),
        (0.3, [0.8774, 0.8214, 0.8885], 0.8466),
        (0.5, [0.6882, 0.6992, 0.8594], 0.7002),
        (0.7, [0.5033, 0.5894, 0.8215], 0.5661),
        (1.0, [0.3068, 0.4505, 0.7597], 0.4096),
    ];
    for (alpha, e, ebar) in rows {
        for (mu, want) in [1.0, 0.5, 0.1].into_iter().zip(e) {
            let got = directional_albedo(mu, alpha, None, 192);
            assert!((got - want).abs() < 2e-3, "E(mu = {mu}, alpha = {alpha}) = {got:.4} vs table {want}");
        }
        let got = mean_albedo(alpha, None, 192, 96);
        assert!((got - ebar).abs() < 1.5e-3, "E-bar(alpha = {alpha}) = {got:.4} vs table {ebar}");
    }
    for alpha in [0.1, 0.5, 1.0] {
        for mu in [0.05, 0.2, 0.4, 0.6, 0.8, 1.0] {
            let e = directional_albedo(mu, alpha, None, 128);
            assert!(e <= 1.0 + 1e-3 && e > 0.0, "E(mu = {mu}, alpha = {alpha}) = {e} violates 0 < E <= 1");
        }
    }
}

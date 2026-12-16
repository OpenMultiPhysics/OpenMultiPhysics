//! White furnace: a white sphere in a uniform environment of radiance 1 returns 1 for every energy-conserving
//! material, whatever the number of bounces. Reference: a surface that reflects all it receives, in an environment of
//! uniform radiance L = 1, has outgoing radiance L = 1 everywhere (the rendering equation's fixed point); a Lambert sphere
//! with albedo 1 is exactly 1 per sample, the GGX metal and the white dielectric base are 1 with the multiple-scattering
//! compensation, the glass sphere without absorption sends everything out again. Without the compensation a GGX metal
//! returns the directional albedo E-bar of its lobe (the disc seen along the axis weights mu by 2 mu dmu), values by direct quadrature
//! of D G2 / (4 mu_o) (Heitz 2014): 0.9718 (alpha 0.1), 0.7002 (0.5), 0.4096 (1.0).
//!
//! Calls the `furnace` check of `omp-cli render-check --quick`: 64 x 64 image, 128 samples per pixel, two seeds, 12 cases (the
//! last a colored compensated metal, per channel against the quadrature of Turquin 2019, three channels, one seed).
//! Tolerance 1 % (1.5 % for the colored metal, whose 32 x 32 tables are interpolated). The Monte Carlo error of a case is the per-sample coefficient of variation of the
//! GGX weight (0.14 at alpha 0.1 up to 0.86 at alpha 1) over about 3 000 pixels x 128 samples: 4e-4 at most
//! for 4e5 samples at cv 0.3, an order of magnitude below the tolerance. Observed on Apple M4 Max / Metal: at most 1.9e-3
//! (a bias of the compensation tables, same sign for both seeds), Lambert and glass 1e-7. Skips without a graphics adapter.

use crate::util::*;

#[test]
fn white_furnace_returns_the_environment_radiance() {
    let Some(c) = gpu_check("furnace") else { return };
    let cases = arr(&c["cases"]);
    assert!(cases.len() >= 12, "expected 12 furnace cases, got {}", cases.len());
    let mut kinds = (0, 0, 0, 0);
    for case in cases {
        let name = case["case"].as_str().unwrap_or("?");
        for (seed, e) in arr(&case["rel_error"]).iter().enumerate() {
            let e = num(e);
            let tol = case.get("tolerance").map(num).unwrap_or(0.01);
            assert!(
                e.abs() <= tol,
                "{name}, seed {}: mean differs from the expected {} by {:.3} %",
                seed + 1,
                case["expected"],
                100.0 * e
            );
        }
        if let Some(d) = case.get("cpu_vs_table") {
            // the uncompensated lobe: the expected value is the quadrature E-bar, which must agree with the tabulated values
            assert!(num(d).abs() < 2e-3, "{name}: quadrature E-bar differs from the table by {}", num(d));
        }
        if name == "lambert" {
            kinds.0 += 1;
        } else if name.contains("uncompensated") {
            kinds.1 += 1;
        } else if name.starts_with("glass") {
            kinds.2 += 1;
        } else {
            kinds.3 += 1;
        }
    }
    assert_eq!(kinds, (1, 3, 1, 7), "cases (lambert, uncompensated metal, glass, compensated incl. the colored metal)");
    assert!(c["pass"].as_bool().unwrap_or(false), "the furnace check reports a failure: {c}");
}

//! Colormap fidelity the data-faithful color pipeline of the path tracer returns, for a flat-lit
//! plane carrying a linear ramp v = x on [0, 1], the colors of the colormap within CIEDE2000 < 2 at every pixel (the
//! tolerance of the check; 2 is a "perceptible at a glance" difference, below 1 is invisible in side-by-side use). The check
//! renders 256 x 8 pixels at 64 samples in three modes: flat colors, data-faithful with the sun on the normal (shading
//! factor S = 1), and data-faithful with the sun at 15 degrees (S = 0.976, which the pipeline normalizes away), and compares
//! every pixel with `apply_cmap(v(x))` computed on the CPU. The difference formula itself is tested in
//! `colormap_delta_e2000_published_pairs`. Observed on Apple M4 Max: at most 1.17. Skips without a graphics adapter.

use crate::util::*;

#[test]
fn gpu_data_faithful_colors_stay_within_delta_e_2() {
    let Some(c) = gpu_check("colormap") else { return };
    let cases = arr(&c["cases"]);
    assert_eq!(cases.len(), 3, "flat, data-faithful at S = 1, data-faithful at 15 degrees");
    for case in cases {
        let max = num(&case["de2000_max"]);
        assert!(max < 2.0, "{}: largest CIEDE2000 difference {max:.3} (limit 2)", case["case"]);
        assert!(num(&case["de2000_mean"]) < 1.0, "{}: mean difference {}", case["case"], case["de2000_mean"]);
        assert_eq!(num(&case["clipped_samples"]), 0.0, "{}: clipped samples", case["case"]);
    }
    assert!(c["pass"].as_bool().unwrap_or(false), "the colormap check reports a failure: {c}");
}

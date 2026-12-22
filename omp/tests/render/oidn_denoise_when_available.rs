//! Optional offline denoiser (`render::oidn`, Intel Open Image Denoise loaded at run time): a noisy image comes out much closer
//! to the noise-free image it was made from. The test skips, with a printed note, when the library is not installed
//! (`omp-cli oidn-install`, or `OMP_OIDN_LIB`); `OMP_RENDER_REQUIRE_OIDN=1` turns the skip into a failure. The argument
//! checks run without the library.
//!
//! Reference image (the ground truth is exact, not a render): 128 x 128 pixels of `albedo x light`, a grey-blue background and a
//! disc of radius 40 of a warm albedo (0.8, 0.5, 0.2), with a smooth illumination gradient L = 0.4 + 0.6 x / 127. The
//! guides are the exact albedo and the shading normal of a dome over the disc (and +z outside), as a renderer's first-hit
//! AOVs are. The input is the reference plus white Gaussian noise of standard deviation 0.1 per channel (Box-Muller from a fixed
//! xorshift stream, clamped at zero because the filter takes non-negative HDR input), so its mean squared error against the
//! reference is about 0.01 (a little less where the clamp acts).
//!
//! Criterion: the mean squared error of the denoised image against the reference is at least 4 times smaller than that of the noisy
//! input. The filter was trained on path-tracing noise and removes white noise of this level from smooth regions almost entirely;
//! a factor 4 (an error of 0.05 per channel left, half the noise) is far less than its usual gain of an order of
//! magnitude and far more than any change a broken call (wrong strides, unset images) would produce. Without guides the
//! filter must at least not make the error larger. Output must be finite and non-negative.

use crate::util::*;
use omp::render::oidn::{available, denoise, unavailable_reason};

const N: usize = 128;

fn gauss(rng: &mut Rng) -> f64 {
    let (u, v) = (rng.f().max(1e-12), rng.f());
    (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
}

fn mse(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / a.len() as f64
}

#[test]
fn denoiser_reduces_the_error_of_a_noisy_image_at_least_four_fold() {
    // argument errors do not need the library
    assert!(denoise(&mut [0.0; 10], None, None, 4, 4).is_err(), "a buffer of the wrong size");
    assert!(denoise(&mut [], None, None, 0, 4).is_err(), "an empty image");
    assert!(denoise(&mut [0.0; 48], Some(&[0.0; 47]), None, 4, 4).is_err(), "a guide of the wrong size");

    if !available() {
        let why = unavailable_reason().unwrap_or_default();
        assert!(
            std::env::var("OMP_RENDER_REQUIRE_OIDN").map_or(true, |v| v == "0" || v.is_empty()),
            "OIDN is required but not available: {why}"
        );
        crate::common::skip_note(&format!(
            "Open Image Denoise is not available ({why}); run `omp-cli oidn-install` or set OMP_OIDN_LIB"
        ));
        return;
    }

    let n = N * N;
    let (mut clean, mut albedo, mut normal) = (vec![0f32; 3 * n], vec![0f32; 3 * n], vec![0f32; 3 * n]);
    for y in 0..N {
        for x in 0..N {
            let (dx, dy) = (x as f64 - 63.5, y as f64 - 63.5);
            let inside = dx * dx + dy * dy < 40.0 * 40.0;
            let a = if inside { [0.8, 0.5, 0.2] } else { [0.30, 0.35, 0.40] };
            let nrm = if inside {
                [dx / 40.0, dy / 40.0, (1.0 - (dx * dx + dy * dy) / 1600.0).sqrt()]
            } else {
                [0.0, 0.0, 1.0]
            };
            let light = 0.4 + 0.6 * x as f64 / 127.0;
            for c in 0..3 {
                let i = 3 * (y * N + x) + c;
                albedo[i] = a[c] as f32;
                normal[i] = nrm[c] as f32;
                clean[i] = (a[c] * light) as f32;
            }
        }
    }
    let mut rng = Rng::new(0x01D2);
    let noisy: Vec<f32> = clean.iter().map(|v| (*v as f64 + 0.1 * gauss(&mut rng)).max(0.0) as f32).collect();
    let before = mse(&noisy, &clean);
    assert!(before > 5e-3 && before < 1.2e-2, "the test input has mean squared error {before:e}, expected about 0.01");

    let mut guided = noisy.clone();
    denoise(&mut guided, Some(&albedo), Some(&normal), N as u32, N as u32).expect("denoise with guides");
    assert!(guided.iter().all(|v| v.is_finite() && *v >= 0.0), "the output has negative or non-finite values");
    let after = mse(&guided, &clean);
    crate::common::measure("oidn_mse_reduction_guided", before / after, 10.0);
    assert!(
        after * 4.0 <= before,
        "with albedo and normal: mean squared error {after:e} after, {before:e} before (a factor {:.1}, at least 4 needed)",
        before / after
    );

    let mut plain = noisy.clone();
    denoise(&mut plain, None, None, N as u32, N as u32).expect("denoise without guides");
    assert!(plain.iter().all(|v| v.is_finite()), "non-finite output without guides");
    let after_plain = mse(&plain, &clean);
    crate::common::measure("oidn_mse_reduction_unguided", before / after_plain, 1.0);
    assert!(after_plain < before, "without guides the error grew: {after_plain:e} vs {before:e}");
    eprintln!(
        "OIDN: mean squared error {before:.2e} -> {after:.2e} with guides ({:.1}x), {after_plain:.2e} without",
        before / after
    );
}

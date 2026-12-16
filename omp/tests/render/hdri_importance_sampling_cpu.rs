//! Importance sampling of an equirectangular environment map (`pt_scene::HdriMap`), on the CPU: the estimators that the
//! path tracer's light sampling relies on.
//!
//! Reference values (exact):
//! * Normalization: with pdf p over the sphere, `E[1 / p] = int_{p > 0} d omega = 4 pi = 12.566`.
//! * Irradiance on the +z plane `E = int L max(cos theta, 0) d omega`. The map is piecewise constant over texels, so the
//!   integral is exact texel by texel: row i spans theta in [t0, t1], `int cos(theta) sin(theta) d theta = (sin^2 t1 -
//!   sin^2 t0) / 2`, times `d phi = 2 pi / w` per texel. For a uniform map L = 1 this telescopes to pi.
//!
//! The estimates are sample means over 400 000 samples. Their tolerance is statistical: four standard errors, estimated
//! from the sample variance (false alarm 6e-5 per estimate, the sequence is fixed anyway), and each standard error must be
//! below 1.5 % of the value so that the check can fail at all. The consistency of `pdf(direction)` with the density returned by
//! `sample` is exact up to the f32 CDFs (1e-3 relative).

use crate::util::*;
use omp::render::pt_scene::HdriMap;
use std::f64::consts::PI;

/// Exact irradiance on the +z plane of a piecewise-constant map, summed over the rows of the upper hemisphere.
fn irradiance_exact(m: &HdriMap) -> [f64; 3] {
    assert!(m.h % 2 == 0, "an even number of rows puts the equator on a row boundary");
    let mut e = [0f64; 3];
    let dphi = 2.0 * PI / m.w as f64;
    for i in 0..m.h / 2 {
        let (t0, t1) = (PI * i as f64 / m.h as f64, PI * (i + 1) as f64 / m.h as f64);
        let wgt = dphi * (t1.sin().powi(2) - t0.sin().powi(2)) * 0.5;
        for j in 0..m.w {
            for c in 0..3 {
                e[c] += m.rgb[3 * (i * m.w + j) + c] as f64 * wgt;
            }
        }
    }
    e
}

/// Mean and standard error of the mean from the sums of x and x^2.
fn mean_se(sum: f64, sumsq: f64, n: usize) -> (f64, f64) {
    let m = sum / n as f64;
    (m, ((sumsq / n as f64 - m * m).max(0.0) / n as f64).sqrt())
}

fn assert_within_4_se(what: &str, est: (f64, f64), exact: f64) {
    let (m, se) = est;
    assert!(se < 0.015 * exact, "{what}: standard error {se:e} is more than 1.5 % of {exact}");
    assert!(
        (m - exact).abs() <= 4.0 * se,
        "{what}: estimate {m} vs exact {exact} (standard error {se:e}, off by {:.1} se)",
        (m - exact).abs() / se
    );
}

fn check_map(label: &str, map: &HdriMap, n: usize, seed: u64) {
    let cdf = map.build_cdf();
    let mut rng = Rng::new(seed);
    let (mut s_inv, mut q_inv) = (0f64, 0f64);
    let (mut s_e, mut q_e) = ([0f64; 3], [0f64; 3]);
    let (mut zero_pdf, mut mismatch) = (0usize, 0usize);
    for _ in 0..n {
        let (d, pdf, l) = map.sample(&cdf, [rng.f(), rng.f()]);
        assert!((len3(d) - 1.0).abs() < 1e-9, "{label}: sampled direction is not a unit vector");
        if pdf <= 0.0 {
            zero_pdf += 1;
            continue;
        }
        let w = 1.0 / pdf;
        s_inv += w;
        q_inv += w * w;
        let p2 = map.pdf(&cdf, d);
        if (p2 - pdf).abs() > 1e-3 * pdf {
            mismatch += 1;
        }
        for c in 0..3 {
            let x = if d[2] > 0.0 { l[c] as f64 * d[2] * w } else { 0.0 };
            s_e[c] += x;
            q_e[c] += x * x;
        }
    }
    assert!(zero_pdf * 1000 < n, "{label}: {zero_pdf} of {n} samples with zero density");
    assert!(
        mismatch * 1000 < n,
        "{label}: pdf(direction) differs from the sampled density for {mismatch} of {n} samples"
    );
    assert_within_4_se(&format!("{label}: E[1/pdf]"), mean_se(s_inv, q_inv, n), 4.0 * PI);
    let exact = irradiance_exact(map);
    let code = map.irradiance_z();
    for c in 0..3 {
        assert!(
            rel(code[c], exact[c]) < 1e-9,
            "{label}: irradiance_z channel {c} = {} vs texel sum {}",
            code[c],
            exact[c]
        );
        assert_within_4_se(&format!("{label}: irradiance channel {c}"), mean_se(s_e[c], q_e[c], n), exact[c]);
    }
}

#[test]
fn uniform_environment_gives_pi_and_four_pi() {
    let (w, h) = (128, 64);
    let map = HdriMap { w, h, rgb: vec![1.0; w * h * 3] };
    let e = map.irradiance_z();
    assert!(e.iter().all(|&x| rel(x, PI) < 1e-12), "irradiance of a uniform white sky {e:?} vs pi");
    check_map("uniform map", &map, 400_000, 17);
}

#[test]
fn procedural_environment_estimators_are_unbiased() {
    // sky gradient, ground, a Sun spot 60x brighter and a bright window: strongly non-uniform
    let map = HdriMap::procedural(256, 128);
    check_map("procedural map", &map, 400_000, 5);
}

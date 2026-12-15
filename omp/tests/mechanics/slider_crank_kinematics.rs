//! Slider-crank kinematics (r = 0.2 m crank, l = 0.5 m connecting rod, ω = 2π rad/s):
//!   x(θ) = r·cos θ + √(l² − r²·sin²θ) ∈ [l − r, l + r] = [0.3, 0.7] m, stroke = 2r = 0.4 m,
//!   v(θ) = −r·ω·sin θ·(1 + r·cos θ / √(l² − r²·sin²θ)), peak |v| = 1.35534 m/s.
//! Tolerance 5e-4 m on extrema and 5e-3 m/s on peak speed for out_dt = 0.01 s sampling (3.6° crank step).

use crate::common::*;

#[test]
fn slider_crank_kinematics() {
    let r = run(&demo("Slider-crank"), 0);
    let (crank_r, rod_l, omega) = (0.2_f64, 0.5_f64, 2.0 * std::f64::consts::PI);
    let w = channel(&r, "Crank", "angular velocity z");
    assert!((w.last().unwrap() - omega).abs() < 1e-6);
    let x = channel(&r, "Piston", "position x");
    let xmin = x.iter().cloned().fold(f64::INFINITY, f64::min);
    let xmax = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let stroke = xmax - xmin;
    assert!((xmin - (rod_l - crank_r)).abs() < 5e-4, "piston min {xmin} m vs l - r = {} m", rod_l - crank_r);
    assert!((xmax - (rod_l + crank_r)).abs() < 5e-4, "piston max {xmax} m vs l + r = {} m", rod_l + crank_r);
    assert!((stroke - 2.0 * crank_r).abs() < 5e-4, "stroke {stroke} m vs 2r = {} m", 2.0 * crank_r);
    // Analytic peak piston speed from exact slider-crank velocity v(θ)
    let vmax_exact = (0..10_000)
        .map(|k| {
            let th = std::f64::consts::TAU * (k as f64) / 10_000.0;
            let (s, c) = th.sin_cos();
            (-crank_r * omega * s * (1.0 + crank_r * c / (rod_l * rod_l - (crank_r * s).powi(2)).sqrt())).abs()
        })
        .fold(0.0_f64, f64::max);
    let vx = channel(&r, "Piston", "velocity x");
    let vmax = vx.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!((vmax - vmax_exact).abs() < 5e-3, "peak piston speed {vmax} m/s vs analytic {vmax_exact:.5} m/s");
}

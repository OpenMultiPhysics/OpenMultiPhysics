//! slider crank kinematics.

use crate::common::*;

#[test]
fn slider_crank_kinematics() {
    let r = run(&demo("Slider-crank"), 0);
    let w = channel(&r, "Crank", "angular velocity z");
    assert!((w.last().unwrap() - 2.0 * std::f64::consts::PI).abs() < 1e-6);
    // piston extrema [l - r, l + r] = [0.3, 0.7] m, stroke = 2r = 0.4 m, peak speed 1.3553 m/s
    let x = channel(&r, "Piston", "position x");
    let xmin = x.iter().cloned().fold(f64::INFINITY, f64::min);
    let xmax = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let stroke = xmax - xmin;
    assert!((xmin - 0.3).abs() < 5e-4, "piston min {xmin} m vs 0.3000 m");
    assert!((xmax - 0.7).abs() < 5e-4, "piston max {xmax} m vs 0.7000 m");
    assert!((stroke - 0.4).abs() < 5e-4, "stroke {stroke} m vs 0.4000 m");
    let vx = channel(&r, "Piston", "velocity x");
    let vmax = vx.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!((vmax - 1.3553).abs() < 5e-3, "peak piston speed {vmax} m/s vs 1.3553 m/s");
}

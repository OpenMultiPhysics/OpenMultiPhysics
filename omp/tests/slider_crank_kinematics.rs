//! slider crank kinematics.

mod common;
use common::*;

#[test]
fn slider_crank_kinematics() {
    let r = run(&demo("Slider-crank"), 0);
    let w = channel(&r, "Crank", "angular velocity z");
    assert!((w.last().unwrap() - 2.0 * std::f64::consts::PI).abs() < 1e-6);
    // piston stroke = 2 × crank radius (0.2 m)
    let x = channel(&r, "Piston", "position x");
    let stroke = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - x.iter().cloned().fold(f64::INFINITY, f64::min);
    assert!((stroke - 0.4).abs() < 5e-3, "stroke {stroke}");
}

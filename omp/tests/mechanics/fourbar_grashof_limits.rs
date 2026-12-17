//! Grashof crank-rocker (four-bar example: crank 0.2, coupler 0.5, rocker 0.4, ground 0.5 m): the
//! crank turns fully and the rocker swings between its limit positions, where crank and coupler
//! are aligned: |O–J2| = coupler ± crank, so cos ψ = (|O–J2|² − g² − r²) / (2·g·r).

use crate::common::*;

#[test]
fn fourbar_grashof_limits() {
    let p = demo_id("fourbar");
    let r = run(&p, 0);
    let (cr, cp, ro, gl) = (0.2f64, 0.5f64, 0.4f64, 0.5f64);
    let psi = |d: f64| ((d * d - gl * gl - ro * ro) / (2.0 * gl * ro)).acos().to_degrees();
    let (lo, hi) = (psi(cp + cr), psi(cp - cr));
    // the rocker stands upright in the design; a positive pitch turns it from z toward x
    let ang: Vec<f64> = channel(&r, "Rocker", "orientation pitch (Y)").iter().map(|pitch| 90.0 - pitch).collect();
    let (mn, mx) = ang.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, v| (a.0.min(*v), a.1.max(*v)));
    assert!(
        (mn - lo).abs() < 0.3 && (mx - hi).abs() < 0.3,
        "rocker range [{mn:.2}°, {mx:.2}°] vs [{lo:.2}°, {hi:.2}°]"
    );
    // the crank turns at the motor speed (full revolutions)
    let w = channel(&r, "Crank", "angular speed |ω|");
    assert!(w.iter().skip(5).all(|v| rel(*v, 2.0) < 1e-3), "crank speed");
}

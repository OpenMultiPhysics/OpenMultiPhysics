//! End-to-end `th_s2s_enclosure` run with a solar load (example `th_s2s_solar_plate`): a 1 m² plate, α = 0.9,
//! ε = 0.85, C = 2000 J/K, sun 800 W/m² at 60° elevation, black surroundings at 293.15 K, no other heat path.
//!
//! * Absorbed power `α G sin60° A = 623.54 W` (the heat flow of the plate's solar source).
//! * Equilibrium `α G sin60° = εσA(T⁴ − T_env⁴)`: `T = (T_env⁴ + 623.54/(0.85σ))^{1/4} = 377.565 K`. After 1800 s
//!   (≈ 9 time constants of `C/(4εσAT³) ≈ 195 s`) the plate is within 0.15 K (residual `84 K · e^{-9}`).
//! * The temperature rises monotonically from the initial 293.15 K.

use crate::common::*;

#[test]
fn s2s_solar_plate_model_equilibrium() {
    let p = demo_id("th_s2s_solar_plate");
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    let r = run(&p, 0);
    let t = channel(&r, "Plate [s1]", "temperature");
    let sigma = 5.670_374_419e-8;
    let q_abs = 0.9 * 800.0 * 60f64.to_radians().sin();
    let t_eq = (293.15f64.powi(4) + q_abs / (0.85 * sigma)).powf(0.25);
    let q = last(&r, "Plate [s1] solar", "heat flow");
    assert!((q - q_abs).abs() < 1e-6 * q_abs, "absorbed solar power {q} W vs {q_abs}");
    let tl = *t.last().unwrap();
    assert!((tl - t_eq).abs() < 0.15, "final temperature {tl} K vs equilibrium {t_eq} K");
    assert!(t.windows(2).all(|w| w[1] >= w[0] - 1e-9), "monotonic warm-up");
    assert!((t[0] - 293.15).abs() < 1.0, "start {}", t[0]);
}

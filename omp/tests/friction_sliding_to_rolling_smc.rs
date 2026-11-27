//! The `friction` example (SMC Hertz contact): solid spheres (r = 0.1 m) launched at v0 = 3 m/s without spin on a
//! floor, with friction coefficients μ = 0.05, 0.2 and 0.6 (the floor has μ = 1, a contact pair uses the smaller
//! value), slide, then roll.
//!
//! Reference (Coulomb sliding of a solid sphere, I = 2/5·m·r²): v = v0 − μ·g·t until the contact point sticks at
//! t* = 2·v0 / (7·μ·g) = 1.748 / 0.437 / 0.146 s, then rolling at v = 5/7·v0 = 2.1429 m/s. With smooth contact the
//! sliding follows Coulomb's law exactly, so the ball does not leave the floor (non-smooth contact lets a ball launched
//! sliding leave the floor at v_n = μ·v0/(1 + 3.5·μ²), which is why the example uses SMC).
//!
//! Tolerances: the time the speed reaches the rolling speed within 1e-3 m/s: 2 % (the sampling of 1 ms is 0.7 % of
//! the shortest t*, the smooth friction law reaches the rolling speed asymptotically); final speed 0.1 %; the
//! lift-off of the center below 1 mm (the Hertz indentation is about 0.04 mm). Before the contact fixes in Chrono
//! (restitution damping, effective radius) the same model gave x(2 s) = 3.034 / 2.473 / 2.348 m.

mod common;
use common::*;

#[test]
fn friction_sliding_to_rolling_smc() {
    let (v0, r_ball, g) = (3.0, 0.1, 9.81);
    let mut p = demo_id("friction");
    p.study.out_dt = 1e-3;
    let r = run(&p, 0);
    let mut fails = vec![];
    for mu in [0.05, 0.2, 0.6] {
        let name = format!("Ball_mu{mu}");
        let vx = channel(&r, &name, "velocity x");
        let z = channel(&r, &name, "position z");
        let rolling = 5.0 / 7.0 * v0;
        let t_star = 2.0 * v0 / (7.0 * mu * g);
        let i = vx.iter().position(|v| *v <= rolling + 1e-3).expect("rolling speed reached");
        let t_roll = r.time[i];
        if rel(t_roll, t_star) > 0.02 {
            fails.push(format!("mu = {mu}: the ball rolls from t = {t_roll:.4} s vs t* = {t_star:.4} s"));
        }
        let v_end = *vx.last().unwrap();
        if rel(v_end, rolling) > 1e-3 {
            fails.push(format!("mu = {mu}: final speed {v_end:.5} m/s vs 5/7·v0 = {rolling:.5} m/s"));
        }
        let lift = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - r_ball;
        if lift > 1e-3 {
            fails.push(format!("mu = {mu}: the ball lifts off the floor by {lift:.2e} m"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

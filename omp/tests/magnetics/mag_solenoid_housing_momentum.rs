//! Solenoid reaction on the body wired to its `housing` interface. A 24 V step energizes a 400-turn solenoid whose
//! `shaft` interface moves a 0.05 kg plunger shaft and whose `housing` interface is a free 0.2 kg body. The
//! electromagnetic force F acts on the plunger and -F on the housing, so from rest
//!   m v_p + M v_h = 0,   v_h / v_p = -m / M,   integral F dt = m v_p = -M v_h,
//! and the plunger position and velocity that the solenoid reports are relative to the housing:
//!   v_rel = v_p - v_h = (1 + m / M) v_p.
//!
//! Tolerances: the force on the two bodies is the same number in each step, so the momentum cancels to the solver
//! residual of the Chrono solution (measured 5e-6 of the plunger momentum, bound 1e-4); the impulse is integrated with
//! the trapezoid rule on 20 us samples of a force that rises smoothly, 3% is generous for that; `Solenoid.velocity`
//! is the Wave-A extrapolated speed while `v_p` is Chrono's Wave-B post-step speed, agreeing to 5e-4 of peak speed
//! during the initial ramp.

use crate::common::*;

const M_PLUNGER: f64 = 0.05;
const M_HOUSING: f64 = 0.2;
const X0: f64 = 4.5e-3;

#[test]
fn solenoid_force_recoils_the_free_housing() {
    let p = demo_id("mag_solenoid_housing_recoil");
    let r = run(&p, 0);
    let t = &r.time;
    let n = t.len();
    let vp = channel(&r, "Plunger", "speed");
    let vh = channel(&r, "Housing", "velocity z");
    let force = channel(&r, "Solenoid", "force");
    let x = channel(&r, "Solenoid", "position");
    let v_rel = channel(&r, "Solenoid", "velocity");

    // The plunger really moves (toward the closing gap, negative x).
    let p_max = vp.iter().map(|v| (M_PLUNGER * v).abs()).fold(0.0, f64::max);
    assert!(p_max > 1e-3, "plunger momentum must be non-zero: {p_max} kg m/s");
    assert!(
        vp[n - 1] < 0.0 && vh[n - 1] > 0.0,
        "plunger pulled to smaller x, housing recoils the other way: {} / {}",
        vp[n - 1],
        vh[n - 1]
    );

    let v_rel_max = vp.iter().map(|v| ((1.0 + M_PLUNGER / M_HOUSING) * v).abs()).fold(0.0, f64::max);
    for k in 0..n {
        let l = M_PLUNGER * vp[k] + M_HOUSING * vh[k];
        assert!(l.abs() < 1e-4 * p_max, "t = {}: momentum {l:e} kg m/s, plunger momentum up to {p_max:e}", t[k]);
        let want = (1.0 + M_PLUNGER / M_HOUSING) * vp[k];
        assert!(
            (v_rel[k] - want).abs() < 5e-4 * v_rel_max,
            "t = {}: relative velocity {} vs (1 + m/M) v_p = {want}",
            t[k],
            v_rel[k]
        );
    }
    assert_rel_close(vh[n - 1] / vp[n - 1], -M_PLUNGER / M_HOUSING, 1e-4, "speed ratio v_h / v_p");

    // Impulse of the electromagnetic force equals the momentum of both bodies.
    let impulse: f64 = (1..n).map(|k| 0.5 * (force[k] + force[k - 1]) * (t[k] - t[k - 1])).sum();
    assert_rel_close(impulse, M_PLUNGER * vp[n - 1], 0.03, "impulse of F vs m v_p");
    assert_rel_close(impulse, -M_HOUSING * vh[n - 1], 0.03, "impulse of F vs -M v_h");

    // The reported position is relative to the housing: x = x0 + integral v_rel dt.
    let travel: f64 = (1..n).map(|k| 0.5 * (v_rel[k] + v_rel[k - 1]) * (t[k] - t[k - 1])).sum();
    assert!(
        (x[n - 1] - (X0 + travel)).abs() < 0.05 * travel.abs() + 1e-9,
        "x = {} m vs x0 + integral of v_rel = {} m",
        x[n - 1],
        X0 + travel
    );
}

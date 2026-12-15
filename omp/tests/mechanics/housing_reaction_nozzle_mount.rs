//! Impulse of a nozzle on its `mount` interface (example `housing_cold_gas_thruster`): a nitrogen tank blows down
//! through a quasi-1D conical nozzle into a 1 bar ambient, the mount wired to a free 10 kg body (no gravity, no joints).
//! The only force on the body is the thrust F(t) = ṁ·u_e + (p_e − p_b)·A_e along the thrust direction, so
//! m·v(t_end) = ∫F dt. The integral is taken from the output samples (out_dt = 1 ms) by the trapezoidal rule, which is
//! within 3 % of the exact impulse for a thrust that peaks at start-up and decays over 0.12 s. Setting the thrust direction
//! to −y must turn the same motion towards −y (the thrust follows the mount's body frame), and an unwired mount would
//! leave the body at rest.

use crate::common::*;

fn impulse(r: &CaseResult) -> f64 {
    let f = channel(r, "Nozzle", "thrust");
    (1..r.time.len()).map(|k| 0.5 * (f[k] + f[k - 1]) * (r.time[k] - r.time[k - 1])).sum()
}

#[test]
fn nozzle_thrust_impulse_moves_the_body() {
    let p = demo_id("housing_cold_gas_thruster");
    let r = run(&p, 0);
    let imp = impulse(&r);
    assert!(imp > 0.5, "the nozzle produces no impulse: {imp} N·s");
    let v = last(&r, "Vehicle", "velocity x");
    assert_rel_close(10.0 * v, imp, 0.03, "m·v against ∫thrust dt along +x");
    assert!(last(&r, "Vehicle", "velocity y").abs() < 1e-9 * v.abs().max(1.0), "body drifts sideways");
    // thrust direction −y
    let mut q = demo_id("housing_cold_gas_thruster");
    set_attr(&mut q, "gas_rocket_nozzle", "dir", v3(0.0, -1.0, 0.0));
    let r2 = run(&q, 0);
    let vy = last(&r2, "Vehicle", "velocity y");
    assert_rel_close(10.0 * vy, -impulse(&r2), 0.03, "m·v against −∫thrust dt along −y");
    assert!(last(&r2, "Vehicle", "velocity x").abs() < 1e-9 * vy.abs().max(1.0), "body drifts along x");
}

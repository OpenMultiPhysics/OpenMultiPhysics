//! FOC in torque mode: 5 N·m on a 0.05 kg·m² Chrono shaft for 0.29 s → ω = T·Δt/J = 29 rad/s, then coasting.

use crate::common::*;

#[test]
fn pmsm_torque_mode_accelerates_flywheel() {
    let p = demo_id("el_pmsm_torque_flywheel");
    let r = run(&p, 0);
    assert!(r.error.is_none(), "{:?}", r.error);
    let w = last(&r, "Flywheel", "speed");
    let w_exact = 5.0 * 0.29 / 0.05;
    assert!(rel(w, w_exact) < 0.01, "final speed {w} rad/s vs T·Δt/J = {w_exact} rad/s");
    let te = channel(&r, "Motor", "electromagnetic torque");
    let k = r.time.iter().position(|t| *t >= 0.2).unwrap();
    assert!((te[k] - 5.0).abs() < 0.05, "torque at 0.2 s: {}", te[k]);
}

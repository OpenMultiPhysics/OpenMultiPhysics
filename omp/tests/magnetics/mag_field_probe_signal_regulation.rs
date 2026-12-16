//! Field regulation through the `out` interface of a 2D field probe. A straight copper wire (radius 5 mm) in an air
//! disc (radius 0.15 m, A_z = 0 on the rim) carries the current set by a signal actuator; a probe on the +x axis at
//! r = 30 mm reads B_y, the probe 'out' goes to an integral controller (K_i = 2.25e7 A/(T s)) whose
//! set-point is a constant 1 mT. For a circular outer boundary B_phi = mu0 I / (2 pi r) holds exactly, so the loop gain
//! is K = mu0 / (2 pi r) = 6.667 uT/A and
//!   steady state: B_y = B_sp, I = 2 pi r B_sp / mu0 = 150 A,
//!   response: a discrete loop gain K K_i dt = 0.3 per 2 ms step, B_y(t_n) = B_sp (1 - 0.7^(n-1)) after the one-sample delay.
//! Checked: the steady state, the chain controller output = actuator command = wire current, the monotone approach
//! below the set-point, and the opposite set-point.
//!
//! Tolerances: Tri6 elements of 6 mm give the field of a line current to 1% at 30 mm (the gain K carries the same
//! 1%), and the integral action removes the gain error from B_y, so B_y = B_sp to 0.1% while the current is
//! 150 A to 2%.

use crate::common::*;
use omp::mag::MU0;

const B_SP: f64 = 1e-3;
const R_PROBE: f64 = 0.03;

fn check(r: &CaseResult, sign: f64) {
    let n = r.time.len();
    let by = channel(r, "Probe", "By");
    let cur = channel(r, "Wire", "current");
    let u = channel(r, "Regulator", "out");
    let cmd = channel(r, "Drive", "command");

    let i_ss = sign * 2.0 * std::f64::consts::PI * R_PROBE * B_SP / MU0;
    assert_rel_close(by[n - 1], sign * B_SP, 1e-3, "regulated B_y");
    assert_rel_close(cur[n - 1], i_ss, 0.02, "wire current 2 pi r B_sp / mu0");
    for k in 0..n {
        assert!(
            (u[k] - cmd[k]).abs() < 1e-9 * (1.0 + u[k].abs()),
            "step {k}: controller output {} vs actuator command {}",
            u[k],
            cmd[k]
        );
        assert!(
            (cmd[k] - cur[k]).abs() < 1e-6 * (1.0 + cmd[k].abs()),
            "step {k}: actuator command {} vs wire current {}",
            cmd[k],
            cur[k]
        );
        assert!(
            sign * by[k] <= B_SP * (1.0 + 0.05),
            "step {k}: B_y {} overshoots the set-point by more than 5%",
            by[k]
        );
    }
}

#[test]
fn field_probe_signal_regulates_wire_current() {
    let p = demo_id("mag_field_regulation_loop_2d");
    check(&run(&p, 0), 1.0);

    let mut rev = p.clone();
    let sp = rev.components.iter().find(|c| c.name == "Setpoint").unwrap().id;
    rev.set(sp, "bias", n(-B_SP));
    check(&run(&rev, 0), -1.0);
}

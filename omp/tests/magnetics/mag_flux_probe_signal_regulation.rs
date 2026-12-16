//! Flux regulation through the `out` interface of a 0D flux probe. A 100-turn current-driven winding magnetizes one
//! 1 mm air gap of 4 cm^2 (R = g / (mu0 A) = 1.989e6 1/H); the probe `out` goes to the measurement input of a
//! gain-scheduled PID block used as an integral controller (K_i = 4e6 A/(Wb s)), the set-point is a constant 0.1 mWb,
//! and a signal actuator writes the controller output into the winding current. Phi = N I / R, so the loop has the
//! gain K = N / R = 5.03e-5 Wb/A and
//!   steady state: Phi = Phi_sp, I = Phi_sp R / N = 1.989 A,
//!   step response: Phi(t) = Phi_sp (1 - exp(-K K_i t)), time constant 1 / (K K_i) = 5 ms.
//! Checked: the steady state, the chain controller output = actuator command = winding current, the response
//! against the exponential, and the opposite set-point (-0.1 mWb gives -1.989 A).
//!
//! Tolerances: the loop is sampled every 1 ms (loop gain a = K K_i dt = 0.201 per step with a one-sample ZOH delay
//! from `control::sample(0.0)` + `ctl.step(t0)`), so the discrete recurrence `Phi[k] = Phi[k-1] + a (Phi_sp - Phi[k-2])`
//! holds to machine precision (checked to 1e-6), the delayed continuous exponential `Phi_sp (1 - exp(-(t - dt)/tau))`
//! agrees within 15% of Phi_sp during the rise, and steady state is reached after 10 time constants to 0.1%.

use crate::common::*;
use omp::mag::MU0;

const PHI_SP: f64 = 1e-4;
const N: f64 = 100.0;
const GAP: f64 = 1e-3;
const AREA: f64 = 4e-4;
const KI: f64 = 4e6;

fn reluctance() -> f64 {
    GAP / (MU0 * AREA)
}

fn check(r: &CaseResult, sign: f64) {
    let t = &r.time;
    let n = t.len();
    let flux = channel(r, "Probe", "flux");
    let cur = channel(r, "Coil", "current");
    let u = channel(r, "Regulator", "out");
    let cmd = channel(r, "Drive", "command");

    let i_ss = sign * PHI_SP * reluctance() / N;
    assert_rel_close(flux[n - 1], sign * PHI_SP, 1e-3, "regulated flux");
    assert_rel_close(cur[n - 1], i_ss, 1e-3, "winding current Phi_sp R / N");
    for k in 0..n {
        assert!(
            (u[k] - cmd[k]).abs() < 1e-9 * (1.0 + u[k].abs()),
            "t = {}: controller output {} vs actuator command {}",
            t[k],
            u[k],
            cmd[k]
        );
        assert!(
            (cmd[k] - cur[k]).abs() < 1e-9 * (1.0 + cmd[k].abs()),
            "t = {}: actuator command {} vs winding current {}",
            t[k],
            cmd[k],
            cur[k]
        );
    }
    let dt = t[1] - t[0];
    let a = KI * (N / reluctance()) * dt;
    let tau = 1.0 / (KI * N / reluctance());
    let mut disc = vec![0.0; n];
    for k in 2..n {
        disc[k] = disc[k - 1] + a * (sign * PHI_SP - disc[k - 2]);
    }
    for k in 0..n {
        assert!(
            (flux[k] - disc[k]).abs() < 1e-6 * PHI_SP,
            "t = {}: flux {} vs exact discrete loop {}",
            t[k],
            flux[k],
            disc[k]
        );
        let want = sign * PHI_SP * (1.0 - (-(t[k] - dt).max(0.0) / tau).exp());
        assert!((flux[k] - want).abs() < 0.15 * PHI_SP, "t = {}: flux {} vs delayed exponential {want}", t[k], flux[k]);
    }
}

#[test]
fn flux_probe_signal_regulates_winding_current() {
    let p = demo_id("mag_flux_regulation_loop_0d");
    check(&run(&p, 0), 1.0);

    let mut rev = p.clone();
    let sp = rev.components.iter().find(|c| c.name == "Setpoint").unwrap().id;
    rev.set(sp, "bias", n(-PHI_SP));
    check(&run(&rev, 0), -1.0);
}

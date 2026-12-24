//! Housing reaction of electric machines on a free frame (example `housing_electric_machines`): a PMSM on a resistive
//! load, an induction machine on a sine grid and a solenoid, each with its `housing` interface wired to a free body
//! (no gravity, no joints). The machine torque (force) acts between its rotor (plunger) and its stator, so the total
//! angular (linear) momentum of rotor + frame stays at its initial value: J_f·(ω_f − ω_f0) + J_b·ω_b = 0 about the
//! housing axis, m_p·v_p + m_c·v_c = 0 for the solenoid. The momentum that changes hands is checked to be large
//! (an unwired housing would react on the ground and leave the frame at rest), and the frame must turn against the
//! flywheel. The tolerance 1e-3 of the exchanged momentum covers the 1e-6 kg·m² reaction shaft carried by the frame and
//! the one-step lag of the staggered shaft coupling.

use crate::common::*;

/// Largest |J_f·(ω_f − ω_f0) + J_b·ω_b| over the run against the momentum J_b·max|ω_b| that is exchanged.
fn check_rotary(r: &CaseResult, fly: &str, frame: &str, jf: f64, jb: f64, w0: f64, min_exchange: f64) {
    let wf = channel(r, fly, "speed");
    let wb = channel(r, frame, "angular velocity z");
    let exchanged = wb.iter().fold(0.0f64, |a, x| a.max((jb * x).abs()));
    assert!(
        exchanged > min_exchange,
        "{frame}: only {exchanged} kg·m²/s exchanged with the housing (< {min_exchange})"
    );
    for (k, (a, c)) in wf.iter().zip(&wb).enumerate() {
        let l = jf * (a - w0) + jb * c;
        assert_abs_below(
            l,
            0.0,
            1e-3 * exchanged,
            &format!("{fly}/{frame} sample {k}: momentum (flywheel {a} rad/s, frame {c} rad/s, exchanged {exchanged})"),
        );
    }
    let (a, c) = (*wf.last().unwrap(), *wb.last().unwrap());
    assert!(
        c * (a - w0) < 0.0,
        "{frame}: the frame turns with the flywheel ({c} rad/s, flywheel change {} rad/s)",
        a - w0
    );
}

#[test]
fn housing_reaction_electric_machines_conserve_momentum() {
    let p = demo_id("housing_electric_machines");
    let r = run(&p, 0);
    // PMSM generator on a resistive load brakes the flywheel: J_f·Δω = 0.05·(−20.5) = −1.03 kg·m²/s ends up in the frame
    check_rotary(&r, "FlyPmsm", "FramePmsm", 0.05, 0.05, 100.0, 0.5);
    // induction machine above synchronous speed brakes the flywheel
    check_rotary(&r, "FlyIm", "FrameIm", 0.5, 0.5, 164.9, 0.5);
    // solenoid: plunger (0.05 kg) against the cart (0.5 kg)
    let vc = channel(&r, "Cart", "velocity x");
    let vp = channel(&r, "Plunger", "speed");
    let pmax = vc.iter().fold(0.0f64, |a, x| a.max((0.5 * x).abs()));
    assert!(pmax > 5e-3, "the solenoid exchanges no momentum with the cart: {pmax} kg·m/s");
    for (k, (a, c)) in vp.iter().zip(&vc).enumerate() {
        let l = 0.05 * a + 0.5 * c;
        assert_abs_below(
            l,
            0.0,
            1e-3 * pmax,
            &format!("solenoid sample {k}: momentum (plunger {a} m/s, cart {c} m/s)"),
        );
    }
    assert!(vp.last().unwrap() * vc.last().unwrap() < 0.0, "plunger and cart move the same way");
}

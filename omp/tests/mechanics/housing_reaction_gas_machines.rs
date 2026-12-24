//! Housing reaction of gas machines on a free frame (example `housing_gas_machines`): a radial turbine expanding air from
//! 4 bar to ambient, a motored reciprocating cylinder and a motored rotary engine rotor, each with its `housing`
//! interface wired to a free body (no gravity, no joints). The gas torque acts between the shaft and the housing, so the
//! angular momentum about the housing axis stays at its initial value: J_f·(ω_f − ω_f0) + J_b·ω_b = 0 at every sample.
//! The exchanged momentum J_b·max|ω_b| must be clearly non-zero (an unwired housing leaves the frame at rest). The
//! cylinder's torque pulses average to zero over the adiabatic cycle, so there only the oscillation is required to
//! exist and to balance. Tolerance 1e-3 of the exchanged momentum: the 1e-6 kg·m² reaction shaft on the frame and the
//! one-step lag of the staggered shaft coupling.

use crate::common::*;

fn check(r: &CaseResult, fly: &str, frame: &str, jf: f64, jb: f64, w0: f64, min_exchange: f64) -> (f64, f64) {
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
    (*wf.last().unwrap(), *wb.last().unwrap())
}

#[test]
fn housing_reaction_gas_machines_conserve_momentum() {
    let p = demo_id("housing_gas_machines");
    let r = run(&p, 0);
    // turbine: the flywheel gains speed, the frame turns the other way
    let (wf, wb) = check(&r, "FlyTurbine", "FrameTurbine", 0.01, 0.1, 2000.0, 0.05);
    assert!(wf > 2000.0 && wb < 0.0, "turbine: flywheel {wf} rad/s, frame {wb} rad/s");
    // motored cylinder compressing 1 → 24 bar: the frame swings up to +2 rad/s and returns to zero
    check(&r, "FlyCyl", "FrameCyl", 0.5, 0.5, 157.08, 0.05);
    // motored rotary rotor pumps its ports: the flywheel slows, the frame turns forwards
    let (wf, wb) = check(&r, "FlyRotor", "FrameRotor", 0.5, 0.5, 314.16, 0.5);
    assert!(wf < 314.16 && wb > 0.0, "rotor: flywheel {wf} rad/s, frame {wb} rad/s");
}

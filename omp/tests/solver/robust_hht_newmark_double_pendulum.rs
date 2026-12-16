//! HHT-alpha against Newmark on a constrained, conservative mechanism: the double pendulum (two links, two hinges,
//! released at rest from the horizontal, no friction, no damping).
//!
//! Reference: conservation of mechanical energy. The total energy `E = sum (T + V)` of the two links is constant, and
//! the example starts at rest with the potential energy at its reference, so `E(t) = E(0) = 0`. The kinetic energy
//! reaches about 20 J within the first second, which is the scale of the checks.
//!   - HHT (the example default) is nearly energy-conserving at this step (1 ms): measured drift 1e-3 J over 1 s,
//!     tolerance 0.01 J (5e-4 of the scale).
//!   - The Newmark of the library has numerical damping by default: it may only lose energy, never gain. Measured
//!     loss 0.08 J in 1 s (0.4 % of the scale); the bound is 1.5 % of the scale.
//!   - The two integrators follow the same trajectory: the largest difference of the elbow angle over 1 s is 0.7 % of
//!     its range with the energy loss of Newmark above, so the check is 2 % of the range (the swing is not yet
//!     chaotic within 1 s: the difference stays small).
//! Run time: two runs of 1 s with 1000 steps each.

use crate::common::*;

fn total_energy(r: &CaseResult) -> Vec<f64> {
    let parts: Vec<Vec<f64>> = [
        ("Link1", "kinetic energy"),
        ("Link1", "potential energy (gravity)"),
        ("Link2", "kinetic energy"),
        ("Link2", "potential energy (gravity)"),
    ]
    .iter()
    .map(|(c, n)| channel(r, c, n))
    .collect();
    (0..r.time.len()).map(|i| parts.iter().map(|s| s[i]).sum()).collect()
}

#[test]
fn hht_and_newmark_agree_and_do_not_create_energy_on_a_double_pendulum() {
    let mut elbow: Vec<Vec<f64>> = vec![];
    for integrator in [Integrator::Hht, Integrator::Newmark] {
        let mut p = demo_id("double_pendulum");
        p.study.integrator = integrator;
        p.study.t_end = 1.0;
        let r = run(&p, 0);
        let e = total_energy(&r);
        let ke_max = channel(&r, "Link1", "kinetic energy")
            .iter()
            .zip(channel(&r, "Link2", "kinetic energy"))
            .map(|(a, b)| a + b)
            .fold(0.0_f64, f64::max);
        assert!(ke_max > 5.0, "{integrator:?}: the pendulum must swing (max kinetic energy {ke_max:.3} J)");
        let e0 = e[0];
        assert!(
            e0.abs() < 1e-9 * ke_max,
            "{integrator:?}: the pendulum should start at rest at the potential reference, E(0) = {e0:.3e} J"
        );
        let gain = e.iter().map(|v| v - e0).fold(f64::MIN, f64::max);
        let loss = e.iter().map(|v| e0 - v).fold(f64::MIN, f64::max);
        assert!(gain < 5e-4 * ke_max, "{integrator:?}: energy gained by {gain:.4e} J (scale {ke_max:.2} J)");
        let loss_bound = if integrator == Integrator::Hht { 5e-4 } else { 1.5e-2 };
        assert!(
            loss < loss_bound * ke_max,
            "{integrator:?}: energy lost {loss:.4e} J, more than {:.1e} of the scale {ke_max:.2} J",
            loss_bound
        );
        elbow.push(channel(&r, "Elbow", "relative rotation z (joint frame)"));
    }
    let range = elbow[0].iter().cloned().fold(f64::MIN, f64::max) - elbow[0].iter().cloned().fold(f64::MAX, f64::min);
    assert!(range > 0.5, "the elbow must swing (range {range:.3} rad)");
    let diff = elbow[0].iter().zip(&elbow[1]).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    assert!(diff < 0.02 * range, "HHT and Newmark elbow angles differ by {diff:.4} rad (range {range:.3} rad)");
}

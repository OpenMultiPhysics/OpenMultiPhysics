//! Reaction of a motion link on a free housing: an electromagnet applies the field torque T to the rotor
//! (`body`) and, by Newton's third law, -T to the housing (`stator_body`). Rotor and housing turn about the
//! same revolute axis, the housing is attached to nothing else, and both start at rest, so with no other
//! torque on the pair
//!   J_r w_r + J_s w_s = 0   and   w_s / w_r = -J_r / J_s,
//! while the rotor itself speeds up: w_r(t) = (1/J_r) integral of T dt. Both bodies have their center of mass
//! on the pivot and the field force acts at the pivot, so F on the rotor and -F on the housing cancel and the
//! pair does not translate.
//!
//! Tolerances: the same torque value is applied to both bodies in each step, so the angular momentum cancels up to
//! the constraint-solver residual (1e-6 of the rotor momentum is generous). The rotor speed is compared with the
//! integral of the link's own torque channel to 2% (trapezoid rule on samples every 2.5 ms of a constant torque,
//! plus a possible one-step lag of the staggered field solve).

use crate::common::*;

const J_ROTOR: f64 = 1.0;
const J_HOUSING: f64 = 4.0;
const M_ROTOR: f64 = 2.0;
const M_HOUSING: f64 = 5.0;
const PIVOT_X: f64 = -0.15;

#[test]
fn field_torque_reaction_on_free_housing_conserves_angular_momentum() {
    let p = demo_id("mag_free_housing_reaction");
    let r = run(&p, 0);
    let t = r.time.clone();
    let wr = channel(&r, "Rotor", "angular velocity z");
    let ws = channel(&r, "Housing", "angular velocity z");
    let torque = channel(&r, "TorqueLink", "torque z");
    let fy = channel(&r, "TorqueLink", "force y");
    let n = t.len();
    assert!(n > 10, "expected a transient with several samples, got {n}");

    // The rotor really turns: |J_r w_r| is far from the angular-momentum residual.
    let l_rotor = J_ROTOR * wr[n - 1];
    assert!(l_rotor.abs() > 0.5, "rotor must be driven by the field torque: J_r w_r = {l_rotor} kg m^2/s");

    // The torque is the force at the armature (about 0.15 m from the pivot) times its lever arm: the armature
    // spans x in [-0.03, 0.03] m, so the lever lies between 0.12 and 0.18 m.
    let (tq, f) = (torque[n - 1].abs(), fy[n - 1].abs());
    assert!(f > 50.0, "armature force must be non-zero: |F_y| = {f} N");
    assert!(tq > 0.12 * f && tq < 0.18 * f, "|T_z| = {tq} N m must be |F_y| = {f} N times a lever of 0.12..0.18 m");

    // Total angular momentum stays 0 at every sample, and the speed ratio is -J_r / J_s.
    let l_max = wr.iter().map(|w| (J_ROTOR * w).abs()).fold(0.0, f64::max);
    for k in 0..n {
        let l = J_ROTOR * wr[k] + J_HOUSING * ws[k];
        assert!(l.abs() < 1e-6 * l_max, "t = {}: J_r w_r + J_s w_s = {l:e}, rotor momentum up to {l_max:e}", t[k]);
    }
    let ratio = ws[n - 1] / wr[n - 1];
    close(ratio, -J_ROTOR / J_HOUSING, 1e-6, "speed ratio w_s / w_r");

    // The rotor speed follows the torque that the link reports.
    let mut w_expected = 0.0;
    for k in 1..n {
        w_expected += 0.5 * (torque[k] + torque[k - 1]) * (t[k] - t[k - 1]) / J_ROTOR;
    }
    assert!(rel(wr[n - 1], w_expected) < 0.02, "w_r = {} rad/s vs integral of T / J_r = {w_expected} rad/s", wr[n - 1]);

    // The force acts at the pivot on both bodies: the center of mass of the pair stays on the pivot.
    for (axis, ref0) in [("x", PIVOT_X), ("y", 0.0)] {
        let nm = format!("position {axis}");
        let (xr, xs) = (channel(&r, "Rotor", &nm), channel(&r, "Housing", &nm));
        for k in 0..n {
            let com = (M_ROTOR * xr[k] + M_HOUSING * xs[k]) / (M_ROTOR + M_HOUSING);
            assert!((com - ref0).abs() < 1e-6, "t = {}: center of mass {axis} = {com} m moved from {ref0} m", t[k]);
        }
    }
}

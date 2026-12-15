//! Reaction of a motion link on a free stator shaft: the field torque T acts on the rotor shaft (`shaft`) and
//! -T on the stator shaft (`stator_shaft`). Both shafts are free and start at rest, so
//!   J_r w_r + J_s w_s = 0,   w_s / w_r = -J_r / J_s,   theta_r = T t^2 / (2 J_r) for a constant torque.
//!
//! Tolerances: the same torque value drives both shafts in every step, so the angular momentum cancels up to the
//! solver residual (1e-6 of the rotor momentum). The torque is constant (static mesh, fixed current), so the
//! rotor angle is compared with T t^2 / (2 J_r) built from the link's torque channel to 2%: the shaft's implicit angle
//! update (theta += omega_new dt) overshoots the exact angle by dt / t = 0.5 ms / 50 ms = 1% at the end of the run.

use crate::common::*;

const J_ROTOR: f64 = 1.0;
const J_STATOR: f64 = 4.0;

#[test]
fn field_torque_reaction_on_free_stator_shaft_conserves_angular_momentum() {
    let p = demo_id("mag_free_stator_shaft_reaction");
    let r = run(&p, 0);
    let t = r.time.clone();
    let wr = channel(&r, "RotorShaft", "speed");
    let ws = channel(&r, "StatorShaft", "speed");
    let th_r = channel(&r, "RotorShaft", "angle");
    let th_s = channel(&r, "StatorShaft", "angle");
    let torque = channel(&r, "TorqueLink", "torque z");
    let n = t.len();
    assert!(n > 10, "expected a transient with several samples, got {n}");

    let l_max = wr.iter().map(|w| (J_ROTOR * w).abs()).fold(0.0, f64::max);
    assert!(l_max > 0.5, "rotor must be driven by the field torque: J_r w_r up to {l_max} kg m^2/s");
    for k in 0..n {
        let l = J_ROTOR * wr[k] + J_STATOR * ws[k];
        assert!(l.abs() < 1e-6 * l_max, "t = {}: J_r w_r + J_s w_s = {l:e}, rotor momentum up to {l_max:e}", t[k]);
        let la = J_ROTOR * th_r[k] + J_STATOR * th_s[k];
        assert!(la.abs() < 1e-6 * J_ROTOR * th_r[n - 1].abs(), "t = {}: J_r theta_r + J_s theta_s = {la:e}", t[k]);
    }
    close(ws[n - 1] / wr[n - 1], -J_ROTOR / J_STATOR, 1e-6, "speed ratio w_s / w_r");

    // Constant torque T (negative: the armature is pulled toward the core, to the right of the pivot).
    let t_end = t[n - 1];
    let tq = torque[n - 1];
    assert!(tq < 0.0, "torque about +z must be negative for an armature to the right of the pivot, got {tq}");
    assert_rel_close(th_r[n - 1], tq * t_end * t_end / (2.0 * J_ROTOR), 0.02, "rotor angle T t^2 / (2 J_r)");
    assert_rel_close(wr[n - 1], tq * t_end / J_ROTOR, 0.02, "rotor speed T t / J_r");
}

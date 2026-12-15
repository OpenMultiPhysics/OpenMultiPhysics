//! Two PMSM / FOC drives on one shaft (example `drive_two_pmsm_one_shaft`): each torque-mode controller commands 5 N·m from
//! 0.01 s to 0.3 s, the shaft carries 0.10 kg·m². The torques add: ΣT/J = 10/0.10 = 100 rad/s², so ω(0.3 s) =
//! 100·0.29 = 29 rad/s, the speed of one machine on 0.05 kg·m² (`el_pmsm_torque_flywheel`) to the same history.
//! Each machine delivers 5 N·m and the two torques are equal at every sample. Tolerances: the speed to 1e-3 (the
//! torque-current loop settles within a few time constants of 2.5 ms; the 0.5 ms step and the 1e-4 current-loop error), the
//! torque split to 1e-6 of the torque (the machines and controllers are identical, so the signals are the same),
//! and the single-machine run agrees to 1e-6 relative (the shaft sees ΣT in both).

use crate::common::*;

#[test]
fn two_machines_on_one_shaft_add_their_torques() {
    let p = demo_id("drive_two_pmsm_one_shaft");
    let r = run(&p, 0);
    let wa = last(&r, "Flywheel", "speed");
    // the hold after the pulse (t = 0.3 s … 0.5 s) at 100·(0.3 − 0.01) rad/s
    assert_rel_close(wa, 29.0, 1e-3, "flywheel speed after the torque pulse");
    let ta = channel(&r, "MotorA", "electromagnetic torque");
    let tb = channel(&r, "MotorB", "electromagnetic torque");
    let tmax = ta.iter().fold(0.0f64, |a, x| a.max(*x));
    assert!(tmax > 4.9 && tmax < 5.5, "machine A peak torque {tmax} N·m");
    for k in 0..ta.len() {
        close(ta[k], tb[k], 1e-6 * 5.0, &format!("torque split at t = {}", r.time[k]));
    }
    // one machine on half the inertia gives the same speed history
    let single = demo_id("el_pmsm_torque_flywheel");
    let r1 = run(&single, 0);
    let w1 = channel(&r1, "Flywheel", "speed");
    let w2 = channel(&r, "Flywheel", "speed");
    assert_eq!(w1.len(), w2.len(), "the runs have different output grids");
    for k in 0..w1.len() {
        close(w2[k], w1[k], 1e-6 * 29.0, &format!("speed against the single machine at t = {}", r.time[k]));
    }
}

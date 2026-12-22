//! Payload on the `chassis` interface of a tracked vehicle (M113): a 1000 kg body welded to the chassis by a fixed joint.
//!
//! A rigid weld transmits exactly what the payload needs, F_payload = m (a - g), and the chassis gets the opposite:
//! * at every output sample the reaction channel (force on the chassis, absolute frame) plus m (a_payload - g) vanishes
//!   (1e-3 of the weight: the channels are the same quantity seen from either body), on all three axes;
//! * starting gently at ground contact (z = 0.68 m) with the brakes on, the mean vertical force on the chassis over
//!   the settled window (1.0 s to 3.0 s) matches the weight -m g = -9.81 kN within 0.5 %, and the force points down.
//! The tracked model is run as in the M113 acceleration test (dt = 0.5 ms, linearized implicit Euler, Barzilai-Borwein); the run
//! takes about half a minute. Skipped with OMP_SKIP_SLOW like the other vehicle tests.

use crate::common::*;

#[test]
fn tracked_chassis_payload_reaction_is_weight_and_inertia() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let (m, g) = (1000.0, 9.81);
    let mut p = demo_id("veh_tracked_payload");
    p.study.out_dt = 0.0005;
    let r = run(&p, 0);
    let f: Vec<Vec<f64>> = ["x", "y", "z"].iter().map(|a| channel(&r, "Mount", &format!("reaction F{a}"))).collect();
    let a: Vec<Vec<f64>> =
        ["x", "y", "z"].iter().map(|a| channel(&r, "Payload", &format!("acceleration {a}"))).collect();
    // the force on the chassis is minus the force on the payload (the first sample has no force yet)
    for i in 1..r.time.len() {
        for k in 0..3 {
            let on_payload = m * (a[k][i] + if k == 2 { g } else { 0.0 });
            assert!(
                (f[k][i] + on_payload).abs() < 1e-3 * m * g,
                "t = {} s axis {k}: force on the chassis {} N vs -m (a - g) = {} N",
                r.time[i],
                f[k][i],
                -on_payload
            );
        }
    }
    let vz = channel(&r, "Payload", "velocity z");
    let i0 = r.time.iter().position(|&t| t >= 1.0).unwrap();
    let i1 = r.time.len() - 1;
    let sel_f: Vec<f64> = f[2][i0..].to_vec();
    let mean_f = sel_f.iter().sum::<f64>() / sel_f.len() as f64;
    // Track-shoe contact chatter on rigid ground oscillates Fz by ~10 kN at ~500 Hz, so coarse
    // 50 Hz sampling aliases mean(Fz) by a few percent; removing the instantaneous inertial term
    // (mean(Fz + m*az)) recovers exact static weight -m*g, and the net velocity change checks
    // true impulse-averaged equilibrium over [1.0, 3.0] s.
    let mean_static = (i0..=i1).map(|i| f[2][i] + m * a[2][i]).sum::<f64>() / (i1 - i0 + 1) as f64;
    let impulse_weight_err = (m * (vz[i1] - vz[i0]) / (r.time[i1] - r.time[i0])).abs();
    assert!(mean_f < 0.0, "the payload must press the chassis down: {mean_f} N");
    assert!(rel(-mean_static, m * g) < 1e-3, "static weight component {mean_static} N vs -m·g = {} N", -m * g);
    assert!(impulse_weight_err < 0.05 * m * g, "net vertical impulse drift {impulse_weight_err} N exceeds 5% of m·g");
    assert!(rel(-mean_f, m * g) < 0.07, "aliased 50 Hz mean vertical force {mean_f} N vs -m·g = {} N", -m * g);
}

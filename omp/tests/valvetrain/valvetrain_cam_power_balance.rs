//! Cam torque and power balance: the camshaft work ∫ T·ω dt between two instants with the valve at rest on the base circle
//! is the energy dissipated in the train (the spring work is returned), a small fraction of the absolute work moved
//! during the lifts (and zero for a conservative train, the damping being the only loss).

use crate::common::*;

#[test]
fn spring_work_is_returned_to_the_camshaft() {
    let mut p = demo_id("vt_ohv_pushrod");
    // clean speed range (1000 to 1240 rpm), resolve the torque of every lift
    p.study.t_end = 0.24;
    p.study.out_dt = 1e-4;
    let r = run(&p, 0);
    let t = &r.time;
    let tq = channel(&r, "Cam", "load torque on the shaft");
    let rpm = channel(&r, "Cam", "speed");
    let lift = channel(&r, "Valve", "lift");
    let i0 = (0..t.len()).find(|&i| t[i] >= 0.05 && lift[i].abs() < 0.01).unwrap();
    let i1 = (0..t.len()).rev().find(|&i| lift[i].abs() < 0.01).unwrap();
    let (mut net, mut abs) = (0.0, 0.0);
    for i in i0..i1 {
        let (pa, pb) = (tq[i] * rpm[i] * std::f64::consts::PI / 30.0, tq[i + 1] * rpm[i + 1] * std::f64::consts::PI / 30.0);
        let dt = t[i + 1] - t[i];
        net += 0.5 * (pa + pb) * dt;
        abs += 0.5 * (pa.abs() + pb.abs()) * dt;
    }
    assert!(abs > 10.0, "absolute cam work {abs} J");
    assert!(net.abs() < 0.05 * abs, "net cam work {net} J against {abs} J moved");
    // the damping only dissipates: the net work is not negative beyond the integration error
    assert!(net > -0.02 * abs, "net cam work {net} J");
}

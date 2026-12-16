//! Operational-space controller as gravity compensation: a planar 2R arm in a vertical plane (shoulder 0.8 m high, link 1: 3 kg, 0.5 m,
//! 25 deg upward; link 2: 2 kg, 0.4 m, 45 deg below the horizontal) hangs on two torque motors driven by an Operational-Space Control
//! block that holds the forward-kinematics pose of the start posture (K_p = 100 1/s^2, K_d = 20 1/s). The rigid-body model inside the
//! controller carries the gravity torques, so the arm must not drift: with the +Y axis convention (positive angles pitch down) the
//! torques that balance the arm are
//!   tau1 = -g (m1 x_c1 + m2 x_c2) = -18.33 N m,   tau2 = -g m2 (x_c2 - x_elbow) = -2.77 N m,
//! with the horizontal positions of the link centres x_c1 = l1/2 cos a1, x_c2 = l1 cos a1 + (l2/2) cos a12 and x_elbow = l1 cos a1
//! (a1 = -25 deg, a12 = 45 deg), and the tip stays at (l1 cos a1 + l2 cos a12, 0.8 - l1 sin a1 - l2 sin a12) = (0.736, 0.728) m.
//! Checks: the tip never moves more than 1 mm from its start position (the model of the controller and of the arm are the same
//! rigid chain; the residual is the one-step hold of the torque and the regularisation of the task-space inertia, both far below
//! 1 mm), the start pose is the analytic one (2 mm), the joint angles stay below 2e-3 rad, the settled torques equal the analytic
//! holding torques (2 % and 3 %, the elbow value is the smaller number), and the same arm with the torque commands clamped to zero
//! falls (the tip moves by more than 0.1 m within 0.5 s), so the hold is the controller's work and not an artefact of the model.

use crate::common::*;

fn num_of(p: &Project, comp: &str, key: &str) -> f64 {
    match p.components.iter().find(|c| c.name == comp).unwrap_or_else(|| panic!("no component {comp}")).params.get(key)
    {
        Some(Value::Num(v)) => *v,
        other => panic!("{comp}.{key} = {other:?}"),
    }
}

#[test]
fn osc_holds_a_raised_two_link_arm_without_drift_and_the_arm_falls_without_it() {
    let p = demo_id("robot_two_link_osc_gravity_hold");
    let (m1, m2) = (num_of(&p, "Link1", "mass"), num_of(&p, "Link2", "mass"));
    let g = -p.study.gravity[2];
    let (l1, l2, z0) = (0.5, 0.4, 0.8);
    let (a1, a12) = ((-25.0_f64).to_radians(), 45.0_f64.to_radians());
    let elbow_x = l1 * a1.cos();
    let (xc1, xc2) = (0.5 * l1 * a1.cos(), elbow_x + 0.5 * l2 * a12.cos());
    let tau1 = -g * (m1 * xc1 + m2 * xc2);
    let tau2 = -g * m2 * (xc2 - elbow_x);
    let tip = (elbow_x + l2 * a12.cos(), z0 - l1 * a1.sin() - l2 * a12.sin());
    assert!((tau1 + 18.33).abs() < 0.01 && (tau2 + 2.77).abs() < 0.01, "example constants changed: {tau1} {tau2}");

    let r = run(&p, 0);
    let t = r.time.clone();
    assert!(t[t.len() - 1] >= 2.99);
    let (px, pz) = (channel(&r, "TcpProbe", "position x"), channel(&r, "TcpProbe", "position z"));
    close(px[0], tip.0, 2e-3, "start tip x");
    close(pz[0], tip.1, 2e-3, "start tip z");
    let drift =
        (0..t.len()).map(|i| ((px[i] - px[0]).powi(2) + (pz[i] - pz[0]).powi(2)).sqrt()).fold(0.0_f64, f64::max);
    assert!(drift < 1e-3, "tip drift {drift} m");
    for name in ["Shoulder", "Elbow"] {
        let q = channel(&r, name, "angle");
        assert!(
            q.iter().all(|x| x.abs() < 2e-3),
            "{name} angle up to {}",
            q.iter().fold(0.0_f64, |a, b| a.max(b.abs()))
        );
    }
    // settled torques (mean of the last second)
    let tail: Vec<usize> = (0..t.len()).filter(|&i| t[i] >= 2.0).collect();
    let mean = |y: &[f64]| tail.iter().map(|&i| y[i]).sum::<f64>() / tail.len() as f64;
    assert_rel_close(mean(&channel(&r, "Tau1", "command")), tau1, 0.02, "shoulder command");
    assert_rel_close(mean(&channel(&r, "Tau2", "command")), tau2, 0.03, "elbow command");
    assert_rel_close(mean(&channel(&r, "Shoulder", "torque")).abs(), tau1.abs(), 0.02, "shoulder torque magnitude");
    assert_rel_close(mean(&channel(&r, "Elbow", "torque")).abs(), tau2.abs(), 0.03, "elbow torque magnitude");

    // same arm without torque: it falls
    let mut q = p.clone();
    for name in ["Tau1", "Tau2"] {
        let id = q.components.iter().find(|c| c.name == name).unwrap().id;
        q.set(id, "u_min", n(0.0));
        q.set(id, "u_max", n(0.0));
    }
    q.study.t_end = 0.5;
    let rf = run(&q, 0);
    let (fx, fz) = (channel(&rf, "TcpProbe", "position x"), channel(&rf, "TcpProbe", "position z"));
    let moved =
        (0..fx.len()).map(|i| ((fx[i] - fx[0]).powi(2) + (fz[i] - fz[0]).powi(2)).sqrt()).fold(0.0_f64, f64::max);
    assert!(moved > 0.1, "the unpowered arm moved only {moved} m");
}

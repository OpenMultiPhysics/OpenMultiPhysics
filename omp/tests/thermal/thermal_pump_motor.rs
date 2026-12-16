//! Shaft-driven coolant pump on a DC motor: the steady speed balances the motor torque k·(V − k·ω)/R_a against the
//! pump load P(ω)/ω = P_rated·ω²/ω_rated³ (affinity laws), and the flow rate is proportional to the speed.

use crate::common::*;

#[test]
fn motor_driven_pump_operating_point() {
    let (v, ra, k) = (24.0, 0.5, 0.05);
    let (q_r, n_r, p_r) = (10.0, 3000.0, 50.0);
    let w_r = n_r * std::f64::consts::PI / 30.0;
    let mut b = B::new("Motor pump", "");
    let s = b.add("el_vsource", "Supply", 0.0, 0.0, &[("dc", n(v))]);
    let m = b.add(
        "el_dc_motor",
        "Motor",
        150.0,
        0.0,
        &[("preset", ch("Custom")), ("ra", n(ra)), ("la", n(1e-3)), ("k", n(k))],
    );
    let g = b.add("el_ground", "GND", 75.0, 120.0, &[]);
    let sh = b.add("shaft", "PumpShaft", 300.0, 0.0, &[("inertia", n(1e-3))]);
    let pump = b.add("th_pump", "Pump", 450.0, 0.0, &[("q", n(q_r)), ("n_rated", n(n_r)), ("p_rated", n(p_r))]);
    let ret = b.add(
        "th_flow",
        "Return",
        450.0,
        240.0,
        &[("same_as", Value::Text("Pump".into())), ("rho", n(1070.0)), ("cp", n(3300.0))],
    );
    let a = b.add("th_mass", "TankA", 300.0, 120.0, &[("c", n(3300.0)), ("T0", n(300.0))]);
    let bb = b.add("th_mass", "TankB", 600.0, 120.0, &[("c", n(3300.0)), ("T0", n(300.0))]);
    b.con(s, "p", m, "p");
    b.con(m, "n", g, "p");
    b.con(s, "n", g, "p");
    b.con(m, "shaft", sh, "shaft");
    b.con(pump, "shaft", sh, "shaft");
    b.con(pump, "in", a, "node");
    b.con(pump, "out", bb, "node");
    b.con(ret, "in", bb, "node");
    b.con(ret, "out", a, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 3.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.01;
    let r = run(&p, 0);
    // k·(V − k·ω)/R_a = P_r·ω²/ω_r³
    let c2 = p_r / w_r.powi(3);
    let w = (-(k * k / ra) + ((k * k / ra).powi(2) + 4.0 * c2 * k * v / ra).sqrt()) / (2.0 * c2);
    let rpm = last(&r, "Pump", "speed");
    assert!(
        rel(rpm, w * 30.0 / std::f64::consts::PI) < 0.01,
        "pump speed {rpm} rpm vs {}",
        w * 30.0 / std::f64::consts::PI
    );
    assert!(rel(last(&r, "Pump", "flow rate"), q_r * w / w_r) < 0.01, "flow {}", last(&r, "Pump", "flow rate"));
    assert!(rel(last(&r, "Return", "flow rate"), q_r * w / w_r) < 0.01, "follower flow");
    assert!(
        rel(last(&r, "Pump", "shaft power"), p_r * (w / w_r).powi(3)) < 0.03,
        "shaft power {}",
        last(&r, "Pump", "shaft power")
    );
}

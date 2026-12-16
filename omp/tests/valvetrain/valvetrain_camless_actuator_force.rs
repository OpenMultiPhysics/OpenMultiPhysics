//! Camless electro-hydraulic valve actuator: while the supply spool is open and the valve at rest the chamber pressure is
//! the supply pressure, the force on the valve is (p_supply − p_return)·A, and the valve settles at the static deflection
//! (F − F_0)/k of its spring; when the window ends the chamber drains and the spring closes the valve.
//!
//! Source: static balance of a hydraulic piston against a linear spring, p·A = F_0 + k·x, with no flow through the
//! closed drain and none through the supply orifice at rest (Merritt, Hydraulic Control Systems, ch. 5: a loaded piston
//! reaches the supply pressure when the flow stops). Actuator: piston area 15 mm², supply 120 bar and return 5 bar
//! (gauge), supply open from 20° to 340° of the 720° cycle at 300 rpm of the crankshaft (1800°/s: from 11 ms to 189 ms);
//! valve of 60 g on a 100 N / 30 N/mm spring (damping 25 N·s/m, 30 g spring mass). F = (120 − 5)·10⁵ Pa·15 mm² = 172.5 N,
//! x = (172.5 − 100)/30 = 2.4167 mm. A run of the model gives 2.41667 mm at 170 ms (the supply orifice damps the motion
//! with a time constant of about 25 ms, so the lift settles within 0.1 % of the end value at 170 ms) and a force of
//! 172.50 N with the chamber at 120.0 bar.
//! Tolerances: 0.5 % on the settled lift, force and pressure (the residual of the exponential approach and the orifice
//! pressure term); the valve is closed (lift below 0.01 mm, chamber at 5 bar ± 0.1) at 0.3 s, after the window.

use crate::common::*;

#[test]
fn actuator_force_is_the_pressure_difference_times_the_piston_area() {
    let (area, p_sup, p_ret) = (15e-6, 120e5, 5e5); // m², Pa, Pa
    let (f0, k) = (100.0, 30.0e3); // N, N/m
    let mut b = B::new("camless valve", "");
    let valve = b.add(
        "vt_valve",
        "Valve",
        0.0,
        0.0,
        &[("mass", n(60.0)), ("diameter", n(30.0)), ("k_seat", n(5e5)), ("seat_zeta", n(0.4))],
    );
    let spring = b.add(
        "vt_spring",
        "Spring",
        0.0,
        200.0,
        &[("preload", n(f0)), ("rate", n(k * 1e-3)), ("damping", n(25.0)), ("mass", n(30.0))],
    );
    let act = b.add(
        "vt_actuator",
        "Actuator",
        200.0,
        0.0,
        &[
            ("t_on", n(20.0)),
            ("t_off", n(340.0)),
            ("period", n(720.0)),
            ("speed_drive", ch("Speed function")),
            ("rpm", f(FnSpec::Const { v: 300.0 })),
            ("angle0", n(0.0)),
            ("area", n(15.0)),
            ("v0", n(2.0)),
            ("p_supply", n(120.0)),
            ("p_return", n(5.0)),
        ],
    );
    b.con(spring, "valve", valve, "spring");
    b.con(act, "valve", valve, "actuator");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.3;
    s.dt = 1e-4;
    s.out_dt = 1e-3;
    let r = run(&b.p, 0);
    let lift = channel(&r, "Valve", "lift");
    let force = channel(&r, "Actuator", "force");
    let pres = channel(&r, "Actuator", "pressure"); // bar
    let i = (0..r.time.len())
        .min_by(|&a, &b| (r.time[a] - 0.17).abs().partial_cmp(&(r.time[b] - 0.17).abs()).unwrap())
        .unwrap();
    let f_hold = (p_sup - p_ret) * area;
    let x_eq = (f_hold - f0) / k * 1e3; // mm
    assert!(
        rel(force[i], f_hold) < 5e-3,
        "t = {}: actuator force {} N vs (p_s − p_r)·A = {f_hold} N",
        r.time[i],
        force[i]
    );
    assert!(rel(pres[i], 120.0) < 5e-3, "t = {}: chamber pressure {} bar vs supply 120 bar", r.time[i], pres[i]);
    assert!(rel(lift[i], x_eq) < 5e-3, "t = {}: lift {} mm vs (F − F_0)/k = {x_eq} mm", r.time[i], lift[i]);
    // after the window the drain opens and the spring closes the valve
    let j = r.time.len() - 1;
    assert!(lift[j].abs() < 0.01, "t = {}: lift {} mm after the window", r.time[j], lift[j]);
    assert!((pres[j] - 5.0).abs() < 0.1, "chamber pressure {} bar after the window", pres[j]);
    assert!(
        rel(last(&r, "Valve", "seat force"), f0) < 5e-3,
        "seat force {} N vs preload {f0} N",
        last(&r, "Valve", "seat force")
    );
}

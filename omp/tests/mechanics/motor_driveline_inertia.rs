//! Rotary motor with a driveline (ChLinkMotorRotationDriveline): rotor and stator are 3D bodies joined as a revolute
//! joint, and each side is tied to a 1D shaft. A torque T between the rotor shaft and the stator shaft (torque source)
//! therefore accelerates each side as one rigid inertia, rotor body J_r plus its shaft j_r, and the stator body J_s plus its
//! shaft j_s, in opposite directions: α_r = T/(J_r + j_r), α_s = −T/(J_s + j_s). The angular momentum of the free pair
//! is zero, the shaft speeds equal the body angular velocities, and the motor angle is θ_r − θ_s. Source: Newton–Euler
//! for two coupled rigid rotors; the only inertias are those given in the model.
//!
//! J_r = 0.2, j_r = 0.1, J_s = 0.4, j_s = 0.3 kg·m², T = 2 N·m: at t = 1 s ω_r = 2/0.3 = 6.667 rad/s, ω_s = −2/0.7 =
//! −2.857 rad/s, relative speed 9.524 rad/s and relative angle 4.762 rad. Tolerance 1e-3 (implicit Euler is exact for a
//! constant torque; the angle carries a 0.1 % offset of the first step, so it is checked to 3e-3).
//!
//! Linear variant (ChLinkMotorLinearDriveline) with the guide on ground: a force F on the slider shaft accelerates the
//! slider body M and its shaft m_s together, a = F/(M + m_s), the shaft speed equals the slider velocity, and the force
//! the motor transmits to the slider is M·a. M = 2 kg, m_s = 0.5 kg, F = 5 N: a = 2 m/s², v(1 s) = 2 m/s, motor force 4 N.
//! (Chrono's linear driveline drives the guide-side inner shafts to zero position, so it is only meaningful with a fixed
//! guide, which is why the guide is not a free body here.) Tolerance 1e-3.

use crate::common::*;

#[test]
fn motor_driveline_inertia() {
    let (jr, jsr, js, jss, torque) = (0.2f64, 0.1f64, 0.4f64, 0.3f64, 2.0f64);
    let mut bld = B::new("driveline motor", "");
    let rotor = bld.add(
        "body",
        "Rotor",
        0.0,
        0.0,
        &[("mass_mode", ch("Given mass and inertia")), ("mass", n(1.0)), ("inertia", v3(0.1, 0.1, jr))],
    );
    let stator = bld.add(
        "body",
        "Stator",
        0.0,
        100.0,
        &[("mass_mode", ch("Given mass and inertia")), ("mass", n(1.0)), ("inertia", v3(0.1, 0.1, js))],
    );
    let sr = bld.add("shaft", "RotorShaft", 200.0, 0.0, &[("inertia", n(jsr))]);
    let ss = bld.add("shaft", "StatorShaft", 200.0, 100.0, &[("inertia", n(jss))]);
    let drv =
        bld.add("motor_driveline", "Drive", 100.0, 50.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let src = bld.add("torque_source", "Torque", 300.0, 50.0, &[("torque", f(FnSpec::Const { v: torque }))]);
    bld.con(drv, "rotor", rotor, "frame");
    bld.con(drv, "stator", stator, "frame");
    bld.con(drv, "rotor shaft", sr, "shaft");
    bld.con(drv, "stator shaft", ss, "shaft");
    bld.con(src, "out", sr, "shaft");
    bld.con(src, "stator", ss, "shaft");
    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.1;
    let r = run(&p, 0);

    let t = *r.time.last().unwrap();
    let (a_r, a_s) = (torque / (jr + jsr), -torque / (js + jss));
    let (w_r, w_s) = (last(&r, "Rotor", "angular velocity z"), last(&r, "Stator", "angular velocity z"));
    assert!(rel(w_r, a_r * t) < 1e-3, "rotor speed {w_r} rad/s vs T·t/(J_r + j_r) = {}", a_r * t);
    assert!(rel(w_s, a_s * t) < 1e-3, "stator speed {w_s} rad/s vs −T·t/(J_s + j_s) = {}", a_s * t);
    // shafts follow their bodies
    assert!(rel(last(&r, "RotorShaft", "speed"), w_r) < 1e-6, "rotor shaft speed vs rotor");
    assert!(rel(last(&r, "StatorShaft", "speed"), w_s) < 1e-6, "stator shaft speed vs stator");
    // motor channels: relative speed and angle
    let w_rel = last(&r, "Drive", "speed");
    assert!(rel(w_rel, (a_r - a_s) * t) < 1e-3, "motor speed {w_rel} rad/s vs {}", (a_r - a_s) * t);
    let ang = last(&r, "Drive", "angle");
    assert!(rel(ang, 0.5 * (a_r - a_s) * t * t) < 3e-3, "motor angle {ang} rad vs {}", 0.5 * (a_r - a_s) * t * t);
    // angular momentum of the free pair (bodies + the shafts tied to them) is zero
    let l = (jr + jsr) * w_r + (js + jss) * w_s;
    assert!(l.abs() < 1e-3 * (jr + jsr) * w_r.abs(), "angular momentum {l} kg·m²/s");
}

#[test]
fn motor_driveline_lin_inertia() {
    let (mass, ms, force) = (2.0f64, 0.5f64, 5.0f64);
    let a = force / (mass + ms);
    let mut bld = B::new("linear driveline motor", "");
    let slider = bld.add(
        "body",
        "Slider",
        0.0,
        0.0,
        &[("mass_mode", ch("Given mass and inertia")), ("mass", n(mass)), ("inertia", v3(0.1, 0.1, 0.1))],
    );
    let sh = bld.add("shaft", "SliderShaft", 200.0, 0.0, &[("inertia", n(ms))]);
    let drv =
        bld.add("motor_driveline_lin", "Drive", 100.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let src = bld.add("applied_torque", "Force", 300.0, 0.0, &[("torque", f(FnSpec::Const { v: force }))]);
    bld.con(drv, "slider", slider, "frame");
    bld.con(drv, "slider shaft", sh, "shaft");
    bld.con(src, "shaft", sh, "shaft");
    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.1;
    let r = run(&p, 0);
    let t = *r.time.last().unwrap();
    let v = last(&r, "Slider", "velocity z");
    assert!(rel(v, a * t) < 1e-3, "slider velocity {v} m/s vs F·t/(M + m_s) = {}", a * t);
    assert!(rel(last(&r, "SliderShaft", "speed"), v) < 1e-6, "slider shaft speed vs slider velocity");
    let fm = last(&r, "Drive", "force");
    assert!(rel(fm, mass * a) < 1e-3, "motor force {fm} N vs M·a = {}", mass * a);
}

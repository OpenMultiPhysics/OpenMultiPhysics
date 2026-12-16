//! Rotary drive → ideal gear (ω_out = τ·ω_in, τ in m/rad) → translational shaft → shaft–body translation → free
//! body: a "rack and pinion" built from 1D shafts. With the coordinate x = τ·θ the kinetic energy is
//! ½·(J + τ²·(M + m_s))·θ̇², so an input torque T gives θ̈ = T / (J + τ²·(M + m_s)), a_body = τ·θ̈ and a body force
//! M·a. For a negligible shaft inertia the force on the body tends to T/τ (virtual work T·δθ = F·τ·δθ). The gear is
//! lossless: the torques it exerts on its two shafts do no net work, R₁·ω₁ + R₂·ω₂ = 0, and the work of the input
//! torque ends up as kinetic energy of the pinion, the rack shaft and the body. Source: Lagrange's equation for one
//! generalised coordinate; virtual work.
//!
//! τ = 0.05 m/rad, J = 0.01 kg·m², M = 10 kg, m_s = 0.5 kg, T = 1 N·m: θ̈ = 1/(0.01 + 0.0025·10.5) = 27.586 rad/s²,
//! a = 1.3793 m/s². Tolerances: backward Euler is exact for the velocity under constant torque (0.1 %), the
//! displacement is not checked; the energy check is exact for a linear power ramp (0.2 %).

use crate::common::*;

fn rack(tau: f64, j: f64, ms: f64, mass: f64, torque: f64) -> Project {
    let mut bld = B::new("rack and pinion from shafts", "");
    let slide = bld.add(
        "body",
        "Slide",
        0.0,
        0.0,
        &[("mass_mode", ch("Given mass and inertia")), ("mass", n(mass)), ("inertia", v3(0.1, 0.1, 0.1))],
    );
    let pinion = bld.add("shaft", "Pinion", 100.0, 0.0, &[("inertia", n(j))]);
    let rack = bld.add("shaft", "Rack", 200.0, 0.0, &[("inertia", n(ms))]);
    let gear = bld.add("gear", "Gear", 150.0, 0.0, &[("ratio", n(tau))]);
    let link =
        bld.add("shaft_body_trans", "Link", 250.0, 0.0, &[("axis", v3(1.0, 0.0, 0.0)), ("pos", v3(0.0, 0.0, 0.0))]);
    let drive = bld.add("applied_torque", "Drive", 50.0, 0.0, &[("torque", f(FnSpec::Const { v: torque }))]);
    bld.add("energy_probe", "Energy", 0.0, 100.0, &[]);
    bld.con(gear, "in", pinion, "shaft");
    bld.con(gear, "out", rack, "shaft");
    bld.con(link, "shaft", rack, "shaft");
    bld.con(link, "body", slide, "frame");
    bld.con(drive, "shaft", pinion, "shaft");
    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.01;
    p
}

#[test]
fn shaft_body_trans_gear_ratio() {
    let (tau, j, ms, mass, torque) = (0.05f64, 0.01f64, 0.5f64, 10.0f64, 1.0f64);
    let r = run(&rack(tau, j, ms, mass, torque), 0);
    let alpha = torque / (j + tau * tau * (mass + ms));
    let a = tau * alpha;
    let t_end = *r.time.last().unwrap();
    let v = last(&r, "Slide", "velocity x");
    assert!(rel(v, a * t_end) < 1e-3, "body velocity {v} vs a·t = {}", a * t_end);
    let w = last(&r, "Pinion", "speed");
    assert!(rel(w, alpha * t_end) < 1e-3, "pinion speed {w} vs α·t = {}", alpha * t_end);
    assert!(rel(last(&r, "Rack", "speed"), v) < 1e-3, "rack shaft speed must equal the body velocity");

    // the lossless gear does no net work on its two shafts
    let (r1, r2) = (channel(&r, "Gear", "torque on input"), channel(&r, "Gear", "torque on output"));
    let (w1, w2) = (channel(&r, "Pinion", "speed"), channel(&r, "Rack", "speed"));
    let p_in = torque * w;
    for k in 1..r.time.len() {
        let net = r1[k] * w1[k] + r2[k] * w2[k];
        assert!(
            net.abs() < 1e-3 * p_in.max(1e-9),
            "t = {}: gear net power {net} W (R1·ω1 = {}, R2·ω2 = {})",
            r.time[k],
            r1[k] * w1[k],
            r2[k] * w2[k]
        );
    }

    // work of the input torque = kinetic energy of body + shafts
    let pw = channel(&r, "Drive", "power");
    let work: f64 = pw.windows(2).zip(r.time.windows(2)).map(|(q, t)| 0.5 * (q[0] + q[1]) * (t[1] - t[0])).sum();
    let ke = last(&r, "Energy", "kinetic energy (bodies)") + last(&r, "Energy", "kinetic energy (shafts)");
    assert!(rel(work, ke) < 2e-3, "work {work} J vs kinetic energy {ke} J");
    let ke_exact = 0.5 * (j + tau * tau * (mass + ms)) * (alpha * t_end).powi(2);
    assert!(rel(ke, ke_exact) < 2e-3, "kinetic energy {ke} J vs ½·J_eff·ω² = {ke_exact} J");
}

#[test]
fn shaft_body_trans_force_is_torque_over_ratio() {
    // negligible shaft inertias: the force on the body tends to T/τ (virtual work)
    let (tau, j, ms, mass, torque) = (0.05f64, 1e-4f64, 1e-3f64, 10.0f64, 1.0f64);
    let r = run(&rack(tau, j, ms, mass, torque), 0);
    let acc = last(&r, "Slide", "acceleration x");
    let force = mass * acc;
    let f_exact = torque / tau;
    // the residual shaft inertias reduce the force by the factor M/(M + m_s + J/τ²) = 0.996, hence the 1 % tolerance
    assert!(rel(force, f_exact) < 1e-2, "force on the body {force} N vs T/τ = {f_exact} N");
}

//! Sign of the reaction channels of the shaft–body couplings (ChShaftBodyRotation / ChShaftBodyTranslation): the
//! channel "reaction torque / force on shaft" must be the load the body exerts on the shaft, so that Newton's law of
//! the shaft, J_s·α = T_applied + R_on_shaft, holds, and, by action and reaction, the body is accelerated by −R_on_shaft:
//! J_b·α_b = −R_on_shaft. Source: Newton's second and third law applied to the two rigidly coupled inertias.
//!
//! Rotation: J_b = 2 kg·m², J_s = 0.5 kg·m², T = 5 N·m, α = 5/2.5 = 2 rad/s², so the body carries J_b·α = 4 N·m and the
//! reaction on the shaft is −4 N·m (it opposes the applied torque: 0.5·2 = 5 − 4).
//! Translation: M = 10 kg, m_s = 0.5 kg, F = 21 N, a = 2 m/s², the reaction on the shaft is −M·a = −20 N.
//! Tolerance 1e-3 of the load: the solver gives the constraint multiplier to its linear-solver tolerance.

use crate::common::*;

fn study(p: &mut Project) {
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.1;
}

#[test]
fn shaft_body_rotation_reaction_on_shaft_sign() {
    let (jb, js, t_app) = (2.0f64, 0.5f64, 5.0f64);
    let alpha = t_app / (jb + js);
    let mut bld = B::new("shaft-body rotation", "");
    let body = bld.add(
        "body",
        "Rotor",
        0.0,
        0.0,
        &[("mass_mode", ch("Given mass and inertia")), ("mass", n(1.0)), ("inertia", v3(0.1, 0.1, jb))],
    );
    let sh = bld.add("shaft", "Sh", 100.0, 0.0, &[("inertia", n(js))]);
    let link = bld.add("shaft_body", "Link", 50.0, 0.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let drive = bld.add("applied_torque", "Drive", 150.0, 0.0, &[("torque", f(FnSpec::Const { v: t_app }))]);
    bld.con(link, "shaft", sh, "shaft");
    bld.con(link, "body", body, "frame");
    bld.con(drive, "shaft", sh, "shaft");
    let mut p = bld.p;
    study(&mut p);
    let r = run(&p, 0);
    let (acc_s, red) = (channel(&r, "Sh", "acceleration"), channel(&r, "Link", "reaction torque on shaft"));
    let acc_b = channel(&r, "Rotor", "angular acceleration z");
    for k in 1..r.time.len() {
        assert!(rel(acc_s[k], alpha) < 1e-3, "t = {}: shaft acceleration {} vs {alpha}", r.time[k], acc_s[k]);
        assert!(rel(acc_b[k], alpha) < 1e-3, "t = {}: body acceleration {} vs {alpha}", r.time[k], acc_b[k]);
        assert!(
            (red[k] + jb * alpha).abs() < 1e-3 * jb * alpha,
            "t = {}: reaction torque on the shaft {} N·m vs −J_b·α = {}",
            r.time[k],
            red[k],
            -jb * alpha
        );
        assert!(
            (js * acc_s[k] - (t_app + red[k])).abs() < 1e-3 * t_app,
            "t = {}: J_s·α = {} vs T + R = {}",
            r.time[k],
            js * acc_s[k],
            t_app + red[k]
        );
    }
}

#[test]
fn shaft_body_trans_reaction_on_shaft_sign() {
    let (mass, ms, force) = (10.0f64, 0.5f64, 21.0f64);
    let a = force / (mass + ms);
    let mut bld = B::new("shaft-body translation", "");
    let body = bld.add(
        "body",
        "Cart",
        0.0,
        0.0,
        &[("mass_mode", ch("Given mass and inertia")), ("mass", n(mass)), ("inertia", v3(0.1, 0.1, 0.1))],
    );
    let sh = bld.add("shaft", "Sh", 100.0, 0.0, &[("inertia", n(ms))]);
    let link =
        bld.add("shaft_body_trans", "Link", 50.0, 0.0, &[("axis", v3(1.0, 0.0, 0.0)), ("pos", v3(0.0, 0.0, 0.0))]);
    let drive = bld.add("applied_torque", "Drive", 150.0, 0.0, &[("torque", f(FnSpec::Const { v: force }))]);
    bld.con(link, "shaft", sh, "shaft");
    bld.con(link, "body", body, "frame");
    bld.con(drive, "shaft", sh, "shaft");
    let mut p = bld.p;
    study(&mut p);
    let r = run(&p, 0);
    let (acc_s, red) = (channel(&r, "Sh", "acceleration"), channel(&r, "Link", "reaction force on shaft"));
    let acc_b = channel(&r, "Cart", "acceleration x");
    for k in 1..r.time.len() {
        assert!(rel(acc_s[k], a) < 1e-3, "t = {}: shaft acceleration {} vs {a}", r.time[k], acc_s[k]);
        assert!(rel(acc_b[k], a) < 1e-3, "t = {}: body acceleration {} vs {a}", r.time[k], acc_b[k]);
        assert!(
            (red[k] + mass * a).abs() < 1e-3 * mass * a,
            "t = {}: reaction force on the shaft {} N vs −M·a = {}",
            r.time[k],
            red[k],
            -mass * a
        );
        assert!(
            (ms * acc_s[k] - (force + red[k])).abs() < 1e-3 * force,
            "t = {}: m_s·a = {} vs F + R = {}",
            r.time[k],
            ms * acc_s[k],
            force + red[k]
        );
    }
}

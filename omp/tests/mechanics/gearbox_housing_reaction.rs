//! Gearbox on a 3D housing (ChShaftsGearbox / ChShaftsGearboxAngled): a speed motor turns the input shaft at ω_in,
//! the output shaft is loaded by a constant torque T_L, and the housing body is welded to ground. With ω_out = τ·ω_in
//! prescribed the output shaft is in torque equilibrium, so the gearbox applies R₂ = −T_L to the output and
//! R₁ = −τ·R₂ = τ·T_L to the input (virtual work: R₁·ω_in + R₂·ω_out = 0, the gearbox is lossless). The reaction
//! on the housing closes the angular momentum balance of the gearbox, R_housing = −(R₁·d₁ + R₂·d₂): for parallel
//! shafts (d₁ = d₂ = x) it is T_L·(1 − τ)·x, an external pair (τ < 0) adds the two torques and an internal pair
//! (0 < τ < 1) subtracts them. Source: torque balance of a massless gear train on a support (Chrono shaft
//! documentation, ChShaftsGearbox), virtual work. The shaft_gearbox example uses τ = −0.25, T_L = −5 N·m and finds
//! R₁ = 1.25, R₂ = 5, R_housing = −6.25 N·m.
//!
//! ω_in = 50 rad/s (the shafts start at the consistent speeds), T_L = −5 N·m. Tolerance 1e-3 of the torque scale: the
//! speeds are prescribed consistently, so the multipliers are algebraic (no time-integration error).

use crate::common::*;

const W_IN: f64 = 50.0;
const T_LOAD: f64 = -5.0;

fn gearbox_model(tau: f64, angled: bool) -> Project {
    let mut bld = B::new("gearbox on a welded housing", "");
    let housing = bld.add(
        "body",
        "Housing",
        0.0,
        0.0,
        &[("mass_mode", ch("Given mass and inertia")), ("mass", n(20.0)), ("inertia", v3(0.5, 0.5, 0.5))],
    );
    let weld = bld.add("fixed_joint", "Weld", 50.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0))]);
    let si = bld.add("shaft", "In", 100.0, 0.0, &[("inertia", n(0.01)), ("speed0", n(W_IN))]);
    let so = bld.add("shaft", "Out", 200.0, 0.0, &[("inertia", n(0.5)), ("speed0", n(tau * W_IN))]);
    let gb = if angled {
        bld.add(
            "gearbox",
            "Gb",
            150.0,
            0.0,
            &[
                ("type", ch("Angled (bevel)")),
                ("ratio", n(tau)),
                ("dir1", v3(1.0, 0.0, 0.0)),
                ("dir2", v3(0.0, 1.0, 0.0)),
            ],
        )
    } else {
        bld.add("gearbox", "Gb", 150.0, 0.0, &[("ratio", n(tau)), ("dir", v3(1.0, 0.0, 0.0))])
    };
    let motor = bld.add("motor_speed", "Motor", 100.0, 100.0, &[("speed", f(FnSpec::Const { v: W_IN }))]);
    let load = bld.add("torque_source", "Load", 200.0, 100.0, &[("torque", f(FnSpec::Const { v: T_LOAD }))]);
    bld.con(weld, "A", housing, "frame");
    bld.con(motor, "out", si, "shaft");
    bld.con(gb, "in", si, "shaft");
    bld.con(gb, "out", so, "shaft");
    bld.con(gb, "housing", housing, "frame");
    bld.con(load, "out", so, "shaft");
    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.3;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.02;
    p
}

fn check_torques(r: &CaseResult, tau: f64) {
    let (r1, r2) = (channel(r, "Gb", "torque on input"), channel(r, "Gb", "torque on output"));
    let (w1, w2) = (channel(r, "In", "speed"), channel(r, "Out", "speed"));
    let scale = T_LOAD.abs();
    for k in 1..r.time.len() {
        assert!(
            (w2[k] - tau * W_IN).abs() < 1e-3 * W_IN.abs(),
            "t = {}: output speed {} vs τ·ω_in = {}",
            r.time[k],
            w2[k],
            tau * W_IN
        );
        assert!(
            (r2[k] + T_LOAD).abs() < 1e-3 * scale,
            "t = {}: torque on output {} vs −T_L = {}",
            r.time[k],
            r2[k],
            -T_LOAD
        );
        assert!(
            (r1[k] - tau * T_LOAD).abs() < 1e-3 * scale,
            "t = {}: torque on input {} vs τ·T_L = {}",
            r.time[k],
            r1[k],
            tau * T_LOAD
        );
        let net = r1[k] * w1[k] + r2[k] * w2[k];
        assert!(net.abs() < 1e-3 * scale * W_IN, "t = {}: net power of the lossless gearbox {net} W", r.time[k]);
    }
}

#[test]
fn gearbox_housing_reaction_parallel() {
    for tau in [-0.25f64, 0.5] {
        let r = run(&gearbox_model(tau, false), 0);
        check_torques(&r, tau);
        let expect = T_LOAD * (1.0 - tau);
        let hx = last(&r, "Gb", "reaction torque on housing x");
        assert!(rel(hx, expect) < 1e-3, "τ = {tau}: housing torque {hx} N·m vs T_L·(1 − τ) = {expect}");
        for ax in ["y", "z"] {
            let h = last(&r, "Gb", &format!("reaction torque on housing {ax}"));
            assert!(h.abs() < 1e-3, "τ = {tau}: housing torque {ax} = {h} N·m, expected 0");
        }
        // the weld carries the housing torque
        let tw = last(&r, "Weld", "reaction |T|");
        assert!(rel(tw, expect.abs()) < 1e-3, "τ = {tau}: weld torque {tw} N·m vs {}", expect.abs());
    }
}

#[test]
fn gearbox_housing_reaction_angled() {
    // bevel gearbox, input shaft along x, output shaft along y: R_housing = −(R₁·x + R₂·y) = (−τ·T_L, T_L, 0)
    let tau = 0.5;
    let r = run(&gearbox_model(tau, true), 0);
    check_torques(&r, tau);
    let (ex, ey) = (-tau * T_LOAD, T_LOAD);
    let (hx, hy) = (last(&r, "Gb", "reaction torque on housing x"), last(&r, "Gb", "reaction torque on housing y"));
    let hz = last(&r, "Gb", "reaction torque on housing z");
    assert!((hx - ex).abs() < 1e-3 * T_LOAD.abs(), "housing torque x {hx} N·m vs −τ·T_L = {ex}");
    assert!((hy - ey).abs() < 1e-3 * T_LOAD.abs(), "housing torque y {hy} N·m vs T_L = {ey}");
    assert!(hz.abs() < 1e-3, "housing torque z {hz} N·m, expected 0");
    let tw = last(&r, "Weld", "reaction |T|");
    assert!(rel(tw, ex.hypot(ey)) < 1e-3, "weld torque {tw} N·m vs {}", ex.hypot(ey));
}

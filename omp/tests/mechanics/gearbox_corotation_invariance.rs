//! A gearbox transmits torque only for motion of the shafts relative to its housing: a free housing spinning rigidly
//! with the gearbox shafts, plus a relative speed that satisfies the gear law, ω₂ − d₂·Ω = τ·(ω₁ − d₁·Ω), is a
//! torque-free motion. With no external torque everything must coast at constant speed and the gearbox must transmit
//! zero torque (rigid-body rotation is a null mode of the constraint; angular momentum and kinetic energy are
//! conserved). Source: frame invariance of a kinematic gear constraint; Euler's equations for an isotropic housing.
//!
//! Free isotropic housing (J = 0.5 kg·m², Ω = 20 rad/s about x), input shaft along x at ω₁ = Ω + 10 rad/s, ratio τ = 0.5.
//! Parallel gearbox: output shaft along x at ω₂ = Ω + τ·10 = 25 rad/s. Bevel gearbox: output shaft along y, which the
//! spin about x does not carry, so ω₂ = τ·10 = 5 rad/s. Tolerance 1e-6 rad/s (and N·m): nothing acts on the system,
//! the solver only has to hold the initial state.

use crate::common::*;

const OMEGA: f64 = 20.0;
const REL: f64 = 10.0;
const TAU: f64 = 0.5;

fn model(angled: bool) -> (Project, f64, f64) {
    let mut bld = B::new("free gearbox housing", "");
    let (w_in, w_out) = if angled { (OMEGA + REL, TAU * REL) } else { (OMEGA + REL, OMEGA + TAU * REL) };
    let housing = bld.add(
        "body",
        "Housing",
        0.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(20.0)),
            ("inertia", v3(0.5, 0.5, 0.5)),
            ("angvel", v3(OMEGA, 0.0, 0.0)),
        ],
    );
    let si = bld.add("shaft", "In", 100.0, 0.0, &[("inertia", n(0.01)), ("speed0", n(w_in))]);
    let so = bld.add("shaft", "Out", 200.0, 0.0, &[("inertia", n(0.5)), ("speed0", n(w_out))]);
    let gb = if angled {
        bld.add(
            "gearbox",
            "Gb",
            150.0,
            0.0,
            &[
                ("type", ch("Angled (bevel)")),
                ("ratio", n(TAU)),
                ("dir1", v3(1.0, 0.0, 0.0)),
                ("dir2", v3(0.0, 1.0, 0.0)),
            ],
        )
    } else {
        bld.add("gearbox", "Gb", 150.0, 0.0, &[("ratio", n(TAU)), ("dir", v3(1.0, 0.0, 0.0))])
    };
    bld.con(gb, "in", si, "shaft");
    bld.con(gb, "out", so, "shaft");
    bld.con(gb, "housing", housing, "frame");
    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.5;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.05;
    (p, w_in, w_out)
}

fn coasts(angled: bool) {
    let (p, w_in, w_out) = model(angled);
    let r = run(&p, 0);
    let kind = if angled { "bevel" } else { "parallel" };
    let tol = 1e-6;
    for k in 0..r.time.len() {
        let t = r.time[k];
        let wh = [
            channel(&r, "Housing", "angular velocity x")[k],
            channel(&r, "Housing", "angular velocity y")[k],
            channel(&r, "Housing", "angular velocity z")[k],
        ];
        assert!(
            (wh[0] - OMEGA).abs() < tol && wh[1].abs() < tol && wh[2].abs() < tol,
            "{kind}, t = {t}: housing angular velocity {wh:?} vs ({OMEGA}, 0, 0)"
        );
        let (a, b) = (channel(&r, "In", "speed")[k], channel(&r, "Out", "speed")[k]);
        assert!((a - w_in).abs() < tol, "{kind}, t = {t}: input shaft speed {a} vs {w_in}");
        assert!((b - w_out).abs() < tol, "{kind}, t = {t}: output shaft speed {b} vs {w_out}");
        for name in [
            "torque on input",
            "torque on output",
            "reaction torque on housing x",
            "reaction torque on housing y",
            "reaction torque on housing z",
        ] {
            let v = channel(&r, "Gb", name)[k];
            assert!(v.abs() < tol, "{kind}, t = {t}: {name} = {v} N·m, expected 0");
        }
    }
}

#[test]
fn gearbox_parallel_corotation_is_torque_free() {
    coasts(false);
}

#[test]
fn gearbox_angled_corotation_is_torque_free() {
    coasts(true);
}

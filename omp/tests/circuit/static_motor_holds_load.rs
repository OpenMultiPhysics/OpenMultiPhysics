//! Static study with a motor on a Chrono shaft: the DC operating point gives the stall current V/R_a and the
//! torque k·V/R_a, which acts on the shaft in the static equilibrium. A DC motor on 1 V twists a torsion spring
//! (K = 50 N·m/rad) through a 20:1 gear: θ = 20·k·V/(R_a·K). The static result matches that angle and the end
//! state of a transient run (the back-EMF damps the motion to rest).

use crate::common::*;

const K: f64 = 0.06;
const RA: f64 = 0.5;
const V: f64 = 1.0;
const KS: f64 = 50.0;

fn model(kind: StudyKind) -> Project {
    let mut b = B::new("static motor", "");
    let src = b.add("el_vsource", "V", 0.0, 0.0, &[("dc", n(V))]);
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let m = b.add(
        "el_dc_motor",
        "Motor",
        0.0,
        0.0,
        &[("preset", ch("Custom")), ("ra", n(RA)), ("la", n(1.5e-3)), ("k", n(K))],
    );
    let rotor = b.add("shaft", "MotorShaft", 0.0, 0.0, &[("inertia", n(5e-4))]);
    let gear = b.add("gear", "Gear20", 0.0, 0.0, &[("ratio", n(1.0 / 20.0))]);
    let out = b.add("shaft", "OutShaft", 0.0, 0.0, &[("inertia", n(1e-3))]);
    let spring = b.add("torsion_spring", "Spring", 0.0, 0.0, &[("k", n(KS)), ("c", n(0.0))]);
    b.con(src, "p", m, "p");
    b.con(src, "n", g, "p");
    b.con(m, "n", g, "p");
    b.con(m, "shaft", rotor, "shaft");
    b.con(gear, "in", rotor, "shaft");
    b.con(gear, "out", out, "shaft");
    b.con(spring, "A", out, "shaft");
    let mut p = b.p;
    p.study.kind = kind;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 3.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.01;
    p
}

#[test]
fn static_motor_holds_load() {
    let exact = 20.0 * K * V / RA / KS;
    let rs = run(&model(StudyKind::Static), 0);
    let th_s = last(&rs, "OutShaft", "angle");
    let te_s = last(&rs, "Motor", "electromagnetic torque");
    let rt = run(&model(StudyKind::Transient), 0);
    let th_t = last(&rt, "OutShaft", "angle");
    println!("static {th_s} rad (torque {te_s} N·m), transient end {th_t} rad, analytic {exact} rad");
    assert!(rel(te_s, K * V / RA) < 1e-6, "stall torque {te_s}");
    assert!(rel(th_s, exact) < 0.01, "static angle {th_s} vs {exact}");
    assert!(rel(th_s, th_t) < 0.01, "static {th_s} vs transient {th_t}");
}

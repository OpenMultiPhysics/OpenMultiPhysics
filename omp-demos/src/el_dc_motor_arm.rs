#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// DC motor (24 V / 100 W data) with an H-bridge and cascaded speed / current PI control lifting a Chrono arm through a 20:1 gear.
pub fn build() -> Project {
    let mut b = B::new(
        "DC motor lifting a Chrono arm",
        "Electric drive co-simulated with Chrono: a 24 V supply, an H-bridge (averaged) and a DC drive controller (speed PI → current PI with back-EMF feedforward) run a permanent-magnet DC motor. Through a 20:1 gear (Chrono shaft elements) the motor raises a 2 kg, 0.5 m arm on a hinge against gravity (ChShaftBodyRotation) and then holds it. The motor torque computed by the circuit is applied to the Chrono shaft in every step; the shaft speed is read back for the controller and the back-EMF.",
    );
    let vdc = b.add("el_vsource", "Vsupply", 60.0, 120.0, &[("dc", n(24.0))]);
    let hb = b.add("el_hbridge", "HBridge", 240.0, 120.0, &[("fsw", n(20e3))]);
    let g = b.add("el_ground", "GND", 60.0, 260.0, &[]);
    let m = b.add("el_dc_motor", "Motor", 420.0, 120.0, &[]);
    let ctl = b.add(
        "el_dc_ctrl",
        "DriveCtrl",
        340.0,
        20.0,
        &[("ref", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.2, 0.0], [0.3, 100.0], [0.8, 100.0], [0.9, 0.0], [2.0, 0.0]] })), ("j_est", n(9.2e-4)), ("i_max", n(8.0))],
    );
    let rotor = b.add("shaft", "MotorShaft", 580.0, 40.0, &[("inertia", n(5e-4))]);
    let gear = b.add("gear", "Gear20", 720.0, 120.0, &[("ratio", n(1.0 / 20.0))]);
    let out = b.add("shaft", "ArmShaft", 860.0, 40.0, &[("inertia", n(1e-3))]);
    let sb = b.add("shaft_body", "ShaftToArm", 1000.0, 120.0, &[("axis", v3(0.0, -1.0, 0.0))]);
    let arm = b.add("body", "Arm", 1140.0, 40.0, &[("mass", n(2.0)), ("pos", v3(0.25, 0.0, 0.0))]);
    b.set_geom(arm, box_asset("Arm", [0.0; 3], [0.5, 0.04, 0.04], [0.0; 3]));
    let hinge = b.add("revolute", "Hinge", 1140.0, 200.0, &[("axis", v3(0.0, 1.0, 0.0)), ("pos", v3(0.0, 0.0, 0.0))]);
    let gnd = b.add("ground", "Frame", 1280.0, 200.0, &[]);
    b.con(vdc, "p", hb, "dcp");
    b.con(vdc, "n", g, "p");
    b.con(hb, "dcn", g, "p");
    b.con(hb, "a", m, "p");
    b.con(hb, "b", m, "n");
    b.con(ctl, "meas", m, "sense");
    b.con(ctl, "cmd", hb, "cmd");
    b.con(m, "shaft", rotor, "shaft");
    b.con(gear, "in", rotor, "shaft");
    b.con(gear, "out", out, "shaft");
    b.con(sb, "shaft", out, "shaft");
    b.con(sb, "body", arm, "frame");
    b.con(hinge, "A", arm, "frame");
    b.con(hinge, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 1.5;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    b.p
}

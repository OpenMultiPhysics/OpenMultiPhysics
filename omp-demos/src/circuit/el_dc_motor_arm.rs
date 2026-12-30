use crate::prelude::*;
use BoolOpOrMod::Union;

/// Gearbox and motor on a post behind the hinge of the arm (the hinge axis is y at the origin).
fn drive_stand_asset() -> GeometryAsset {
    let bar = |c: [f64; 3], s: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(s), rot_deg: pv3([0.0; 3]) };
    let cyl = |y0: f64, y1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, y0, 0.0]), b: pv3([0.0, y1, 0.0]), radius: pnum(r) };
    cad_csg(
        "DriveStand",
        vec![
            ("Base plate", Union, bar([0.0, -0.12, -0.46], [0.24, 0.20, 0.02])),
            ("Post", Union, bar([0.0, -0.085, -0.25], [0.06, 0.05, 0.42])),
            ("Gearbox", Union, bar([0.0, -0.085, 0.0], [0.10, 0.065, 0.10])),
            ("Motor flange", Union, cyl(-0.128, -0.11, 0.042)),
            ("Motor", Union, cyl(-0.22, -0.12, 0.034)),
            ("Motor end cap", Union, cyl(-0.232, -0.215, 0.026)),
            ("Output shaft", Union, cyl(-0.06, 0.02, 0.0085)),
        ],
    )
}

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
    let gear = b.add(
        "gear",
        "Gear20",
        720.0,
        120.0,
        &[
            ("sizing", ch("Module & teeth")),
            ("tooth_form", ch("Spur")),
            ("internal", yes()),
            ("teeth_in", i(20)),
            ("teeth_out", i(400)),
            ("module_mm", n(1.0)),
            ("pressure_angle_deg", n(20.0)),
            ("face_width_mm", n(12.0)),
            ("backlash_mm", n(0.05)),
            ("tip_relief_um", n(8.0)),
            ("tip_relief_b_um", n(8.0)),
            ("lead_crowning_um", n(5.0)),
        ],
    );
    let out = b.add("shaft", "ArmShaft", 860.0, 40.0, &[("inertia", n(1e-3))]);
    let sb = b.add("shaft_body", "ShaftToArm", 1000.0, 120.0, &[("axis", v3(0.0, -1.0, 0.0))]);
    // the drawn link does not set the mass properties: they are those of a 0.5 x 0.04 x 0.04 m bar
    let arm = b.add(
        "body",
        "Arm",
        1140.0,
        40.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(2.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(2.0 / 12.0 * 0.0032, 2.0 / 12.0 * 0.2516, 2.0 / 12.0 * 0.2516)),
            ("pos", v3(0.25, 0.0, 0.0)),
        ],
    );
    import_step(&mut b, arm, "arm_link_500y");
    let stand = b.add("body", "Stand", 1280.0, 320.0, &[("fixed", yes()), ("collide", no())]);
    b.set_geom(stand, drive_stand_asset());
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

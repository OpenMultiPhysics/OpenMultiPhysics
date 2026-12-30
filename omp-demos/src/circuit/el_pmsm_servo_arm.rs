use crate::prelude::*;
use BoolOpOrMod::Union;

/// Servo gearbox and motor on a column behind the hinge of the arm (the hinge axis is y at the origin).
fn drive_stand_asset() -> GeometryAsset {
    let bar = |c: [f64; 3], s: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(s), rot_deg: pv3([0.0; 3]) };
    let cyl = |y0: f64, y1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, y0, 0.0]), b: pv3([0.0, y1, 0.0]), radius: pnum(r) };
    cad_csg(
        "DriveStand",
        vec![
            ("Base plate", Union, bar([0.0, -0.13, -0.61], [0.32, 0.26, 0.025])),
            ("Column", Union, bar([0.0, -0.10, -0.33], [0.09, 0.08, 0.56])),
            ("Gearbox", Union, cyl(-0.14, -0.035, 0.07)),
            ("Motor", Union, bar([0.0, -0.20, 0.0], [0.09, 0.13, 0.09])),
            ("Encoder", Union, cyl(-0.295, -0.26, 0.032)),
            ("Output flange", Union, cyl(-0.04, -0.018, 0.038)),
            ("Hinge pin", Union, cyl(-0.025, 0.02, 0.011)),
        ],
    )
}

/// PMSM servo: trapezoidal speed profile swinging a 10 kg arm through a 10:1 gear against gravity.
pub fn build() -> Project {
    let mut b = B::new(
        "PMSM servo swinging a robot arm",
        "Motion control study: a PMSM under FOC speed control follows a trapezoidal speed profile (±300 rpm motor, 10:1 Chrono gear) that swings a 10 kg, 0.6 m arm about a horizontal hinge up by about 1.2 rad and back. The gravity torque on the motor changes with the arm angle (up to 2.9 N·m), so the q-axis current follows the arm position while the speed loop keeps the profile; during the down stroke the motor brakes (generating). Chrono: shafts, gear, ChShaftBodyRotation, revolute hinge.",
    );
    let vdc = b.add("el_vsource", "Vdc", 60.0, 120.0, &[("dc", n(540.0))]);
    let inv = b.add("el_inverter3", "Inverter", 240.0, 120.0, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
    let g = b.add("el_ground", "GND", 60.0, 260.0, &[]);
    let m = b.add("el_pmsm", "Motor", 420.0, 120.0, &[]);
    let profile = FnSpec::Table { pts: vec![[0.0, 0.0], [0.1, 0.0], [0.2, 300.0], [0.5, 300.0], [0.6, 0.0], [0.9, 0.0], [1.0, -300.0], [1.3, -300.0], [1.4, 0.0], [1.8, 0.0]] };
    let foc = b.add("el_foc", "Servo", 340.0, 20.0, &[("mode", ch("Speed")), ("ref", f(profile)), ("alpha_c", n(400.0)), ("alpha_s", n(25.0)), ("j_est", n(0.014)), ("i_max", n(12.0))]);
    let rotor = b.add("shaft", "MotorShaft", 580.0, 40.0, &[("inertia", n(2e-3))]);
    let gear = b.add(
        "gear",
        "Gear10",
        720.0,
        120.0,
        &[
            ("sizing", ch("Module & teeth")),
            ("tooth_form", ch("Helical")),
            ("internal", yes()),
            ("teeth_in", i(20)),
            ("teeth_out", i(200)),
            ("module_mm", n(1.5)),
            ("pressure_angle_deg", n(20.0)),
            ("helix_angle_deg", n(15.0)),
            ("face_width_mm", n(18.0)),
            ("backlash_mm", n(0.06)),
            ("tip_relief_um", n(10.0)),
            ("tip_relief_b_um", n(10.0)),
            ("profile_crowning_um", n(3.0)),
            ("lead_crowning_um", n(6.0)),
        ],
    );
    let out = b.add("shaft", "ArmShaft", 860.0, 40.0, &[("inertia", n(1e-3))]);
    let sb = b.add("shaft_body", "ShaftToArm", 1000.0, 120.0, &[("axis", v3(0.0, -1.0, 0.0))]);
    // the drawn link does not set the mass properties: they are those of a 0.6 x 0.05 x 0.05 m bar
    let arm = b.add(
        "body",
        "Arm",
        1140.0,
        40.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(10.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(10.0 / 12.0 * 0.005, 10.0 / 12.0 * 0.3625, 10.0 / 12.0 * 0.3625)),
            ("pos", v3(0.3, 0.0, 0.0)),
        ],
    );
    import_step(&mut b, arm, "joint_eye_link_600");
    let stand = b.add("body", "Stand", 1280.0, 320.0, &[("fixed", yes()), ("collide", no())]);
    b.set_geom(stand, drive_stand_asset());
    let hinge = b.add("revolute", "Hinge", 1140.0, 200.0, &[("axis", v3(0.0, 1.0, 0.0)), ("pos", v3(0.0, 0.0, 0.0))]);
    let gnd = b.add("ground", "Frame", 1280.0, 200.0, &[]);
    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", g, "p");
    b.con(inv, "dcn", g, "p");
    b.con(inv, "a", m, "a");
    b.con(inv, "b", m, "b");
    b.con(inv, "c", m, "c");
    b.con(foc, "meas", m, "sense");
    b.con(foc, "cmd", inv, "cmd");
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
    s.t_end = 1.8;
    s.dt = 5e-4;
    s.out_dt = 5e-3;
    b.p
}

use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

/// A free body for the driveline motors: no joints, mass and inertia given, the shape drawn only.
fn part(b: &mut B, x: f32, y: f32, mass: f64, j: f64, shape: GeometryAsset) -> u32 {
    let params = [("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(mass)), ("inertia", v3(j, j, j))];
    let id = b.add("body", &shape.name, x, y, &params);
    b.set_geom(id, shape);
    id
}

/// Motor casing about the x axis with a quarter cut away, so that the rotor shows.
fn stator_asset() -> GeometryAsset {
    let cyl =
        |x0: f64, x1: f64, r: f64| GeomOp::Cylinder { a: pv3([x0, 0.0, 0.0]), b: pv3([x1, 0.0, 0.0]), radius: pnum(r) };
    let bx =
        |center: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(center), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    cad_csg(
        "Stator",
        vec![
            ("Casing", Union, cyl(-0.11, 0.11, 0.12)),
            ("Feet", Union, bx([0.0, 0.0, -0.115], [0.18, 0.22, 0.03])),
            ("Inside", Subtract, cyl(-0.09, 0.09, 0.098)),
            ("Shaft bore", Subtract, cyl(-0.13, 0.13, 0.028)),
            ("Cutaway", Subtract, bx([0.0, -0.1, 0.1], [0.3, 0.2, 0.2])),
        ],
    )
}

/// Wound rotor on its shaft with the output disc, inside the casing.
fn rotor_asset() -> GeometryAsset {
    let cyl =
        |x0: f64, x1: f64, r: f64| GeomOp::Cylinder { a: pv3([x0, 0.0, 0.0]), b: pv3([x1, 0.0, 0.0]), radius: pnum(r) };
    let slot =
        |deg: f64| GeomOp::Box { center: pv3([0.0; 3]), size: pv3([0.14, 0.18, 0.014]), rot_deg: pv3([deg, 0.0, 0.0]) };
    cad_csg(
        "Rotor",
        vec![
            ("Armature", Union, cyl(-0.075, 0.075, 0.08)),
            ("Slot 1", Subtract, slot(0.0)),
            ("Slot 2", Subtract, slot(45.0)),
            ("Slot 3", Subtract, slot(90.0)),
            ("Slot 4", Subtract, slot(135.0)),
            ("Core", Union, cyl(-0.075, 0.075, 0.05)),
            ("Shaft", Union, cyl(-0.15, 0.17, 0.022)),
            ("Output disc", Union, cyl(0.15, 0.175, 0.07)),
        ],
    )
}

/// Bed of the linear motor along x, drawn 3 m along y, where the motor is on the model.
fn guide_asset() -> GeometryAsset {
    let bx = |y: f64, z: f64, w: f64, h: f64| GeomOp::Box {
        center: pv3([0.0, y, z]),
        size: pv3([1.2, w, h]),
        rot_deg: pv3([0.0; 3]),
    };
    cad_union(
        "Guide",
        vec![
            ("Bed", bx(3.0, -0.07, 0.24, 0.04)),
            ("Rail left", bx(2.93, -0.035, 0.03, 0.04)),
            ("Rail right", bx(3.07, -0.035, 0.03, 0.04)),
        ],
    )
}

/// Moving carriage on the two rails of the bed, drawn towards the rear end: it travels 0.83 m against the bed.
fn slider_asset() -> GeometryAsset {
    let bx =
        |center: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(center), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    cad_csg(
        "Slider",
        vec![
            ("Carriage", Union, bx([-0.45, 3.0, 0.015], [0.2, 0.22, 0.09])),
            ("Rail groove left", Subtract, bx([-0.45, 2.93, -0.03], [0.3, 0.034, 0.034])),
            ("Rail groove right", Subtract, bx([-0.45, 3.07, -0.03], [0.3, 0.034, 0.034])),
            ("Force flange", Union, bx([-0.36, 3.0, 0.08], [0.02, 0.1, 0.05])),
        ],
    )
}

/// Driveline motors (rotary and linear) whose rotor and stator, slider and guide are all free 3D bodies, driven by a 1D
/// torque (force) applied between the rotor shaft and the stator shaft. Equal and opposite reactions:
/// rotary: ω_rotor = T·t/J_r, ω_stator = −T·t/J_s (shafts nearly massless);
/// linear: v_slider = F·t/m_s, v_guide = −F·t/m_g.
pub fn build() -> Project {
    let mut b = B::new(
        "Driveline motors on free bodies - rotor against stator, slider against guide",
        "Lane 1: a rotary driveline motor between a rotor body (0.02 kg·m² about x) and a stator body (0.05 kg·m²), both free, no gravity. A 2 N·m torque source acts between the rotor shaft and the stator shaft (both 1 µkg·m²). The rotor turns forwards and the stator backwards: ω_rotor = T·t/J_r = 100 rad/s² · t (49.998 rad/s at 0.5 s) and ω_stator = −T·t/J_s = −40 rad/s² · t (−20.00 rad/s). The motor speed is the relative speed, 70 rad/s, and the angular momentum J_r·ω_r + J_s·ω_s = 0 at every instant. \
Lane 2: a linear driveline motor (prismatic) between a 2 kg slider and a 6 kg guide, free, no gravity. A 10 N force source acts between the slider shaft and the guide shaft (the translational shaft inertias are 1 µkg). The slider accelerates at F/m_s = 5 m/s² (2.50 m/s at 0.5 s), the guide recoils at F/m_g = 1.667 m/s² (−0.833 m/s); the relative speed is 3.33 m/s and the motor reads the 10 N force. The bed and carriage of this lane are drawn 3 m along y, where the motor sits.",
    );
    // lane 1: rotary
    let rotor = part(&mut b, 420.0, 20.0, 1.0, 0.02, rotor_asset());
    let stator = part(&mut b, 420.0, 260.0, 1.0, 0.05, stator_asset());
    let spindle = b.add(
        "motor_driveline",
        "Spindle",
        420.0,
        140.0,
        &[
            ("axis", v3(1.0, 0.0, 0.0)),
            ("axis_mode", ch("Absolute")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    let rs = b.add("shaft", "RShaft", 200.0, 60.0, &[("inertia", n(1e-6))]);
    let ss = b.add("shaft", "SShaft", 200.0, 220.0, &[("inertia", n(1e-6))]);
    let drive = b.add("torque_source", "Drive", 40.0, 140.0, &[("torque", fc(2.0))]);
    b.con(spindle, "rotor", rotor, "frame");
    b.con(spindle, "stator", stator, "frame");
    b.con(spindle, "rotor shaft", rs, "shaft");
    b.con(spindle, "stator shaft", ss, "shaft");
    b.con(drive, "out", rs, "shaft");
    b.con(drive, "stator", ss, "shaft");
    // lane 2: linear
    let slider = part(&mut b, 420.0, 420.0, 2.0, 0.01, slider_asset());
    let guide = part(&mut b, 420.0, 660.0, 6.0, 0.04, guide_asset());
    let rail = b.add(
        "motor_driveline_lin",
        "Rail",
        420.0,
        540.0,
        &[
            ("axis", v3(1.0, 0.0, 0.0)),
            ("axis_mode", ch("Absolute")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 3.0, 0.0)),
        ],
    );
    let sls = b.add("shaft", "SlideShaft", 200.0, 460.0, &[("inertia", n(1e-6))]);
    let gds = b.add("shaft", "GuideShaft", 200.0, 620.0, &[("inertia", n(1e-6))]);
    let push = b.add("torque_source", "Push", 40.0, 540.0, &[("torque", fc(10.0))]);
    b.con(rail, "slider", slider, "frame");
    b.con(rail, "guide", guide, "frame");
    b.con(rail, "slider shaft", sls, "shaft");
    b.con(rail, "guide shaft", gds, "shaft");
    b.con(push, "out", sls, "shaft");
    b.con(push, "stator", gds, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.5;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}

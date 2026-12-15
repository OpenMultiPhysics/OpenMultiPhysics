#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// A free body for the driveline motors: no joints, mass and inertia given, with a box geometry.
fn part(b: &mut B, name: &str, x: f32, y: f32, mass: f64, j: f64) -> u32 {
    let id = b.add("body", name, x, y, &[("mass_mode", ch("Given mass and inertia")), ("mass", n(mass)), ("inertia", v3(j, j, j))]);
    b.set_geom(id, box_asset(name, [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    id
}

/// Driveline motors (rotary and linear) whose rotor and stator, slider and guide are all free 3D bodies, driven by a 1D
/// torque (force) applied between the rotor shaft and the stator shaft. Equal and opposite reactions:
/// rotary: ω_rotor = T·t/J_r, ω_stator = −T·t/J_s (shafts nearly massless);
/// linear: v_slider = F·t/m_s, v_guide = −F·t/m_g.
pub fn build() -> Project {
    let mut b = B::new(
        "Driveline motors on free bodies - rotor against stator, slider against guide",
        "Lane 1: a rotary driveline motor between a rotor body (0.02 kg·m² about x) and a stator body (0.05 kg·m²), both free, no gravity. A 2 N·m torque source acts between the rotor shaft and the stator shaft (both 1 µkg·m²). The rotor turns forwards and the stator backwards: ω_rotor = T·t/J_r = 100 rad/s² · t (49.998 rad/s at 0.5 s) and ω_stator = −T·t/J_s = −40 rad/s² · t (−20.00 rad/s). The motor speed is the relative speed, 70 rad/s, and the angular momentum J_r·ω_r + J_s·ω_s = 0 at every instant. \
Lane 2: a linear driveline motor (prismatic) between a 2 kg slider and a 6 kg guide, free, no gravity. A 10 N force source acts between the slider shaft and the guide shaft (the translational shaft inertias are 1 µkg). The slider accelerates at F/m_s = 5 m/s² (2.50 m/s at 0.5 s), the guide recoils at F/m_g = 1.667 m/s² (−0.833 m/s); the relative speed is 3.33 m/s and the motor reads the 10 N force.",
    );
    // lane 1: rotary
    let rotor = part(&mut b, "Rotor", 420.0, 20.0, 1.0, 0.02);
    let stator = part(&mut b, "Stator", 420.0, 260.0, 1.0, 0.05);
    let spindle = b.add("motor_driveline", "Spindle", 420.0, 140.0, &[("axis", v3(1.0, 0.0, 0.0)), ("axis_mode", ch("Absolute")), ("loc_mode", ch("Absolute")), ("pos", v3(0.0, 0.0, 0.0))]);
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
    let slider = part(&mut b, "Slider", 420.0, 420.0, 2.0, 0.01);
    let guide = part(&mut b, "Guide", 420.0, 660.0, 6.0, 0.04);
    let rail = b.add("motor_driveline_lin", "Rail", 420.0, 540.0, &[("axis", v3(1.0, 0.0, 0.0)), ("axis_mode", ch("Absolute")), ("loc_mode", ch("Absolute")), ("pos", v3(0.0, 3.0, 0.0))]);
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

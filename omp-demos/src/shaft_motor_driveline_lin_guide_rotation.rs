#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// A linear driveline motor turns as one rigid unit about its axis: the prismatic joint locks the rotation of the slider
/// and the guide, and the guide rotation shaft is the 1D image of that rotation. A torque T on the guide rotation shaft
/// (J_shaft) then accelerates the slider, the guide and the shaft together: dω/dt = T/(I_slider + I_guide + J_shaft).
pub fn build() -> Project {
    let mut b = B::new(
        "Linear driveline motor - rotation of the guide shaft",
        "A linear driveline motor between a 2 kg slider (0.01 kg·m² about x) and a 6 kg guide (0.04 kg·m²), both free, no gravity. The prismatic joint locks the relative rotation, so the rotation shaft of the guide (0.01 kg·m²) turns with the two bodies. A 0.5 N·m torque source on that shaft, the other end unconnected (the torsional reference is the ground), accelerates the whole unit at T/(I_slider + I_guide + J_shaft) = 0.5/0.06 = 8.33 rad/s²: after 0.5 s the slider, the guide and the shaft all turn at 4.167 rad/s, and the angular momentum (0.06 kg·m² · 4.167 rad/s = 0.25 N·m·s) equals T·t.",
    );
    let slider = b.add("body", "Slider", 420.0, 20.0, &[("mass_mode", ch("Given mass and inertia")), ("mass", n(2.0)), ("inertia", v3(0.01, 0.01, 0.01))]);
    let guide = b.add("body", "Guide", 420.0, 260.0, &[("mass_mode", ch("Given mass and inertia")), ("mass", n(6.0)), ("inertia", v3(0.04, 0.04, 0.04))]);
    b.set_geom(slider, box_asset("Slider", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    b.set_geom(guide, box_asset("Guide", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let rail = b.add("motor_driveline_lin", "Rail", 420.0, 140.0, &[("axis", v3(1.0, 0.0, 0.0)), ("axis_mode", ch("Absolute")), ("loc_mode", ch("Absolute")), ("pos", v3(0.0, 0.0, 0.0))]);
    let sls = b.add("shaft", "SlideShaft", 200.0, 40.0, &[("inertia", n(1e-6))]);
    let gds = b.add("shaft", "GuideShaft", 200.0, 140.0, &[("inertia", n(1e-6))]);
    let grs = b.add("shaft", "GuideRot", 200.0, 240.0, &[("inertia", n(0.01))]);
    let tw = b.add("torque_source", "Twist", 40.0, 240.0, &[("torque", fc(0.5))]);
    b.con(rail, "slider", slider, "frame");
    b.con(rail, "guide", guide, "frame");
    b.con(rail, "slider shaft", sls, "shaft");
    b.con(rail, "guide shaft", gds, "shaft");
    b.con(rail, "guide rot. shaft", grs, "shaft");
    b.con(tw, "out", grs, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.5;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}

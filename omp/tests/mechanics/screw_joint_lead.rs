//! Screw joint: the nut advances by one pitch per turn, Δz = pitch·Δθ/2π (a body sinking under
//! gravity on a vertical screw).

use crate::common::*;

#[test]
fn screw_joint_lead() {
    let pitch = 0.01;
    let mut bld = B::new("screw", "");
    let nut = bld.add("body", "Nut", 100.0, 0.0, &[("density", n(7800.0))]);
    bld.set_geom(nut, cyl_asset("Nut", [0.0, 0.0, -0.015], [0.0, 0.0, 0.015], 0.05));
    let sc = bld.add(
        "screw",
        "Thread",
        0.0,
        0.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0)), ("pitch", n(pitch))],
    );
    bld.con(sc, "A", nut, "frame");
    let mut p = bld.p;
    p.study.t_end = 0.5;
    let r = run(&p, 0);
    let z = channel(&r, "Nut", "position z");
    let wz = channel(&r, "Nut", "angular velocity z");
    let vz = channel(&r, "Nut", "velocity z");
    let k = r.time.len() - 1;
    assert!(z[k] < -1e-4, "the nut does not move: z = {}", z[k]);
    assert!(
        rel(vz[k].abs(), pitch * wz[k].abs() / (2.0 * std::f64::consts::PI)) < 1e-3,
        "v = {} vs pitch·ω/2π = {}",
        vz[k],
        pitch * wz[k] / (2.0 * std::f64::consts::PI)
    );
}

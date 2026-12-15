//! Guide rotation shaft of the linear driveline motor (example `shaft_motor_driveline_lin_guide_rotation`). The prismatic
//! joint locks the rotation of slider and guide, and 'guide rot. shaft' is the 1D image of that rotation, so a torque T
//! on it accelerates slider, guide and shaft together: ω = T·t/(I_slider + I_guide + J_shaft) = 0.5·t/0.06 (4.167 rad/s at
//! 0.5 s), the same for all three at every instant. Tolerance 1e-3 of the final speed for equal speeds and for the
//! value (the 1e-6 shafts shift it by 1.6e-5 relative); the rotation of a 1 ms step is resolved well within that.

use crate::common::*;

#[test]
fn guide_rotation_shaft_turns_with_the_bodies() {
    let p = demo_id("shaft_motor_driveline_lin_guide_rotation");
    let r = run(&p, 0);
    let (tq, inertia) = (0.5, 0.01 + 0.04 + 0.01);
    let t = *r.time.last().unwrap();
    let w = tq * t / inertia;
    let ws = channel(&r, "Slider", "angular velocity x");
    let wg = channel(&r, "Guide", "angular velocity x");
    let wr = channel(&r, "GuideRot", "speed");
    assert_rel_close(*wg.last().unwrap(), w, 1e-3, "guide rotation speed T·t/ΣI");
    for k in 0..r.time.len() {
        close(ws[k], wg[k], 1e-3 * w, &format!("slider against guide at t = {}", r.time[k]));
        close(wr[k], wg[k], 1e-3 * w, &format!("guide rotation shaft against the guide body at t = {}", r.time[k]));
    }
}

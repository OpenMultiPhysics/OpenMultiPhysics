//! Rotor and stator interfaces of the driveline motors (example `shaft_motor_driveline_reaction`). Rotary lane: a 2 N·m
//! torque source between the rotor shaft and the stator shaft (1e-6 kg·m² each) of a driveline motor between a free rotor
//! body (0.02 kg·m² about x) and a free stator body (0.05 kg·m²): ω_r = T·t/J_r, ω_s = −T·t/J_s, motor speed ω_r − ω_s,
//! motor torque T, J_r·ω_r + J_s·ω_s = 0. Linear lane: a 10 N force between the slider shaft and the guide shaft of a
//! linear driveline motor between a free 2 kg slider and a free 6 kg guide: v_s = F·t/m_s, v_g = −F·t/m_g. The 1e-6
//! inertias of the shafts shift the accelerations by 5e-5 relative, so the tolerance is 1e-3 at t = 0.5 s (the backward
//! Euler step of 1 ms adds nothing for constant forces).

use crate::common::*;

#[test]
fn driveline_motor_rotor_and_stator_react_equally() {
    let p = demo_id("shaft_motor_driveline_reaction");
    let r = run(&p, 0);
    let t = *r.time.last().unwrap();
    let (jr, js, tq) = (0.02, 0.05, 2.0);
    let wr = last(&r, "Rotor", "angular velocity x");
    let ws = last(&r, "Stator", "angular velocity x");
    assert_rel_close(wr, tq * t / jr, 1e-3, "rotor speed T·t/J_r");
    assert_rel_close(ws, -tq * t / js, 1e-3, "stator speed −T·t/J_s");
    close(jr * wr + js * ws, 0.0, 1e-3 * jr * wr, "angular momentum of rotor + stator");
    assert_rel_close(last(&r, "Spindle", "speed"), wr - ws, 1e-3, "motor speed is the relative speed");
    assert_rel_close(last(&r, "Spindle", "torque"), tq, 1e-3, "motor torque");
    // the other rotation axes and the translations stay at rest
    for (body, axis) in [
        ("Rotor", "angular velocity y"),
        ("Rotor", "angular velocity z"),
        ("Stator", "angular velocity y"),
        ("Stator", "angular velocity z"),
    ] {
        close(last(&r, body, axis), 0.0, 1e-6 * wr, &format!("{body} {axis}"));
    }
    // linear lane
    let (ms, mg, f) = (2.0, 6.0, 10.0);
    let vs = last(&r, "Slider", "velocity x");
    let vg = last(&r, "Guide", "velocity x");
    assert_rel_close(vs, f * t / ms, 1e-3, "slider speed F·t/m_s");
    assert_rel_close(vg, -f * t / mg, 1e-3, "guide speed −F·t/m_g");
    close(ms * vs + mg * vg, 0.0, 1e-3 * ms * vs, "linear momentum of slider + guide");
    assert_rel_close(last(&r, "Rail", "speed"), vs - vg, 1e-3, "rail speed is the relative speed");
    assert_rel_close(last(&r, "Rail", "force"), f, 1e-3, "rail force");
}

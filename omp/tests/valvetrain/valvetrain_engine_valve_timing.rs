//! Single-cylinder engine with simulated valvetrains: the valve lifts that set the flow area follow the lobes of the cams
//! on the flywheel shaft (half crank speed), the cylinder produces positive indicated work and the cam torque loads the
//! shaft.

use crate::common::*;

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics.iter().find(|m| m.0 == comp && m.1 == name).unwrap_or_else(|| panic!("metric {comp}:{name} in {:?}", r.metrics.iter().map(|m| (&m.0, &m.1)).collect::<Vec<_>>())).2
}

#[test]
fn simulated_valve_lift_opens_the_cylinder_at_the_cam_angles() {
    let p = demo_id("vt_engine_cylinder");
    let r = run(&p, 0);
    let ang_i = channel(&r, "IntakeCam", "angle");
    let lift_i = channel(&r, "IntakeValve", "lift");
    let ang_e = channel(&r, "ExhaustCam", "angle");
    let lift_e = channel(&r, "ExhaustValve", "lift");
    let max = |v: &[f64]| v.iter().cloned().fold(f64::MIN, f64::max);
    // peak lifts of the kinematic design: 1.5 × cam lift − 0.1 mm lash
    assert!((max(&lift_i) - 8.99).abs() < 0.1, "intake valve peak lift {} mm", max(&lift_i));
    assert!((max(&lift_e) - 8.45).abs() < 0.1, "exhaust valve peak lift {} mm", max(&lift_e));
    // the lift is only positive on the lobe: nominal 175° to 290° (intake) and 65° to 185° (exhaust) of the cam angle
    for i in 0..lift_i.len() {
        if lift_i[i] > 0.05 {
            assert!(ang_i[i] > 175.0 && ang_i[i] < 290.0, "intake valve open ({} mm) at the cam angle {}°", lift_i[i], ang_i[i]);
        }
        if lift_i[i] > 8.0 {
            assert!(ang_i[i] > 215.0 && ang_i[i] < 245.0, "intake valve at {} mm at the cam angle {}°", lift_i[i], ang_i[i]);
        }
        if lift_e[i] > 0.05 {
            assert!(ang_e[i] > 65.0 && ang_e[i] < 185.0, "exhaust valve open ({} mm) at the cam angle {}°", lift_e[i], ang_e[i]);
        }
    }
    // the cam turns at half the crank speed: one lobe per two flywheel revolutions (3000 rpm = 50 rev/s: 40 ms per 4-stroke cycle, 0.4 s = 10 cycles)
    let crank_rpm = channel(&r, "Flywheel", "speed (rpm)");
    let icam_rpm = channel(&r, "IntakeCam", "speed");
    let ecam_rpm = channel(&r, "ExhaustCam", "speed");
    for i in (10..crank_rpm.len()).step_by(20) {
        assert!((icam_rpm[i] / crank_rpm[i] - 0.5).abs() < 1e-3, "intake cam/crank speed ratio {} at t={}", icam_rpm[i] / crank_rpm[i], r.time[i]);
        assert!((ecam_rpm[i] / crank_rpm[i] - 0.5).abs() < 1e-3, "exhaust cam/crank speed ratio {} at t={}", ecam_rpm[i] / crank_rpm[i], r.time[i]);
    }
    let nb = metric(&r, "IntakeValve", "kinematic maximum lift");
    assert!((nb - 8.99).abs() < 0.05, "kinematic maximum lift {nb} mm");
    // the spring valves do not float at 1500 cam rpm
    assert_eq!(*channel(&r, "IntakeValve", "bounces").last().unwrap() as i64, 0);
    assert_eq!(*channel(&r, "ExhaustValve", "bounces").last().unwrap() as i64, 0);
    // stoichiometric 0.5 L CR 10 CH4 SI engine at 3000 rpm WOT: net IMEP ≈ 10.54 bar
    let imep = metric(&r, "Cylinder", "IMEP (net, last cycle)");
    assert!(rel(imep, 10.54) < 0.05, "IMEP {imep} bar vs reference 10.54 bar");
}

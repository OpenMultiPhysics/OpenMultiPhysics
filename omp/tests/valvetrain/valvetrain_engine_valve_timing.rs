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
    // the cam turns at half the crank speed: one lobe per two flywheel revolutions (3000 rpm: 24 ms per cycle, 0.4 s = 16.7 cycles)
    let nb = metric(&r, "IntakeValve", "kinematic maximum lift");
    assert!((nb - 8.99).abs() < 0.05, "kinematic maximum lift {nb} mm");
    // the spring valves do not float at 1500 cam rpm
    assert_eq!(*channel(&r, "IntakeValve", "bounces").last().unwrap() as i64, 0);
    assert_eq!(*channel(&r, "ExhaustValve", "bounces").last().unwrap() as i64, 0);
    // the engine runs: positive indicated work of the last cycle, plausible IMEP
    let imep = metric(&r, "Cylinder", "IMEP (net, last cycle)");
    assert!(imep > 4.0 && imep < 14.0, "IMEP {imep} bar");
}

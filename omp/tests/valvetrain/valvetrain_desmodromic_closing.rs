//! Desmodromic valve versus a spring-closed valve on the same opening cam: the spring valve floats and bounces above its
//! kinematic float speed, the desmodromic valve cannot leave the upper bound B + clearance of its closing cam (9.0 mm
//! closing cam lift plus 0.05 mm clearance) and does not bounce.

use crate::common::*;

#[test]
fn closing_arm_holds_the_valve_at_the_cam_profile() {
    let p = demo_id("vt_desmodromic");
    let r = run(&p, 0);
    let t = &r.time;
    let at = |s: f64| t.iter().position(|x| *x >= s - 1e-9).unwrap();
    let max = |v: &[f64]| v.iter().cloned().fold(f64::MIN, f64::max);
    let sl = channel(&r, "Spring valve", "lift");
    let dl = channel(&r, "Desmo valve", "lift");
    let sb = channel(&r, "Spring valve", "bounces");
    let db = channel(&r, "Desmo valve", "bounces");
    // kinematic lift 1.5 × 6 mm − 0.15 mm lash = 8.85 mm
    let kin = max(&channel(&r, "Spring valve", "kinematic lift"));
    assert!((kin - 8.85).abs() < 0.02, "kinematic lift {kin} mm");
    // spring valve below its float speed (cam below 2300 rpm, t < 0.2 s): follows the kinematic lift, no bounce
    let i = at(0.2);
    assert!(max(&sl[..i]) < kin + 0.1, "spring valve lift {} mm", max(&sl[..i]));
    assert_eq!(sb[i] as i64, 0);
    // far above it (t > 2 s: 5000 rpm and more): it flies past 15 mm and bounces on the seat
    let j = at(2.0);
    assert!(max(&sl[j..]) > 15.0, "spring valve lift {} mm above the float speed", max(&sl[j..]));
    assert!(*sb.last().unwrap() > 100.0, "spring valve bounces {}", sb.last().unwrap());
    // the desmodromic valve stays between the kinematic lift and the closing bound at any speed
    let bound = 9.0 + 0.05;
    assert!(max(&dl) < bound + 0.1, "desmodromic valve lift {} mm exceeds the closing bound {bound} mm", max(&dl));
    assert!(max(&dl) > kin - 0.1, "desmodromic valve lift {} mm", max(&dl));
    // and it hardly bounces (a few bounces at the highest speeds only) with a bounded seating velocity
    assert!(*db.last().unwrap() < 30.0, "desmodromic valve bounces {}", db.last().unwrap());
    let sv = max(&channel(&r, "Desmo valve", "seating velocity"));
    assert!(sv < 3.0, "desmodromic seating velocity {sv} m/s");
}

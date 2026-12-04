//! Pushrod valvetrain on a speed ramp: below the float speed the valve follows the kinematic lift of the cam (rocker ratio
//! times cam lift less the lash) and seats on the spring preload without bouncing; around the kinematic float speed
//! ω² = F_spring(x) / (m_eff·|x″|) the valve starts to bounce and then flies off the cam.

use crate::common::*;

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics.iter().find(|m| m.0 == comp && m.1 == name).unwrap_or_else(|| panic!("metric {comp}:{name} in {:?}", r.metrics.iter().map(|m| (&m.0, &m.1)).collect::<Vec<_>>())).2
}

#[test]
fn ohv_valve_follows_the_cam_up_to_the_float_speed() {
    let p = demo_id("vt_ohv_pushrod");
    let r = run(&p, 0);
    let t = &r.time;
    let at = |s: f64| t.iter().position(|x| *x >= s - 1e-9).unwrap();
    let lift = channel(&r, "Valve", "lift");
    let kin = channel(&r, "Valve", "kinematic lift");
    let bounces = channel(&r, "Valve", "bounces");
    let seat = channel(&r, "Valve", "seat force");
    // the kinematic lift: 1.6 × 6.5 mm cam lift less 0.25 mm lash
    let kmax = kin.iter().cloned().fold(f64::MIN, f64::max);
    assert!((kmax - 10.15).abs() < 0.02, "kinematic peak lift {kmax} mm");
    // cam speed below 1750 rpm (t < 0.75 s): the real lift follows the kinematic lift within the train compliance
    let i1 = at(0.7);
    let peak = lift[..i1].iter().cloned().fold(f64::MIN, f64::max);
    assert!(peak > kmax - 0.25 && peak < kmax + 0.1, "peak lift {peak} mm below the float speed, kinematic {kmax} mm");
    assert_eq!(bounces[i1] as i64, 0, "no bounce below the float speed");
    // seated at the base circle the spring preload (340 N) holds the valve on its seat
    let i0 = at(0.25);
    let fs = (0..i0).rev().find(|&i| lift[i].abs() < 0.01).map(|i| seat[i]).unwrap();
    assert!((fs - 340.0).abs() < 2.0, "seat force {fs} N, spring preload 340 N");
    // the kinematic float speed of the reduced mass is reported and sits between 2100 and 2500 cam rpm
    let nf = metric(&r, "Valve", "kinematic float speed (cam)");
    assert!(nf > 2100.0 && nf < 2500.0, "kinematic float speed {nf} rpm");
    // above it the valve bounces and flies off the cam
    let nb = *bounces.last().unwrap();
    assert!(nb > 10.0, "bounces {nb}");
    let vmax = metric(&r, "Valve", "maximum lift");
    assert!(vmax > 13.0, "maximum lift {vmax} mm above the float speed");
    let sep = metric(&r, "Valve", "cam separation events (float)");
    assert!(sep > 0.0, "cam separation events {sep}");
    // the seating velocity grows with the speed: ~0.1 m/s at 1250 rpm, m/s above the float speed
    let sv = channel(&r, "Valve", "seating velocity");
    assert!(sv[at(0.25)] < 0.3, "seating velocity {} m/s at 1250 rpm", sv[at(0.25)]);
    let svmax = sv.iter().cloned().fold(f64::MIN, f64::max);
    assert!(svmax > 2.0, "peak seating velocity {svmax} m/s");
}

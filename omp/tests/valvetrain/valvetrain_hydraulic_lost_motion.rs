//! Hydraulic lost-motion valve actuation: with the spill valve closed over the whole lobe the oil column transmits the cam
//! lift one to one (area ratio 1); a solenoid that opens the spill valve at 165° of the cam angle collapses the lift: the
//! valve peaks below the cam lift of the full-lift valve and lands softly on the snubber.

use crate::common::*;

#[test]
fn spill_valve_cuts_the_lift_short() {
    let p = demo_id("vt_hydraulic_vva");
    let r = run(&p, 0);
    let max = |v: &[f64]| v.iter().cloned().fold(f64::MIN, f64::max);
    let ca = channel(&r, "Valve A", "lift");
    let cb = channel(&r, "Valve B", "lift");
    let cam = channel(&r, "Cam", "lift");
    // valve A: the rigid oil column reproduces the cam lift (1:1 pistons, no lash)
    assert!((max(&ca) - max(&cam)).abs() < 0.1, "valve A lift {} mm, cam {} mm", max(&ca), max(&cam));
    // valve B: the early spill cuts the lift; peak near the cam lift at 165° (8.2 mm) plus the coast of the valve
    assert!(max(&cb) < max(&ca) - 0.3, "valve B lift {} mm, valve A {} mm", max(&cb), max(&ca));
    assert!(max(&cb) > 7.5, "valve B lift {} mm", max(&cb));
    // soft landing of both valves
    assert!(max(&channel(&r, "Valve A", "seating velocity")) < 0.5);
    assert!(max(&channel(&r, "Valve B", "seating velocity")) < 0.5);
    // the solenoid switches the spill valve: closed from 100° (A) / 100° to 165° (B), open for B after 165°
    let ang = channel(&r, "Cam", "angle");
    let sa = channel(&r, "Oil chamber A", "spill valve open");
    let sb = channel(&r, "Oil chamber B", "spill valve open");
    let sel = |lo: f64, hi: f64| (0..ang.len()).filter(|&i| ang[i] > lo && ang[i] < hi).collect::<Vec<_>>();
    assert!(!sel(120.0, 160.0).is_empty(), "no samples with the cam angle between 120° and 160°");
    for i in sel(120.0, 160.0) {
        assert!(sa[i] == 0.0 && sb[i] == 0.0, "both spill valves closed at {}°", ang[i]);
    }
    assert!(!sel(170.0, 250.0).is_empty(), "no samples with the cam angle between 170° and 250°");
    for i in sel(170.0, 250.0) {
        assert!(sa[i] == 0.0 && sb[i] == 1.0, "spill valve B open and A closed at {}°", ang[i]);
    }
    // outside the window of A (base circle) the spill valve is open
    assert!(!sel(300.0, 350.0).is_empty(), "no samples with the cam angle between 300° and 350°");
    for i in sel(300.0, 350.0) {
        assert!(sa[i] == 1.0 && sb[i] == 1.0, "both open on the base circle at {}°", ang[i]);
    }
}

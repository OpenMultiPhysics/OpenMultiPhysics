//! Freewheel (one-way clutch, free in reverse): driven by an oscillating input, the output never
//! turns backward and carries no torque while it overruns the input (freewheel example).

mod common;
use common::*;

#[test]
fn freewheel_one_way() {
    let r = run(&demo_id("freewheel"), 0);
    let w = channel(&r, "Output", "speed");
    let wd = channel(&r, "Driver", "speed");
    let t = channel(&r, "Freewheel", "transmitted torque");
    let peak = w.iter().cloned().fold(0.0, f64::max);
    assert!(peak > 1.0, "the output is not driven: peak speed {peak}");
    assert!(w.iter().all(|v| *v > -1e-3 * peak), "the output turns backward: min {}", w.iter().cloned().fold(f64::INFINITY, f64::min));
    // overrunning (output faster than the input): no torque
    for k in 0..w.len() {
        if w[k] - wd[k] > 0.05 * peak {
            assert!(t[k].abs() < 1e-2, "torque {} while overrunning at {} s", t[k], r.time[k]);
        }
    }
}

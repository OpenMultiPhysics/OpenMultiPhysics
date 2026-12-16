//! Freewheel (one-way clutch, free in reverse): driven by an oscillating input, the output never
//! turns backward and carries no torque while it overruns the input (freewheel example).

use crate::common::*;

#[test]
fn freewheel_one_way() {
    let r = run(&demo_id("freewheel"), 0);
    let w = channel(&r, "Output", "speed");
    let wd = channel(&r, "Driver", "speed");
    let t = channel(&r, "Freewheel", "transmitted torque");
    let peak = w.iter().cloned().fold(0.0, f64::max);
    assert!(peak > 1.0, "the output is not driven: peak speed {peak}");
    assert!(
        w.iter().all(|v| *v > -1e-3 * peak),
        "the output turns backward: min {}",
        w.iter().cloned().fold(f64::INFINITY, f64::min)
    );
    // overrunning (output faster than the input): no torque
    for k in 0..w.len() {
        if w[k] - wd[k] > 0.05 * peak {
            assert!(t[k].abs() < 1e-2, "torque {} while overrunning at {} s", t[k], r.time[k]);
        }
    }
    // linear brake coast-down from peak speed 2*pi rad/s at tmax/J = 0.05/0.2 = 0.25 rad/s^2 over 4 s
    let w_end = *w.last().unwrap();
    let w_exact = 2.0 * std::f64::consts::PI - 0.25 * 4.0;
    assert!(rel(w_end, w_exact) < 1e-3, "coast-down end speed {w_end} rad/s vs exact {w_exact} rad/s");
}

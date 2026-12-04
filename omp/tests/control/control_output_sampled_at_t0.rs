//! A controller's channels at t = 0 hold its first sample, not defaults.
//!
//! PI-free P controller (K_p = 2, bias 0, limits ±100 N·m) on the speed of a shaft that starts at rest, set-point
//! 10 rad/s: the law u = K_p·(r − y) gives u(0) = 2·(10 − 0) = 20 N·m, error 10 rad/s, measurement 0. The study
//! samples the controllers once before the initial result frame is recorded; with the old order the first frame
//! showed the default output 0 and error 0 until the first step had been taken.

use crate::common::*;

#[test]
fn first_frame_shows_the_first_controller_sample() {
    let mut p = pid_shaft_plant(1.0, 0.5, 10.0, 2.0, 0.0, 100.0);
    p.study.t_end = 0.2;
    p.study.dt = 0.01;
    p.study.out_dt = 0.01;
    let r = run(&p, 0);
    let g = |name: &str| channel(&r, "Cruise", name)[0];
    assert!((g("setpoint") - 10.0).abs() < 1e-12, "setpoint {}", g("setpoint"));
    assert!(g("measurement").abs() < 1e-12, "measurement {}", g("measurement"));
    assert!((g("error") - 10.0).abs() < 1e-12, "error {}", g("error"));
    assert!((g("output") - 20.0).abs() < 1e-12, "output {} vs K_p·e = 20", g("output"));
    assert!((g("enabled") - 1.0).abs() < 1e-12, "enabled {}", g("enabled"));
}

//! Limits of the time steps in the model check:
//! - Mechanical studies (`pendulum`) require the transient step and output interval to be at least 1e-8 s
//!   (`MIN_TIME_STEP`) and never negative or NaN.
//! - Pure non-mechanical electrical/thermal/magnetic studies (`el_rc_step`, bare `el_ground`) and the Run Setup
//!   circuit time step accept down to 1e-15 s (`MIN_CIRCUIT_STEP`), reject smaller steps such as 5e-16 s, and
//!   accept 0.0 (automatic) for `circuit.step`.

use crate::common::*;
use omp::model::{MIN_CIRCUIT_STEP, MIN_TIME_STEP};

#[test]
fn time_step_limits() {
    assert_eq!(MIN_TIME_STEP, 1e-8);
    assert_eq!(MIN_CIRCUIT_STEP, 1e-15);

    // Mechanical study: dt and out_dt must be at least MIN_TIME_STEP (1e-8 s)
    let mut pm = demo_id("pendulum");
    assert!(validation_errors(&pm).is_empty(), "{:?}", validation_errors(&pm));
    pm.study.dt = 1e-8;
    pm.study.out_dt = 1e-6;
    assert!(validation_errors(&pm).iter().all(|e| !e.contains("time step")), "{:?}", validation_errors(&pm));
    for bad in [9e-9, 1e-9, 0.0, -1e-6, f64::NAN] {
        pm.study.dt = bad;
        assert!(validation_errors(&pm).iter().any(|e| e.contains("time step")), "mech dt = {bad}");
    }
    pm.study.dt = 1e-6;
    for bad in [-1e-3, 0.0, 9e-9, 1e-9] {
        pm.study.out_dt = bad;
        assert!(validation_errors(&pm).iter().any(|e| e.contains("output interval")), "mech out_dt = {bad}");
    }

    // Pure electrical study (el_rc_step): dt, out_dt, and circuit.step accept 1e-15 s and reject 5e-16 s
    let mut p = demo_id("el_rc_step");
    assert!(validation_errors(&p).is_empty());
    p.study.dt = 1e-15;
    p.study.out_dt = 1e-15;
    p.study.circuit.step = 1e-15;
    assert!(
        validation_errors(&p).iter().all(|e| !e.contains("time step") && !e.contains("output interval")),
        "{:?}",
        validation_errors(&p)
    );
    for bad in [5e-16, 0.0, -1e-6, f64::NAN] {
        p.study.dt = bad;
        assert!(validation_errors(&p).iter().any(|e| e.contains("time step")), "el dt = {bad}");
    }
    p.study.dt = 1e-15;
    for bad in [5e-16, 0.0, -1e-6, f64::NAN] {
        p.study.out_dt = bad;
        assert!(validation_errors(&p).iter().any(|e| e.contains("output interval")), "el out_dt = {bad}");
    }
    p.study.out_dt = 1e-15;
    for bad in [5e-16, -1e-6, f64::NAN] {
        p.study.circuit.step = bad;
        assert!(validation_errors(&p).iter().any(|e| e.contains("circuit time step")), "el circuit.step = {bad}");
    }
    p.study.circuit.step = 0.0;
    assert!(validation_errors(&p).iter().all(|e| !e.contains("circuit time step")));

    // Bare el_ground: 0.0 (automatic) or >= 1e-15 s accepted, 5e-16 s rejected
    let mut b = B::new("x", "");
    b.add("el_ground", "GND", 100.0, 0.0, &[]);
    b.p.study.dt = 1e-15;
    b.p.study.out_dt = 1e-15;
    b.p.study.circuit.step = -1e-6;
    assert!(validation_errors(&b.p).iter().any(|e| e.contains("circuit time step")));
    b.p.study.circuit.step = 5e-16;
    assert!(validation_errors(&b.p).iter().any(|e| e.contains("circuit time step")));
    b.p.study.circuit.step = 1e-15;
    assert!(validation_errors(&b.p).iter().all(|e| !e.contains("circuit time step")));
    b.p.study.circuit.step = 0.0;
    assert!(validation_errors(&b.p).iter().all(|e| !e.contains("circuit time step")));
}

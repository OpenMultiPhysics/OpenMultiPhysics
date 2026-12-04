//! Limits of the time steps in the model check: the transient step and the output interval must be at least 1e-8 s
//! (`MIN_TIME_STEP`) and never negative or NaN, and the circuit time step of the Run Setup is 0 (automatic) or at
//! least 1e-8 s. Boundary values 1e-8 (accepted) and 9e-9 (refused) are tested on the RC step example and on a bare
//! ground component; no numerical tolerance.

use crate::common::*;
use omp::model::MIN_TIME_STEP;

#[test]
fn time_step_limits() {
    assert_eq!(MIN_TIME_STEP, 1e-8);
    let mut p = demo_id("el_rc_step");
    assert!(validation_errors(&p).is_empty());
    // 1e-8 is the smallest accepted step
    p.study.dt = 1e-8;
    p.study.out_dt = 1e-6;
    assert!(validation_errors(&p).iter().all(|e| !e.contains("time step")), "{:?}", validation_errors(&p));
    for bad in [9e-9, 1e-9, 0.0, -1e-6, f64::NAN] {
        p.study.dt = bad;
        assert!(validation_errors(&p).iter().any(|e| e.contains("time step")), "dt = {bad}");
    }
    p.study.dt = 1e-6;
    for bad in [-1e-3, 0.0, 1e-9] {
        p.study.out_dt = bad;
        assert!(validation_errors(&p).iter().any(|e| e.contains("output interval")), "out_dt = {bad}");
    }
    // circuit time step (Run Setup): 0 (automatic) or ≥ 1e-8
    let mut b = B::new("x", "");
    b.add("el_ground", "GND", 100.0, 0.0, &[]);
    b.p.study.circuit.step = -1e-6;
    assert!(validation_errors(&b.p).iter().any(|e| e.contains("circuit time step")));
    b.p.study.circuit.step = 1e-9;
    assert!(validation_errors(&b.p).iter().any(|e| e.contains("circuit time step")));
    b.p.study.circuit.step = 1e-8;
    assert!(validation_errors(&b.p).iter().all(|e| !e.contains("circuit time step")));
    b.p.study.circuit.step = 0.0;
    assert!(validation_errors(&b.p).iter().all(|e| !e.contains("circuit time step")));
}

//! The `ctl_fmu` block with the built-in `builtin:lag1` FMU against the exact first-order response, at the
//! block level (`FmuBlock`) and inside a run of a model.
//!
//! The block gives the FMU the inputs of an instant, advances it from the previous instant, and returns the outputs at
//! the new instant. For a constant input u the lag y' = (k u - y)/tau is advanced exactly: y(t) = k u (1 - exp(-t/tau)).

use crate::common::*;
use omp::fmu_import::{BUILTIN_LAG, FmuBlock, split_names};

#[test]
fn block_output_is_the_exact_first_order_response_at_every_sample() {
    let (tau, k, u, dt) = (20.0, 800.0, 1.0, 0.5);
    let blk = FmuBlock::new(BUILTIN_LAG, "Lag", "u", "y", "tau=20; k=800", 0.0, 0.0).unwrap();
    assert_eq!(blk.in_names, vec!["u"]);
    assert_eq!(blk.out_names, vec!["y"]);
    let y0 = blk.step(0.0, &[u]);
    assert_eq!(y0, vec![0.0], "the lag starts at rest");
    let mut worst: f64 = 0.0;
    for j in 1..=600 {
        let y = blk.step(dt, &[u])[0];
        worst = worst.max((y - k * u * (1.0 - (-(j as f64) * dt / tau).exp())).abs());
    }
    assert!(worst < 1e-6, "largest deviation {worst}");
    assert!(blk.take_error().is_none());
}

#[test]
fn communication_step_holds_the_output_between_points() {
    let blk = FmuBlock::new(BUILTIN_LAG, "Lag", "u", "y", "tau=10; k=1", 2.0, 0.0).unwrap();
    blk.step(0.0, &[1.0]);
    let mut ys = vec![];
    for _ in 0..8 {
        ys.push(blk.step(0.5, &[1.0])[0]);
    }
    // communication points every 2 s = every 4th sample
    assert_eq!(ys[0], 0.0);
    assert_eq!(ys[1], 0.0);
    assert_eq!(ys[2], 0.0);
    assert!((ys[3] - (1.0 - (-0.2f64).exp())).abs() < 1e-12, "first point at 2 s: {}", ys[3]);
    assert_eq!(ys[4], ys[3]);
    assert_eq!(ys[6], ys[3]);
    assert!((ys[7] - (1.0 - (-0.4f64).exp())).abs() < 1e-12, "second point at 4 s: {}", ys[7]);
}

#[test]
fn block_configuration_errors_name_the_problem() {
    let e = FmuBlock::new(BUILTIN_LAG, "Lag", "nonsense", "y", "", 0.0, 0.0).unwrap_err();
    assert!(e.contains("nonsense") && e.contains("tau"), "the message lists the variables: {e}");
    let e = FmuBlock::new(BUILTIN_LAG, "Lag", "u", "y", "tau", 0.0, 0.0).unwrap_err();
    assert!(e.contains("name=value"), "{e}");
    let e = FmuBlock::new("builtin:nothing", "Lag", "u", "y", "", 0.0, 0.0).unwrap_err();
    assert!(e.contains("builtin:lag1"), "{e}");
    let e = FmuBlock::new("no_such_actuator_model.fmu", "Lag", "u", "y", "", 0.0, 0.0).unwrap_err();
    assert!(e.contains("no_such_actuator_model.fmu"), "{e}");
    let e = FmuBlock::new(BUILTIN_LAG, "Lag", "u;u;u;u;u;u;u", "y", "", 0.0, 0.0).unwrap_err();
    assert!(e.contains('6'), "at most six ports: {e}");
    assert_eq!(split_names(" a ;b\n\n c ;"), vec!["a", "b", "c"]);
}

#[test]
fn run_with_a_missing_fmu_file_fails_with_the_file_name() {
    let mut b = crate::support::thermal_plant_builder(1.0, 0.1, 0.0);
    b.add("ctl_gain", "Cmd", 100.0, 300.0, &[("gain", n(0.0)), ("bias", n(1.0))]);
    b.add(
        "ctl_fmu",
        "Act",
        300.0,
        300.0,
        &[
            ("fmu", omp::demos::txt("no_such_actuator_model.fmu")),
            ("in_vars", omp::demos::txt("u")),
            ("out_vars", omp::demos::txt("y")),
        ],
    );
    let r = run_case(&b.p, 0, &AtomicBool::new(false), &mut |_| {});
    let e = r.error.expect("the run reports the missing file");
    assert!(e.contains("no_such_actuator_model.fmu"), "{e}");
}

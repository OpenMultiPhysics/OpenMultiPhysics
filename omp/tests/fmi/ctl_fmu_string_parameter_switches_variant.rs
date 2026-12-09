//! String start values of an FMU select a variant (FMI String parameters): `mode=lag` is the first-order lag,
//! `mode=passthrough` returns k u at once. Also the type-dependent reading of start values.

use omp::fmu_import::{BUILTIN_LAG, FmuBlock, FmuUnit};

#[test]
fn string_parameter_switches_between_lag_and_passthrough() {
    let lag = FmuBlock::new(BUILTIN_LAG, "A", "u", "y", "mode=lag; tau=5; k=3", 0.0, 0.0).unwrap();
    let pass = FmuBlock::new(BUILTIN_LAG, "B", "u", "y", "mode=\"passthrough\"; tau=5; k=3", 0.0, 0.0).unwrap();
    assert_eq!(lag.step(0.0, &[2.0]), vec![0.0]);
    assert_eq!(pass.step(0.0, &[2.0]), vec![6.0], "passthrough: y = k u already at the first sample");
    for j in 1..=10 {
        let t = j as f64 * 0.5;
        let yl = lag.step(0.5, &[2.0])[0];
        let yp = pass.step(0.5, &[2.0])[0];
        assert!((yl - 6.0 * (1.0 - (-t / 5.0f64).exp())).abs() < 1e-9);
        assert_eq!(yp, 6.0);
    }
    // the input is re-read at every sample
    assert_eq!(pass.step(0.5, &[5.0]), vec![15.0]);
}

#[test]
fn start_values_are_read_by_the_type_of_the_variable() {
    let mut unit = FmuUnit::load(BUILTIN_LAG, "typed").unwrap();
    unit.begin(0.0, None, None).unwrap();
    unit.set_named("k", "2.5").unwrap();
    assert!(unit.set_named("k", "two").unwrap_err().contains("not a number"));
    assert!(unit.set_named("mode", "turbo").is_err(), "the FMU rejects a value it does not know");
    assert!(unit.set_named("nope", "1").unwrap_err().contains("no variable 'nope'"));
    unit.set_named("mode", "'passthrough'").unwrap();
    let mode_vr = unit.variable("mode").unwrap().vr;
    assert_eq!(unit.get_strings(&[mode_vr]).unwrap(), vec!["passthrough".to_string()]);
    unit.exit_initialization().unwrap();
    assert!(unit.exit_initialization().is_err(), "initialization mode is left once");
    let (u, y, k) = (unit.real_vr("u").unwrap(), unit.real_vr("y").unwrap(), unit.real_vr("k").unwrap());
    unit.set_reals(&[u], &[4.0]).unwrap();
    unit.do_step(0.0, 1.0).unwrap();
    assert_eq!(unit.get_reals(&[y, k]).unwrap(), vec![10.0, 2.5]);
    unit.terminate().unwrap();
}

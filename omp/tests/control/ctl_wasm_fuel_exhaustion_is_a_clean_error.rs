//! Resource limits of user code: a module that never returns ends with a "fuel exhausted" error that names the module
//! and the entry point (no hang, no panic), the block holds its outputs, a total fuel budget ends a healthy module
//! deterministically, and a trap or a bad status is an error as well.

use omp::usercode::{CtlWasmBlock, Entry, Limits, UserCodeError, UserModule};

/// Module whose `omp_step` loops forever.
const SPIN: &str = r#"(module
  (memory (export "memory") 1)
  (func (export "omp_abi_version") (result i32) (i32.const 1))
  (func (export "omp_alloc") (param i32) (result i32) (i32.const 1024))
  (func (export "omp_step") (param i32 i32 i32 i32) (result i32)
    (loop $l (br $l))
    (i32.const 0)))"#;

/// Module whose `omp_step` writes y = 2 u1 (so a healthy call is cheap) but traps for a negative input and returns
/// status 7 for an input above 100.
const DOUBLER: &str = r#"(module
  (memory (export "memory") 1)
  (func (export "omp_abi_version") (result i32) (i32.const 1))
  (func (export "omp_alloc") (param i32) (result i32) (i32.const 1024))
  (func (export "omp_step") (param $in i32) (param $nin i32) (param $out i32) (param $nout i32) (result i32)
    (local $u f64)
    (local.set $u (f64.load offset=16 (local.get $in)))
    (if (f64.lt (local.get $u) (f64.const 0)) (then unreachable))
    (if (f64.gt (local.get $u) (f64.const 100)) (then (return (i32.const 7))))
    (f64.store (local.get $out) (f64.mul (f64.const 2) (local.get $u)))
    (i32.const 0)))"#;

fn small_fuel() -> Limits {
    Limits { fuel_per_call: 100_000, ..Limits::default() }
}

#[test]
fn runaway_loop_ends_with_a_fuel_error_and_the_block_holds_its_output() {
    let m = UserModule::load(SPIN, &small_fuel()).unwrap();
    let e = m.call(Entry::Step, &[0.0, 0.1, 1.0], 1).unwrap_err();
    assert!(matches!(&e, UserCodeError::OutOfFuel { entry: "omp_step", fuel: 100_000, .. }), "{e:?}");
    let msg = e.to_string();
    assert!(msg.contains("fuel exhausted") && msg.contains("omp_step"), "{msg}");

    let blk = CtlWasmBlock::new(SPIN, "", 1, 1, &small_fuel()).unwrap();
    assert_eq!(blk.step(0.0, 0.1, &[1.0]), vec![0.0], "the block holds its (initial) output");
    let err = blk.take_error().expect("the error is reported");
    assert!(err.contains("fuel exhausted"), "{err}");
    assert!(blk.take_error().is_none(), "reported once");
    // an errored block stays quiet and holds
    assert_eq!(blk.step(0.1, 0.1, &[1.0]), vec![0.0]);
}

#[test]
fn total_fuel_budget_stops_a_healthy_module_deterministically() {
    let limits = Limits { total_fuel: Some(5_000), ..Limits::default() };
    let m = UserModule::load("builtin:pi", &limits).unwrap();
    m.init(&[1.0, 0.0, -10.0, 10.0]).unwrap();
    let mut calls = 0;
    let err = loop {
        match m.call(Entry::Step, &[0.0, 0.1, 1.0, 0.0], 1) {
            Ok(_) => calls += 1,
            Err(e) => break e,
        }
        assert!(calls < 10_000, "the budget must run out");
    };
    assert!(
        matches!(err, UserCodeError::BudgetExhausted { total: 5_000, .. })
            || matches!(err, UserCodeError::OutOfFuel { .. }),
        "{err:?}"
    );
    assert!(calls > 10, "a few dozen cheap calls fit in 5000 instructions: {calls}");
    assert!(m.fuel_used() <= 5_000, "used {}", m.fuel_used());
    // the same budget stops at the same call again
    let m2 = UserModule::load("builtin:pi", &limits).unwrap();
    m2.init(&[1.0, 0.0, -10.0, 10.0]).unwrap();
    let mut calls2 = 0;
    while m2.call(Entry::Step, &[0.0, 0.1, 1.0, 0.0], 1).is_ok() {
        calls2 += 1;
    }
    assert_eq!(calls, calls2, "fuel is deterministic");
}

#[test]
fn trap_and_bad_status_are_errors_not_panics() {
    let m = UserModule::load(DOUBLER, &Limits::default()).unwrap();
    assert_eq!(m.call(Entry::Step, &[0.0, 0.1, 21.0], 1).unwrap(), vec![42.0]);
    let e = m.call(Entry::Step, &[0.0, 0.1, -1.0], 1).unwrap_err();
    assert!(matches!(&e, UserCodeError::Trap { entry: "omp_step", .. }), "{e:?}");
    // the instance survives a trap
    assert_eq!(m.call(Entry::Step, &[0.0, 0.1, 1.5], 1).unwrap(), vec![3.0]);
    let e = m.call(Entry::Step, &[0.0, 0.1, 500.0], 1).unwrap_err();
    assert_eq!(e, UserCodeError::Guest { module: "inline".into(), entry: "omp_step", status: 7 });
    assert!(e.to_string().contains("status 7"));
    // entry points the module does not export
    let e = m.call(Entry::Kpi, &[0.0], 1).unwrap_err();
    assert!(matches!(e, UserCodeError::Missing { entry: "omp_kpi", .. }), "{e:?}");

    let blk = CtlWasmBlock::new(DOUBLER, "", 1, 1, &Limits::default()).unwrap();
    assert_eq!(blk.step(0.0, 0.1, &[2.0]), vec![4.0]);
    assert_eq!(blk.step(0.1, 0.1, &[-1.0]), vec![4.0], "a trapped block holds its last output");
    assert!(blk.take_error().unwrap().contains("trap"));
}

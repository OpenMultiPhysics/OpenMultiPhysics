//! An exported model, run the way an importer runs the FMU (`FmuRuntime`: set inputs, `do_step`, get outputs), against
//! the analytic step response of the RC plant and against a normal run of the same model.
//!
//! Plant: C = 500 J/K, conductance g to 300 K ambient, constant heater power P0:
//!   T(t) = 300 + P0/g (1 - exp(-g t / C)).

use crate::common::*;
use crate::support::*;
use omp::fmu_export::{FmuOptions, FmuRuntime, FmuSpec};

fn runtime(project: &Project) -> FmuRuntime {
    let spec = FmuSpec::from_project(project, &FmuOptions::default()).unwrap();
    FmuRuntime::from_parts(project.clone(), spec)
}

#[test]
fn heater_step_through_the_fmu_follows_the_exponential_and_a_normal_run() {
    let (p0, t_end) = (800.0, 100.0);
    let project = thermal_plant(t_end, 0.1, 0.0);
    let mut rt = runtime(&project);
    let (vr_p, vr_t) = (heater_input(rt.spec()).vr, temperature_output(rt.spec()).vr);
    rt.exit_initialization().unwrap();
    assert!((rt.get_real(vr_t).unwrap() - 300.0).abs() < 1e-9, "starts at the initial temperature");
    rt.set_real(vr_p, p0).unwrap();
    // communication steps of 1 s = 10 internal steps
    let mut worst: f64 = 0.0;
    for k in 1..=100 {
        rt.do_step(1.0).unwrap();
        let t = k as f64;
        worst = worst.max((rt.get_real(vr_t).unwrap() - thermal_analytic(t, p0, 10.0)).abs());
    }
    assert!((rt.time() - t_end).abs() < 1e-6);
    assert!(
        worst < 0.05,
        "largest deviation from the analytic response {worst} K (first-order scheme, 0.1 s step; exact BE error ~0.029 K)"
    );

    // the same model run in the application with the heater at P0 from the start
    let direct = run(&thermal_plant(t_end, 0.1, p0), 0);
    let t_run = last(&direct, "Plant", "temperature");
    let t_fmu = rt.get_real(vr_t).unwrap();
    assert!(
        (t_run - t_fmu).abs() < 0.03,
        "FMU {t_fmu} K, run {t_run} K, analytic {}",
        thermal_analytic(t_end, p0, 10.0)
    );
}

#[test]
fn parameter_set_before_initialization_changes_the_time_constant() {
    let (p0, t_end) = (800.0, 100.0);
    let project = thermal_plant(t_end, 0.1, 0.0);
    let mut rt = runtime(&project);
    let (vr_p, vr_t) = (heater_input(rt.spec()).vr, temperature_output(rt.spec()).vr);
    let vr_g = rt.spec().params.iter().find(|p| p.name == "g").unwrap().vr;
    assert_eq!(rt.get_real(vr_g).unwrap(), 10.0, "the case value is the start value");
    rt.set_real(vr_g, 20.0).unwrap(); // tau = 25 s, final rise 40 K
    rt.exit_initialization().unwrap();
    assert!(rt.set_real(vr_g, 5.0).is_err(), "a fixed parameter cannot change once initialization is left");
    rt.set_real(vr_p, p0).unwrap();
    for _ in 0..100 {
        rt.do_step(1.0).unwrap();
    }
    let t = rt.get_real(vr_t).unwrap();
    let want = thermal_analytic(t_end, p0, 20.0);
    assert!((t - want).abs() < 0.02, "g = 20 W/K: {t} K, analytic {want} K");
}

#[test]
fn reset_restores_the_instantiated_state_and_a_step_off_the_grid_is_refused() {
    let project = thermal_plant(50.0, 0.1, 0.0);
    let mut rt = runtime(&project);
    let (vr_p, vr_t) = (heater_input(rt.spec()).vr, temperature_output(rt.spec()).vr);
    rt.exit_initialization().unwrap();
    rt.set_real(vr_p, 600.0).unwrap();
    rt.do_step(5.0).unwrap();
    assert!(rt.get_real(vr_t).unwrap() > 300.5);
    assert!(rt.do_step(0.05).is_err(), "half an internal step is not a communication step");
    rt.reset();
    assert!(!rt.is_initialized());
    assert_eq!(rt.get_real(vr_p).unwrap(), 0.0, "the input is back at its start value");
    rt.exit_initialization().unwrap();
    assert!((rt.get_real(vr_t).unwrap() - 300.0).abs() < 1e-9);
    assert_eq!(rt.time(), 0.0);
    rt.do_step(5.0).unwrap();
    assert!((rt.get_real(vr_t).unwrap() - 300.0).abs() < 1e-6, "heater off: the plant stays at ambient");
}

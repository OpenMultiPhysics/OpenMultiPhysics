//! Guided calibration of the shipped example `cal_thermal_rc_bench` (a transient thermal-network model with the synthetic
//! measurement as a project table): channel mapping by name, fit of the case parameters r_th / c_th through full model
//! runs, and the corrected model reproducing the measured steady state.

use crate::common::*;
use omp::opt::calibrate::*;

#[test]
fn guided_calibration_of_the_thermal_rc_example() {
    let mut p = demo_id("cal_thermal_rc_bench");
    let data = daq_from_tables(&p, MEASURED_TABLE_PREFIX).expect("measurement in the project");
    // wrong initial guess: the model before calibration misses the measured final temperature (338.15 K) by a lot
    let before = run(&p, 0);
    let t_before = *channel(&before, "Chip", "temperature").last().unwrap();
    assert!((t_before - 338.15).abs() > 5.0, "uncalibrated final temperature {t_before}");

    let (mut setup, log) = guide_setup(&p, &data, &before, 10.0).expect("guided setup");
    assert!(log.iter().any(|l| l.contains("Chip.temperature")), "{log:?}");
    assert_eq!(setup.params.len(), 2);
    assert_eq!(setup.channels.len(), 1);
    setup.max_evals = 200;
    let res = calibrate_project(&p, &data, &setup, &AtomicBool::new(false)).expect("calibration");
    let r = res.params.iter().find(|f| f.name == "r_th").unwrap().value;
    let c = res.params.iter().find(|f| f.name == "c_th").unwrap().value;
    assert!((r - 0.8).abs() < 0.03 * 0.8, "R = {r}\n{}", res.summary());
    assert!((c - 45.0).abs() < 0.04 * 45.0, "C = {c}\n{}", res.summary());
    assert!(res.nrmse_total < 0.02, "NRMSE {}", res.nrmse_total);

    // the corrected model reaches the measured steady state (T_amb + P·R = 338.15 K)
    res.apply_to_project(&mut p);
    let after = run(&p, 0);
    let t_after = *channel(&after, "Chip", "temperature").last().unwrap();
    assert!((t_after - 338.15).abs() < 1.5, "calibrated final temperature {t_after}");
}

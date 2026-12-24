//! Physics & optimization validation for `opt_formula_porpoising_suspension`
//! (ground-effect open-wheel formula car: 3D suspension geometry and spring/damper
//! optimization against high-speed aerodynamic porpoising across 150–350 km/h).

use crate::common::*;
use omp::opt::kpi::eval_measurement;
use omp::opt::run_optimization;
use omp::opt::schema::EvalStatus;
use std::sync::atomic::AtomicBool;

#[test]
fn opt_formula_porpoising_baseline_vs_optimized_and_bo() {
    let p = demo_id("opt_formula_porpoising_suspension");
    let issues = omp::validate::validate(&p);
    let errs: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(&p)).collect();
    assert!(errs.is_empty(), "model check errors: {errs:?}");

    let opt = p.opt.as_ref().expect("opt setup");
    assert_eq!(opt.vars.len(), 8, "expected 4 geometric + 4 spring/damper design variables");

    // Case 0: Baseline (Porpoising) — soft, shallow-angle 32 deg pushrods squat into the
    // diffuser stall cliff above ~240 km/h and enter self-excited ~4.7 Hz porpoising.
    let res0 = run(&p, 0);
    let obj0 = eval_measurement(&opt.objectives[0].expr, &res0, &[], "").unwrap();
    let az_rms0 = eval_measurement("rms(\"Chassis.acceleration z\", 0.5, 4.5)", &res0, &[], "").unwrap();
    let ay_rms0 = eval_measurement("rms(\"Chassis.angular acceleration y\", 0.5, 4.5)", &res0, &[], "").unwrap();
    let df0 = eval_measurement("mean(\"AeroFront.force\", 3.6, 4.5) + mean(\"AeroRear.force\", 3.6, 4.5)", &res0, &[], "").unwrap();
    let plank_r0 = eval_measurement("max(\"PlankRear.force\")", &res0, &[], "").unwrap();

    measure("formula_baseline_porpoising_obj", obj0, 23.25);
    measure("formula_baseline_az_rms", az_rms0, 11.30);
    measure("formula_baseline_downforce_350_n", df0, 15_800.0);

    assert!(az_rms0 > 7.0, "baseline should porpoise strongly (rms a_z = {az_rms0:.2} m/s^2)");
    assert!(ay_rms0 > 4.0, "baseline should exhibit strong pitch porpoising (rms a_y = {ay_rms0:.2} rad/s^2)");
    assert!(plank_r0 > 5_000.0, "baseline should strike the rear titanium skid plank (peak = {plank_r0:.0} N)");
    assert!(df0 < 24_000.0, "baseline downforce should collapse under cyclic Venturi stall ({df0:.0} N)");

    // Case 1: Optimized (Anti-Porpoising) — interior optimum discovered by constrained BO.
    let res1 = run(&p, 1);
    let obj1 = eval_measurement(&opt.objectives[0].expr, &res1, &[], "").unwrap();
    let az_rms1 = eval_measurement("rms(\"Chassis.acceleration z\", 0.5, 4.5)", &res1, &[], "").unwrap();
    let ay_rms1 = eval_measurement("rms(\"Chassis.angular acceleration y\", 0.5, 4.5)", &res1, &[], "").unwrap();
    let df1 = eval_measurement("mean(\"AeroFront.force\", 3.6, 4.5) + mean(\"AeroRear.force\", 3.6, 4.5)", &res1, &[], "").unwrap();
    let hf_min1 = eval_measurement("min(\"FrontRideProbe.relative position z\")", &res1, &[], "").unwrap();
    let hr_min1 = eval_measurement("min(\"RearRideProbe.relative position z\")", &res1, &[], "").unwrap();
    let plank_f1 = eval_measurement("max(\"PlankFront.force\")", &res1, &[], "").unwrap();
    let plank_r1 = eval_measurement("max(\"PlankRear.force\")", &res1, &[], "").unwrap();

    measure("formula_optimized_porpoising_obj", obj1, 3.40);
    measure("formula_optimized_az_rms", az_rms1, 3.18);
    measure("formula_optimized_downforce_350_n", df1, 34_100.0);

    assert!(obj1 < 0.25 * obj0, "optimized porpoising objective ({obj1:.2}) should cut baseline ({obj0:.2}) by > 75%");
    assert!(ay_rms1 < 0.1 * ay_rms0, "optimized pitch RMS ({ay_rms1:.3}) should drop > 90% vs baseline ({ay_rms0:.2})");
    assert!(df1 >= 33_500.0, "optimized 350 km/h downforce ({df1:.0} N) must preserve >= 33.5 kN");
    assert!(hf_min1 >= 0.016, "optimized front clearance ({:.1} mm) must stay >= 16 mm", hf_min1 * 1e3);
    assert!(hr_min1 >= 0.025, "optimized rear clearance ({:.1} mm) must stay >= 25 mm", hr_min1 * 1e3);
    assert!(plank_f1 < 1.0 && plank_r1 < 1.0, "optimized car must have zero plank strikes (F={plank_f1:.1}, R={plank_r1:.1} N)");

    // End-to-end constrained Bayesian optimization check (compact 36-eval budget, ~0.6 s).
    let mut p_opt = p.clone();
    if let Some(cfg) = p_opt.opt.as_mut() {
        cfg.settings.doe_samples = 16;
        cfg.settings.max_evals = 36;
    }
    let opt_res =
        run_optimization(&p_opt, &AtomicBool::new(false), None).expect("opt_formula_porpoising_suspension BO run");
    let best_feas = opt_res
        .candidates
        .iter()
        .filter(|c| c.status == EvalStatus::Ok && c.feasible)
        .min_by(|a, b| a.objectives[0].total_cmp(&b.objectives[0]))
        .expect("constrained BO must find at least one feasible anti-porpoising setup");

    measure("formula_bo_best_obj", best_feas.objectives[0], 3.8);
    assert!(
        best_feas.objectives[0] < 0.30 * obj0,
        "BO feasible best ({:.2}) should reduce baseline porpoising ({obj0:.2}) by > 70%",
        best_feas.objectives[0]
    );
}

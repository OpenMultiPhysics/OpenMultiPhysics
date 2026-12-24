//! Physics & optimization validation for `opt_formula_porpoising_suspension`
//! (ground-effect open-wheel formula car: live 3D D3Q19 LBM CFD-FSI aerodynamics +
//! 3D pushrod suspension geometry and spring/damper optimization against high-speed
//! porpoising across 150–350 km/h).

use crate::common::*;
use omp::opt::kpi::eval_measurement;

#[test]
fn opt_formula_porpoising_3d_lbm_baseline_vs_optimized() {
    let p = demo_id("opt_formula_porpoising_suspension");
    let issues = omp::validate::validate(&p);
    let msgs: Vec<String> = issues.iter().map(|i| i.text(&p)).collect();
    assert!(msgs.is_empty(), "expected zero check issues, got: {msgs:?}");

    let opt = p.opt.as_ref().expect("opt setup");
    assert_eq!(opt.vars.len(), 8, "expected 4 geometric + 4 spring/damper design variables");
    assert_eq!(opt.constraints.len(), 3, "expected downforce + front/rear clearance constraints");

    // Case 0: Baseline (Porpoising) — shallow 28 deg pushrods and soft springs squat onto the
    // rear skid plank above ~240 km/h, stalling the 3D LBM underbody into violent porpoising.
    let res0 = run(&p, 0);
    let obj0 = eval_measurement(&opt.objectives[0].expr, &res0, &[], "").unwrap();
    let az_rms0 = eval_measurement("rms(\"Chassis.acceleration z\", 0.20, 0.85)", &res0, &[], "").unwrap();
    let ay_rms0 = eval_measurement("rms(\"Chassis.angular acceleration y\", 0.20, 0.85)", &res0, &[], "").unwrap();
    let df0 = eval_measurement(
        "-(mean(\"UnderbodyAero.force z\", 0.45, 0.85) + mean(\"FrontWingAero.force z\", 0.45, 0.85) + mean(\"RearWingAero.force z\", 0.45, 0.85))",
        &res0,
        &[],
        "",
    )
    .unwrap();
    let plank_r0 = eval_measurement("max(\"PlankRear.force\")", &res0, &[], "").unwrap();

    measure("formula_3d_baseline_porpoising_obj", obj0, 30.04);
    measure("formula_3d_baseline_az_rms", az_rms0, 13.60);
    measure("formula_3d_baseline_downforce_350_n", df0, -150.0);

    assert!(obj0 > 12.0, "baseline should porpoise strongly (obj = {obj0:.2} m/s^2)");
    assert!(az_rms0 > 5.0, "baseline heave acceleration RMS should be high ({az_rms0:.2} m/s^2)");
    assert!(ay_rms0 > 4.0, "baseline pitch acceleration RMS should be high ({ay_rms0:.2} rad/s^2)");
    assert!(plank_r0 > 5_000.0, "baseline should strike rear titanium skid plank (peak = {plank_r0:.0} N)");
    assert!(df0 < 4_000.0, "baseline 3D LBM downforce should collapse under cyclic stall ({df0:.0} N)");

    // Case 1: Optimized (Anti-Porpoising) — steep 62/60 deg pushrods, raised rake & stiffer damping.
    let res1 = run(&p, 1);
    let obj1 = eval_measurement(&opt.objectives[0].expr, &res1, &[], "").unwrap();
    let az_rms1 = eval_measurement("rms(\"Chassis.acceleration z\", 0.20, 0.85)", &res1, &[], "").unwrap();
    let ay_rms1 = eval_measurement("rms(\"Chassis.angular acceleration y\", 0.20, 0.85)", &res1, &[], "").unwrap();
    let ub1 = eval_measurement("-mean(\"UnderbodyAero.force z\", 0.45, 0.85)", &res1, &[], "").unwrap();
    let fw1 = eval_measurement("-mean(\"FrontWingAero.force z\", 0.45, 0.85)", &res1, &[], "").unwrap();
    let rw1 = eval_measurement("-mean(\"RearWingAero.force z\", 0.45, 0.85)", &res1, &[], "").unwrap();
    let df1 = ub1 + fw1 + rw1;
    let hf_min1 = eval_measurement("min(\"FrontRideProbe.relative position z\")", &res1, &[], "").unwrap();
    let hr_min1 = eval_measurement("min(\"RearRideProbe.relative position z\")", &res1, &[], "").unwrap();
    let plank_f1 = eval_measurement("max(\"PlankFront.force\")", &res1, &[], "").unwrap();
    let plank_r1 = eval_measurement("max(\"PlankRear.force\")", &res1, &[], "").unwrap();

    measure("formula_3d_optimized_porpoising_obj", obj1, 1.08);
    measure("formula_3d_optimized_az_rms", az_rms1, 0.64);
    measure("formula_3d_optimized_downforce_350_n", df1, 6_270.0);

    assert!(obj1 < 0.20 * obj0, "optimized porpoising obj ({obj1:.2}) must cut baseline ({obj0:.2}) by > 80%");
    assert!(ay_rms1 < 0.15 * ay_rms0, "optimized pitch RMS ({ay_rms1:.3}) must drop > 85% vs baseline ({ay_rms0:.2})");
    assert!(ub1 > 200.0 && fw1 > 1_000.0 && rw1 > 1_000.0, "all 3 LBM surfaces must generate downforce (UB={ub1:.0}, FW={fw1:.0}, RW={rw1:.0} N)");
    assert!(df1 >= 5_500.0, "optimized 350 km/h 3D LBM downforce ({df1:.0} N) must stay >= 5.5 kN");
    assert!(hf_min1 >= 0.016, "optimized front clearance ({:.1} mm) must stay >= 16 mm", hf_min1 * 1e3);
    assert!(hr_min1 >= 0.022, "optimized rear clearance ({:.1} mm) must stay >= 22 mm", hr_min1 * 1e3);
    assert!(plank_f1 < 1.0 && plank_r1 < 1.0, "optimized car must have zero plank strikes (F={plank_f1:.1}, R={plank_r1:.1} N)");
}

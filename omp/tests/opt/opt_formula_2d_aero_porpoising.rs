//! Physics & optimization validation for `opt_formula_2d_aero_porpoising`
//! (2D ground-effect formula car: live 2D D2Q9 LBM CFD-FSI optimization simultaneously
//! varying morphing Venturi floor throat, rear diffuser angle, front/rear wing geometry,
//! and suspension parameters across 150–350 km/h).

use crate::common::*;
use omp::opt::kpi::eval_measurement;

#[test]
fn opt_formula_2d_lbm_morphing_aero_baseline_vs_optimized() {
    let p = demo_id("opt_formula_2d_aero_porpoising");
    let issues = omp::validate::validate(&p);
    let msgs: Vec<String> = issues.iter().map(|i| i.text(&p)).collect();
    assert!(msgs.is_empty(), "expected zero check issues, got: {msgs:?}");

    let opt = p.opt.as_ref().expect("opt setup");
    assert_eq!(opt.vars.len(), 9, "expected 5 morphing aero geometry + 4 suspension design variables");
    assert_eq!(opt.constraints.len(), 3, "expected downforce + front/rear clearance constraints");

    // Case 0: Baseline (Porpoising) — deep 40 mm Venturi throat and soft suspension squat onto the
    // rear skid plank (15.5 kN strike) with strong heave + pitch porpoising.
    let res0 = run(&p, 0);
    let obj0 = eval_measurement(&opt.objectives[0].expr, &res0, &[], "").unwrap();
    let ay_rms0 = eval_measurement("rms(\"Chassis.acceleration y\", 0.20, 0.85)", &res0, &[], "").unwrap();
    let arz_rms0 = eval_measurement("rms(\"Chassis.angular acceleration z\", 0.20, 0.85)", &res0, &[], "").unwrap();
    let df0 = eval_measurement(
        "-(mean(\"UnderbodyAero.force y\", 0.45, 0.85) + mean(\"FrontWingAero.force y\", 0.45, 0.85) + mean(\"RearWingAero.force y\", 0.45, 0.85))",
        &res0,
        &[],
        "",
    )
    .unwrap();
    let plank_r0 = eval_measurement("max(\"PlankRear.force\")", &res0, &[], "").unwrap();

    measure("formula_2d_baseline_porpoising_obj", obj0, 12.11);
    measure("formula_2d_baseline_ay_rms", ay_rms0, 5.12);
    measure("formula_2d_baseline_downforce_350_n", df0, 16_460.0);

    assert!(obj0 > 6.0, "baseline should porpoise strongly (obj = {obj0:.2} m/s^2)");
    assert!(ay_rms0 > 2.5, "baseline heave RMS should be high ({ay_rms0:.2} m/s^2)");
    assert!(arz_rms0 > 2.0, "baseline pitch RMS should be high ({arz_rms0:.2} rad/s^2)");
    assert!(plank_r0 > 3_000.0, "baseline should strike rear skid plank (peak = {plank_r0:.0} N)");
    assert!(df0 > 10_000.0, "baseline 2D LBM should generate substantial downforce ({df0:.0} N)");

    // Case 1: Optimized (Aero + Suspension) — BO-discovered interior optimum with shallower 7.4 mm
    // Venturi throat, 21.4 deg rear diffuser, 12.3/14.7 deg wings, raised rake, and stiffened springs.
    let res1 = run(&p, 1);
    let obj1 = eval_measurement(&opt.objectives[0].expr, &res1, &[], "").unwrap();
    let ay_rms1 = eval_measurement("rms(\"Chassis.acceleration y\", 0.20, 0.85)", &res1, &[], "").unwrap();
    let arz_rms1 = eval_measurement("rms(\"Chassis.angular acceleration z\", 0.20, 0.85)", &res1, &[], "").unwrap();
    let ub1 = eval_measurement("-mean(\"UnderbodyAero.force y\", 0.45, 0.85)", &res1, &[], "").unwrap();
    let fw1 = eval_measurement("-mean(\"FrontWingAero.force y\", 0.45, 0.85)", &res1, &[], "").unwrap();
    let rw1 = eval_measurement("-mean(\"RearWingAero.force y\", 0.45, 0.85)", &res1, &[], "").unwrap();
    let df1 = ub1 + fw1 + rw1;
    let hf_min1 = eval_measurement("min(\"FrontRideProbe.relative position y\")", &res1, &[], "").unwrap();
    let hr_min1 = eval_measurement("min(\"RearRideProbe.relative position y\")", &res1, &[], "").unwrap();
    let plank_f1 = eval_measurement("max(\"PlankFront.force\")", &res1, &[], "").unwrap();
    let plank_r1 = eval_measurement("max(\"PlankRear.force\")", &res1, &[], "").unwrap();

    measure("formula_2d_optimized_porpoising_obj", obj1, 1.15);
    measure("formula_2d_optimized_ay_rms", ay_rms1, 0.60);
    measure("formula_2d_optimized_downforce_350_n", df1, 24_990.0);

    assert!(obj1 < 0.25 * obj0, "optimized porpoising obj ({obj1:.2}) must cut baseline ({obj0:.2}) by > 75%");
    assert!(arz_rms1 < 0.25 * arz_rms0, "optimized pitch RMS ({arz_rms1:.3}) must drop > 75% vs baseline ({arz_rms0:.2})");
    assert!(ub1 > 10_000.0 && fw1 > 500.0 && rw1 > 2_000.0, "all 3 morphing 2D LBM surfaces must generate downforce (UB={ub1:.0}, FW={fw1:.0}, RW={rw1:.0} N)");
    assert!(df1 >= 18_000.0 && df1 > df0, "optimized 350 km/h 2D LBM downforce ({df1:.0} N) must exceed 18 kN and beat baseline ({df0:.0} N)");
    assert!(hf_min1 >= 0.020, "optimized front clearance ({:.1} mm) must stay >= 20 mm", hf_min1 * 1e3);
    assert!(hr_min1 >= 0.025, "optimized rear clearance ({:.1} mm) must stay >= 25 mm", hr_min1 * 1e3);
    assert!(plank_f1 < 1.0 && plank_r1 < 1.0, "optimized car must have zero plank strikes (F={plank_f1:.1}, R={plank_r1:.1} N)");
}

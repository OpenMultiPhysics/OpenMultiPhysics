//! Physics validation tests for `thd()` / windowed `mean()` / `rms()` KPI reductions
//! and end-to-end verification of `opt_ev_charger_dab` (75 kW, 380-500 VAC, 150-1000 V /
//! up to 800 A SiC AFE + DAB EV fast charger efficiency vs AC grid current THD optimization).

use crate::common::*;
use omp::demos::layout_flow;
use omp::model::StudyKind;
use omp::opt::kpi::eval_measurement;
use omp::opt::run_optimization;
use omp::opt::schema::EvalStatus;
use omp::run::CaseResult;
use std::f64::consts::TAU;
use std::sync::atomic::AtomicBool;

fn harmonic_case_result() -> CaseResult {
    let f0 = 60.0_f64;
    let dt = 1e-5_f64;
    let t_end = 0.08_f64;
    let n = (t_end / dt).round() as usize;
    let mut time = Vec::with_capacity(n + 1);
    let mut y = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let t = k as f64 * dt;
        time.push(t);
        // Transient DC offset before t = 0.02 s, pure multi-harmonic AC for t >= 0.02 s:
        // y(t) = 2.0 + 100*sin(w0*t) + 3*sin(5*w0*t) + 4*cos(7*w0*t)
        // Analytic THD for t >= 0.03 s (3 full cycles): sqrt(3^2 + 4^2) / 100 = 0.05 (5.0 %)
        // Analytic RMS for t >= 0.03 s: sqrt(2^2 + 0.5*(100^2 + 3^2 + 4^2)) = sqrt(5016.5) = 70.82725464...
        let dc = if t < 0.02 { 50.0 * (1.0 - t / 0.02) + 2.0 } else { 2.0 };
        let val =
            dc + 100.0 * (TAU * f0 * t).sin() + 3.0 * (5.0 * TAU * f0 * t).sin() + 4.0 * (7.0 * TAU * f0 * t).cos();
        y.push(val);
    }
    CaseResult {
        case: 0,
        case_name: "synthetic".into(),
        kind: StudyKind::Transient,
        channels: vec![omp::run::ChannelMeta { comp: "Line".into(), name: "current".into(), unit: "A".into() }],
        time,
        data: vec![y],
        frames: vec![],
        modes: vec![],
        spectra: vec![],
        visuals: vec![],
        arrows: vec![],
        fields: vec![],
        metrics: vec![],
        size: 1.0,
        log: vec![],
        error: None,
        wall_time: 0.0,
        simulated_time: None,
        solver_wall_time: None,
        n_coords: (0, 0, 0),
        field_name: String::new(),
        harmonics: vec![],
        flow: None,
        flow_frames: vec![],
        audio: vec![],
        curves: vec![],
        pathways: vec![],
        circ: None,
        mech: None,
        therm: None,
        vehicles: vec![],
        cfd: None,
        nozzle_fields: vec![],
        pde_fields: vec![],
        mag: None,
        mag_3d: None,
        sensor_raw: vec![],
        stress_tensors: vec![],
        fe_volumes: vec![],
        fatigue_maps: vec![],
        audit: None,
        topopt: None,
        store: None,
        store_key: omp::run::StoreKey::fresh(),
        sections: Default::default(),
    }
}

#[test]
fn kpi_thd_and_windowed_mean_rms_match_analytic_harmonics() {
    let res = harmonic_case_result();
    let mean_w = eval_measurement("mean(\"Line.current\", 0.03, 0.08)", &res, &[], "").unwrap();
    let rms_w = eval_measurement("rms(\"Line.current\", 0.03, 0.08)", &res, &[], "").unwrap();
    let thd_w = eval_measurement("thd(\"Line.current\", 60.0, 0.03)", &res, &[], "").unwrap();
    assert!((mean_w - 2.0).abs() < 1e-4, "windowed mean = {mean_w}, expected 2.0");
    let expected_rms = (2.0_f64.powi(2) + 0.5 * (100.0_f64.powi(2) + 3.0_f64.powi(2) + 4.0_f64.powi(2))).sqrt();
    assert!((rms_w - expected_rms).abs() < 1e-3, "windowed rms = {rms_w}, expected {expected_rms}");
    assert!((thd_w - 0.05).abs() < 1e-3, "thd = {thd_w}, expected 0.05");
}

#[test]
fn opt_ev_charger_dab_check_layout_nominal_and_pareto() {
    let p = demo_id("opt_ev_charger_dab");
    let issues = omp::validate::validate(&p);
    let errs: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(&p)).collect();
    assert!(errs.is_empty(), "model check errors: {errs:?}");

    let q = layout_flow::quality(&p);
    assert_eq!(q.overlap, 0, "layout has {} box overlaps", q.overlap);
    assert_eq!(q.label, 0, "layout has {} label collisions", q.label);
    assert_eq!(q.line_box, 0, "layout has {} lines through boxes", q.line_box);

    // Nominal 480 VAC -> 800 V / 75 kW case
    let res = run(&p, 0);
    let rating_notes: Vec<&str> =
        res.log.iter().flat_map(|l| l.lines()).filter(|l| l.contains("exceeds the rat")).collect();
    assert!(rating_notes.is_empty(), "unexpected device rating notes: {rating_notes:?}");

    let vout_ss = eval_measurement("mean(\"Vout.voltage\", 0.03, 0.08)", &res, &[], "").unwrap();
    assert!((vout_ss - 800.0).abs() < 2.0, "steady-state Vout = {vout_ss:.2} V, expected 800 V");

    let pout_ss = eval_measurement("mean(\"Iout.power (V·I to ground)\", 0.03, 0.08)", &res, &[], "").unwrap();
    assert!((pout_ss - 75_000.0).abs() < 500.0, "steady-state Pout = {pout_ss:.1} W, expected 75000 W");

    let opt = p.opt.as_ref().expect("opt setup");
    let eff = eval_measurement(&opt.objectives[0].expr, &res, &[], "").unwrap();
    let thd = eval_measurement(&opt.objectives[1].expr, &res, &[], "").unwrap();
    measure("dab_nominal_eff_pct", eff, 98.56);
    measure("dab_nominal_thd_pct", thd, 0.71);

    // Phasor energy balance (independent of the efficiency expression): the 3-phase grid power at (almost) unity power
    // factor is P = sqrt(3) V_LL I_rms, with V_LL = 480 V (the demo drives each phase with V_LL sqrt(2/3) peak). The
    // reactive current of the 15 uF filter capacitors (omega C V_ph = 1.6 A of 91.5 A) lowers cos(phi) to 0.9998, and
    // 0.7 % THD adds 0.003 % to the rms, so the neglected terms move the ratio P_current / P_meter by at most 2.5e-4
    // (1 / cos(phi) = 1.0002 plus the rms increase). Observed 5.6e-5; the bound is 2.5e-4, still far below a real power error.
    let p_grid_w = eval_measurement(
        "((at_time(\"GridA.energy delivered\", 0.08) - at_time(\"GridA.energy delivered\", 0.03)) + (at_time(\"GridB.energy delivered\", 0.08) - at_time(\"GridB.energy delivered\", 0.03)) + (at_time(\"GridC.energy delivered\", 0.08) - at_time(\"GridC.energy delivered\", 0.03))) / 0.05",
        &res,
        &[],
        "",
    )
    .unwrap();
    let i_rms = eval_measurement("rms(\"LgridA.current\", 0.03, 0.08)", &res, &[], "").unwrap();
    let p_from_current = 3.0_f64.sqrt() * 480.0 * i_rms;
    measure("dab_grid_power_from_current_w", p_from_current, p_grid_w);
    assert!(
        (p_from_current / p_grid_w - 1.0).abs() < 2.5e-4,
        "grid power from phase current {p_from_current:.0} W vs energy-meter power {p_grid_w:.0} W"
    );

    assert!(eff > 97.5 && eff < 99.8, "nominal efficiency = {eff:.2} % out of physical range");
    assert!(thd > 0.2 && thd < 5.0, "nominal AC current THD = {thd:.2} % out of expected range");

    let mut p_opt = p.clone();
    if let Some(opt_cfg) = p_opt.opt.as_mut() {
        opt_cfg.settings.doe_samples = 8;
        opt_cfg.settings.max_evals = 14;
    }
    let opt_res = run_optimization(&p_opt, &AtomicBool::new(false), None).expect("opt_ev_charger_dab optimization");
    let feasible: Vec<_> = opt_res.candidates.iter().filter(|c| c.status == EvalStatus::Ok && c.feasible).collect();
    measure("dab_feasible_count", feasible.len() as f64, 8.0);
    assert!(feasible.len() >= 3, "expected >= 3 feasible candidates, got {}", feasible.len());
    for c in &feasible {
        assert!(c.objectives[0] > 97.0, "feasible efficiency too low: {}", c.objectives[0]);
        assert!(c.objectives[1] <= 5.0, "feasible THD exceeded IEEE 519: {}", c.objectives[1]);
    }
}

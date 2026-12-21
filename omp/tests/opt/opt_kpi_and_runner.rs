//! Integration tests for measurement expression evaluation (`kpi`), `CaseSetup::with_overrides`,
//! `validate` checks on `OptSetup`/`McSetup`, `EvalMode::KpiOnly` vs `EvalMode::Full`,
//! end-to-end Chrono optimization (`run_optimization`), and Robust Design Optimization (RDO)
//! with `OptGoal::Target`.

use crate::common::*;
use omp::model::{CaseParam, StudyKind, Value};
use omp::opt::kpi::{eval_constraint_margin, eval_measurement, objective_to_min};
use omp::opt::run_optimization;
use omp::opt::schema::{
    CmpOp, Constraint, CorrelationSpec, DesignVar, Distribution, DoeSampler, McOutputSpec, McSettings, McSetup,
    Objective, OptGoal, OptMethod, OptSettings, OptSetup, UncertainVar, VarKind,
};
use omp::run::{CaseResult, ChannelMeta, EvalMode, run_case_with_mode};
use omp::wbm_link::Spectrum;

fn synthetic_result() -> CaseResult {
    CaseResult {
        case: 0,
        case_name: "synthetic".into(),
        kind: StudyKind::Transient,
        channels: vec![
            ChannelMeta { comp: "Sensor".into(), name: "x".into(), unit: "m".into() },
            ChannelMeta { comp: "Sensor".into(), name: "bad".into(), unit: "m".into() },
            ChannelMeta { comp: "A".into(), name: "len".into(), unit: "m".into() },
            ChannelMeta { comp: "B".into(), name: "len".into(), unit: "mm".into() },
            ChannelMeta { comp: "C".into(), name: "dt".into(), unit: "s".into() },
        ],
        time: vec![0.0, 0.25, 0.5, 0.75, 1.0],
        data: vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![1.0, f64::NAN, 3.0, f64::INFINITY, 5.0],
            vec![1.0, 1.0, 1.0, 1.0, 1.0],
            vec![500.0, 500.0, 500.0, 500.0, 500.0],
            vec![2.0, 2.0, 2.0, 2.0, 2.0],
        ],
        frames: vec![],
        modes: vec![],
        spectra: vec![Spectrum {
            comp: "Mic".into(),
            name: "SPL".into(),
            unit: "dB".into(),
            freq: vec![100.0, 200.0, 300.0],
            data: vec![-45.0, -8.0, -22.0],
        }],
        visuals: vec![],
        arrows: vec![],
        fields: vec![],
        metrics: vec![("Drive".into(), "eta".into(), 0.92, "-".into())],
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
fn kpi_eval_measurement_units_nan_spectra_and_constraints() {
    let res = synthetic_result();
    let params = vec![("k".to_string(), 250.0)];

    // 1. Arithmetic, constants, scalar functions, metric lookup, and parameter references
    let arith = eval_measurement("2 * sin(pi / 6) + sqrt(9) + hypot(3, 4)", &res, &params, "").unwrap();
    assert!((arith - 9.0).abs() < 1e-12, "arith = {arith}, expected 9.0");
    let p_expr = eval_measurement("k * 2 + metric(\"Drive.eta\") * 100", &res, &params, "").unwrap();
    assert!((p_expr - 592.0).abs() < 1e-12, "p_expr = {p_expr}, expected 592.0");

    // 2. [unit] annotations and target unit conversions
    let len_cm = eval_measurement("100 [mm] + 0.5 [m]", &res, &params, "cm").unwrap();
    assert!((len_cm - 60.0).abs() < 1e-12, "100 mm + 0.5 m = {len_cm} cm, expected 60.0");

    // 3. Time-weighted reductions on finite channel and strict NaN/Inf rejection on corrupted channel.
    // On t = [0.0, 0.25, 0.5, 0.75, 1.0], y(t) = 1 + 4t = [1.0, 2.0, 3.0, 4.0, 5.0]:
    //   exact trapezoid mean = int_0^1 (1 + 4t) dt = 3.0
    //   exact piecewise-linear quadratic integral rms = sqrt(int_0^1 (1 + 4t)^2 dt)
    //     = sqrt(((1 + 4)^3 - 1^3) / 12) = sqrt(124 / 12) = sqrt(31 / 3)
    let mean_x = eval_measurement("mean(\"Sensor.x\")", &res, &params, "").unwrap();
    let min_x = eval_measurement("min(\"Sensor.x\")", &res, &params, "").unwrap();
    let max_x = eval_measurement("max(\"Sensor.x\")", &res, &params, "").unwrap();
    let rms_x = eval_measurement("rms(\"Sensor.x\")", &res, &params, "").unwrap();
    assert!((mean_x - 3.0).abs() < 1e-12, "mean_x = {mean_x}, expected 3.0");
    assert!((min_x - 1.0).abs() < 1e-12, "min_x = {min_x}, expected 1.0");
    assert!((max_x - 5.0).abs() < 1e-12, "max_x = {max_x}, expected 5.0");
    let expected_rms = (31.0_f64 / 3.0).sqrt();
    assert!((rms_x - expected_rms).abs() < 1e-12, "rms_x = {rms_x}, expected {expected_rms}");

    for red in ["mean", "rms", "min", "max"] {
        let expr = format!("{red}(\"Sensor.bad\")");
        assert!(
            eval_measurement(&expr, &res, &params, "").is_err(),
            "{expr} must fail when channel contains NaN or Inf"
        );
    }

    // 4. Signed spectrum_peak on negative dB spectra (-8 dB > -22 dB > -45 dB)
    let pk_amp = eval_measurement("peak_amp(\"Mic.SPL\")", &res, &params, "").unwrap();
    let pk_freq = eval_measurement("peak_freq(\"Mic.SPL\")", &res, &params, "Hz").unwrap();
    let sp_max = eval_measurement("spectrum_max(\"Mic.SPL\")", &res, &params, "").unwrap();
    let sp_min = eval_measurement("spectrum_min(\"Mic.SPL\")", &res, &params, "").unwrap();
    assert!((pk_amp - (-8.0)).abs() < 1e-12, "peak_amp = {pk_amp}, expected -8.0");
    assert!((pk_freq - 200.0).abs() < 1e-12, "peak_freq = {pk_freq}, expected 200.0");
    assert!((sp_max - (-8.0)).abs() < 1e-12, "spectrum_max = {sp_max}, expected -8.0");
    assert!((sp_min - (-45.0)).abs() < 1e-12, "spectrum_min = {sp_min}, expected -45.0");

    // 5. Non-strict DimInfo::Known scale alignment (m + mm -> 1.5 m or 1500 mm)
    let sum_si = eval_measurement("mean(\"A.len\") + mean(\"B.len\")", &res, &params, "").unwrap();
    let sum_mm = eval_measurement("mean(\"A.len\") + mean(\"B.len\")", &res, &params, "mm").unwrap();
    assert!((sum_si - 1.5).abs() < 1e-12, "m + mm in SI = {sum_si}, expected 1.5");
    assert!((sum_mm - 1500.0).abs() < 1e-12, "m + mm in mm = {sum_mm}, expected 1500.0");

    // 6. Dimension mismatch errors (addition of m and s, and target unit mismatch)
    let err_add = eval_measurement("mean(\"A.len\") + mean(\"C.dt\")", &res, &params, "").unwrap_err();
    assert!(err_add.contains("cannot add"), "unexpected add mismatch error: {err_add}");
    let err_tgt = eval_measurement("mean(\"A.len\")", &res, &params, "s").unwrap_err();
    assert!(err_tgt.contains("unit mismatch"), "unexpected target mismatch error: {err_tgt}");

    // 7. eval_constraint_margin sign convention (<= 0 feasible, > 0 violated)
    let c_le = Constraint { name: "le".into(), expr: "mean(\"Sensor.x\")".into(), op: CmpOp::Le, limit: 2.9, tol: 0.2 };
    // val = 3.0 <= 2.9 + 0.2 => margin = 3.0 - 2.9 - 0.2 = -0.1 <= 0
    assert!((eval_constraint_margin(&c_le, &res, &params).unwrap() - (-0.1)).abs() < 1e-12);

    let c_le_viol =
        Constraint { name: "le_v".into(), expr: "mean(\"Sensor.x\")".into(), op: CmpOp::Le, limit: 2.7, tol: 0.2 };
    assert!((eval_constraint_margin(&c_le_viol, &res, &params).unwrap() - 0.1).abs() < 1e-12);

    let c_ge = Constraint { name: "ge".into(), expr: "mean(\"Sensor.x\")".into(), op: CmpOp::Ge, limit: 3.1, tol: 0.2 };
    // 3.1 - 3.0 - 0.2 = -0.1 <= 0
    assert!((eval_constraint_margin(&c_ge, &res, &params).unwrap() - (-0.1)).abs() < 1e-12);

    let c_eq =
        Constraint { name: "eq".into(), expr: "mean(\"Sensor.x\")".into(), op: CmpOp::Eq, limit: 3.05, tol: 0.1 };
    // |3.0 - 3.05| - 0.1 = -0.05 <= 0
    assert!((eval_constraint_margin(&c_eq, &res, &params).unwrap() - (-0.05)).abs() < 1e-12);
}

#[test]
fn case_setup_overrides_and_opt_mc_validation() {
    let mut p = demo_id("spring_mass_cases");
    let orig_cases = p.cases.clone();

    // CaseSetup::with_overrides preserves units and does not mutate original
    let ov = orig_cases.with_overrides(1, &[("k".into(), 9000.0), ("extra".into(), 42.0)]);
    assert_eq!(ov.cases.len(), 1);
    assert_eq!(ov.value("k", 0), Some(9000.0));
    assert_eq!(ov.value("c", 0), Some(20.0));
    assert_eq!(ov.value("extra", 0), Some(42.0));
    assert_eq!(ov.params.iter().find(|cp| cp.name == "k").unwrap().unit, "N/m");
    assert_eq!(ov.params.iter().find(|cp| cp.name == "c").unwrap().unit, "N·s/m");
    assert_eq!(orig_cases.value("k", 1), Some(5000.0));
    assert!(orig_cases.value("extra", 0).is_none());

    // Valid OptSetup + McSetup pass validation without errors
    p.opt = Some(OptSetup {
        vars: vec![
            DesignVar {
                param: "k".into(),
                kind: VarKind::Continuous { lo: 1000.0, hi: 20000.0, log_scale: false },
                unit: "N/m".into(),
                initial: Some(5000.0),
            },
            DesignVar {
                param: "c".into(),
                kind: VarKind::Continuous { lo: 5.0, hi: 200.0, log_scale: false },
                unit: "N·s/m".into(),
                initial: None,
            },
        ],
        objectives: vec![Objective {
            name: "deflection".into(),
            expr: "rms(\"Suspension.deflection\")".into(),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: "m".into(),
        }],
        constraints: vec![Constraint {
            name: "force_lim".into(),
            expr: "max(\"Suspension.force\")".into(),
            op: CmpOp::Le,
            limit: 1000.0,
            tol: 0.0,
        }],
        settings: OptSettings::default(),
    });
    p.mc = Some(McSetup {
        vars: vec![
            UncertainVar {
                param: "k".into(),
                unit: "N/m".into(),
                dist: Distribution::Normal { mean: 5000.0, std: 250.0 },
            },
            UncertainVar {
                param: "c".into(),
                unit: "N·s/m".into(),
                dist: Distribution::Uniform { lo: 15.0, hi: 25.0 },
            },
        ],
        correlations: CorrelationSpec { pairs: vec![("k".into(), "c".into(), 0.3)] },
        outputs: vec![McOutputSpec {
            name: "defl".into(),
            expr: "rms(\"Suspension.deflection\")".into(),
            unit: "m".into(),
            lsl: Some(0.0),
            usl: Some(0.1),
        }],
        constraints: vec![],
        settings: McSettings::default(),
    });
    let ok_errs = validation_errors(&p);
    assert!(ok_errs.is_empty(), "valid OptSetup/McSetup failed validation: {ok_errs:?}");

    // Invalid OptSetup & McSetup including unit incompatibility between DesignVar/UncertainVar and CaseParam
    p.opt = Some(OptSetup {
        vars: vec![
            DesignVar {
                param: "k".into(),
                kind: VarKind::Continuous { lo: -1.0, hi: 10.0, log_scale: true },
                unit: "m".into(),
                initial: None,
            },
            DesignVar {
                param: "k".into(),
                kind: VarKind::Continuous { lo: 1.0, hi: 2.0, log_scale: false },
                unit: String::new(),
                initial: None,
            },
        ],
        objectives: vec![Objective { name: "bad".into(), expr: "unknown_fn(\"x\")".into(), ..Default::default() }],
        constraints: vec![],
        settings: OptSettings { max_evals: 0, ..Default::default() },
    });
    p.mc = Some(McSetup {
        vars: vec![UncertainVar {
            param: "c".into(),
            unit: "m".into(),
            dist: Distribution::Normal { mean: 20.0, std: -1.0 },
        }],
        correlations: CorrelationSpec { pairs: vec![("c".into(), "missing_var".into(), 1.5)] },
        outputs: vec![McOutputSpec {
            name: "bad_lim".into(),
            expr: "rms(\"Suspension.deflection\")".into(),
            unit: String::new(),
            lsl: Some(0.5),
            usl: Some(0.1),
        }],
        constraints: vec![],
        settings: McSettings { n_samples: 0, ..Default::default() },
    });
    let errs = validation_errors(&p);
    let joined = errs.join("\n");
    assert!(joined.contains("incompatible with Case Setup parameter unit"), "missing unit mismatch error:\n{joined}");
    assert!(joined.contains("log_scale requires lo > 0"), "missing log_scale error:\n{joined}");
    assert!(joined.contains("duplicate design variable"), "missing duplicate var error:\n{joined}");
    assert!(joined.contains("max_evals must be greater than 0"), "missing max_evals error:\n{joined}");
    assert!(joined.contains("std > 0"), "missing Normal std error:\n{joined}");
    assert!(joined.contains("not a declared uncertain variable"), "missing correlation var error:\n{joined}");
    assert!(joined.contains("|r| <= 1"), "missing correlation bound error:\n{joined}");
    assert!(joined.contains("lsl (0.5) must be less than usl (0.1)"), "missing lsl/usl error:\n{joined}");
    assert!(joined.contains("n_samples must be greater than 0"), "missing n_samples error:\n{joined}");
}

#[test]
fn eval_mode_kpi_only_matches_full_trajectories() {
    let p = demo_id("spring_mass_cases");
    let cancel = AtomicBool::new(false);
    let full = run_case_with_mode(&p, 0, EvalMode::Full, &cancel, &mut |_| {}, &mut |_| {}, None);
    let kpi = run_case_with_mode(&p, 0, EvalMode::KpiOnly, &cancel, &mut |_| {}, &mut |_| {}, None);

    assert!(full.error.is_none(), "Full run failed: {:?}", full.error);
    assert!(kpi.error.is_none(), "KpiOnly run failed: {:?}", kpi.error);
    assert!(!full.frames.is_empty(), "Full mode should record 3D frames");
    assert!(kpi.frames.is_empty(), "KpiOnly mode must skip 3D frames");
    assert_eq!(kpi.time, full.time, "time grids differ");
    assert_eq!(kpi.channels.len(), full.channels.len(), "channel count differs");
    assert_eq!(kpi.metrics, full.metrics, "scalar metrics differ");

    for (c, (dk, df)) in kpi.data.iter().zip(full.data.iter()).enumerate() {
        assert_eq!(dk.len(), df.len(), "channel {c} length differs");
        let ch = &kpi.channels[c];
        if ch.comp == "Solver" && (ch.name.contains("wall time") || ch.name.contains("real-time factor")) {
            continue;
        }
        for (i, (&vk, &vf)) in dk.iter().zip(df.iter()).enumerate() {
            assert!(
                (vk - vf).abs() < 1e-12,
                "channel {c} ({} | {}) sample {i}: KpiOnly={vk} vs Full={vf}",
                ch.comp,
                ch.name
            );
        }
    }
}

#[test]
fn spring_mass_optimization_and_rdo_target() {
    // 1. Deterministic optimization on fast Chrono spring-mass oscillator (<= 35 evals)
    let mut p = demo_id("spring_mass_cases");
    p.study.t_end = 1.5;
    p.study.dt = 2e-3;
    p.study.out_dt = 5e-3;
    p.opt = Some(OptSetup {
        vars: vec![
            DesignVar {
                param: "k".into(),
                kind: VarKind::Continuous { lo: 2000.0, hi: 10000.0, log_scale: false },
                unit: "N/m".into(),
                initial: Some(2500.0),
            },
            DesignVar {
                param: "c".into(),
                kind: VarKind::Continuous { lo: 10.0, hi: 150.0, log_scale: false },
                unit: "N·s/m".into(),
                initial: Some(20.0),
            },
        ],
        objectives: vec![Objective {
            name: "defl_rms".into(),
            expr: "rms(\"Suspension.deflection\")".into(),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: "m".into(),
        }],
        constraints: vec![],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 8,
            max_evals: 25,
            seed: 42,
            ..Default::default()
        },
    });
    let cancel = AtomicBool::new(false);
    let res = run_optimization(&p, &cancel, None).unwrap();
    assert!(res.candidates.len() <= 35, "expected <= 35 evals, got {}", res.candidates.len());
    let best = &res.candidates[res.best_index.expect("spring-mass opt best")];
    assert!(best.feasible);
    // Analytic static deflection m*g/k: at k=2000 -> 49.05 mm; at k=10000 -> 9.81 mm.
    // BO should find stiff, well-damped design with RMS deflection << 25 mm.
    assert!(best.objectives[0] < 0.018, "optimized RMS deflection = {} m, expected < 0.018 m", best.objectives[0]);
    assert!(best.params[0] > 7000.0, "optimized stiffness k = {} N/m, expected > 7000 N/m", best.params[0]);

    // 2. Robust Design Optimization (RDO) with OptGoal::Target and rdo_sigma_weight > 0
    // Static equilibrium deflection delta(k, m) = m * g / k.
    // For target = 0.03 m and m ~ N(10, 1) kg, deterministic k* = 98.1 / 0.03 = 3270 N/m.
    let mut rdo_p = demo_id("spring_mass_cases");
    rdo_p.study.t_end = 1.0;
    rdo_p.study.dt = 2e-3;
    rdo_p.study.out_dt = 5e-3;
    if let Some(mass) = rdo_p.components.iter_mut().find(|c| c.name == "Mass") {
        mass.params.insert("mass".into(), Value::Param("m".into()));
    }
    if let Some(bump) = rdo_p.components.iter_mut().find(|c| c.name == "Bump") {
        bump.params.insert("fn".into(), f(FnSpec::Const { v: 0.0 }));
    }
    if let Some(cp_c) = rdo_p.cases.params.iter_mut().find(|cp| cp.name == "c") {
        cp_c.values = vec![150.0; cp_c.values.len()];
    }
    rdo_p.cases.params.push(CaseParam {
        name: "m".into(),
        unit: "kg".into(),
        description: "mass".into(),
        values: vec![10.0, 10.0, 10.0],
    });
    rdo_p.mc = Some(McSetup {
        vars: vec![UncertainVar {
            param: "m".into(),
            unit: "kg".into(),
            dist: Distribution::Normal { mean: 10.0, std: 1.0 },
        }],
        ..Default::default()
    });
    let target_defl = 0.03;
    rdo_p.opt = Some(OptSetup {
        vars: vec![DesignVar {
            param: "k".into(),
            kind: VarKind::Continuous { lo: 1500.0, hi: 5500.0, log_scale: false },
            unit: "N/m".into(),
            initial: Some(2500.0),
        }],
        objectives: vec![Objective {
            name: "final_defl".into(),
            expr: "final(\"Suspension.deflection\")".into(),
            goal: OptGoal::Target(target_defl),
            weight: 1.0,
            unit: "m".into(),
        }],
        constraints: vec![],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 5,
            max_evals: 16,
            rdo_sigma_weight: 2.0,
            rdo_samples: 8,
            seed: 42,
            ..Default::default()
        },
    });
    let rdo_res = run_optimization(&rdo_p, &cancel, None).unwrap();
    let rdo_best = &rdo_res.candidates[rdo_res.best_index.expect("RDO best")];
    // For OptGoal::Target(t), engine encodes RDO score as t + score_min so objective_to_min recovers score_min >= 0.
    assert!(
        rdo_best.objectives[0] >= target_defl,
        "RDO Target raw display {} must be >= target {target_defl}",
        rdo_best.objectives[0]
    );
    let score_min = objective_to_min(OptGoal::Target(target_defl), rdo_best.objectives[0]);
    assert!(score_min < 0.01, "RDO Target score mu + 2*sigma = {score_min}, expected < 0.01");
    assert!(
        rel(rdo_best.params[0], 3270.0) < 0.05,
        "RDO stiffness k = {:.1} N/m, expected within 5% of analytical 3270 N/m",
        rdo_best.params[0]
    );
}

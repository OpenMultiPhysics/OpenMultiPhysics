//! `user_kpi(ch, "module", ...)` in a measurement expression (`opt::kpi`, `usercode::KpiHook`, entry `omp_kpi`): the RMS KPI of
//! `builtin:physics` (trapezoid rule on y^2) of a sampled sine against the analytic value A / sqrt(2) and against the built-in
//! `rms()` (which integrates the piecewise-linear signal exactly: the two differ by the trapezoid error of y^2).
//!
//! Series: y = 3 sin(2 pi t) for t in [0, 2] s at 2001 samples (two periods). Expected: RMS 3 / sqrt(2) = 2.1213; the user KPI
//! within 1e-6 relative of it, within 1e-5 of `rms()`; it composes with scalar arithmetic (`user_kpi(...) / 3`); a module
//! without `omp_kpi` and an unknown module are errors, and `user_kpi` is rejected by the adjoint (derivative-free methods only).

use crate::common::*;
use omp::opt::kpi::{check_measurement_expr, eval_measurement};
use omp::run::{CaseResult, ChannelMeta};

fn sine_result() -> CaseResult {
    let t: Vec<f64> = (0..2001).map(|i| i as f64 * 1e-3).collect();
    let y: Vec<f64> = t.iter().map(|t| 3.0 * (2.0 * std::f64::consts::PI * t).sin()).collect();
    let mut r: CaseResult = serde_json::from_value(serde_json::json!({
        "case": 0, "case_name": "sine", "kind": "Transient",
        "channels": [], "time": [], "data": [], "frames": [], "modes": [], "spectra": [], "visuals": [], "arrows": [],
        "fields": [], "metrics": [], "size": 1.0, "log": [], "error": null, "wall_time": 0.0, "n_coords": [0, 0, 0],
        "field_name": "", "harmonics": [], "flow": null, "flow_frames": [], "audio": [], "curves": [], "pathways": [],
        "circ": null, "mech": null, "therm": null, "vehicles": [], "cfd": null, "nozzle_fields": [], "pde_fields": [],
        "mag": null, "mag_3d": null, "audit": null
    }))
    .expect("empty case result");
    r.channels = vec![ChannelMeta { comp: "Src".into(), name: "v".into(), unit: "V".into() }];
    r.time = t;
    r.data = vec![y];
    r
}

#[test]
fn user_kpi_is_the_module_rms() {
    let res = sine_result();
    let exact = 3.0 / 2f64.sqrt();
    let user = eval_measurement(r#"user_kpi("Src.v", "builtin:physics")"#, &res, &[], "").unwrap();
    assert!(((user - exact) / exact).abs() < 1e-6, "user RMS {user} vs {exact}");
    let built_in = eval_measurement(r#"rms("Src.v")"#, &res, &[], "").unwrap();
    assert!(((user - built_in) / built_in).abs() < 1e-5, "user {user} vs rms() {built_in}");
    let ratio = eval_measurement(r#"user_kpi("Src.v", "builtin:physics") / 3"#, &res, &[], "").unwrap();
    assert!((ratio - exact / 3.0).abs() < 1e-6);

    assert!(check_measurement_expr(r#"user_kpi("Src.v", "builtin:physics")"#).is_ok());
    assert!(check_measurement_expr(r#"user_kpi("Src.v")"#).is_err(), "needs the module");
    let e = eval_measurement(r#"user_kpi("Src.v", "builtin:pi", 1, 0, -1, 1)"#, &res, &[], "").unwrap_err();
    assert!(e.contains("omp_kpi"), "{e}");
    let e = eval_measurement(r#"user_kpi("Src.v", "nothing.wasm")"#, &res, &[], "").unwrap_err();
    assert!(e.contains("nothing.wasm"), "{e}");
}

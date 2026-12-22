//! End-to-end agentic MCP workflow tests for design-space exploration, surrogate screening,
//! verification guardrails, and surrogate-accelerated Monte Carlo UQ with Gaussian copula
//! correlations and Sobol sensitivity indices.
//!
//! 1. `mcp_end_to_end_surrogate_screening_and_guardrails`:
//!    Loads `spring_mass_cases` (`m = 10 kg`, `g = 9.81 m/s^2`, `k in [2000, 10000] N/m`,
//!    `c in [10, 150] N·s/m`), shortens `t_end` to `1.0 s`, and drives the full Neural Concept
//!    loop via `omp::mcp::tools::call_tool`:
//!    `define_optimization` -> `run_doe` (Sobol, 8) -> `train_surrogate` (`gp_matern52`) ->
//!    `screen_surrogate` (500 QMC -> top 4, `verified=false`) -> `apply_design` refusal
//!    guardrails -> `promote_and_verify` (`eval_mode="full"`) -> `apply_design` (`add_case`,
//!    `"VerifiedBest"`) -> `get_design_space_summary` (`< MAX_OUT` with full stage log).
//!    Physics check: static equilibrium deflection `m*g/k in [9.81, 49.05] mm`; transient RMS
//!    deflection over `[0, 1] s` with the `500 N` bump pulse lies in `(0.005, 0.10) m`.
//!
//! 2. `mcp_end_to_end_monte_carlo_uq`:
//!    Constructs a DC voltage divider (`V_out = V_s * R_2 / (R_1 + R_2)`) via MCP tools in a
//!    `Static` study with `V_s ~ N(10.0, 0.5^2) V`, correlated batch resistors
//!    `R_1, R_2 ~ N_trunc(1000, 50^2; [700, 1300]) ohm` (`rho = 0.7`), `LSL = 4.4 V`,
//!    `USL = 5.6 V`, and constraint `V_out <= 5.4 V`, then runs PCE-accelerated Monte Carlo UQ
//!    (`n_train = 32`, `n_samples = 500`, `compute_sobol = true`).
//!    Analytic first-order reference:
//!    - `mu_Vout ≈ 5.000 V`
//!    - `sigma_Vout ≈ sqrt((0.5 * 0.5)^2 + (2.5e-3 * 50)^2 * (2 - 2 * 0.7)) ≈ 0.2681 V`
//!    - `C_pk ≈ (5.6 - 5.0) / (3 * 0.2681) ≈ 0.746`
//!    - `P_f = P(V_out > 5.4) ≈ Phi(-0.4 / 0.2681) = Phi(-1.492) ≈ 0.0678`, `beta ≈ 1.492`
//!    - `Vs` variance share `≈ 0.0625 / 0.071875 ≈ 0.87` (`|sobol_first(Vs) - 0.869| < 0.02`).
//!
//!    The first-order values are approximate (V is nonlinear in R1, R2). Exact values by 2D Gauss-Hermite style
//!    quadrature over the correlated resistor pair and the closed-form normal tail in `Vs` (the 6-sigma truncation
//!    is negligible): `mu = 5.0000 V`, `sigma = 0.26825 V`, `Cpk = 0.7456`, `P_f = 0.0689`, `beta = 1.484`.
//!    With 500 samples the sampling standard deviations are about 0.0113 (`P_f`), 0.0085 V (`sigma`) and 0.012 V
//!    (`mu`). The asserted bands are the exact values +- 3 sampling sd: `P_f in [0.035, 0.103]`, `beta in [1.26, 1.82]`,
//!    `|mu - 5| < 0.036 V`, `|sigma - 0.26825| < 0.026 V`, `Cpk in [0.64, 0.88]`.

use crate::common::measure;
use omp::mcp::tools::{Access, Local, MAX_OUT, call_tool};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

fn call(l: &Local, tool: &str, args: Value) -> Result<String, String> {
    call_tool(l, tool, &args, &Arc::new(AtomicBool::new(false)))
}

fn ok(l: &Local, tool: &str, args: Value) -> String {
    call(l, tool, args.clone()).unwrap_or_else(|e| panic!("{tool} {args}: {e}"))
}

fn ok_json(l: &Local, tool: &str, args: Value) -> Value {
    let raw = ok(l, tool, args.clone());
    assert!(raw.len() < MAX_OUT, "{tool} output length {} >= MAX_OUT ({MAX_OUT}): {raw}", raw.len());
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("{tool} returned invalid JSON ({e}): {raw}"))
}

#[test]
fn mcp_end_to_end_surrogate_screening_and_guardrails() {
    let l = Local::new();
    ok(&l, "load_example", json!({"name": "spring_mass_cases"}));
    ok(&l, "set_study", json!({"kind": "transient", "t_end": 1.0, "dt": 0.002, "out_dt": 0.005}));

    // 1. Define 2-variable optimization on spring stiffness k and damping c
    let def_j = ok_json(
        &l,
        "define_optimization",
        json!({
            "vars": [
                {"param": "k", "kind": "continuous", "lo": 2000.0, "hi": 10000.0, "unit": "N/m"},
                {"param": "c", "kind": "continuous", "lo": 10.0, "hi": 150.0, "unit": "N·s/m"}
            ],
            "objectives": [
                {"name": "defl_rms", "expr": "rms(\"Suspension.deflection\")", "goal": "minimize", "unit": "m"}
            ],
            "constraints": [
                {"name": "max_defl", "expr": "max(\"Suspension.deflection\")", "op": "le", "limit": 0.08}
            ],
            "settings": {
                "doe_sampler": "sobol",
                "doe_samples": 8,
                "surrogate_kind": "gp_matern52",
                "seed": 42
            }
        }),
    );
    assert_eq!(def_j["ok"], json!(true), "define_optimization errors: {def_j}");
    assert_eq!(def_j["vars"].as_array().unwrap().len(), 2);
    assert_eq!(def_j["objectives"].as_array().unwrap().len(), 1);
    assert_eq!(def_j["constraints"].as_array().unwrap().len(), 1);
    assert!(def_j["validation_errors"].as_array().unwrap().is_empty());

    // 2. Run Sobol DOE with 8 samples
    let doe_j = ok_json(&l, "run_doe", json!({"doe_samples": 8, "doe_sampler": "sobol", "seed": 42, "top_k": 4}));
    assert_eq!(doe_j["n_evaluated"], json!(8), "DOE summary: {doe_j}");
    let doe_top = doe_j["top_candidates"].as_array().unwrap();
    assert_eq!(doe_top.len(), 4);
    for c in doe_top {
        assert_eq!(c["verified"], json!(true));
        assert_eq!(c["params"].as_array().unwrap().len(), 2);
    }

    // 3. Train Matérn-5/2 GP surrogates for obj:0 and con:0
    let train_j = ok_json(&l, "train_surrogate", json!({"kind": "gp_matern52", "seed": 42}));
    assert_eq!(train_j["trained"], json!(2), "train_surrogate: {train_j}");
    assert_eq!(train_j["keys"], json!(["obj:0", "con:0"]));
    assert_eq!(train_j["n_train_points"], json!(8));
    let diags = train_j["diagnostics"].as_array().unwrap();
    assert_eq!(diags.len(), 2);
    for d in diags {
        let q2 = d["q2_loo"].as_f64().expect("finite q2_loo");
        let nrmse = d["nrmse"].as_f64().expect("finite nrmse");
        assert!(q2.is_finite() && q2 > 0.7, "weak GP surrogate q2_loo={q2} in {d}");
        assert!(nrmse.is_finite() && nrmse >= 0.0 && nrmse < 0.25, "high GP surrogate nrmse={nrmse} in {d}");
    }

    // 4. Screen 500 QMC surrogate samples -> top 4 unverified candidates with finite pred_std
    let scr_j = ok_json(&l, "screen_surrogate", json!({"n_candidates": 500, "top_k": 4, "seed": 42}));
    assert_eq!(scr_j["n_screened"], json!(500));
    assert_eq!(scr_j["top_k"], json!(4));
    let screened = scr_j["candidates"].as_array().unwrap();
    assert_eq!(screened.len(), 4);
    for c in screened {
        assert_eq!(c["verified"], json!(false), "screened candidate must be unverified: {c}");
        let params = c["params"].as_array().unwrap();
        assert_eq!(params.len(), 2);
        let k_val = params[0].as_f64().unwrap();
        let c_val = params[1].as_f64().unwrap();
        assert!((2000.0..=10000.0).contains(&k_val), "screened k={k_val} out of bounds");
        assert!((10.0..=150.0).contains(&c_val), "screened c={c_val} out of bounds");
        let pred_std = c["pred_std"].as_array().expect("pred_std present");
        assert!(!pred_std.is_empty());
        for s in pred_std {
            let sv = s.as_f64().expect("finite pred_std");
            assert!(sv.is_finite() && sv >= 0.0, "invalid pred_std {sv}");
        }
    }
    let top_params = screened[0]["params"].clone();

    // 5. Guardrail check: apply_design refuses screened params with allow_unverified omitted or false
    let err_omitted = call(&l, "apply_design", json!({"params": top_params}))
        .expect_err("apply_design without allow_unverified must refuse unverified params");
    assert!(
        err_omitted.contains("unverified") && err_omitted.contains("promote_and_verify"),
        "unexpected refusal message: {err_omitted}"
    );
    let err_false = call(&l, "apply_design", json!({"params": top_params, "allow_unverified": false}))
        .expect_err("apply_design with allow_unverified=false must refuse unverified params");
    assert!(
        err_false.contains("unverified") && err_false.contains("promote_and_verify"),
        "unexpected refusal message: {err_false}"
    );

    // 6. Promote and verify top screened candidate in full solver mode
    let ver_j = ok_json(&l, "promote_and_verify", json!({"designs": [top_params], "eval_mode": "full"}));
    assert_eq!(ver_j["eval_mode"], json!("full"));
    assert_eq!(ver_j["n_verified"], json!(1), "promote_and_verify: {ver_j}");
    assert_eq!(ver_j["n_failed"], json!(0));
    assert_eq!(ver_j["results_updated"], json!(true));
    let ver_cand = &ver_j["candidates"][0];
    assert_eq!(ver_cand["verified"], json!(true));
    assert_eq!(ver_cand["status"], json!("ok"));
    let ver_rms = ver_cand["objectives"][0].as_f64().unwrap();
    assert!(
        (0.005..0.10).contains(&ver_rms),
        "verified RMS deflection {ver_rms} m outside physical envelope (0.005, 0.10) m"
    );
    let cid = ver_cand["id"].as_u64().expect("candidate id");
    let ver_k = ver_cand["params"][0].as_f64().unwrap();
    let ver_c = ver_cand["params"][1].as_f64().unwrap();

    // Confirm full-mode 3D results were stored in session
    l.edit(
        "check full results",
        Box::new(|ctx| {
            assert_eq!(ctx.results.len(), 1, "expected 1 full result in session");
            assert!(!ctx.results[0].frames.is_empty(), "full mode promote_and_verify must populate 3D frames");
            assert_eq!(ctx.project.cases.cases.len(), 3, "guardrail refusals must not mutate CaseSetup");
            Ok(Value::Null)
        }),
    )
    .unwrap();

    // 7. Apply verified candidate as a new case "VerifiedBest" and verify CaseSetup
    let app_j =
        ok_json(&l, "apply_design", json!({"candidate_id": cid, "mode": "add_case", "case_name": "VerifiedBest"}));
    assert_eq!(app_j["ok"], json!(true));
    assert_eq!(app_j["mode"], json!("add_case"));
    assert_eq!(app_j["case_index"], json!(3));
    assert_eq!(app_j["case_name"], json!("VerifiedBest"));
    assert_eq!(app_j["verified"], json!(true));

    l.edit(
        "check CaseSetup",
        Box::new(move |ctx| {
            assert_eq!(ctx.project.cases.cases.len(), 4);
            assert_eq!(ctx.project.cases.cases[3].name, "VerifiedBest");
            let applied_k = ctx.project.cases.value("k", 3).expect("case 3 k");
            let applied_c = ctx.project.cases.value("c", 3).expect("case 3 c");
            assert!((applied_k - ver_k).abs() < 1e-9, "CaseSetup k={applied_k} vs verified k={ver_k}");
            assert!((applied_c - ver_c).abs() < 1e-9, "CaseSetup c={applied_c} vs verified c={ver_c}");
            Ok(Value::Null)
        }),
    )
    .unwrap();

    // 8. Query design-space summary and check size bound + complete Engineering Design Log
    let sum_j = ok_json(&l, "get_design_space_summary", json!({"pareto_only": false, "include_log": true}));
    assert_eq!(sum_j["has_opt_setup"], json!(true));
    assert_eq!(sum_j["has_opt_result"], json!(true));
    assert_eq!(sum_j["opt"]["total_candidates"], json!(9));
    assert_eq!(sum_j["opt"]["n_verified"], json!(9));

    let stages: Vec<&str> =
        sum_j["design_log"].as_array().unwrap().iter().filter_map(|e| e["stage"].as_str()).collect();
    for expected_stage in ["Define Opt", "DOE", "Surrogate", "Verify", "Apply"] {
        assert!(stages.contains(&expected_stage), "design_log missing stage '{expected_stage}'; stages = {stages:?}");
    }
}

#[test]
fn mcp_end_to_end_monte_carlo_uq() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "divider_mc"}));

    // Build DC voltage divider: VsSrc -> R1 -> (Vout) -> R2 -> GND
    ok(&l, "add_component", json!({"kind": "el_vsource", "name": "VsSrc", "params": {"dc": "[Vs]"}}));
    ok(&l, "add_component", json!({"kind": "el_resistor", "name": "R1", "params": {"r": "[R1]"}}));
    ok(&l, "add_component", json!({"kind": "el_resistor", "name": "R2", "params": {"r": "[R2]"}}));
    ok(&l, "add_component", json!({"kind": "el_voltmeter", "name": "Vout"}));
    ok(&l, "add_component", json!({"kind": "el_ground", "name": "GND"}));

    ok(&l, "connect", json!({"a": "VsSrc", "b": "R1", "interface_a": "p", "interface_b": "p"}));
    ok(&l, "connect", json!({"a": "R1", "b": "R2", "interface_a": "n", "interface_b": "p"}));
    ok(&l, "connect", json!({"a": "R2", "b": "GND", "interface_a": "n", "interface_b": "p"}));
    ok(&l, "connect", json!({"a": "VsSrc", "b": "GND", "interface_a": "n", "interface_b": "p"}));
    ok(&l, "connect", json!({"a": "Vout", "b": "R2", "interface_a": "p", "interface_b": "p"}));
    ok(&l, "connect", json!({"a": "Vout", "b": "GND", "interface_a": "n", "interface_b": "p"}));

    ok(&l, "set_study", json!({"kind": "static", "gravity": [0, 0, 0]}));

    // Define Monte Carlo UQ with 3 uncertain inputs, R1-R2 correlation rho = 0.7, LSL/USL, and limit constraint
    let mc_def = ok_json(
        &l,
        "define_monte_carlo",
        json!({
            "vars": [
                {"param": "Vs", "unit": "V", "dist": {"type": "normal", "mean": 10.0, "std": 0.5}},
                {"param": "R1", "unit": "ohm", "dist": {"type": "truncated_normal", "mean": 1000.0, "std": 50.0, "lo": 700.0, "hi": 1300.0}},
                {"param": "R2", "unit": "ohm", "dist": {"type": "truncated_normal", "mean": 1000.0, "std": 50.0, "lo": 700.0, "hi": 1300.0}}
            ],
            "correlations": [["R1", "R2", 0.7]],
            "outputs": [
                {"name": "v_out", "expr": "final(\"Vout.voltage\")", "unit": "V", "lsl": 4.4, "usl": 5.6}
            ],
            "constraints": [
                {"name": "v_out_max", "expr": "final(\"Vout.voltage\")", "op": "le", "limit": 5.4}
            ],
            "settings": {
                "sampler": "lhs",
                "use_surrogate": true,
                "surrogate_kind": "pce",
                "surrogate_train_samples": 32,
                "n_samples": 500,
                "compute_sobol": true,
                "seed": 42
            }
        }),
    );
    assert_eq!(mc_def["ok"], json!(true), "define_monte_carlo: {mc_def}");
    assert_eq!(mc_def["correlations"], json!(1));
    assert_eq!(mc_def["created_case_params"], json!(["Vs", "R1", "R2"]));

    // Run PCE-accelerated Monte Carlo with Sobol sensitivity analysis
    let mc_j = ok_json(
        &l,
        "run_monte_carlo",
        json!({
            "use_surrogate": true,
            "surrogate_kind": "pce",
            "surrogate_train_samples": 32,
            "n_samples": 500,
            "compute_sobol": true,
            "seed": 42
        }),
    );
    assert_eq!(mc_j["n_samples"], json!(500), "mc summary: {mc_j}");
    assert_eq!(mc_j["n_failed"], json!(0));

    // Reliability checks vs analytic first-order Gaussian divider reference (pf ≈ 0.0678, beta ≈ 1.492)
    let pf = mc_j["pf"].as_f64().expect("finite pf");
    // Exact P_f = 0.0689 (quadrature, see header). The estimator is a binomial fraction of 500 samples (sd 0.0113 at
    // most; LHS only reduces it) of a PCE surrogate that is exact to its q2_loo, so the band is exact +- 3 sd.
    measure("mc_pf", pf, 0.0689);
    assert!((0.035..0.103).contains(&pf), "pf = {pf} outside expected [0.035, 0.103] (exact 0.0689)");
    let ci = mc_j["pf_ci95"].as_array().expect("pf_ci95 array");
    assert_eq!(ci.len(), 2);
    let ci_lo = ci[0].as_f64().unwrap();
    let ci_hi = ci[1].as_f64().unwrap();
    assert!(0.0 <= ci_lo && ci_lo <= pf && pf <= ci_hi && ci_hi <= 1.0 && ci_hi > ci_lo, "invalid pf_ci95: {ci:?}");
    let beta = mc_j["reliability_beta"].as_f64().expect("finite reliability_beta");
    // beta = -Phi^-1(pf): the pf band [0.035, 0.103] maps to [1.264, 1.812] around the exact 1.484.
    measure("mc_beta", beta, 1.484);
    assert!((1.26..1.82).contains(&beta), "reliability_beta = {beta} outside expected [1.26, 1.82] (exact 1.484)");

    // PCE surrogate quality check
    let sdiag = mc_j["surrogate_diag"].as_array().expect("surrogate_diag");
    assert!(!sdiag.is_empty());
    let q2_out = sdiag[0]["q2_loo"].as_f64().expect("finite PCE q2_loo");
    assert!(q2_out > 0.99, "expected PCE q2_loo > 0.99 on smooth voltage divider, got {q2_out}");

    // KPI moments, Cpk, and Sobol sensitivity checks
    let st = &mc_j["stats_summary"][0];
    assert_eq!(st["name"], json!("v_out"));
    let mean = st["mean"].as_f64().unwrap();
    let std = st["std"].as_f64().unwrap();
    let cpk = st["cpk"].as_f64().expect("finite cpk");
    // Sampling sd of 500 samples: mean 0.012 V, std 0.0085 V (sigma / sqrt(2 (n - 1))); bands are exact +- 3 sd.
    // Cpk = (USL - mean) / (3 std) over mean in 5 +- 0.036, std in 0.26825 +- 0.026 spans [0.64, 0.88] around 0.7456.
    measure("mc_mean_v", mean, 5.0);
    measure("mc_std_v", std, 0.26825);
    measure("mc_cpk", cpk, 0.7456);
    assert!((mean - 5.0).abs() < 0.036, "mean Vout = {mean} V vs exact 5.0 V");
    assert!((std - 0.26825).abs() < 0.026, "std Vout = {std} V vs exact 0.26825 V");
    assert!((0.64..0.88).contains(&cpk), "Cpk = {cpk} outside expected [0.64, 0.88] (exact 0.7456)");

    let sens = st["top_sensitivities"].as_array().expect("top_sensitivities");
    assert_eq!(sens.len(), 3);
    let mut vs_s1 = None;
    for entry in sens {
        let vname = entry["var"].as_str().unwrap();
        let s1 = entry["sobol_first"].as_f64().expect("finite sobol_first");
        let stot = entry["sobol_total"].as_f64().expect("finite sobol_total");
        assert!(s1.is_finite() && (0.0..=1.0).contains(&s1), "{vname} invalid S_i = {s1}");
        assert!(stot.is_finite() && (0.0..=1.0).contains(&stot), "{vname} invalid S_Ti = {stot}");
        assert!(stot + 1e-12 >= s1, "{vname} S_Ti ({stot}) < S_i ({s1})");
        if vname == "Vs" {
            vs_s1 = Some(s1);
        }
    }
    let vs_s1 = vs_s1.expect("Vs present in sensitivities");
    // Exact first-order index of Vs: 0.25 E[g]^2 / Var(V) = 0.869 (g = R2 / (R1 + R2)).
    measure("mc_sobol_vs", vs_s1, 0.869);
    // Observed 0.8686 (deviation 4.5e-4: the 32-point PCE surrogate is near exact for this smooth ratio); bound 0.02.
    assert!((vs_s1 - 0.869).abs() < 0.02, "expected Vs S_1 = 0.869 (analytic), got {vs_s1}");

    // Verify get_design_space_summary exposes MC summary cleanly under MAX_OUT
    let sum_j = ok_json(&l, "get_design_space_summary", json!({"include_mc": true, "include_log": true}));
    assert_eq!(sum_j["has_mc_setup"], json!(true));
    assert_eq!(sum_j["has_mc_result"], json!(true));
    assert_eq!(sum_j["mc"]["n_samples"], json!(500));
    assert_eq!(sum_j["mc"]["pf"], mc_j["pf"]);
    assert_eq!(sum_j["mc"]["stats_summary"][0]["cpk"], st["cpk"]);

    let stages: Vec<&str> =
        sum_j["design_log"].as_array().unwrap().iter().filter_map(|e| e["stage"].as_str()).collect();
    assert!(stages.contains(&"Define MC"), "design_log missing 'Define MC': {stages:?}");
    assert!(stages.contains(&"Monte Carlo"), "design_log missing 'Monte Carlo': {stages:?}");
}

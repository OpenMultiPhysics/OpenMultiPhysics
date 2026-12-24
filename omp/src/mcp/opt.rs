//! Agentic design-space tools: parametric optimization, DOE, surrogate modeling & screening,
//! Monte Carlo UQ, high-fidelity verification, and case application.
//!
//! Quick tools (`define_optimization`, `define_monte_carlo`, `define_random_field`,
//! `get_design_space_summary`, `apply_design`) run inside `acc.edit`.
//! Long-running physics tools (`run_doe`, `run_optimization`, `run_monte_carlo`, `run_reliability`,
//! `run_mop`, `train_surrogate`, `screen_surrogate`, `promote_and_verify`) follow the `run_study`
//! concurrency pattern in `tools.rs`: validate and snapshot inside a brief `acc.edit`, execute
//! solvers outside `acc.edit`, then write results back.

use super::params::{bool_of, num_of};
use super::tools::{Access, Ctx, Effect, ToolEntry, arg, b_arg, f_arg, int, nu, obj, s_arg, st, u_arg};
use crate::model::Project;
use crate::opt::copula::GaussianCopula;
use crate::opt::engine::{
    eval_case_kpis, rebuild_opt_summary, train_surrogates_from_result,
};
use crate::opt::OptMsg;
use crate::opt::kpi::check_measurement_expr;
use crate::opt::partial_opt_result;
use crate::opt::mop::{MopSettings, run_mop_with_setup};
use crate::opt::random_field::{
    CovKernel, FieldDomain, FieldMarginal, KlSettings, RandomField, RandomFieldSpec, lognormal_from_mean_cov,
};
use crate::opt::reliability::run_reliability_with_setup;
use crate::opt::samplers::DomainCodec;
use crate::opt::schema::{
    Candidate, CmpOp, Constraint, CorrelationSpec, DesignLogEntry, DesignVar, Distribution, DoeSampler, EvalStatus,
    GradMode, McOutputSpec, McSampler, McSettings, McSetup, MonteCarloResult, Objective, OptGoal, OptMethod,
    OptSettings, OptSetup, OptimizationResult, ReliabilitySettings, SurrogateKind, UncertainVar, VarKind,
};
use crate::opt::surrogate::screen_surrogate as opt_screen_surrogate;
use crate::run::{CaseResult, EvalMode, EvalRequest, run_eval_batch, wall_clock};
use serde_json::{Value as Json, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

const HARD_CAP_DOE_SAMPLES: usize = 500;
const DEFAULT_CAP_OPT_EVALS: usize = 1000;
const HARD_CAP_OPT_EVALS: usize = 2000;
const HARD_CAP_MC_DIRECT: usize = 2000;
const HARD_CAP_MC_SURROGATE: usize = 50_000;
const HARD_CAP_MC_TRAIN: usize = 500;
const HARD_CAP_SCREEN: usize = 50_000;
const HARD_CAP_VERIFY_BATCH: usize = 25;
const HARD_CAP_WALL_S: f64 = 300.0;
const MAX_JSON_OUT: usize = 13_000;

/// Tool registrations contributed to [`super::tools::tool_defs`].
pub(super) fn entries() -> Vec<ToolEntry> {
    use Effect::*;
    vec![
        ToolEntry::edit_ctx(
            "define_optimization",
            Edits,
            "Define or update parametric optimization / DOE setup on the model (design variables, objectives, constraints, and solver/DOE/surrogate settings). Validates expressions and bounds; optionally creates missing CaseParams. Call validate_model before running.",
            obj(
                json!({
                    "vars": json!({"type": "array", "description": "design variables: [{param, kind?: 'continuous'|'integer'|'discrete', lo?, hi?, log_scale?, values?, unit?, initial?}]", "items": {"type": "object"}}),
                    "objectives": json!({"type": "array", "description": "objectives: [{name, expr, goal?: 'minimize'|'maximize'|'target', target?, weight?, unit?}]", "items": {"type": "object"}}),
                    "constraints": json!({"type": "array", "description": "constraints: [{name, expr, op?: 'le'|'ge'|'eq', limit, tol?}]", "items": {"type": "object"}}),
                    "settings": json!({"type": "object", "description": "optional settings: {method?, doe_sampler?, doe_samples?, max_evals?, batch_size?, seed?, max_wall_s?, use_gradients?, surrogate_kind?, pce_degree?, verify_top_k?, rdo_sigma_weight?, rdo_samples?}"}),
                    "create_missing_params": crate::mcp::tools::bo("create missing CaseParams in project.cases initialized at midpoint/initial (default true)"),
                    "replace": crate::mcp::tools::bo("replace the entire optimization setup instead of merging provided fields (default false)")
                }),
                &[],
            ),
            define_optimization,
        ),
        ToolEntry::edit_ctx(
            "define_monte_carlo",
            Edits,
            "Define or update Monte Carlo uncertainty quantification setup (uncertain input distributions, correlations, KPI outputs with optional LSL/USL, constraints, and sampler/surrogate settings). Validates expressions and correlation matrix.",
            obj(
                json!({
                    "vars": json!({"type": "array", "description": "uncertain variables: [{param, unit?, dist: {type: 'normal'|'truncated_normal'|'log_normal'|'uniform'|'triangular'|'weibull'|'beta'|'empirical', ...}}]", "items": {"type": "object"}}),
                    "correlations": json!({"type": "array", "description": "optional pairwise rank correlations: [[var_a, var_b, rho], ...] or [{a, b, rho}, ...]", "items": {}}),
                    "outputs": json!({"type": "array", "description": "output KPIs: [{name, expr, unit?, lsl?, usl?}]", "items": {"type": "object"}}),
                    "constraints": json!({"type": "array", "description": "constraints: [{name, expr, op?: 'le'|'ge'|'eq', limit, tol?}]", "items": {"type": "object"}}),
                    "settings": json!({"type": "object", "description": "optional settings: {sampler?: 'plain'|'lhs'|'sobol', n_samples?, seed?, use_surrogate?, surrogate_train_samples?, surrogate_kind?, compute_sobol?, tracked_channels?, max_wall_s?}"}),
                    "create_missing_params": crate::mcp::tools::bo("create missing CaseParams initialized at distribution nominal/mean (default true)"),
                    "replace": crate::mcp::tools::bo("replace the entire Monte Carlo setup instead of merging provided fields (default false)")
                }),
                &[],
            ),
            define_monte_carlo,
        ),
        ToolEntry::direct(
            "run_doe",
            Runs,
            "Run Design of Experiments (MaximinLHS, Sobol, Halton, or CCD) on the active optimization setup in KpiOnly mode (capped at 500 samples, 300 s). Stores results in the Design Space view and returns compact JSON with top candidates.",
            obj(
                json!({
                    "doe_samples": int("number of DOE samples (1..=500; default: setup.settings.doe_samples)"),
                    "doe_sampler": st("maximin_lhs | sobol | halton | ccd"),
                    "seed": int("RNG seed"),
                    "max_wall_s": nu("wall-time cap [s] (<= 300)"),
                    "top_k": int("number of top candidates to return in JSON summary (default 8, max 20)"),
                    "checkpoint_every_s": nu("write a partial results file (.ompr) every this many seconds while the study runs (at least 5; default: none; with only checkpoint_path: 60)"),
                    "checkpoint_path": st("file (.ompr) for the checkpoints (default: a file of <temp>/omp-checkpoints/, removed when the run finishes; a file you name is never removed)")
                }),
                &[],
            ),
            run_doe,
        )
        .with_trace_run(),
        ToolEntry::direct(
            "run_optimization",
            Runs,
            "Run parametric optimization (Auto, BayesianOpt, CMA-ES, NSGA-II, BOBYQA, NelderMead, L-BFGS-B, or MultiFidelity) on project.opt. Enforces budget/wall-time caps (max_evals <= 1000 default or 2000 explicit, max_wall_s <= 300 s). Returns compact JSON with best design and Pareto front.",
            obj(
                json!({
                    "method": st("auto | bayesian_opt | cma_es | nsga2 | bobyqa | nelder_mead | lbfgsb | multi_fidelity"),
                    "max_evals": int("maximum physics evaluations (default guard 1000, hard cap 2000)"),
                    "doe_samples": int("initial DOE samples (1..=500)"),
                    "seed": int("RNG seed"),
                    "max_wall_s": nu("wall-time cap [s] (<= 300)"),
                    "top_k": int("max Pareto / top candidates returned in JSON (default 10, max 25)"),
                    "checkpoint_every_s": nu("write a partial results file (.ompr) every this many seconds while the study runs (at least 5; default: none; with only checkpoint_path: 60)"),
                    "checkpoint_path": st("file (.ompr) for the checkpoints (default: a file of <temp>/omp-checkpoints/, removed when the run finishes; a file you name is never removed)")
                }),
                &[],
            ),
            run_optimization,
        )
        .with_trace_run(),
        ToolEntry::direct(
            "run_monte_carlo",
            Runs,
            "Run Monte Carlo UQ (Plain, LHS, or Sobol with Gaussian copula and optional PCE/GP/RBF/PINN surrogate acceleration). Enforces caps (<= 2000 direct or <= 50000 surrogate samples, <= 500 train samples, <= 300 s). Returns Pf, reliability beta, KPI stats, and sensitivities.",
            obj(
                json!({
                    "sampler": st("plain | lhs | sobol"),
                    "n_samples": int("number of MC samples (<= 2000 direct, <= 50000 with use_surrogate)"),
                    "use_surrogate": crate::mcp::tools::bo("enable surrogate-accelerated MC"),
                    "surrogate_train_samples": int("training samples when use_surrogate=true (<= 500)"),
                    "surrogate_kind": st("gp_matern52 | pce | rbf | mlp_pinn"),
                    "compute_sobol": crate::mcp::tools::bo("compute Saltelli Sobol first/total sensitivity indices"),
                    "seed": int("RNG seed"),
                    "max_wall_s": nu("wall-time cap [s] (<= 300)"),
                    "checkpoint_every_s": nu("accepted for uniformity: this study cannot be written part-way, so no file is written (the job shows its progress)"),
                    "checkpoint_path": st("accepted with checkpoint_every_s; no file is written for this study")
                }),
                &[],
            ),
            run_monte_carlo,
        )
        .with_trace_run(),
        ToolEntry::direct(
            "run_reliability",
            Runs,
            "Structural reliability of one limit state of the Monte Carlo setup (project.mc: uncertain vars, correlations, constraints; call define_monte_carlo first). The limit state is G = -(constraint margin), failure at G <= 0 (constraint 'expr <= limit' fails when expr > limit). Methods: form (iHL-RF design point), sorm (default; FORM + Breitung / Hohenbichler-Rackwitz / Tvedt), ispud (line sampling at the design point), importance_sampling, directional, subset, monte_carlo. Correlated and non-normal inputs use the Nataf transform. Every limit-state evaluation is a model run (<= 300 s; sampling methods <= 2000 samples). Returns beta, Pf, design point, importance factors, curvatures, confidence interval, run count.",
            obj(
                json!({
                    "constraint": int("index of the constraint in project.mc.constraints (default 0)"),
                    "method": st("form | sorm | ispud | importance_sampling | directional | subset | monte_carlo (default sorm)"),
                    "nataf": crate::mcp::tools::bo("treat correlations as Pearson and solve the Nataf equation (default true); false = normal-score copula correlation"),
                    "n_samples": int("samples / lines / directions / samples per level of the sampling methods (default 1000, <= 2000)"),
                    "seed": int("RNG seed"),
                    "fd_step": nu("finite-difference step of the gradient in standard-normal space (default 1e-3)"),
                    "hessian_step": nu("finite-difference step of the SORM Hessian (default 2e-2)"),
                    "max_iter": int("max HL-RF iterations (default 50)"),
                    "improved_hlrf": crate::mcp::tools::bo("improved HL-RF line search (default true)"),
                    "max_wall_s": nu("wall-time cap [s] (<= 300)"),
                    "checkpoint_every_s": nu("accepted for uniformity: this study cannot be written part-way, so no file is written (the job shows its progress)"),
                    "checkpoint_path": st("accepted with checkpoint_every_s; no file is written for this study")
                }),
                &[],
            ),
            run_reliability,
        )
        .with_trace_run(),
        ToolEntry::direct(
            "run_mop",
            Runs,
            "Surrogate tournament on the Monte Carlo setup (project.mc outputs as responses, vars as inputs): Sobol samples are run through the model, then a tournament of linear / quadratic / cubic polynomial, MLS, kriging, GP, PCE and RBF surrogates is scored by cross-validated R² (CV R²); inputs are filtered by CV R² importance (after Most & Will, 2008). Returns per output the best model, its CV R² (keys cv_r2, cv_r2_importance, cv_r2_all_inputs), the selected inputs and importances, and the tournament table (<= 300 s, <= 2000 samples).",
            obj(
                json!({
                    "n_samples": int("model runs for the training sample (default 200, 10..2000)"),
                    "checkpoint_every_s": nu("accepted for uniformity: this study cannot be written part-way, so no file is written"),
                    "checkpoint_path": st("accepted with checkpoint_every_s; no file is written for this study"),
                    "settings": json!({"type": "object", "description": "optional settings of the surrogate tournament: {folds?, seed?, models?: ['linear'|'quadratic'|'cubic'|'mls'|'kriging'|'gp'|'pce'|'rbf_tps'|'rbf_gaussian'], filter_inputs?: bool, min_gain?, selection_models?, tie_tol?, max_filter_inputs?}"})
                }),
                &[],
            ),
            run_mop,
        )
        .with_trace_run(),
        ToolEntry::edit_ctx(
            "define_random_field",
            ReadOnly,
            "Karhunen-Loeve expansion of a lognormal random field on a line [0, length] with `cells` equal cells (Nystroem midpoint). Returns eigenvalues, captured variance fraction and one model expression per cell, mean*exp(s*sum_k c_ik*xi_k - s^2/2), in the mode amplitudes xi1..xiM ~ N(0,1) (add them as case params and as uncertain vars N(0,1), set cell i's expression as the Young's modulus / property of segment i). Nothing in the model is changed.",
            obj(
                json!({
                    "length": nu("length of the line [m]"),
                    "cells": int("number of cells (segments), <= 2000"),
                    "kernel": st("exponential | squared_exponential | matern32 | matern52 (default exponential)"),
                    "corr_length": nu("correlation length [m]"),
                    "mean": nu("mean of the field (e.g. Young's modulus [Pa])"),
                    "cov": nu("coefficient of variation of the field (default 0.1)"),
                    "modes": int("max number of KL modes (default 8)"),
                    "variance_fraction": nu("variance fraction to retain (default 0.95)"),
                    "prefix": st("name prefix of the amplitude case parameters (default 'xi')")
                }),
                &["length", "cells", "corr_length", "mean"],
            ),
            define_random_field,
        ),
        ToolEntry::direct(
            "train_surrogate",
            Runs,
            "Train surrogate models (GpMatern52, Pce, Rbf, or MlpPinn) on verified candidates in the current optimization/DOE archive for all objectives and constraints. Computes LOO Q^2 and NRMSE diagnostics.",
            obj(
                json!({
                    "kind": st("gp_matern52 | pce | rbf | mlp_pinn (default: setup.settings.surrogate.kind)"),
                    "pce_degree": int("polynomial chaos total degree (1..=8)"),
                    "pinn_pde_weight": nu("PINN PDE residual weight"),
                    "pinn_bc_weight": nu("PINN BC residual weight"),
                    "seed": int("RNG seed")
                }),
                &[],
            ),
            train_surrogate,
        ),
        ToolEntry::direct(
            "screen_surrogate",
            ReadOnly,
            "Evaluate up to 50000 QMC samples on the trained surrogates and polish with L-BFGS-B / NSGA-II to propose diverse top_k candidate designs. Read-only: every returned candidate is marked verified=false and MUST be verified via promote_and_verify before applying.",
            obj(
                json!({
                    "n_candidates": int("number of QMC samples to screen (default 2000, max 50000)"),
                    "top_k": int("number of diverse top candidates to return (default 8, max 50)"),
                    "seed": int("RNG seed")
                }),
                &[],
            ),
            screen_surrogate,
        ),
        ToolEntry::edit_ctx(
            "get_design_space_summary",
            ReadOnly,
            "Query paginated/filtered optimization candidates, Pareto front, surrogate diagnostics, Monte Carlo summary, and the Engineering Design Log as compact JSON.",
            obj(
                json!({
                    "offset": int("candidate pagination offset (default 0)"),
                    "limit": int("max candidates returned (default 20, max 50)"),
                    "feasible_only": crate::mcp::tools::bo("only return feasible candidates"),
                    "pareto_only": crate::mcp::tools::bo("only return Pareto-optimal candidates"),
                    "include_mc": crate::mcp::tools::bo("include Monte Carlo UQ summary (default true)"),
                    "include_log": crate::mcp::tools::bo("include Engineering Design Log entries (default true)")
                }),
                &[],
            ),
            get_design_space_summary,
        ),
        ToolEntry::direct(
            "promote_and_verify",
            Runs,
            "Verify candidate designs against the true physics solver (via candidate_ids from opt_result and/or explicit parameter vectors in designs). Runs EvalMode::Full by default so 3D/CFD/time-series results open in the GUI, updates opt_result with verified=true, and logs the Verify stage.",
            obj(
                json!({
                    "candidate_ids": json!({"type": "array", "items": {"type": "integer"}, "description": "candidate IDs in opt_result to re-evaluate/verify"}),
                    "designs": json!({"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "parameter vectors [[x0, x1, ...], ...] in DesignVar units (e.g. from screen_surrogate)"}),
                    "eval_mode": st("full | kpi_only (default 'full')")
                }),
                &[],
            ),
            promote_and_verify,
        ),
        ToolEntry::edit_ctx(
            "apply_design",
            Edits,
            "Apply a verified candidate (by candidate_id or params) into project.cases (converting DesignVar units to CaseParam units). Refuses unverified candidates (verified=false) unless allow_unverified=true is explicitly passed.",
            obj(
                json!({
                    "candidate_id": int("candidate ID in opt_result"),
                    "params": json!({"type": "array", "items": {"type": "number"}, "description": "explicit parameter vector in DesignVar units"}),
                    "mode": st("update_case | add_case (default 'update_case')"),
                    "case": int("case index for update_case (default 0)"),
                    "case_name": st("name for add_case (default 'Opt #id')"),
                    "allow_unverified": crate::mcp::tools::bo("explicitly allow applying an unverified/surrogate-only candidate (default false)")
                }),
                &[],
            ),
            apply_design,
        ),
    ]
}

// ---------------------------------------------------------------------------------------------
// JSON budget & compact formatting helpers
// ---------------------------------------------------------------------------------------------

/// Shrinks `arr_field` on `obj` until serialized JSON fits within `MAX_JSON_OUT`, so output is
/// never truncated into invalid JSON by `tools::clip`.
fn json_bounded(mut val: Json, shrink_keys: &[&str]) -> Result<String, String> {
    let mut s = serde_json::to_string(&val).map_err(|e| e.to_string())?;
    for key in shrink_keys {
        while s.len() > MAX_JSON_OUT {
            let len = val.get(*key).and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
            if len <= 1 {
                if len == 1
                    && let Some(arr) = val.get_mut(*key).and_then(|v| v.as_array_mut())
                {
                    arr.clear();
                    val[format!("{key}_truncated")] = Json::Bool(true);
                    s = serde_json::to_string(&val).map_err(|e| e.to_string())?;
                }
                break;
            }
            if let Some(arr) = val.get_mut(*key).and_then(|v| v.as_array_mut()) {
                arr.truncate(len / 2);
                val[format!("{key}_truncated")] = Json::Bool(true);
            }
            s = serde_json::to_string(&val).map_err(|e| e.to_string())?;
        }
    }
    if s.len() > MAX_JSON_OUT {
        return Err(format!(
            "result JSON exceeds {MAX_JSON_OUT} bytes even after compacting; request fewer items with limit/top_k"
        ));
    }
    Ok(s)
}

fn eval_status_str(s: &EvalStatus) -> Json {
    match s {
        EvalStatus::Pending => json!("pending"),
        EvalStatus::Running => json!("running"),
        EvalStatus::Ok => json!("ok"),
        EvalStatus::Failed(e) => json!({ "failed": e }),
    }
}

fn candidate_json(c: &Candidate) -> Json {
    let mut o = json!({
        "id": c.id,
        "params": c.params,
        "objectives": c.objectives,
        "constraints": c.constraints,
        "feasible": c.feasible,
        "max_violation": c.max_violation,
        "verified": c.verified,
        "status": eval_status_str(&c.status),
        "wall_time": c.wall_time,
    });
    if !c.pred_std.is_empty() {
        o["pred_std"] = json!(c.pred_std);
    }
    o
}

fn diag_json(d: &crate::opt::schema::SurrogateDiagnostics) -> Json {
    json!({
        "output_name": d.output_name,
        "kind": format!("{:?}", d.kind),
        "q2_loo": d.q2_loo,
        "nrmse": d.nrmse,
        "n_train": d.n_train,
        "warning": d.warning,
    })
}

fn norm_key(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect()
}

// ---------------------------------------------------------------------------------------------
// Parsing helpers for opt / mc schemas
// ---------------------------------------------------------------------------------------------

fn parse_opt_method(s: &str) -> Result<OptMethod, String> {
    match norm_key(s).as_str() {
        "auto" => Ok(OptMethod::Auto),
        "bayesianopt" | "bo" => Ok(OptMethod::BayesianOpt),
        "cmaes" => Ok(OptMethod::CmaEs),
        "nsga2" | "nsgaii" => Ok(OptMethod::Nsga2),
        "bobyqa" => Ok(OptMethod::Bobyqa),
        "neldermead" => Ok(OptMethod::NelderMead),
        "lbfgsb" => Ok(OptMethod::LbfgsB),
        "multifidelity" => Ok(OptMethod::MultiFidelity),
        _ => Err(format!(
            "unknown method '{s}'; expected auto, bayesian_opt, cma_es, nsga2, bobyqa, nelder_mead, lbfgsb, or multi_fidelity"
        )),
    }
}

fn parse_doe_sampler(s: &str) -> Result<DoeSampler, String> {
    match norm_key(s).as_str() {
        "maximinlhs" | "lhs" => Ok(DoeSampler::MaximinLhs),
        "sobol" => Ok(DoeSampler::Sobol),
        "halton" => Ok(DoeSampler::Halton),
        "ccd" => Ok(DoeSampler::Ccd),
        _ => Err(format!("unknown doe_sampler '{s}'; expected maximin_lhs, sobol, halton, or ccd")),
    }
}

fn parse_surrogate_kind(s: &str) -> Result<SurrogateKind, String> {
    match norm_key(s).as_str() {
        "gpmatern52" | "gp" | "kriging" => Ok(SurrogateKind::GpMatern52),
        "pce" => Ok(SurrogateKind::Pce),
        "rbf" => Ok(SurrogateKind::Rbf),
        "mlppinn" | "pinn" | "mlp" => Ok(SurrogateKind::MlpPinn),
        _ => Err(format!("unknown surrogate_kind '{s}'; expected gp_matern52, pce, rbf, or mlp_pinn")),
    }
}

fn parse_grad_mode(s: &str) -> Result<GradMode, String> {
    match norm_key(s).as_str() {
        "auto" => Ok(GradMode::Auto),
        "on" | "true" => Ok(GradMode::On),
        "off" | "false" => Ok(GradMode::Off),
        _ => Err(format!("unknown use_gradients '{s}'; expected auto, on, or off")),
    }
}

fn parse_mc_sampler(s: &str) -> Result<McSampler, String> {
    match norm_key(s).as_str() {
        "plain" | "mc" | "random" => Ok(McSampler::Plain),
        "lhs" => Ok(McSampler::Lhs),
        "sobol" => Ok(McSampler::Sobol),
        _ => Err(format!("unknown sampler '{s}'; expected plain, lhs, or sobol")),
    }
}

fn parse_cmp_op(s: &str) -> Result<CmpOp, String> {
    match s.trim().to_lowercase().as_str() {
        "le" | "<=" => Ok(CmpOp::Le),
        "ge" | ">=" => Ok(CmpOp::Ge),
        "eq" | "==" | "=" => Ok(CmpOp::Eq),
        _ => Err(format!("unknown constraint op '{s}'; expected le (<=), ge (>=), or eq (==)")),
    }
}

fn req_str(o: &serde_json::Map<String, Json>, k: &str, ctx: &str) -> Result<String, String> {
    o.get(k)
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("{ctx}: missing non-empty '{k}'"))
}

fn req_num(o: &serde_json::Map<String, Json>, k: &str, ctx: &str) -> Result<f64, String> {
    o.get(k).and_then(num_of).filter(|x| x.is_finite()).ok_or_else(|| format!("{ctx}: '{k}' must be a finite number"))
}

fn opt_num(o: &serde_json::Map<String, Json>, k: &str) -> Result<Option<f64>, String> {
    match o.get(k).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => {
            num_of(v).filter(|x| x.is_finite()).map(Some).ok_or_else(|| format!("'{k}' must be a finite number"))
        }
    }
}

fn parse_design_vars(v: &Json) -> Result<Vec<DesignVar>, String> {
    let arr = v.as_array().ok_or("'vars' must be an array")?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let ctx = format!("vars[{i}]");
        let o = item.as_object().ok_or_else(|| format!("{ctx} must be an object"))?;
        let param = req_str(o, "param", &ctx)?;
        let unit = o.get("unit").and_then(|u| u.as_str()).unwrap_or("").trim().to_string();
        let initial = opt_num(o, "initial")?;

        let kind_str = o.get("kind").or_else(|| o.get("type")).and_then(|k| k.as_str()).map(norm_key);

        let kind = match kind_str.as_deref() {
            Some("discrete") => {
                let vals = o
                    .get("values")
                    .and_then(|x| x.as_array())
                    .ok_or_else(|| format!("{ctx}: discrete variable requires 'values' array"))?
                    .iter()
                    .map(|x| {
                        num_of(x)
                            .filter(|n| n.is_finite())
                            .ok_or_else(|| format!("{ctx}: discrete values must be finite numbers"))
                    })
                    .collect::<Result<Vec<f64>, _>>()?;
                VarKind::Discrete(vals)
            }
            Some("integer") | Some("int") => {
                let lo = req_num(o, "lo", &ctx)?;
                let hi = req_num(o, "hi", &ctx)?;
                if lo.fract() != 0.0 || hi.fract() != 0.0 {
                    return Err(format!("{ctx}: integer bounds 'lo' and 'hi' must be integers"));
                }
                VarKind::Integer { lo: lo as i64, hi: hi as i64 }
            }
            Some("continuous") => {
                let lo = req_num(o, "lo", &ctx)?;
                let hi = req_num(o, "hi", &ctx)?;
                let log_scale = o.get("log_scale").and_then(bool_of).unwrap_or(false);
                VarKind::Continuous { lo, hi, log_scale }
            }
            Some(other) => {
                return Err(format!("{ctx}: unknown kind '{other}'; expected continuous, integer, or discrete"));
            }
            None => {
                if let Some(vals) = o.get("values").and_then(|x| x.as_array()) {
                    let parsed = vals
                        .iter()
                        .map(|x| {
                            num_of(x)
                                .filter(|n| n.is_finite())
                                .ok_or_else(|| format!("{ctx}: discrete values must be finite numbers"))
                        })
                        .collect::<Result<Vec<f64>, _>>()?;
                    VarKind::Discrete(parsed)
                } else {
                    let lo = req_num(o, "lo", &ctx)?;
                    let hi = req_num(o, "hi", &ctx)?;
                    let log_scale = o.get("log_scale").and_then(bool_of).unwrap_or(false);
                    VarKind::Continuous { lo, hi, log_scale }
                }
            }
        };
        out.push(DesignVar { param, kind, unit, initial });
    }
    Ok(out)
}

fn parse_objectives(v: &Json) -> Result<Vec<Objective>, String> {
    let arr = v.as_array().ok_or("'objectives' must be an array")?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let ctx = format!("objectives[{i}]");
        let o = item.as_object().ok_or_else(|| format!("{ctx} must be an object"))?;
        let name = req_str(o, "name", &ctx)?;
        let expr = req_str(o, "expr", &ctx)?;
        check_measurement_expr(&expr).map_err(|e| format!("{ctx} ('{name}'): invalid measurement expr: {e}"))?;
        let goal = match o.get("goal").and_then(|g| g.as_str()).map(norm_key).as_deref() {
            None | Some("minimize") | Some("min") => OptGoal::Minimize,
            Some("maximize") | Some("max") => OptGoal::Maximize,
            Some("target") => {
                let t = req_num(o, "target", &ctx)?;
                OptGoal::Target(t)
            }
            Some(other) => {
                return Err(format!("{ctx}: unknown goal '{other}'; expected minimize, maximize, or target"));
            }
        };
        let weight = opt_num(o, "weight")?.unwrap_or(1.0);
        if weight < 0.0 {
            return Err(format!("{ctx}: weight must be >= 0"));
        }
        let unit = o.get("unit").and_then(|u| u.as_str()).unwrap_or("").trim().to_string();
        out.push(Objective { name, expr, goal, weight, unit });
    }
    Ok(out)
}

fn parse_constraints(v: &Json) -> Result<Vec<Constraint>, String> {
    let arr = v.as_array().ok_or("'constraints' must be an array")?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let ctx = format!("constraints[{i}]");
        let o = item.as_object().ok_or_else(|| format!("{ctx} must be an object"))?;
        let name = req_str(o, "name", &ctx)?;
        let expr = req_str(o, "expr", &ctx)?;
        check_measurement_expr(&expr).map_err(|e| format!("{ctx} ('{name}'): invalid measurement expr: {e}"))?;
        let op = match o.get("op").and_then(|x| x.as_str()) {
            None => CmpOp::Le,
            Some(s) => parse_cmp_op(s)?,
        };
        let limit = req_num(o, "limit", &ctx)?;
        let tol = opt_num(o, "tol")?.unwrap_or(0.0);
        if tol < 0.0 {
            return Err(format!("{ctx}: tol must be >= 0"));
        }
        out.push(Constraint { name, expr, op, limit, tol });
    }
    Ok(out)
}

fn parse_opt_settings(v: &Json, mut cur: OptSettings) -> Result<OptSettings, String> {
    let o = v.as_object().ok_or("'settings' must be an object")?;
    if let Some(s) = o.get("method").and_then(|x| x.as_str()) {
        cur.method = parse_opt_method(s)?;
    }
    if let Some(s) = o.get("doe_sampler").and_then(|x| x.as_str()) {
        cur.doe_sampler = parse_doe_sampler(s)?;
    }
    if let Some(n) = o.get("doe_samples").and_then(num_of) {
        if n < 1.0 || n.fract() != 0.0 {
            return Err("settings.doe_samples must be a positive integer".into());
        }
        cur.doe_samples = (n as usize).min(HARD_CAP_DOE_SAMPLES);
    }
    if let Some(n) = o.get("max_evals").and_then(num_of) {
        if n < 1.0 || n.fract() != 0.0 {
            return Err("settings.max_evals must be a positive integer".into());
        }
        let m = n as usize;
        if m > HARD_CAP_OPT_EVALS {
            return Err(format!("settings.max_evals ({m}) exceeds hard cap {HARD_CAP_OPT_EVALS}"));
        }
        cur.max_evals = m;
    }
    if let Some(n) = o.get("batch_size").and_then(num_of) {
        if n < 0.0 || n.fract() != 0.0 {
            return Err("settings.batch_size must be a non-negative integer".into());
        }
        cur.batch_size = n as usize;
    }
    if let Some(n) = o.get("seed").and_then(num_of) {
        if n < 0.0 || n.fract() != 0.0 {
            return Err("settings.seed must be a non-negative integer".into());
        }
        cur.seed = n as u64;
    }
    if let Some(w) = opt_num(o, "max_wall_s")? {
        if w <= 0.0 {
            return Err("settings.max_wall_s must be positive".into());
        }
        cur.max_wall_s = w.min(HARD_CAP_WALL_S);
    }
    if let Some(s) = o.get("use_gradients").and_then(|x| x.as_str()) {
        cur.use_gradients = parse_grad_mode(s)?;
    }
    if let Some(s) = o.get("surrogate_kind").and_then(|x| x.as_str()) {
        cur.surrogate.kind = parse_surrogate_kind(s)?;
    }
    if let Some(n) = o.get("pce_degree").and_then(num_of) {
        if n < 1.0 || n.fract() != 0.0 {
            return Err("settings.pce_degree must be a positive integer".into());
        }
        cur.surrogate.pce_degree = (n as usize).clamp(1, 8);
    }
    if let Some(n) = o.get("verify_top_k").and_then(num_of) {
        if n < 1.0 || n.fract() != 0.0 {
            return Err("settings.verify_top_k must be a positive integer".into());
        }
        cur.surrogate.verify_top_k = (n as usize).clamp(1, 50);
    }
    if let Some(w) = opt_num(o, "rdo_sigma_weight")? {
        if w < 0.0 {
            return Err("settings.rdo_sigma_weight must be >= 0".into());
        }
        cur.rdo_sigma_weight = w;
    }
    if let Some(n) = o.get("rdo_samples").and_then(num_of) {
        if n < 1.0 || n.fract() != 0.0 {
            return Err("settings.rdo_samples must be a positive integer".into());
        }
        cur.rdo_samples = (n as usize).clamp(4, 200);
    }
    if let Some(det) = o.get("deterministic").and_then(|x| x.as_bool()) {
        cur.deterministic = det;
    }
    Ok(cur)
}

fn parse_distribution(v: &Json, ctx: &str) -> Result<Distribution, String> {
    let o = v.as_object().ok_or_else(|| format!("{ctx}.dist must be an object"))?;
    let (kind, body) = if let Some(t) = o.get("type").and_then(|x| x.as_str()) {
        (norm_key(t), o)
    } else if o.len() == 1
        && let Some((k, inner)) = o.iter().next()
    {
        let inner_o = inner.as_object().ok_or_else(|| format!("{ctx}.dist.{k} must be an object"))?;
        (norm_key(k), inner_o)
    } else {
        return Err(format!(
            "{ctx}.dist requires 'type' (normal, truncated_normal, log_normal, uniform, triangular, weibull, beta, empirical)"
        ));
    };
    match kind.as_str() {
        "normal" => Ok(Distribution::Normal { mean: req_num(body, "mean", ctx)?, std: req_num(body, "std", ctx)? }),
        "truncatednormal" => Ok(Distribution::TruncatedNormal {
            mean: req_num(body, "mean", ctx)?,
            std: req_num(body, "std", ctx)?,
            lo: req_num(body, "lo", ctx)?,
            hi: req_num(body, "hi", ctx)?,
        }),
        "lognormal" => Ok(Distribution::LogNormal {
            mu_ln: req_num(body, "mu_ln", ctx)?,
            sigma_ln: req_num(body, "sigma_ln", ctx)?,
        }),
        "uniform" => Ok(Distribution::Uniform { lo: req_num(body, "lo", ctx)?, hi: req_num(body, "hi", ctx)? }),
        "triangular" => Ok(Distribution::Triangular {
            lo: req_num(body, "lo", ctx)?,
            mode: req_num(body, "mode", ctx)?,
            hi: req_num(body, "hi", ctx)?,
        }),
        "weibull" => {
            Ok(Distribution::Weibull { shape: req_num(body, "shape", ctx)?, scale: req_num(body, "scale", ctx)? })
        }
        "beta" => Ok(Distribution::Beta {
            alpha: req_num(body, "alpha", ctx)?,
            beta: req_num(body, "beta", ctx)?,
            lo: req_num(body, "lo", ctx)?,
            hi: req_num(body, "hi", ctx)?,
        }),
        "empirical" => {
            let values = body
                .get("values")
                .and_then(|x| x.as_array())
                .ok_or_else(|| format!("{ctx}: empirical dist requires 'values' array"))?
                .iter()
                .map(|x| {
                    num_of(x).filter(|n| n.is_finite()).ok_or_else(|| format!("{ctx}: empirical values must be finite"))
                })
                .collect::<Result<Vec<f64>, _>>()?;
            let weights = match body.get("weights").and_then(|x| x.as_array()) {
                None => Vec::new(),
                Some(arr) => arr
                    .iter()
                    .map(|x| {
                        num_of(x)
                            .filter(|n| n.is_finite())
                            .ok_or_else(|| format!("{ctx}: empirical weights must be finite"))
                    })
                    .collect::<Result<Vec<f64>, _>>()?,
            };
            Ok(Distribution::Empirical { values, weights })
        }
        _ => Err(format!("{ctx}: unknown distribution '{kind}'")),
    }
}

fn parse_uncertain_vars(v: &Json) -> Result<Vec<UncertainVar>, String> {
    let arr = v.as_array().ok_or("'vars' must be an array")?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let ctx = format!("vars[{i}]");
        let o = item.as_object().ok_or_else(|| format!("{ctx} must be an object"))?;
        let param = req_str(o, "param", &ctx)?;
        let unit = o.get("unit").and_then(|u| u.as_str()).unwrap_or("").trim().to_string();
        let dist_val = o.get("dist").ok_or_else(|| format!("{ctx}: missing 'dist'"))?;
        let dist = parse_distribution(dist_val, &ctx)?;
        out.push(UncertainVar { param, unit, dist });
    }
    Ok(out)
}

fn parse_correlations(v: &Json) -> Result<CorrelationSpec, String> {
    let arr = v.as_array().ok_or("'correlations' must be an array")?;
    let mut pairs = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let ctx = format!("correlations[{i}]");
        if let Some(pair) = item.as_array() {
            if pair.len() != 3 {
                return Err(format!("{ctx} must be [var_a, var_b, rho]"));
            }
            let a = pair[0].as_str().ok_or_else(|| format!("{ctx}[0] must be a string"))?.trim().to_string();
            let b = pair[1].as_str().ok_or_else(|| format!("{ctx}[1] must be a string"))?.trim().to_string();
            let rho = num_of(&pair[2])
                .filter(|r| r.is_finite())
                .ok_or_else(|| format!("{ctx}[2] must be a finite number"))?;
            pairs.push((a, b, rho));
        } else if let Some(o) = item.as_object() {
            let a = req_str(o, "a", &ctx)?;
            let b = req_str(o, "b", &ctx)?;
            let rho = req_num(o, "rho", &ctx)?;
            pairs.push((a, b, rho));
        } else {
            return Err(format!("{ctx} must be [var_a, var_b, rho] or {{a, b, rho}}"));
        }
    }
    Ok(CorrelationSpec { pairs })
}

fn parse_mc_outputs(v: &Json) -> Result<Vec<McOutputSpec>, String> {
    let arr = v.as_array().ok_or("'outputs' must be an array")?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let ctx = format!("outputs[{i}]");
        let o = item.as_object().ok_or_else(|| format!("{ctx} must be an object"))?;
        let name = req_str(o, "name", &ctx)?;
        let expr = req_str(o, "expr", &ctx)?;
        check_measurement_expr(&expr).map_err(|e| format!("{ctx} ('{name}'): invalid measurement expr: {e}"))?;
        let unit = o.get("unit").and_then(|u| u.as_str()).unwrap_or("").trim().to_string();
        let lsl = opt_num(o, "lsl")?;
        let usl = opt_num(o, "usl")?;
        out.push(McOutputSpec { name, expr, unit, lsl, usl });
    }
    Ok(out)
}

fn parse_mc_settings(v: &Json, mut cur: McSettings) -> Result<McSettings, String> {
    let o = v.as_object().ok_or("'settings' must be an object")?;
    if let Some(s) = o.get("sampler").and_then(|x| x.as_str()) {
        cur.sampler = parse_mc_sampler(s)?;
    }
    if let Some(b) = o.get("use_surrogate").and_then(bool_of) {
        cur.use_surrogate = b;
    }
    if let Some(n) = o.get("n_samples").and_then(num_of) {
        if n < 1.0 || n.fract() != 0.0 {
            return Err("settings.n_samples must be a positive integer".into());
        }
        cur.n_samples = n as usize;
    }
    if let Some(n) = o.get("surrogate_train_samples").and_then(num_of) {
        if n < 2.0 || n.fract() != 0.0 {
            return Err("settings.surrogate_train_samples must be an integer >= 2".into());
        }
        cur.surrogate_train_samples = (n as usize).min(HARD_CAP_MC_TRAIN);
    }
    if let Some(s) = o.get("surrogate_kind").and_then(|x| x.as_str()) {
        cur.surrogate_kind = parse_surrogate_kind(s)?;
    }
    if let Some(b) = o.get("compute_sobol").and_then(bool_of) {
        cur.compute_sobol = b;
    }
    if let Some(n) = o.get("seed").and_then(num_of) {
        if n < 0.0 || n.fract() != 0.0 {
            return Err("settings.seed must be a non-negative integer".into());
        }
        cur.seed = n as u64;
    }
    if let Some(arr) = o.get("tracked_channels").and_then(|x| x.as_array()) {
        cur.tracked_channels =
            arr.iter().filter_map(|x| x.as_str().map(|s| s.trim().to_string())).filter(|s| !s.is_empty()).collect();
    }
    if let Some(w) = opt_num(o, "max_wall_s")? {
        if w <= 0.0 {
            return Err("settings.max_wall_s must be positive".into());
        }
        cur.max_wall_s = w.min(HARD_CAP_WALL_S);
    }
    let cap = if cur.use_surrogate { HARD_CAP_MC_SURROGATE } else { HARD_CAP_MC_DIRECT };
    if cur.n_samples > cap {
        return Err(format!(
            "settings.n_samples ({}) exceeds cap {cap} for {}",
            cur.n_samples,
            if cur.use_surrogate { "surrogate MC" } else { "direct solver MC" }
        ));
    }
    Ok(cur)
}

fn nominal_design_val(v: &DesignVar) -> f64 {
    if let Some(init) = v.initial
        && init.is_finite()
    {
        return init;
    }
    match &v.kind {
        VarKind::Continuous { lo, hi, log_scale } => {
            if *log_scale && *lo > 0.0 && *hi > 0.0 {
                (lo * hi).sqrt()
            } else {
                0.5 * (lo + hi)
            }
        }
        VarKind::Integer { lo, hi } => ((lo + hi) / 2) as f64,
        VarKind::Discrete(vals) => vals.first().copied().unwrap_or(0.0),
    }
}

fn nominal_uncertain_val(v: &UncertainVar) -> f64 {
    match &v.dist {
        Distribution::Normal { mean, .. } | Distribution::TruncatedNormal { mean, .. } => *mean,
        Distribution::LogNormal { mu_ln, .. } => mu_ln.exp(),
        Distribution::Uniform { lo, hi } => 0.5 * (lo + hi),
        Distribution::Triangular { mode, .. } => *mode,
        Distribution::Weibull { shape, scale } => {
            if *shape > 0.0 {
                *scale * (1.0 / shape).exp().min(2.0)
            } else {
                *scale
            }
        }
        Distribution::Beta { alpha, beta, lo, hi } => {
            let frac = if alpha + beta > 0.0 { alpha / (alpha + beta) } else { 0.5 };
            lo + frac * (hi - lo)
        }
        Distribution::Empirical { values, .. } => values.first().copied().unwrap_or(0.0),
    }
}

fn ensure_case_param(p: &mut Project, name: &str, val: f64, unit: &str) -> bool {
    if p.cases.params.iter().any(|cp| cp.name == name) {
        return false;
    }
    if p.cases.cases.is_empty() {
        p.cases.add_case();
    }
    p.cases.add_param(name, val);
    if !unit.trim().is_empty()
        && crate::units::parse_unit(unit.trim()).is_ok()
        && let Some(cp) = p.cases.params.iter_mut().find(|cp| cp.name == name)
    {
        cp.unit = unit.trim().to_string();
    }
    true
}

// ---------------------------------------------------------------------------------------------
// Quick Tools (run inside acc.edit)
// ---------------------------------------------------------------------------------------------

fn define_optimization(c: &mut Ctx, a: &Json) -> Result<String, String> {
    let replace = b_arg(a, "replace")?.unwrap_or(false);
    let create_missing = b_arg(a, "create_missing_params")?.unwrap_or(true);

    let mut opt = if replace { OptSetup::default() } else { c.project.opt.clone().unwrap_or_default() };

    if let Some(v) = arg(a, "vars") {
        opt.vars = parse_design_vars(v)?;
    }
    if let Some(v) = arg(a, "objectives") {
        opt.objectives = parse_objectives(v)?;
    }
    if let Some(v) = arg(a, "constraints") {
        opt.constraints = parse_constraints(v)?;
    }
    if let Some(v) = arg(a, "settings") {
        opt.settings = parse_opt_settings(v, opt.settings)?;
    }

    if opt.vars.is_empty() {
        return Err("define_optimization requires at least one variable in 'vars'".into());
    }
    // Validate bounds & duplicate names via DomainCodec
    DomainCodec::new(opt.vars.clone())?;

    let mut created_params = Vec::new();
    let mut missing_params = Vec::new();
    for v in &opt.vars {
        let pname = v.param.trim();
        if !c.project.cases.params.iter().any(|cp| cp.name == pname) {
            if create_missing {
                let nom = nominal_design_val(v);
                if ensure_case_param(c.project, pname, nom, &v.unit) {
                    created_params.push(pname.to_string());
                }
            } else {
                missing_params.push(pname.to_string());
            }
        }
    }

    let ref_params = c.project.referenced_params();
    let unreferenced_vars: Vec<String> = opt
        .vars
        .iter()
        .map(|v| v.param.trim().to_string())
        .filter(|name| !ref_params.iter().any(|r| r == name))
        .collect();

    c.project.opt = Some(opt.clone());
    c.surrogates.clear();

    let issues = crate::subassembly::validate(c.project);
    let val_errors: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(c.project)).collect();
    let mut val_warnings: Vec<String> = issues.iter().filter(|i| !i.error).map(|i| i.text(c.project)).collect();
    if !missing_params.is_empty() {
        val_warnings.push(format!("missing CaseParams (create_missing_params=false): {}", missing_params.join(", ")));
    }
    if !unreferenced_vars.is_empty() {
        val_warnings.push(format!(
            "design variable(s) not yet referenced as \"[param]\" in any component or geometry attribute: {}",
            unreferenced_vars.join(", ")
        ));
    }

    c.design_log.push(DesignLogEntry {
        timestamp: wall_clock(),
        stage: "Define Opt".into(),
        summary: format!(
            "Configured {} var(s), {} objective(s), {} constraint(s); method={:?}, max_evals={}",
            opt.vars.len(),
            opt.objectives.len(),
            opt.constraints.len(),
            opt.settings.method,
            opt.settings.max_evals
        ),
        verified: false,
    });

    json_bounded(
        json!({
            "ok": val_errors.is_empty(),
            "vars": opt.vars.iter().map(|v| json!({"param": v.param, "unit": v.unit, "kind": format!("{:?}", v.kind)})).collect::<Vec<_>>(),
            "objectives": opt.objectives.iter().map(|o| json!({"name": o.name, "expr": o.expr, "goal": format!("{:?}", o.goal), "unit": o.unit})).collect::<Vec<_>>(),
            "constraints": opt.constraints.iter().map(|cn| json!({"name": cn.name, "expr": cn.expr, "op": format!("{:?}", cn.op), "limit": cn.limit})).collect::<Vec<_>>(),
            "created_case_params": created_params,
            "missing_case_params": missing_params,
            "validation_errors": val_errors,
            "validation_warnings": val_warnings,
        }),
        &["vars", "objectives", "constraints", "validation_warnings"],
    )
}

fn define_monte_carlo(c: &mut Ctx, a: &Json) -> Result<String, String> {
    let replace = b_arg(a, "replace")?.unwrap_or(false);
    let create_missing = b_arg(a, "create_missing_params")?.unwrap_or(true);

    let mut mc = if replace { McSetup::default() } else { c.project.mc.clone().unwrap_or_default() };

    if let Some(v) = arg(a, "vars") {
        mc.vars = parse_uncertain_vars(v)?;
    }
    if let Some(v) = arg(a, "correlations") {
        mc.correlations = parse_correlations(v)?;
    }
    if let Some(v) = arg(a, "outputs") {
        mc.outputs = parse_mc_outputs(v)?;
    }
    if let Some(v) = arg(a, "constraints") {
        mc.constraints = parse_constraints(v)?;
    }
    if let Some(v) = arg(a, "settings") {
        mc.settings = parse_mc_settings(v, mc.settings)?;
    }

    if mc.vars.is_empty() {
        return Err("define_monte_carlo requires at least one uncertain variable in 'vars'".into());
    }
    // Validate distributions and copula correlation matrix immediately
    let (_, corr_warn) = GaussianCopula::new(&mc.vars, &mc.correlations)?;

    let mut created_params = Vec::new();
    let mut missing_params = Vec::new();
    for v in &mc.vars {
        let pname = v.param.trim();
        if !c.project.cases.params.iter().any(|cp| cp.name == pname) {
            if create_missing {
                let nom = nominal_uncertain_val(v);
                if ensure_case_param(c.project, pname, nom, &v.unit) {
                    created_params.push(pname.to_string());
                }
            } else {
                missing_params.push(pname.to_string());
            }
        }
    }

    c.project.mc = Some(mc.clone());
    let issues = crate::subassembly::validate(c.project);
    let val_errors: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(c.project)).collect();
    let mut val_warnings: Vec<String> = issues.iter().filter(|i| !i.error).map(|i| i.text(c.project)).collect();
    if let Some(cw) = corr_warn {
        val_warnings.push(cw);
    }
    if !missing_params.is_empty() {
        val_warnings.push(format!("missing CaseParams (create_missing_params=false): {}", missing_params.join(", ")));
    }

    c.design_log.push(DesignLogEntry {
        timestamp: wall_clock(),
        stage: "Define MC".into(),
        summary: format!(
            "Configured {} uncertain var(s), {} output(s), {} constraint(s); sampler={:?}, n_samples={}, use_surrogate={}",
            mc.vars.len(),
            mc.outputs.len(),
            mc.constraints.len(),
            mc.settings.sampler,
            mc.settings.n_samples,
            mc.settings.use_surrogate
        ),
        verified: false,
    });

    json_bounded(
        json!({
            "ok": val_errors.is_empty(),
            "vars": mc.vars.iter().map(|v| json!({"param": v.param, "unit": v.unit, "dist": format!("{:?}", v.dist)})).collect::<Vec<_>>(),
            "outputs": mc.outputs.iter().map(|o| json!({"name": o.name, "expr": o.expr, "unit": o.unit, "lsl": o.lsl, "usl": o.usl})).collect::<Vec<_>>(),
            "constraints": mc.constraints.iter().map(|cn| json!({"name": cn.name, "expr": cn.expr, "op": format!("{:?}", cn.op), "limit": cn.limit})).collect::<Vec<_>>(),
            "correlations": mc.correlations.pairs.len(),
            "created_case_params": created_params,
            "missing_case_params": missing_params,
            "validation_errors": val_errors,
            "validation_warnings": val_warnings,
        }),
        &["vars", "outputs", "constraints", "validation_warnings"],
    )
}

pub(super) fn train_surrogate(acc: &dyn Access, a: &Json, _cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let kind_arg = s_arg(a, "kind").map(parse_surrogate_kind).transpose()?;
    let deg_arg = u_arg(a, "pce_degree")?.map(|d| d.clamp(1, 8));
    let pde_w_arg = match f_arg(a, "pinn_pde_weight")? {
        Some(w) if !w.is_finite() || w < 0.0 => return Err("'pinn_pde_weight' must be finite and >= 0".into()),
        other => other,
    };
    let bc_w_arg = match f_arg(a, "pinn_bc_weight")? {
        Some(w) if !w.is_finite() || w < 0.0 => return Err("'pinn_bc_weight' must be finite and >= 0".into()),
        other => other,
    };
    let seed_arg = u_arg(a, "seed")?.map(|x| x as u64);

    let snap = acc.edit(
        "train_surrogate snapshot",
        Box::new(move |c| {
            let mut setup =
                c.project.opt.clone().ok_or("no optimization setup (project.opt); call define_optimization first")?;
            let opt_res = c
                .opt_result
                .as_ref()
                .ok_or("no DOE/optimization candidates yet; call run_doe or run_optimization first")?;

            if let Some(k) = kind_arg {
                setup.settings.surrogate.kind = k;
            }
            if let Some(deg) = deg_arg {
                setup.settings.surrogate.pce_degree = deg;
            }
            if let Some(w) = pde_w_arg {
                setup.settings.surrogate.pinn_pde_weight = w;
            }
            if let Some(w) = bc_w_arg {
                setup.settings.surrogate.pinn_bc_weight = w;
            }
            if let Some(seed) = seed_arg {
                setup.settings.seed = seed;
            }

            let mut verified_archive = opt_res.clone();
            verified_archive.candidates.retain(|cand| cand.verified && matches!(cand.status, EvalStatus::Ok));
            if verified_archive.candidates.len() < 2 {
                return Err(format!(
                    "need at least 2 verified successful candidates to train a surrogate (found {})",
                    verified_archive.candidates.len()
                ));
            }
            Ok(serde_json::to_value((setup, verified_archive)).map_err(|e| e.to_string())?)
        }),
    )?;
    let (setup, verified_archive): (OptSetup, OptimizationResult) =
        serde_json::from_value(snap).map_err(|e| e.to_string())?;

    let (obj_surrs, con_surrs, diags) = train_surrogates_from_result(&setup, &verified_archive)?;
    let n_train_pts = verified_archive.candidates.len();
    let kind_str = format!("{:?}", setup.settings.surrogate.kind);

    let min_q2 = diags.iter().map(|d| d.q2_loo).filter(|q| q.is_finite()).fold(f64::INFINITY, f64::min);
    let q2_str = if min_q2.is_finite() { format!("{min_q2:.3}") } else { "n/a".into() };

    let mut keys = Vec::with_capacity(obj_surrs.len() + con_surrs.len());
    for m in 0..obj_surrs.len() {
        keys.push(format!("obj:{m}"));
    }
    for m in 0..con_surrs.len() {
        keys.push(format!("con:{m}"));
    }
    let diag_vals: Vec<Json> = diags.iter().map(diag_json).collect();
    let keys_out = keys.clone();
    let kind_str_out = kind_str.clone();

    let _ = acc.edit(
        "train_surrogate commit",
        Box::new(move |c| {
            c.surrogates.clear();
            for (m, model) in obj_surrs.into_iter().enumerate() {
                c.surrogates.insert(format!("obj:{m}"), model);
            }
            for (m, model) in con_surrs.into_iter().enumerate() {
                c.surrogates.insert(format!("con:{m}"), model);
            }
            let entry = DesignLogEntry {
                timestamp: wall_clock(),
                stage: "Surrogate".into(),
                summary: format!(
                    "Trained {} {kind_str} model(s) on {n_train_pts} verified point(s); min Q^2_LOO = {q2_str}",
                    keys.len(),
                ),
                verified: false,
            };
            c.design_log.push(entry.clone());
            if let Some(res) = c.opt_result.as_mut() {
                res.surrogate_diag = diags;
                res.log.push(entry);
            }
            c.opt_mc_changed = true;
            Ok(Json::Null)
        }),
    )?;

    json_bounded(
        json!({
            "trained": keys_out.len(),
            "kind": kind_str_out,
            "n_train_points": n_train_pts,
            "keys": keys_out,
            "diagnostics": diag_vals,
        }),
        &["diagnostics", "keys"],
    )
}

pub(super) fn screen_surrogate(acc: &dyn Access, a: &Json, _cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let n_candidates = u_arg(a, "n_candidates")?.unwrap_or(2000).clamp(1, HARD_CAP_SCREEN);
    let top_k = u_arg(a, "top_k")?.unwrap_or(8).clamp(1, 50);
    let seed_arg = u_arg(a, "seed")?.map(|x| x as u64);

    let (tx_snap, rx_snap) = std::sync::mpsc::channel::<(
        OptSetup,
        Vec<crate::opt::surrogate::SurrogateModel>,
        Vec<crate::opt::surrogate::SurrogateModel>,
    )>();
    acc.edit(
        "screen_surrogate snapshot",
        Box::new(move |c| {
            let setup =
                c.project.opt.clone().ok_or("no optimization setup (project.opt); call define_optimization first")?;
            if setup.objectives.is_empty() {
                return Err("screen_surrogate requires at least one objective in project.opt".into());
            }
            if c.surrogates.is_empty() {
                return Err("no trained surrogates in session; call train_surrogate first".into());
            }
            let mut obj_surrs = Vec::with_capacity(setup.objectives.len());
            for m in 0..setup.objectives.len() {
                let key = format!("obj:{m}");
                let model = c
                    .surrogates
                    .get(&key)
                    .ok_or_else(|| format!("missing trained surrogate '{key}'; call train_surrogate first"))?;
                obj_surrs.push(model.clone());
            }
            let mut con_surrs = Vec::with_capacity(setup.constraints.len());
            for m in 0..setup.constraints.len() {
                let key = format!("con:{m}");
                let model = c
                    .surrogates
                    .get(&key)
                    .ok_or_else(|| format!("missing trained surrogate '{key}'; call train_surrogate first"))?;
                con_surrs.push(model.clone());
            }
            let _ = tx_snap.send((setup, obj_surrs, con_surrs));
            Ok(Json::Null)
        }),
    )?;
    let (setup, obj_surrs, con_surrs) =
        rx_snap.recv().map_err(|_| "screen_surrogate failed to snapshot surrogates".to_string())?;
    let codec = DomainCodec::new(setup.vars.clone())?;
    let seed = seed_arg.unwrap_or(setup.settings.seed);

    let screened = opt_screen_surrogate(
        &codec,
        &obj_surrs,
        &con_surrs,
        &setup.objectives,
        &setup.constraints,
        n_candidates,
        top_k,
        seed,
    );

    let cand_json: Vec<Json> = screened
        .iter()
        .enumerate()
        .map(|(rank, cand)| {
            json!({
                "screen_rank": rank,
                "params": cand.params,
                "objectives": cand.objectives,
                "constraints": cand.constraints,
                "feasible": cand.feasible,
                "max_violation": cand.max_violation,
                "pred_std": cand.pred_std,
                "verified": false,
            })
        })
        .collect();

    json_bounded(
        json!({
            "n_screened": n_candidates,
            "top_k": cand_json.len(),
            "var_names": setup.vars.iter().map(|v| &v.param).collect::<Vec<_>>(),
            "var_units": setup.vars.iter().map(|v| &v.unit).collect::<Vec<_>>(),
            "obj_names": setup.objectives.iter().map(|o| &o.name).collect::<Vec<_>>(),
            "con_names": setup.constraints.iter().map(|cn| &cn.name).collect::<Vec<_>>(),
            "candidates": cand_json,
            "note": "Surrogate predictions only (verified=false). Pass candidate 'params' to promote_and_verify(designs=...) before apply_design.",
        }),
        &["candidates"],
    )
}

fn get_design_space_summary(c: &mut Ctx, a: &Json) -> Result<String, String> {
    let offset = u_arg(a, "offset")?.unwrap_or(0);
    let limit = u_arg(a, "limit")?.unwrap_or(20).clamp(1, 50);
    let feasible_only = b_arg(a, "feasible_only")?.unwrap_or(false);
    let pareto_only = b_arg(a, "pareto_only")?.unwrap_or(false);
    let include_mc = b_arg(a, "include_mc")?.unwrap_or(true);
    let include_log = b_arg(a, "include_log")?.unwrap_or(true);

    let opt_json = if let Some(opt) = c.opt_result.as_ref() {
        let mut indices: Vec<usize> =
            if pareto_only { opt.pareto_indices.clone() } else { (0..opt.candidates.len()).collect() };
        if feasible_only {
            indices.retain(|&i| opt.candidates.get(i).is_some_and(|x| x.feasible));
        }
        let total_matching = indices.len();
        let page: Vec<Json> = indices
            .into_iter()
            .skip(offset)
            .take(limit)
            .filter_map(|i| opt.candidates.get(i).map(candidate_json))
            .collect();

        let n_feasible = opt.candidates.iter().filter(|x| x.feasible).count();
        let n_verified = opt.candidates.iter().filter(|x| x.verified).count();
        json!({
            "method_used": opt.method_used,
            "var_names": opt.var_names,
            "var_units": opt.var_units,
            "obj_names": opt.obj_names,
            "obj_units": opt.obj_units,
            "con_names": opt.con_names,
            "total_candidates": opt.candidates.len(),
            "total_matching": total_matching,
            "n_feasible": n_feasible,
            "n_verified": n_verified,
            "pareto_count": opt.pareto_indices.len(),
            "best_candidate": opt.best_index.and_then(|i| opt.candidates.get(i)).map(candidate_json),
            "offset": offset,
            "limit": limit,
            "candidates": page,
            "surrogate_diag": opt.surrogate_diag.iter().map(diag_json).collect::<Vec<_>>(),
            "wall_time": opt.wall_time,
            "stopped_reason": opt.stopped_reason,
        })
    } else {
        Json::Null
    };

    let mc_json = if include_mc && let Some(mc) = c.mc_result.as_ref() { mc_summary_json(mc) } else { Json::Null };

    let log_json: Vec<Json> = if include_log {
        c.design_log
            .iter()
            .rev()
            .take(30)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .map(|e| {
                json!({
                    "timestamp": e.timestamp,
                    "stage": e.stage,
                    "summary": e.summary,
                    "verified": e.verified,
                })
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut root = json!({
        "has_opt_setup": c.project.opt.is_some(),
        "has_mc_setup": c.project.mc.is_some(),
        "has_opt_result": c.opt_result.is_some(),
        "has_mc_result": c.mc_result.is_some(),
        "trained_surrogates": c.surrogates.keys().cloned().collect::<Vec<_>>(),
        "opt": opt_json,
        "mc": mc_json,
        "design_log_count": c.design_log.len(),
        "design_log": log_json,
    });

    // Shrink nested candidate/stats/log arrays cleanly if large
    let mut cands_truncated = false;
    while serde_json::to_string(&root).map(|s| s.len()).unwrap_or(0) > MAX_JSON_OUT {
        let cand_len =
            root.get("opt").and_then(|v| v.get("candidates")).and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
        if cand_len > 0 {
            if let Some(arr) = root
                .get_mut("opt")
                .and_then(|v| v.as_object_mut())
                .and_then(|o| o.get_mut("candidates"))
                .and_then(|v| v.as_array_mut())
            {
                arr.truncate(cand_len / 2);
                cands_truncated = true;
            }
            continue;
        }
        let mc_len = root
            .get("mc")
            .and_then(|v| v.get("stats_summary"))
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        if mc_len > 0 {
            if let Some(arr) = root
                .get_mut("mc")
                .and_then(|v| v.as_object_mut())
                .and_then(|o| o.get_mut("stats_summary"))
                .and_then(|v| v.as_array_mut())
            {
                arr.truncate(mc_len / 2);
            }
            continue;
        }
        break;
    }
    if cands_truncated && let Some(opt_obj) = root.get_mut("opt").and_then(|v| v.as_object_mut()) {
        opt_obj.insert("candidates_truncated".into(), Json::Bool(true));
    }
    json_bounded(root, &["design_log"])
}

fn apply_design(c: &mut Ctx, a: &Json) -> Result<String, String> {
    let allow_unverified = b_arg(a, "allow_unverified")?.unwrap_or(false);
    let mode = s_arg(a, "mode").unwrap_or("update_case").to_lowercase();
    if mode != "update_case" && mode != "add_case" {
        return Err(format!("unknown mode '{mode}'; expected 'update_case' or 'add_case'"));
    }

    let (cand_id_opt, params, cand_verified) = if let Some(cid) = u_arg(a, "candidate_id")? {
        let opt_res =
            c.opt_result.as_ref().ok_or("no opt_result yet; run_doe, run_optimization, or promote_and_verify first")?;
        let cand = opt_res
            .candidates
            .iter()
            .find(|x| x.id == cid)
            .ok_or_else(|| format!("candidate_id #{cid} not found in opt_result"))?;
        (Some(cand.id), cand.params.clone(), cand.verified && matches!(cand.status, EvalStatus::Ok))
    } else if let Some(pv) = arg(a, "params") {
        let arr = pv.as_array().ok_or("'params' must be an array of numbers")?;
        let parsed = arr
            .iter()
            .map(|x| {
                num_of(x).filter(|n| n.is_finite()).ok_or_else(|| "'params' entries must be finite numbers".to_string())
            })
            .collect::<Result<Vec<f64>, _>>()?;
        let matched = c.opt_result.as_ref().and_then(|res| {
            res.candidates.iter().find(|cand| {
                cand.verified
                    && matches!(cand.status, EvalStatus::Ok)
                    && cand.params.len() == parsed.len()
                    && cand.params.iter().zip(parsed.iter()).all(|(x, y)| (x - y).abs() <= 1e-9 * x.abs().max(1.0))
            })
        });
        (matched.map(|m| m.id), parsed, matched.is_some())
    } else {
        return Err("provide either 'candidate_id' or 'params'".into());
    };

    // Guardrail: never apply unverified/surrogate-only candidates silently
    if !cand_verified && !allow_unverified {
        return Err(
            "refusing to apply unverified candidate (verified=false); run promote_and_verify first, or pass allow_unverified: true to override"
                .into(),
        );
    }

    let (var_names, var_units): (Vec<String>, Vec<String>) = if let Some(opt) = c.project.opt.as_ref() {
        (opt.vars.iter().map(|v| v.param.clone()).collect(), opt.vars.iter().map(|v| v.unit.clone()).collect())
    } else if let Some(res) = c.opt_result.as_ref() {
        (res.var_names.clone(), res.var_units.clone())
    } else {
        return Err("no variable definitions found (neither project.opt nor opt_result)".into());
    };

    if params.len() != var_names.len() {
        return Err(format!(
            "parameter vector length {} does not match {} design variable(s)",
            params.len(),
            var_names.len()
        ));
    }

    let mut converted_vals = Vec::with_capacity(var_names.len());
    for (j, name) in var_names.iter().enumerate() {
        let raw = params[j];
        let src_unit = var_units.get(j).map(|s| s.trim()).unwrap_or("");
        let (val, dst_unit) = convert_to_case_param_unit(c.project, name, src_unit, raw);
        converted_vals.push((name.clone(), val, dst_unit));
    }

    if c.project.cases.cases.is_empty() {
        c.project.cases.add_case();
    }

    let ci = if mode == "add_case" {
        c.project.cases.add_case();
        let idx = c.project.cases.cases.len() - 1;
        let base_name =
            s_arg(a, "case_name").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).unwrap_or_else(|| {
                match cand_id_opt {
                    Some(id) => format!("Opt #{id}"),
                    None => "Opt design".into(),
                }
            });
        let mut name = base_name.clone();
        let mut suffix = 2usize;
        while c.project.cases.cases[..idx].iter().any(|cs| cs.name == name) {
            name = format!("{base_name} ({suffix})");
            suffix += 1;
        }
        c.project.cases.cases[idx].name = name;
        idx
    } else {
        let idx = u_arg(a, "case")?.unwrap_or(0);
        if idx >= c.project.cases.cases.len() {
            return Err(format!("no case {idx} (cases 0..{})", c.project.cases.cases.len() - 1));
        }
        idx
    };

    let ncase = c.project.cases.cases.len();
    for (j, (pname, val, _)) in converted_vals.iter().enumerate() {
        if let Some(cp) = c.project.cases.params.iter_mut().find(|p| p.name == *pname) {
            cp.values.resize(ncase, cp.values.last().copied().unwrap_or(0.0));
            cp.values[ci] = *val;
        } else {
            c.project.cases.add_param(pname, *val);
            if let Some(cp) = c.project.cases.params.iter_mut().find(|p| p.name == *pname)
                && let Some(u) = var_units.get(j)
                && !u.trim().is_empty()
                && crate::units::parse_unit(u.trim()).is_ok()
            {
                cp.unit = u.trim().to_string();
            }
        }
    }

    let cname = c.project.cases.cases[ci].name.clone();
    let label = match cand_id_opt {
        Some(id) => format!("candidate #{id}"),
        None => "explicit params".into(),
    };
    c.design_log.push(DesignLogEntry {
        timestamp: wall_clock(),
        stage: "Apply".into(),
        summary: format!(
            "Applied {label} ({}) to case [{ci}] '{cname}' ({mode})",
            if cand_verified { "verified" } else { "UNVERIFIED override" }
        ),
        verified: cand_verified,
    });

    json_bounded(
        json!({
            "ok": true,
            "mode": mode,
            "case_index": ci,
            "case_name": cname,
            "candidate_id": cand_id_opt,
            "verified": cand_verified,
            "applied_params": converted_vals.iter().map(|(n, v, u)| json!({"param": n, "value": v, "unit": u})).collect::<Vec<_>>(),
        }),
        &["applied_params"],
    )
}

// ---------------------------------------------------------------------------------------------
// Long-running physics tools (run outside acc.edit like run_study)
// ---------------------------------------------------------------------------------------------

pub(super) fn run_doe(acc: &dyn Access, a: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let (project, mut setup) = snapshot_project_and_opt(acc, "run_doe")?;
    validate_project_for_run(&project)?;
    let codec = DomainCodec::new(setup.vars.clone())?;
    if codec.dim() == 0 {
        return Err("DOE requires at least one design variable".into());
    }

    let mut clamped_note: Option<String> = None;
    if let Some(s) = s_arg(a, "doe_sampler") {
        setup.settings.doe_sampler = parse_doe_sampler(s)?;
    }
    if let Some(n) = u_arg(a, "doe_samples")? {
        if n == 0 {
            return Err("'doe_samples' must be >= 1".into());
        }
        if n > HARD_CAP_DOE_SAMPLES {
            clamped_note = Some(format!("doe_samples clamped from {n} to {HARD_CAP_DOE_SAMPLES}"));
        }
        setup.settings.doe_samples = n.min(HARD_CAP_DOE_SAMPLES);
    } else if setup.settings.doe_samples > HARD_CAP_DOE_SAMPLES {
        clamped_note =
            Some(format!("doe_samples clamped from {} to {HARD_CAP_DOE_SAMPLES}", setup.settings.doe_samples));
        setup.settings.doe_samples = HARD_CAP_DOE_SAMPLES;
    }
    // Ensure max_evals doesn't silently cut doe_samples below requested DOE size
    setup.settings.max_evals = setup.settings.max_evals.max(setup.settings.doe_samples);
    if let Some(seed) = u_arg(a, "seed")? {
        setup.settings.seed = seed as u64;
    }
    if let Some(w) = f_arg(a, "max_wall_s")? {
        if w <= 0.0 || !w.is_finite() {
            return Err("'max_wall_s' must be positive".into());
        }
        setup.settings.max_wall_s = w.min(HARD_CAP_WALL_S);
    } else {
        setup.settings.max_wall_s = setup.settings.max_wall_s.min(HARD_CAP_WALL_S);
    }
    let top_k = u_arg(a, "top_k")?.unwrap_or(8).clamp(1, 20);

    let (res, ck_note) = run_opt_checkpointed("run_doe", a, &project, &setup, true, cancel)?;
    let mut summary = doe_summary_json(&res, top_k, clamped_note);
    add_checkpoint_note(&mut summary, ck_note);

    let stored = res.clone();
    let _ = acc.edit(
        "run_doe results",
        Box::new(move |c| {
            if stored.log.is_empty() {
                c.design_log.push(DesignLogEntry {
                    timestamp: wall_clock(),
                    stage: "DOE".into(),
                    summary: format!("Evaluated {} sample(s) with {}", stored.candidates.len(), stored.method_used),
                    verified: true,
                });
            } else {
                c.design_log.extend(stored.log.iter().cloned());
            }
            *c.opt_result = Some(stored);
            c.surrogates.clear();
            c.opt_mc_changed = true;
            Ok(Json::Null)
        }),
    );

    json_bounded(summary, &["top_candidates"])
}

pub(super) fn run_optimization(acc: &dyn Access, a: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let (project, mut setup) = snapshot_project_and_opt(acc, "run_optimization")?;
    validate_project_for_run(&project)?;
    let codec = DomainCodec::new(setup.vars.clone())?;
    if codec.dim() == 0 {
        return Err("optimization requires at least one design variable".into());
    }
    if setup.objectives.is_empty() {
        return Err("optimization requires at least one objective".into());
    }

    if let Some(m) = s_arg(a, "method") {
        setup.settings.method = parse_opt_method(m)?;
    }
    if let Some(n) = u_arg(a, "max_evals")? {
        if n == 0 {
            return Err("'max_evals' must be >= 1".into());
        }
        if n > HARD_CAP_OPT_EVALS {
            return Err(format!("'max_evals' ({n}) exceeds hard cap {HARD_CAP_OPT_EVALS}"));
        }
        setup.settings.max_evals = n;
    } else {
        setup.settings.max_evals = setup.settings.max_evals.clamp(1, DEFAULT_CAP_OPT_EVALS);
    }
    if let Some(n) = u_arg(a, "doe_samples")? {
        if n == 0 {
            return Err("'doe_samples' must be >= 1".into());
        }
        setup.settings.doe_samples = n.min(HARD_CAP_DOE_SAMPLES);
    } else {
        setup.settings.doe_samples = setup.settings.doe_samples.min(HARD_CAP_DOE_SAMPLES);
    }
    if let Some(seed) = u_arg(a, "seed")? {
        setup.settings.seed = seed as u64;
    }
    if let Some(w) = f_arg(a, "max_wall_s")? {
        if w <= 0.0 || !w.is_finite() {
            return Err("'max_wall_s' must be positive".into());
        }
        setup.settings.max_wall_s = w.min(HARD_CAP_WALL_S);
    } else {
        setup.settings.max_wall_s = setup.settings.max_wall_s.min(HARD_CAP_WALL_S);
    }
    let top_k = u_arg(a, "top_k")?.unwrap_or(10).clamp(1, 25);

    let (res, ck_note) = run_opt_checkpointed("run_optimization", a, &project, &setup, false, cancel)?;
    let mut summary = opt_summary_json(&res, top_k);
    add_checkpoint_note(&mut summary, ck_note);

    let stored = res.clone();
    let _ = acc.edit(
        "run_optimization results",
        Box::new(move |c| {
            if stored.log.is_empty() {
                c.design_log.push(DesignLogEntry {
                    timestamp: wall_clock(),
                    stage: "Optimization".into(),
                    summary: format!(
                        "{} finished ({} candidate(s), {} Pareto)",
                        stored.method_used,
                        stored.candidates.len(),
                        stored.pareto_indices.len()
                    ),
                    verified: true,
                });
            } else {
                c.design_log.extend(stored.log.iter().cloned());
            }
            *c.opt_result = Some(stored);
            c.surrogates.clear();
            c.opt_mc_changed = true;
            Ok(Json::Null)
        }),
    );

    json_bounded(summary, &["pareto_front"])
}

pub(super) fn run_monte_carlo(acc: &dyn Access, a: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let (project, mut setup) = snapshot_project_and_mc(acc, "run_monte_carlo")?;
    validate_project_for_run(&project)?;
    if setup.vars.is_empty() {
        return Err("Monte Carlo requires at least one uncertain variable".into());
    }
    GaussianCopula::new(&setup.vars, &setup.correlations)?;

    if let Some(s) = s_arg(a, "sampler") {
        setup.settings.sampler = parse_mc_sampler(s)?;
    }
    if let Some(b) = b_arg(a, "use_surrogate")? {
        setup.settings.use_surrogate = b;
    }
    if let Some(n) = u_arg(a, "surrogate_train_samples")? {
        if n < 2 {
            return Err("'surrogate_train_samples' must be >= 2".into());
        }
        setup.settings.surrogate_train_samples = n.min(HARD_CAP_MC_TRAIN);
    } else {
        setup.settings.surrogate_train_samples = setup.settings.surrogate_train_samples.min(HARD_CAP_MC_TRAIN);
    }
    if let Some(s) = s_arg(a, "surrogate_kind") {
        setup.settings.surrogate_kind = parse_surrogate_kind(s)?;
    }
    if let Some(b) = b_arg(a, "compute_sobol")? {
        setup.settings.compute_sobol = b;
    }
    if let Some(seed) = u_arg(a, "seed")? {
        setup.settings.seed = seed as u64;
    }
    if let Some(w) = f_arg(a, "max_wall_s")? {
        if w <= 0.0 || !w.is_finite() {
            return Err("'max_wall_s' must be positive".into());
        }
        setup.settings.max_wall_s = w.min(HARD_CAP_WALL_S);
    } else {
        setup.settings.max_wall_s = setup.settings.max_wall_s.min(HARD_CAP_WALL_S);
    }

    let mc_cap = if setup.settings.use_surrogate { HARD_CAP_MC_SURROGATE } else { HARD_CAP_MC_DIRECT };
    if let Some(n) = u_arg(a, "n_samples")? {
        if n == 0 {
            return Err("'n_samples' must be >= 1".into());
        }
        if n > mc_cap {
            return Err(format!(
                "'n_samples' ({n}) exceeds cap {mc_cap} for {}",
                if setup.settings.use_surrogate { "surrogate MC" } else { "direct solver MC" }
            ));
        }
        setup.settings.n_samples = n;
    } else {
        setup.settings.n_samples = setup.settings.n_samples.clamp(1, mc_cap);
    }

    let used_surrogate = setup.settings.use_surrogate;
    let ck_asked = super::checkpoint::opts_from_args(a)?.is_some();
    let res = if ck_asked {
        // no file: the engine reports progress only; the job shows it
        let job = omp_core::ops::job::current_job_id();
        let mut progress = |done: usize, total: usize, stage: &str| {
            if let Some(id) = &job {
                omp_core::ops::job::global().report_progress(id, done as f32 / total.max(1) as f32, stage);
            }
        };
        omp_core::ops::study::run_mc_study(&project, &setup, cancel, Some(&mut progress))?
    } else {
        omp_core::ops::study::run_mc_study(&project, &setup, cancel, None)?
    };
    let mut summary = mc_summary_json(&res);
    if ck_asked {
        add_checkpoint_note(&mut summary, Some(NO_FILE_NOTE.to_string()));
    }

    let stored = res.clone();
    let _ = acc.edit(
        "run_monte_carlo results",
        Box::new(move |c| {
            let n = stored.samples_x.len();
            c.design_log.push(DesignLogEntry {
                timestamp: wall_clock(),
                stage: "Monte Carlo".into(),
                summary: format!(
                    "Evaluated {n} sample(s) (Pf = {:.3}%, β = {:.2}{})",
                    stored.pf * 100.0,
                    stored.reliability_beta,
                    if used_surrogate { ", surrogate-accelerated" } else { "" }
                ),
                verified: !used_surrogate,
            });
            *c.mc_result = Some(stored);
            c.opt_mc_changed = true;
            Ok(Json::Null)
        }),
    );

    json_bounded(summary, &["stats_summary"])
}

pub(super) fn run_reliability(acc: &dyn Access, a: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let (project, setup) = snapshot_project_and_mc(acc, "run_reliability")?;
    validate_project_for_run(&project)?;
    let ck_asked = super::checkpoint::opts_from_args(a)?.is_some();
    let mut own = a.clone();
    if let Some(o) = own.as_object_mut() {
        o.remove("checkpoint_every_s");
        o.remove("checkpoint_path");
    }
    let mut st: ReliabilitySettings =
        serde_json::from_value(own).map_err(|e| format!("invalid reliability arguments: {e}"))?;
    if st.n_samples == 0 {
        return Err("'n_samples' must be >= 1".into());
    }
    st.n_samples = st.n_samples.min(HARD_CAP_MC_DIRECT);
    if !(st.max_wall_s > 0.0) || !st.max_wall_s.is_finite() {
        return Err("'max_wall_s' must be positive".into());
    }
    st.max_wall_s = st.max_wall_s.min(HARD_CAP_WALL_S);

    let res = run_reliability_with_setup(&project, &setup, &st, cancel)?;
    let (beta, pf) = res
        .sampling
        .as_ref()
        .map(|s| (s.beta, s.pf))
        .or_else(|| res.sorm.as_ref().map(|s| (s.beta_tvedt, s.pf_tvedt)))
        .or_else(|| res.form.as_ref().map(|f| (f.beta, f.pf)))
        .unwrap_or((f64::NAN, f64::NAN));
    let (method, n_evals) = (res.method.clone(), res.n_evals);
    let _ = acc.edit(
        "run_reliability results",
        Box::new(move |c| {
            c.design_log.push(DesignLogEntry {
                timestamp: wall_clock(),
                stage: "Reliability".into(),
                summary: format!("{method}: Pf = {pf:.3e}, β = {beta:.3} ({n_evals} model runs)"),
                verified: true,
            });
            Ok(Json::Null)
        }),
    );
    let mut out = serde_json::to_value(&res).map_err(|e| e.to_string())?;
    if ck_asked {
        add_checkpoint_note(&mut out, Some(NO_FILE_NOTE.to_string()));
    }
    json_bounded(out, &[])
}

/// The cross-validated score of the tournament is a plain cross-validated R²: `cop*` keys of the result are reported as
/// `cv_r2*`.
fn rename_cv_r2_keys(v: &mut Json) {
    match v {
        Json::Object(o) => {
            let keys: Vec<String> = o.keys().filter(|k| *k == "cop" || k.starts_with("cop_")).cloned().collect();
            for k in keys {
                if let Some(x) = o.remove(&k) {
                    o.insert(format!("cv_r2{}", &k[3..]), x);
                }
            }
            o.values_mut().for_each(rename_cv_r2_keys);
        }
        Json::Array(a) => a.iter_mut().for_each(rename_cv_r2_keys),
        _ => {}
    }
}

pub(super) fn run_mop(acc: &dyn Access, a: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let (project, setup) = snapshot_project_and_mc(acc, "run_mop")?;
    validate_project_for_run(&project)?;
    let set: MopSettings = match arg(a, "settings") {
        Some(v) => serde_json::from_value(v.clone()).map_err(|e| format!("invalid run_mop settings: {e}"))?,
        None => MopSettings::default(),
    };
    let n = u_arg(a, "n_samples")?.unwrap_or(200);
    if !(10..=HARD_CAP_MC_DIRECT).contains(&n) {
        return Err(format!("'n_samples' must be in 10..={HARD_CAP_MC_DIRECT}"));
    }
    let ck_asked = super::checkpoint::opts_from_args(a)?.is_some();
    let res = run_mop_with_setup(&project, &setup, &set, n, cancel)?;
    let mut val = serde_json::to_value(&res).map_err(|e| e.to_string())?;
    if let Some(o) = val.as_object_mut() {
        o.remove("samples_x");
        o.remove("samples_y");
    }
    rename_cv_r2_keys(&mut val);
    if ck_asked {
        add_checkpoint_note(&mut val, Some(NO_FILE_NOTE.to_string()));
    }
    json_bounded(val, &["outputs"])
}

fn define_random_field(_c: &mut Ctx, a: &Json) -> Result<String, String> {
    let length = f_arg(a, "length")?.ok_or("'length' is required")?;
    let cells = u_arg(a, "cells")?.ok_or("'cells' is required")?;
    if cells == 0 || cells > 2000 {
        return Err("'cells' must be in 1..=2000".into());
    }
    let corr_length = f_arg(a, "corr_length")?.ok_or("'corr_length' is required")?;
    let mean = f_arg(a, "mean")?.ok_or("'mean' is required")?;
    let cov = f_arg(a, "cov")?.unwrap_or(0.1);
    if !(mean > 0.0) || !(cov > 0.0) {
        return Err("'mean' and 'cov' must be positive (lognormal field)".into());
    }
    let kernel: CovKernel = serde_json::from_value(json!(s_arg(a, "kernel").unwrap_or("exponential")))
        .map_err(|_| "'kernel' must be exponential | squared_exponential | matern32 | matern52".to_string())?;
    let prefix = s_arg(a, "prefix").unwrap_or("xi");
    let dom = FieldDomain::line(length, cells)?;
    let mut spec =
        RandomFieldSpec::new(kernel, corr_length, FieldMarginal::Translated(lognormal_from_mean_cov(mean, cov)));
    spec.kl = KlSettings {
        max_modes: u_arg(a, "modes")?.unwrap_or(8).max(1),
        variance_fraction: f_arg(a, "variance_fraction")?.unwrap_or(0.95),
        max_cells: 4000,
    };
    let rf = RandomField::build(&dom, &spec)?;
    json_bounded(
        json!({
            "n_modes": rf.n_modes(),
            "variance_captured": rf.kl().variance_captured(),
            "eigenvalues": rf.kl().eigenvalues,
            "amplitudes": (1..=rf.n_modes()).map(|k| format!("{prefix}{k}")).collect::<Vec<_>>(),
            "expressions": rf.lognormal_cell_expressions(mean, cov, prefix),
            "warnings": rf.warnings,
            "note": "cell i of the line has its centroid at (i + 0.5) * length / cells; set expression i as the attribute of segment i, add the amplitudes as case params (value 0) and as uncertain vars N(0, 1) in define_monte_carlo"
        }),
        &["expressions"],
    )
}

pub(super) fn promote_and_verify(acc: &dyn Access, a: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let eval_mode_str = s_arg(a, "eval_mode").unwrap_or("full").to_lowercase();
    let full_mode = match eval_mode_str.as_str() {
        "full" => true,
        "kpi_only" | "kpionly" => false,
        _ => return Err(format!("unknown eval_mode '{eval_mode_str}'; expected 'full' or 'kpi_only'")),
    };

    let req_ids: Vec<usize> = match arg(a, "candidate_ids") {
        None => Vec::new(),
        Some(v) => v
            .as_array()
            .ok_or("'candidate_ids' must be an array of integers")?
            .iter()
            .map(|x| {
                num_of(x)
                    .filter(|n| *n >= 0.0 && n.fract() == 0.0)
                    .map(|n| n as usize)
                    .ok_or_else(|| "'candidate_ids' entries must be non-negative integers".to_string())
            })
            .collect::<Result<Vec<usize>, _>>()?,
    };
    let req_designs: Vec<Vec<f64>> = match arg(a, "designs") {
        None => Vec::new(),
        Some(v) => v
            .as_array()
            .ok_or("'designs' must be an array of parameter vectors")?
            .iter()
            .map(|row| {
                row.as_array()
                    .ok_or_else(|| "each entry in 'designs' must be an array of numbers".to_string())?
                    .iter()
                    .map(|x| {
                        num_of(x)
                            .filter(|n| n.is_finite())
                            .ok_or_else(|| "design values must be finite numbers".to_string())
                    })
                    .collect::<Result<Vec<f64>, _>>()
            })
            .collect::<Result<Vec<Vec<f64>>, _>>()?,
    };
    if req_ids.is_empty() && req_designs.is_empty() {
        return Err("provide at least one entry in 'candidate_ids' or 'designs'".into());
    }
    if req_ids.len() + req_designs.len() > HARD_CAP_VERIFY_BATCH {
        return Err(format!(
            "cannot verify more than {HARD_CAP_VERIFY_BATCH} candidates in one call (got {})",
            req_ids.len() + req_designs.len()
        ));
    }

    let req_ids_c = req_ids.clone();
    let req_designs_c = req_designs.clone();
    let snap = acc.edit(
        "promote_and_verify",
        Box::new(move |c| {
            let root = crate::subassembly::rooted(c.project).into_owned();
            let setup =
                root.opt.as_ref().ok_or("no optimization setup (project.opt); call define_optimization first")?;
            let dim = setup.vars.len();
            if dim == 0 {
                return Err("optimization setup has no design variables".into());
            }
            let mut items: Vec<(Option<usize>, Vec<f64>)> = Vec::new();
            for &cid in &req_ids_c {
                let opt_res =
                    c.opt_result.as_ref().ok_or("no opt_result yet; pass 'designs' or run DOE/optimization first")?;
                let cand = opt_res
                    .candidates
                    .iter()
                    .find(|x| x.id == cid)
                    .ok_or_else(|| format!("candidate_id #{cid} not found in opt_result"))?;
                if cand.params.len() != dim {
                    return Err(format!("candidate #{cid} has {} params, expected {dim}", cand.params.len()));
                }
                items.push((Some(cid), cand.params.clone()));
            }
            for (di, d) in req_designs_c.iter().enumerate() {
                if d.len() != dim {
                    return Err(format!("designs[{di}] has {} params, expected {dim}", d.len()));
                }
                items.push((None, d.clone()));
            }
            let next_id = c.opt_result.as_ref().and_then(|r| r.candidates.iter().map(|x| x.id + 1).max()).unwrap_or(0);
            Ok(json!({
                "project": root,
                "items": items,
                "next_id": next_id,
            }))
        }),
    )?;

    let project: Project = serde_json::from_value(snap["project"].clone()).map_err(|e| e.to_string())?;
    let items: Vec<(Option<usize>, Vec<f64>)> =
        serde_json::from_value(snap["items"].clone()).map_err(|e| e.to_string())?;
    let mut next_id = snap["next_id"].as_u64().unwrap_or(0) as usize;

    validate_project_for_run(&project)?;
    let setup = project.opt.clone().ok_or("no optimization setup (project.opt)")?;
    let codec = DomainCodec::new(setup.vars.clone())?;

    let mode = if full_mode { EvalMode::Full } else { EvalMode::KpiOnly };
    let mut reqs = Vec::with_capacity(items.len());
    let mut assigned_ids: Vec<(bool, usize, Vec<f64>)> = Vec::with_capacity(items.len());
    for (existing_id, phys) in items {
        let (is_existing, cid) = match existing_id {
            Some(id) => (true, id),
            None => {
                let id = next_id;
                next_id += 1;
                (false, id)
            }
        };
        let overrides = build_design_overrides(&project, &codec, &phys);
        reqs.push(EvalRequest { id: cid, overrides, mode });
        assigned_ids.push((is_existing, cid, phys));
    }

    let outcomes = run_eval_batch(&project, &reqs, cancel, None);
    let mut verified_cands = Vec::with_capacity(outcomes.len());
    let mut full_results: Vec<CaseResult> = Vec::new();
    for (k, out) in outcomes.into_iter().enumerate() {
        if out.result.error.as_deref() == Some(crate::run::STOPPED) {
            continue;
        }
        let (_, cid, ref phys) = assigned_ids[k];
        let cand =
            eval_case_kpis(cid, phys.clone(), &reqs[k].overrides, &out.result, &setup.objectives, &setup.constraints);
        if full_mode {
            let mut cr = out.result;
            cr.case = full_results.len();
            cr.case_name = format!("Opt #{cid}");
            full_results.push(cr);
        }
        verified_cands.push((assigned_ids[k].0, cand));
    }

    let is_rdo = setup.settings.rdo_sigma_weight > 0.0 && project.mc.as_ref().is_some_and(|mc| !mc.vars.is_empty());
    let rdo_warning = is_rdo.then(|| {
        "RDO is active (rdo_sigma_weight > 0); nominal single-run verification was returned without overwriting RDO-scored archive objectives".to_string()
    });

    let n_verified = verified_cands.iter().filter(|(_, c)| c.verified && matches!(c.status, EvalStatus::Ok)).count();
    let n_failed = verified_cands.len().saturating_sub(n_verified);
    let resp_cands: Vec<Json> = verified_cands.iter().map(|(_, c)| candidate_json(c)).collect();

    let proj_name = project.name.clone();
    let setup_c = setup.clone();
    let eval_mode_log = eval_mode_str.clone();
    let rdo_warn_log = rdo_warning.clone();
    let _ = acc.edit(
        "promote_and_verify results",
        Box::new(move |c| {
            let mut res = c.opt_result.take().unwrap_or_else(|| OptimizationResult {
                var_names: setup_c.vars.iter().map(|v| v.param.clone()).collect(),
                var_units: setup_c.vars.iter().map(|v| v.unit.clone()).collect(),
                obj_names: setup_c.objectives.iter().map(|o| o.name.clone()).collect(),
                obj_units: setup_c.objectives.iter().map(|o| o.unit.clone()).collect(),
                con_names: setup_c.constraints.iter().map(|cn| cn.name.clone()).collect(),
                method_used: "Verified".into(),
                ..Default::default()
            });
            if !is_rdo {
                for (is_existing, cand) in verified_cands {
                    if is_existing && let Some(slot) = res.candidates.iter_mut().find(|x| x.id == cand.id) {
                        *slot = cand;
                    } else {
                        res.candidates.push(cand);
                    }
                }
                rebuild_opt_summary(&mut res, &setup_c);
            }
            let summary = match rdo_warn_log {
                Some(ref w) => format!(
                    "Verified {}/{} nominal candidate(s) ({eval_mode_log} mode); {w}",
                    n_verified,
                    n_verified + n_failed
                ),
                None => format!(
                    "Verified {}/{} candidate(s) with true solver ({eval_mode_log} mode)",
                    n_verified,
                    n_verified + n_failed
                ),
            };
            let entry =
                DesignLogEntry { timestamp: wall_clock(), stage: "Verify".into(), summary, verified: n_verified > 0 };
            res.log.push(entry.clone());
            c.design_log.push(entry);
            *c.opt_result = Some(res);
            c.opt_mc_changed = true;
            if full_mode && !full_results.is_empty() {
                *c.results = full_results;
                *c.results_name = proj_name;
                c.results_changed = true;
            }
            Ok(Json::Null)
        }),
    );

    let mut payload = json!({
        "eval_mode": eval_mode_str,
        "n_verified": n_verified,
        "n_failed": n_failed,
        "results_updated": full_mode,
        "candidates": resp_cands,
    });
    if let Some(w) = rdo_warning {
        payload["rdo_warning"] = json!(w);
    }
    json_bounded(payload, &["candidates"])
}

// ---------------------------------------------------------------------------------------------
// Snapshot, validation, KPI & conversion helpers
// ---------------------------------------------------------------------------------------------

/// The note of a study that cannot be written part-way, when a checkpoint was asked for.
const NO_FILE_NOTE: &str =
    "no checkpoint file was written: this study cannot be written part-way (a background job shows its progress)";

/// Adds the key `checkpoint` (where the last checkpoint is, or why there is none) to the object `v`.
fn add_checkpoint_note(v: &mut Json, note: Option<String>) {
    if let (Some(n), Some(o)) = (note, v.as_object_mut()) {
        o.insert("checkpoint".into(), json!(n));
    }
}

/// Writes the checkpoint of a DOE / optimization run: the model with the candidates evaluated so far.
fn write_opt_checkpoint(
    w: &mut super::checkpoint::Writer,
    project: &Project,
    setup: &OptSetup,
    method: &str,
    wall: f64,
    cands: &[Candidate],
    total: usize,
    reason: &str,
) -> Result<(), String> {
    if cands.is_empty() {
        return Ok(());
    }
    let mut part = partial_opt_result(setup, method, cands.to_vec(), wall)?;
    part.stopped_reason = Some(format!(
        "checkpoint of a study that was still running ({reason}): {} of {total} evaluations finished",
        cands.len()
    ));
    w.write(reason, cands.len() as f64, total.max(cands.len()) as f64, |tmp| {
        crate::run::save_file_full(tmp, project, None, Some(&part), None)
    })
}

/// Runs the DOE or optimization like the tool always did; with `checkpoint_every_s` / `checkpoint_path` it also writes the
/// finished candidates to a results file on a timer and when the run is stopped. Returns the result and, for a foreground
/// call that stopped early, the note that says where the last checkpoint is.
fn run_opt_checkpointed(
    tool: &str,
    a: &Json,
    project: &Project,
    setup: &OptSetup,
    doe: bool,
    cancel: &Arc<AtomicBool>,
) -> Result<(OptimizationResult, Option<String>), String> {
    use omp_core::ops::study::{run_opt_study, run_opt_study_msgs};
    let Some(o) = super::checkpoint::opts_from_args(a)? else {
        return Ok((run_opt_study(project, setup, doe, cancel, None)?, None));
    };
    let mut w = super::checkpoint::Writer::start(tool, &o)?;
    let method = if doe { "doe".to_string() } else { format!("{:?}", setup.settings.method) };
    let t0 = std::time::Instant::now();
    let mut cands: Vec<Candidate> = vec![];
    let mut total = setup.settings.max_evals;
    let mut warnings: Vec<String> = vec![];
    let out = run_opt_study_msgs(project, setup, doe, cancel, &mut |msg| match msg {
        OptMsg::Progress { total: t, .. } => total = t,
        OptMsg::CandidateDone(c) => {
            cands.push(*c);
            if w.due()
                && let Err(e) =
                    write_opt_checkpoint(&mut w, project, setup, &method, t0.elapsed().as_secs_f64(), &cands, total, "timer")
            {
                warnings.push(format!("checkpoint not written: {e}"));
            }
        }
        _ => {}
    });
    let foreground = omp_core::ops::job::current_job_id().is_none();
    let stopped = cancel.load(Ordering::Relaxed);
    let keep = match &out {
        Ok(r) => stopped || r.stopped_reason.is_some(),
        Err(_) => true,
    };
    if keep {
        let reason = if stopped { "cancelled" } else { "stopped" };
        let wrote = match &out {
            // the engine returned what it had: that result is the checkpoint
            Ok(r) if !r.candidates.is_empty() => w.write(reason, r.candidates.len() as f64, total.max(r.candidates.len()) as f64, |tmp| {
                crate::run::save_file_full(tmp, project, None, Some(r), None)
            }),
            _ => write_opt_checkpoint(&mut w, project, setup, &method, t0.elapsed().as_secs_f64(), &cands, total, reason),
        };
        if let Err(e) = wrote {
            warnings.push(format!("final checkpoint not written: {e}"));
        }
    } else if let Ok(r) = &out {
        if !w.is_owned()
            && let Err(e) = w.write("finished", r.candidates.len() as f64, r.candidates.len() as f64, |tmp| {
                crate::run::save_file_full(tmp, project, None, Some(r), None)
            })
        {
            warnings.push(format!("final checkpoint not written: {e}"));
        }
        w.finished();
    }
    let note = if keep && foreground { super::checkpoint::stopped_note(&w) } else { None };
    let note = match (note, warnings.is_empty()) {
        (n, true) => n,
        (n, false) => Some(format!("{}{}", n.map(|n| format!("{n}; ")).unwrap_or_default(), warnings.join("; "))),
    };
    match out {
        Ok(r) => Ok((r, note)),
        Err(e) => Err(match note {
            Some(n) => format!("{e}\n{n}"),
            None => e,
        }),
    }
}

fn snapshot_project_and_opt(acc: &dyn Access, label: &str) -> Result<(Project, OptSetup), String> {
    let snap = acc.edit(
        label,
        Box::new(|c| {
            let root = crate::subassembly::rooted(c.project).into_owned();
            if root.opt.is_none() {
                return Err("no optimization setup (project.opt); call define_optimization first".into());
            }
            serde_json::to_value(&root).map_err(|e| e.to_string())
        }),
    )?;
    let project: Project = serde_json::from_value(snap).map_err(|e| e.to_string())?;
    let setup = project.opt.clone().ok_or("no optimization setup (project.opt); call define_optimization first")?;
    Ok((project, setup))
}

fn snapshot_project_and_mc(acc: &dyn Access, label: &str) -> Result<(Project, McSetup), String> {
    let snap = acc.edit(
        label,
        Box::new(|c| {
            let root = crate::subassembly::rooted(c.project).into_owned();
            if root.mc.is_none() {
                return Err("no Monte Carlo setup (project.mc); call define_monte_carlo first".into());
            }
            serde_json::to_value(&root).map_err(|e| e.to_string())
        }),
    )?;
    let project: Project = serde_json::from_value(snap).map_err(|e| e.to_string())?;
    let setup = project.mc.clone().ok_or("no Monte Carlo setup (project.mc); call define_monte_carlo first")?;
    Ok((project, setup))
}

fn validate_project_for_run(project: &Project) -> Result<(), String> {
    omp_core::ops::study::check_runnable(project).map(|_| ())
}

fn convert_to_case_param_unit(project: &Project, param: &str, src_unit: &str, val: f64) -> (f64, String) {
    let from = src_unit.trim();
    let dst =
        project.cases.params.iter().find(|p| p.name == param).map(|p| p.unit.trim().to_string()).unwrap_or_default();
    if from.is_empty() {
        return (val, dst);
    }
    let Ok(uf) = crate::units::parse_unit(from) else {
        return (val, if dst.is_empty() { from.to_string() } else { dst });
    };
    if dst.is_empty() {
        return (val * uf.factor + uf.offset, String::new());
    }
    if let Ok(ut) = crate::units::parse_unit(&dst)
        && uf.dim == ut.dim
        && ut.factor != 0.0
    {
        return ((val * uf.factor + uf.offset - ut.offset) / ut.factor, dst);
    }
    (val, dst)
}

fn build_design_overrides(project: &Project, codec: &DomainCodec, phys: &[f64]) -> Vec<(String, f64)> {
    codec
        .vars()
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let raw = phys.get(i).copied().unwrap_or(0.0);
            let (converted, _) = convert_to_case_param_unit(project, &v.param, &v.unit, raw);
            (v.param.clone(), converted)
        })
        .collect()
}

fn doe_summary_json(res: &OptimizationResult, top_k: usize, clamped_note: Option<String>) -> Json {
    let n_evaluated = res.candidates.len();
    let n_feasible = res.candidates.iter().filter(|c| c.feasible).count();
    let mut ranked: Vec<usize> = (0..res.candidates.len()).collect();
    ranked.sort_by(|&a, &b| {
        let ca = &res.candidates[a];
        let cb = &res.candidates[b];
        let oka = matches!(ca.status, EvalStatus::Ok);
        let okb = matches!(cb.status, EvalStatus::Ok);
        okb.cmp(&oka)
            .then_with(|| cb.feasible.cmp(&ca.feasible))
            .then_with(|| ca.max_violation.total_cmp(&cb.max_violation))
            .then_with(|| {
                let sa: f64 = ca.objectives.iter().copied().filter(|x| x.is_finite()).sum();
                let sb: f64 = cb.objectives.iter().copied().filter(|x| x.is_finite()).sum();
                sa.total_cmp(&sb)
            })
    });
    let top: Vec<Json> = ranked.into_iter().take(top_k).map(|i| candidate_json(&res.candidates[i])).collect();
    let mut out = json!({
        "method": res.method_used,
        "var_names": res.var_names,
        "var_units": res.var_units,
        "obj_names": res.obj_names,
        "obj_units": res.obj_units,
        "con_names": res.con_names,
        "n_evaluated": n_evaluated,
        "n_feasible": n_feasible,
        "best_index": res.best_index,
        "top_candidates": top,
        "surrogate_diag": res.surrogate_diag.iter().map(diag_json).collect::<Vec<_>>(),
        "wall_time": res.wall_time,
        "stopped_reason": res.stopped_reason,
    });
    if let Some(note) = clamped_note {
        out["note"] = Json::String(note);
    }
    out
}

fn opt_summary_json(res: &OptimizationResult, top_k: usize) -> Json {
    let n_evaluated = res.candidates.len();
    let n_feasible = res.candidates.iter().filter(|c| c.feasible).count();
    let pareto_front: Vec<Json> =
        res.pareto_indices.iter().take(top_k).filter_map(|&i| res.candidates.get(i).map(candidate_json)).collect();
    let conv_len = res.convergence.len();
    let conv_tail: Vec<Json> =
        res.convergence.iter().skip(conv_len.saturating_sub(10)).map(|(id, val)| json!([id, val])).collect();
    json!({
        "method_used": res.method_used,
        "var_names": res.var_names,
        "var_units": res.var_units,
        "obj_names": res.obj_names,
        "obj_units": res.obj_units,
        "con_names": res.con_names,
        "n_evaluated": n_evaluated,
        "n_feasible": n_feasible,
        "pareto_count": res.pareto_indices.len(),
        "best_candidate": res.best_index.and_then(|i| res.candidates.get(i)).map(candidate_json),
        "pareto_front": pareto_front,
        "convergence_tail": conv_tail,
        "surrogate_diag": res.surrogate_diag.iter().map(diag_json).collect::<Vec<_>>(),
        "wall_time": res.wall_time,
        "stopped_reason": res.stopped_reason,
    })
}

fn mc_summary_json(mc: &MonteCarloResult) -> Json {
    let stats_summary: Vec<Json> = mc
        .stats
        .iter()
        .map(|st| {
            let mut sens = st.sensitivities.clone();
            sens.sort_by(|a, b| b.sobol_total.abs().total_cmp(&a.sobol_total.abs()));
            let top_sens: Vec<Json> = sens
                .into_iter()
                .take(5)
                .map(|s| {
                    json!({
                        "var": s.var_name,
                        "sobol_first": s.sobol_first,
                        "sobol_total": s.sobol_total,
                        "pearson_r": s.pearson_r,
                        "spearman_rho": s.spearman_rho,
                        "prcc": s.prcc,
                    })
                })
                .collect();
            json!({
                "name": st.name,
                "unit": st.unit,
                "n": st.n,
                "mean": st.mean,
                "std": st.std,
                "min": st.min,
                "max": st.max,
                "p5": st.p5,
                "p50": st.p50,
                "p95": st.p95,
                "lsl": st.lsl,
                "usl": st.usl,
                "cp": st.cp,
                "cpk": st.cpk,
                "top_sensitivities": top_sens,
            })
        })
        .collect();
    json!({
        "n_samples": mc.samples_x.len(),
        "n_feasible": mc.n_feasible,
        "n_failed": mc.n_failed,
        "pf": mc.pf,
        "pf_ci95": mc.pf_ci95,
        "pf_pessimistic": mc.pf_pessimistic,
        "reliability_beta": mc.reliability_beta,
        "stats_summary": stats_summary,
        "surrogate_diag": mc.surrogate_diag.iter().map(diag_json).collect::<Vec<_>>(),
        "wall_time": mc.wall_time,
        "stopped_reason": mc.stopped_reason,
    })
}

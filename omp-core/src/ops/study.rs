//! `design_study` and `mc_study`: the studies a model carries (`project.opt`: Design of Experiments or optimization;
//! `project.mc`: Monte Carlo), run as the model sets them up, for the command line (`omp-cli doe`, `opt`, `mc`).
//!
//! The MCP tools `run_doe`, `run_optimization` and `run_monte_carlo` run the same engines under tool limits (sample and
//! wall-time caps, a compact JSON reply, the result stored in the live session). These operations apply no caps, print the
//! progress of the engine while it runs, and return the full result as JSON or a summary text; with `out` the model and
//! the results are written to a results file.

use super::args::{b_arg, s_arg};
use super::ctx::Access;
use super::effect::Effect;
use super::registry::{CliAlias, CliMeta, Needs, OpEntry, RunCtl};
use super::target::{Target, load};
use crate::model::Project;
use crate::opt::inverse::{InverseMsg, InverseResult, InverseSetup};
use crate::opt::schema::{McSetup, OptSetup};
use crate::opt::{EvalStatus, McMsg, MonteCarloResult, OptMsg, OptimizationResult};
use std::sync::atomic::AtomicBool;
use serde_json::Value as Json;
use std::fmt::Write as _;
use std::path::Path;


/// Refuses a model with errors (the text lists them) and returns the texts of its warnings.
pub fn check_runnable(p: &Project) -> Result<Vec<String>, String> {
    let issues = crate::subassembly::validate(p);
    let errors: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(p)).collect();
    if !errors.is_empty() {
        return Err(format!(
            "cannot run: {} model error(s):\n{}",
            errors.len(),
            errors.iter().take(15).map(|e| format!("  {e}")).collect::<Vec<_>>().join("\n")
        ));
    }
    Ok(issues.iter().filter(|i| !i.error).map(|i| i.text(p)).collect())
}

/// Refuses a model with errors and prints the warnings to stderr unless the output is JSON.
fn check_model(p: &Project, json: bool) -> Result<(), String> {
    let warnings = check_runnable(p)?;
    if !json {
        for w in warnings {
            eprintln!("warning {w}");
        }
    }
    Ok(())
}

/// Progress of a Design of Experiments or optimization run: evaluations done, total, best objective so far, stage.
pub type OptProgress<'a> = &'a mut dyn FnMut(usize, usize, Option<f64>, &str);

/// Progress of a Monte Carlo run: samples done, total, stage.
pub type McProgress<'a> = &'a mut dyn FnMut(usize, usize, &str);

/// Runs the Design of Experiments (`doe`) or the optimization of `setup` on `project`. With a `progress` callback the
/// engine runs on its own thread and the callback gets every progress message on the calling thread; without one the
/// engine runs on the calling thread. The caller has checked the model ([`check_runnable`]) and the setup.
pub fn run_opt_study(
    project: &Project,
    setup: &OptSetup,
    doe: bool,
    cancel: &AtomicBool,
    progress: Option<OptProgress<'_>>,
) -> Result<OptimizationResult, String> {
    match progress {
        None => run_opt_engine(project, setup, doe, cancel, None),
        Some(progress) => run_opt_study_msgs(project, setup, doe, cancel, &mut |msg| {
            if let OptMsg::Progress { done, total, best, stage } = msg {
                progress(done, total, best, &stage);
            }
        }),
    }
}

fn run_opt_engine(
    project: &Project,
    setup: &OptSetup,
    doe: bool,
    cancel: &AtomicBool,
    tx: Option<&std::sync::mpsc::Sender<OptMsg>>,
) -> Result<OptimizationResult, String> {
    if doe {
        crate::opt::engine::run_doe_with_setup(project, setup, cancel, tx)
    } else {
        crate::opt::engine::run_optimization_with_setup(project, setup, cancel, tx)
    }
}

/// [`run_opt_study`] that hands every message of the engine (progress, each finished candidate) to `on_msg`, on the calling
/// thread while the engine runs on its own.
pub fn run_opt_study_msgs(
    project: &Project,
    setup: &OptSetup,
    doe: bool,
    cancel: &AtomicBool,
    on_msg: &mut dyn FnMut(OptMsg),
) -> Result<OptimizationResult, String> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::scope(|s| {
        let handle = s.spawn(move || run_opt_engine(project, setup, doe, cancel, Some(&tx)));
        // the loop ends when the engine has returned and dropped its sender
        for msg in rx {
            on_msg(msg);
        }
        handle.join().unwrap_or_else(|_| Err("optimization thread panicked".into()))
    })
}

/// Runs the Monte Carlo study of `setup` on `project`, with the progress handling of [`run_opt_study`].
pub fn run_mc_study(
    project: &Project,
    setup: &McSetup,
    cancel: &AtomicBool,
    progress: Option<McProgress<'_>>,
) -> Result<MonteCarloResult, String> {
    let Some(progress) = progress else { return crate::opt::engine::run_monte_carlo_with_setup(project, setup, cancel, None) };
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::scope(|s| {
        let handle = s.spawn(move || crate::opt::engine::run_monte_carlo_with_setup(project, setup, cancel, Some(&tx)));
        for msg in rx {
            if let McMsg::Progress { done, total, stage } = msg {
                progress(done, total, &stage);
            }
        }
        handle.join().unwrap_or_else(|_| Err("Monte Carlo thread panicked".into()))
    })
}

/// Runs the inverse problem analysis of `setup` (optionally coupled to `project`), with the progress
/// handling of [`run_opt_study`].
pub fn run_inverse_study(
    project: Option<&Project>,
    setup: &InverseSetup,
    cancel: &AtomicBool,
    progress: Option<OptProgress<'_>>,
) -> Result<InverseResult, String> {
    let Some(progress) = progress else {
        return crate::opt::inverse::solve_inverse(project, setup, cancel, None);
    };
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::scope(|s| {
        let handle = s.spawn(move || crate::opt::inverse::solve_inverse(project, setup, cancel, Some(&tx)));
        for msg in rx {
            let InverseMsg::Progress { done, total, loss, stage } = msg;
            progress(done, total, loss, &stage);
        }
        handle.join().unwrap_or_else(|_| Err("inverse problem thread panicked".into()))
    })
}

/// Writes the model with its stored results and the new study result to `out`.
fn save(
    out: &str,
    loaded: &Target,
    opt: Option<&OptimizationResult>,
    mc: Option<&MonteCarloResult>,
) -> Result<(), String> {
    let stored = (!loaded.results.is_empty()).then_some(loaded.results.as_slice());
    crate::run::save_file_full(Path::new(out), &loaded.project, stored, opt, mc)
        .map_err(|e| format!("cannot write '{out}': {e}"))
}

fn json_line<T: serde::Serialize>(res: &T, what: &str) -> Result<String, String> {
    let mut s = serde_json::to_string(res).map_err(|e| format!("cannot serialize {what} result: {e}"))?;
    s.push('\n');
    Ok(s)
}

/// The Design of Experiments or optimization of the model, run as `project.opt` sets it up.
pub fn design_study(_acc: &dyn Access, a: &Json, ctl: &RunCtl) -> Result<String, String> {
    let target = s_arg(a, "target").ok_or("missing <model.json|demo_id>")?;
    let is_doe = match s_arg(a, "kind").unwrap_or("optimization") {
        "doe" => true,
        "optimization" => false,
        other => return Err(format!("unknown 'kind' '{other}'; use doe or optimization")),
    };
    let json = b_arg(a, "json")?.unwrap_or(false);
    let loaded = load(target)?;
    let p = &loaded.project;
    check_model(p, json)?;
    if p.opt.is_none() {
        return Err(format!("model '{}' has no optimization/DOE setup (`opt` is not configured)", p.name));
    }
    let label = if is_doe { "DOE" } else { "Optimization" };
    if !json {
        println!("== {} ({label})", p.name);
    }
    let mut on_progress = |done: usize, total: usize, best: Option<f64>, stage: &str| {
        ctl.report(done as f32 / total.max(1) as f32, stage);
        if !json {
            let best_s = best.map(|b| format!(" | best = {b:.6e}")).unwrap_or_default();
            println!("   [{stage}] {done}/{total}{best_s}");
        }
    };
    let setup = p.opt.as_ref().ok_or("project has no optimization/DOE setup")?;
    let res = run_opt_study(p, setup, is_doe, &ctl.cancel, Some(&mut on_progress))?;
    let mut text = String::new();
    if let Some(out) = s_arg(a, "out") {
        save(out, &loaded, Some(&res), loaded.mc.as_ref())?;
        if !json {
            let what = if is_doe { "DOE" } else { "optimization" };
            let _ = writeln!(text, "saved model and {what} results to {out}");
        }
    }
    if json {
        text.push_str(&json_line(&res, "optimization")?);
    } else {
        text.push_str(&opt_summary_text(&p.name, &res));
    }
    Ok(text)
}

/// The Monte Carlo study of the model, run as `project.mc` sets it up.
pub fn mc_study(_acc: &dyn Access, a: &Json, ctl: &RunCtl) -> Result<String, String> {
    let target = s_arg(a, "target").ok_or("missing <model.json|demo_id>")?;
    let json = b_arg(a, "json")?.unwrap_or(false);
    let loaded = load(target)?;
    let p = &loaded.project;
    check_model(p, json)?;
    if p.mc.is_none() {
        return Err(format!("model '{}' has no Monte Carlo setup (`mc` is not configured)", p.name));
    }
    if !json {
        println!("== {} (Monte Carlo)", p.name);
    }
    let mut on_progress = |done: usize, total: usize, stage: &str| {
        ctl.report(done as f32 / total.max(1) as f32, stage);
        if !json {
            println!("   [{stage}] {done}/{total}");
        }
    };
    let setup = p.mc.as_ref().ok_or("project has no Monte Carlo setup")?;
    let res = run_mc_study(p, setup, &ctl.cancel, Some(&mut on_progress))?;
    let mut text = String::new();
    if let Some(out) = s_arg(a, "out") {
        save(out, &loaded, loaded.opt.as_ref(), Some(&res))?;
        if !json {
            let _ = writeln!(text, "saved model and Monte Carlo results to {out}");
        }
    }
    if json {
        text.push_str(&json_line(&res, "Monte Carlo")?);
    } else {
        text.push_str(&mc_summary_text(&p.name, &res));
    }
    Ok(text)
}

/// The inverse problem analysis of the model, run as `project.inverse` sets it up.
pub fn inverse_study(_acc: &dyn Access, a: &Json, ctl: &RunCtl) -> Result<String, String> {
    let target = s_arg(a, "target").ok_or("missing <model.json|demo_id>")?;
    let json = b_arg(a, "json")?.unwrap_or(false);
    let loaded = load(target)?;
    let p = &loaded.project;
    let mut setup = p
        .inverse
        .clone()
        .ok_or_else(|| format!("model '{}' has no inverse setup (`inverse` is not configured)", p.name))?;
    if let Some(m) = s_arg(a, "method") {
        setup.settings.method = crate::opt::inverse::InverseMethod::parse(m)
            .ok_or_else(|| format!("unknown inverse method '{m}'; use auto, pinn, pino, adjoint, lm, or esmda"))?;
    }
    if !p.components.is_empty() {
        check_model(p, json)?;
    }
    if !json {
        println!("== {} (Inverse Problem)", p.name);
    }
    let mut on_progress = |done: usize, total: usize, loss: Option<f64>, stage: &str| {
        ctl.report(done as f32 / total.max(1) as f32, stage);
        if !json {
            let ls = loss.map(|v| format!(" | loss = {v:.6e}")).unwrap_or_default();
            println!("   [{stage}] {done}/{total}{ls}");
        }
    };
    let res = run_inverse_study(Some(p), &setup, &ctl.cancel, Some(&mut on_progress))?;
    if json {
        json_line(&res, "inverse")
    } else {
        Ok(res.summary_text(&p.name))
    }
}

/// Text summary of an optimization / DOE result (`omp-cli show` prints the same).
pub fn opt_summary_text(title: &str, res: &OptimizationResult) -> String {
    let mut s = String::new();
    let ok_count = res.candidates.iter().filter(|c| matches!(c.status, EvalStatus::Ok)).count();
    let feas_count = res.candidates.iter().filter(|c| matches!(c.status, EvalStatus::Ok) && c.feasible).count();
    let fail_count = res.candidates.len().saturating_sub(ok_count);
    let _ = writeln!(s, "== {title} | method: {} | {:.2} s wall", res.method_used, res.wall_time);
    let _ = writeln!(
            s,
        "   evaluations: {} total ({ok_count} ok, {fail_count} failed), {feas_count} feasible, {} Pareto",
        res.candidates.len(),
        res.pareto_indices.len()
    );
    if let Some(reason) = &res.stopped_reason {
        let _ = writeln!(s, "   stopped early: {reason}");
    }
    if let Some(idx) = res.best_index
        && let Some(best) = res.candidates.get(idx)
    {
        let status = if best.feasible {
            "feasible".to_string()
        } else {
            format!("infeasible, max_violation = {:.4e}", best.max_violation)
        };
        let _ = writeln!(s, "   best candidate #{} ({status}):", best.id);
        for (i, &val) in best.params.iter().enumerate() {
            let name = res.var_names.get(i).map(|s| s.as_str()).unwrap_or("var");
            let unit = res.var_units.get(i).map(|s| s.as_str()).unwrap_or("");
            if unit.is_empty() {
                let _ = writeln!(s, "      param  {name:<24} = {val:.6e}");
            } else {
                let _ = writeln!(s, "      param  {name:<24} = {val:.6e} {unit}");
            }
        }
        for (i, &val) in best.objectives.iter().enumerate() {
            let name = res.obj_names.get(i).map(|s| s.as_str()).unwrap_or("obj");
            let unit = res.obj_units.get(i).map(|s| s.as_str()).unwrap_or("");
            if unit.is_empty() {
                let _ = writeln!(s, "      obj    {name:<24} = {val:.6e}");
            } else {
                let _ = writeln!(s, "      obj    {name:<24} = {val:.6e} {unit}");
            }
        }
        for (i, &val) in best.constraints.iter().enumerate() {
            let name = res.con_names.get(i).map(|s| s.as_str()).unwrap_or("con");
            let _ = writeln!(s, "      con    {name:<24} = {val:+.6e} (margin <= 0)");
        }
    } else {
        let _ = writeln!(s, "   best candidate: none");
    }
    if !res.surrogate_diag.is_empty() {
        let _ = writeln!(s, "   surrogate diagnostics:");
        for d in &res.surrogate_diag {
            let warn = d.warning.as_deref().map(|w| format!(" [{w}]")).unwrap_or_default();
            let _ = writeln!(
            s,
                "      {:<24} ({:?}, n={}): Q2_LOO = {:.4}, NRMSE = {:.4}{warn}",
                d.output_name, d.kind, d.n_train, d.q2_loo, d.nrmse
            );
        }
    }
    s
}


/// Text summary of a Monte Carlo result.
pub fn mc_summary_text(title: &str, res: &MonteCarloResult) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "== {title} | Monte Carlo UQ | {:.2} s wall", res.wall_time);
    let _ = writeln!(out, "   samples: {} total ({} feasible, {} failed)", res.samples_x.len(), res.n_feasible, res.n_failed);
    let _ = writeln!(
            out,
        "   Pf = {:.4}% ({:.4e}), 95% CI [{:.4}%, {:.4}%], reliability beta = {:.4}",
        res.pf * 100.0,
        res.pf,
        res.pf_ci95[0] * 100.0,
        res.pf_ci95[1] * 100.0,
        res.reliability_beta
    );
    if let Some(pf_p) = res.pf_pessimistic {
        let _ = writeln!(out, "   Pf (pessimistic, counting failed runs) = {:.4}% ({:.4e})", pf_p * 100.0, pf_p);
    }
    if let Some(reason) = &res.stopped_reason {
        let _ = writeln!(out, "   stopped early: {reason}");
    }
    for s in &res.stats {
        let unit_s = if s.unit.is_empty() { String::new() } else { format!(" [{}]", s.unit) };
        let _ = writeln!(out, "   output {}{unit_s} (n={}):", s.name, s.n);
        let _ = writeln!(
            out,
            "      mean = {:.6e} +/- {:.6e} (skew = {:.3}, kurt = {:.3})",
            s.mean, s.std, s.skewness, s.excess_kurtosis
        );
        let _ = writeln!(
            out,
            "      quantiles: min={:.4e}  P5={:.4e}  P50={:.4e}  P95={:.4e}  max={:.4e}",
            s.min, s.p5, s.p50, s.p95, s.max
        );
        if s.lsl.is_some() || s.usl.is_some() || s.cp.is_some() || s.cpk.is_some() {
            let lsl = s.lsl.map(|v| format!("{v:.4e}")).unwrap_or_else(|| "-".into());
            let usl = s.usl.map(|v| format!("{v:.4e}")).unwrap_or_else(|| "-".into());
            let cp = s.cp.map(|v| format!("{v:.4}")).unwrap_or_else(|| "-".into());
            let cpk = s.cpk.map(|v| format!("{v:.4}")).unwrap_or_else(|| "-".into());
            let _ = writeln!(out, "      capability: LSL={lsl}, USL={usl}, Cp={cp}, Cpk={cpk}");
        }
        if !s.sensitivities.is_empty() {
            let mut ranked: Vec<_> = s.sensitivities.iter().collect();
            ranked.sort_by(|a, b| {
                b.sobol_total
                    .abs()
                    .total_cmp(&a.sobol_total.abs())
                    .then_with(|| b.pearson_r.abs().total_cmp(&a.pearson_r.abs()))
            });
            let _ = writeln!(out, "      sensitivity ranking:");
            for (rank, v) in ranked.iter().enumerate() {
                let _ = writeln!(
            out,
                    "        {:>2}. {:<20} S_i={:+.4}  S_Ti={:.4}  r={:+.4}  rho={:+.4}  PRCC={:+.4}",
                    rank + 1,
                    v.var_name,
                    v.sobol_first,
                    v.sobol_total,
                    v.pearson_r,
                    v.spearman_rho,
                    v.prcc
                );
            }
        }
    }
    if !res.surrogate_diag.is_empty() {
        let _ = writeln!(out, "   surrogate diagnostics:");
        for d in &res.surrogate_diag {
            let warn = d.warning.as_deref().map(|w| format!(" [{w}]")).unwrap_or_default();
            let _ = writeln!(
            out,
                "      {:<24} ({:?}, n={}): Q2_LOO = {:.4}, NRMSE = {:.4}{warn}",
                d.output_name, d.kind, d.n_train, d.q2_loo, d.nrmse
            );
        }
    }
    out
}

static DESIGN_CLI: CliMeta = CliMeta {
    aliases: &[
        CliAlias {
            command: "doe",
            positionals: &["target"],
            flag_map: &[],
            fixed: &[("kind", "doe")],
            purpose: "Design of Experiments sampling",
        },
        CliAlias {
            command: "opt",
            positionals: &["target"],
            flag_map: &[],
            fixed: &[("kind", "optimization")],
            purpose: "parametric optimization",
        },
    ],
    synopsis: "<model.json|example> [--out <file.ompr>] [--json]",
    examples: &["omp-cli doe opt_spring_mass_tuning --json", "omp-cli opt opt_thermal_adjoint_heatsink --out run.ompr"],
    status: None,
};

static MC_CLI: CliMeta = CliMeta {
    aliases: &[CliAlias {
        command: "mc",
        positionals: &["target"],
        flag_map: &[],
        fixed: &[],
        purpose: "Monte Carlo uncertainty quantification",
    }],
    synopsis: "<model.json|example> [--out <file.ompr>] [--json]",
    examples: &["omp-cli mc mc_gas_blowdown_uncertainty --json"],
    status: None,
};

static INVERSE_CLI: CliMeta = CliMeta {
    aliases: &[CliAlias {
        command: "inverse",
        positionals: &["target"],
        flag_map: &[],
        fixed: &[],
        purpose: "inverse problem analysis (estimate BCs, ICs, sources, or parameters from sensors)",
    }],
    synopsis: "<model.json|example> [--method auto|pinn|pino|adjoint|lm|esmda] [--json]",
    examples: &["omp-cli inverse inverse_heat_wall_flux --json"],
    status: None,
};

/// The operations of this module (command line only: the MCP tools `run_doe`, `run_optimization` and `run_monte_carlo`
/// run the same engines with tool limits and a compact reply).
pub fn entries() -> Vec<OpEntry> {
    vec![
        OpEntry::direct_ctl(
            "design_study",
            Effect::Files,
            "Design of Experiments or optimization of a model file or example, run as the model's 'opt' setup says (no tool limits; progress lines while it runs). The result is printed as a summary, or as the full result JSON with 'json'; with 'out' the model and the result are written to a results file (.ompr). The model must have an optimization / DOE setup (define_optimization).",
            crate::mcp_tool_args! {
                req target: string => "model file or example number / id",
                kind: string => "doe | optimization (default optimization)",
                json: boolean => "print the full result as one line of JSON instead of the summary (default false)",
                out: string => "write the model with the result to this results file (.ompr)",
            },
            design_study,
        )
        .with_cli(Needs::None, None, &DESIGN_CLI)
        .command_line_only(),
        OpEntry::direct_ctl(
            "mc_study",
            Effect::Files,
            "Monte Carlo uncertainty quantification of a model file or example, run as the model's 'mc' setup says (no tool limits; progress lines while it runs). The result is printed as a summary, or as the full result JSON with 'json'; with 'out' the model and the result are written to a results file (.ompr). The model must have a Monte Carlo setup (define_monte_carlo).",
            crate::mcp_tool_args! {
                req target: string => "model file or example number / id",
                json: boolean => "print the full result as one line of JSON instead of the summary (default false)",
                out: string => "write the model with the result to this results file (.ompr)",
            },
            mc_study,
        )
        .with_cli(Needs::None, None, &MC_CLI)
        .command_line_only(),
        OpEntry::direct_ctl(
            "inverse_study",
            Effect::Files,
            "Inverse problem analysis of a model file or example, run as the model's 'inverse' setup specifies (PINN, PINO, Tier-A adjoint, MAP Gauss-Newton, or ES-MDA) to estimate boundary conditions, initial conditions, sources, or physical parameters from sensor measurements.",
            crate::mcp_tool_args! {
                req target: string => "model file or example number / id",
                method: string => "optional solver override: auto | pinn | pino | adjoint | lm | esmda",
                json: boolean => "print the full result as one line of JSON instead of the summary (default false)",
            },
            inverse_study,
        )
        .with_cli(Needs::None, None, &INVERSE_CLI)
        .command_line_only(),
    ]
}

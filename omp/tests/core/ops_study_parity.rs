//! `omp-cli doe`, `opt` and `mc` run the studies a model carries (`project.opt`, `project.mc`) through the operations
//! `design_study` and `mc_study`. They run the same engines as the MCP tools `run_doe`, `run_optimization` and
//! `run_monte_carlo`, without the tool limits and with the full result as output. The tests pin that the command, the
//! operation by name and the engine called directly give the same result (the wall time is the only value that differs
//! between two runs, so it is set to zero before comparing), that the MCP tool agrees on the counts and the probability of
//! failure for the same model, and that the exit codes follow the table.
//!
//! Models: the heatsink sizing example (thermal adjoint, seeded, a few dozen evaluations) for DOE and optimization, and the
//! tank blowdown example (256 correlated samples through a surrogate) for Monte Carlo; every run takes well under a second.

use crate::common::mcp::{call, ok};
use omp::mcp::cli_call;
use omp::mcp::tools::{Local, tool_defs};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

const OPT_MODEL: &str = "opt_thermal_adjoint_heatsink";
const MC_MODEL: &str = "mc_gas_blowdown_uncertainty";

fn words(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("omp_ops_study_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The result without its timing content: every `wall_time`, and the elapsed-time stamp of the log entries.
fn without_wall_time(mut v: Value) -> Value {
    fn walk(v: &mut Value) {
        match v {
            Value::Object(m) => {
                if let Some(w) = m.get_mut("wall_time") {
                    *w = json!(0);
                }
                if let Some(w) = m.get_mut("timestamp") {
                    *w = json!("");
                }
                m.values_mut().for_each(walk);
            }
            Value::Array(a) => a.iter_mut().for_each(walk),
            _ => {}
        }
    }
    walk(&mut v);
    v
}

fn json_of_stdout(stdout: &str) -> Value {
    without_wall_time(serde_json::from_str(stdout.trim()).unwrap_or_else(|e| panic!("not JSON ({e}): {stdout}")))
}

fn example(id: &str) -> omp::model::Project {
    let d = omp::demos::demos().into_iter().find(|d| d.id == id).unwrap_or_else(|| panic!("no example {id}"));
    (d.build)()
}

/// The text after the first line (the first line holds the wall time).
fn after_first_line(s: &str) -> &str {
    s.split_once('\n').map(|x| x.1).unwrap_or("")
}

#[test]
fn doe_and_opt_commands_equal_the_operation_the_engine_and_agree_with_the_tools() {
    let project = example(OPT_MODEL);
    let never = AtomicBool::new(false);
    for (command, kind) in [("doe", "doe"), ("opt", "optimization")] {
        let o = cli_call::run_alias(command, &words(&[OPT_MODEL, "--json"]));
        assert_eq!(o.code, 0, "{command}: {}{}", o.stdout, o.stderr);
        let cli = json_of_stdout(&o.stdout);
        // the operation by name
        let c = cli_call::run_call(&words(&["design_study", &format!("target={OPT_MODEL}"), &format!("kind={kind}"), "json=true"]));
        assert_eq!(c.code, 0, "{}{}", c.stdout, c.stderr);
        assert_eq!(json_of_stdout(&c.stdout), cli, "{command}: the command and the operation differ");
        // the engine called directly
        let direct = if kind == "doe" {
            omp::opt::run_doe(&project, &never, None)
        } else {
            omp::opt::run_optimization(&project, &never, None)
        }
        .expect("engine run");
        assert_eq!(without_wall_time(serde_json::to_value(&direct).unwrap()), cli, "{command}: the engine result differs");

        // the text form: the summary of the same result
        let t = cli_call::run_alias(command, &words(&[OPT_MODEL]));
        assert_eq!(t.code, 0, "{}{}", t.stdout, t.stderr);
        assert_eq!(
            after_first_line(&t.stdout),
            after_first_line(&omp_core::ops::study::opt_summary_text(&project.name, &direct)),
            "{command}: summary text"
        );

        // the MCP tool, on the same example: the same evaluations and the same variables
        let l = Local::new();
        ok(&l, "load_example", json!({"name": OPT_MODEL}));
        let tool = if kind == "doe" { "run_doe" } else { "run_optimization" };
        let r: Value = serde_json::from_str(&ok(&l, tool, json!({}))).unwrap();
        assert_eq!(r["var_names"], cli["var_names"], "{tool}");
        assert_eq!(r["n_evaluated"], json!(cli["candidates"].as_array().unwrap().len()), "{tool}");
    }
}

#[test]
fn mc_command_equals_the_operation_the_engine_and_agrees_with_the_tool() {
    let project = example(MC_MODEL);
    let never = AtomicBool::new(false);
    let o = cli_call::run_alias("mc", &words(&[MC_MODEL, "--json"]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    let cli = json_of_stdout(&o.stdout);
    let c = cli_call::run_call(&words(&["mc_study", &format!("target={MC_MODEL}"), "json=true"]));
    assert_eq!(json_of_stdout(&c.stdout), cli);
    let direct = omp::opt::run_monte_carlo(&project, &never, None).expect("engine run");
    assert_eq!(without_wall_time(serde_json::to_value(&direct).unwrap()), cli);

    let t = cli_call::run_alias("mc", &words(&[MC_MODEL]));
    assert_eq!(t.code, 0, "{}{}", t.stdout, t.stderr);
    assert_eq!(after_first_line(&t.stdout), after_first_line(&omp_core::ops::study::mc_summary_text(&project.name, &direct)));

    // the tool reports the same counts and the same probability of failure (the sample is within its limits)
    let l = Local::new();
    ok(&l, "load_example", json!({"name": MC_MODEL}));
    let r: Value = serde_json::from_str(&ok(&l, "run_monte_carlo", json!({}))).unwrap();
    assert_eq!(r["n_samples"], json!(cli["samples_x"].as_array().unwrap().len()));
    assert_eq!(r["n_feasible"], cli["n_feasible"]);
    assert_eq!(r["pf"], cli["pf"]);
    assert_eq!(r["reliability_beta"], cli["reliability_beta"]);
}

#[test]
fn out_writes_the_model_with_the_result_and_keeps_the_other_stored_result() {
    let dir = scratch("out");
    let opt_file = dir.join("opt.ompr").display().to_string();
    let o = cli_call::run_alias("opt", &words(&[OPT_MODEL, "--out", &opt_file]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(o.stdout.starts_with(&format!("saved model and optimization results to {opt_file}\n== ")), "{}", o.stdout);
    let (_, _, opt, mc) = omp::run::load_file_full(std::path::Path::new(&opt_file)).expect("saved file loads");
    assert!(opt.is_some_and(|r| !r.candidates.is_empty()) && mc.is_none());

    // a study run on a file that already holds the other result keeps it
    let mc_file = dir.join("mc.ompr").display().to_string();
    let o = cli_call::run_alias("mc", &words(&[MC_MODEL, "--out", &mc_file]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(o.stdout.starts_with(&format!("saved model and Monte Carlo results to {mc_file}\n== ")), "{}", o.stdout);
    let (_, _, opt, mc) = omp::run::load_file_full(std::path::Path::new(&mc_file)).expect("saved file loads");
    assert!(opt.is_none() && mc.is_some_and(|r| r.n_feasible > 0));
    let o = cli_call::run_alias("mc", &words(&[&mc_file, "--json", "--out", &dir.join("again.ompr").display().to_string()]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    // an unwritable destination (below a file) is an I/O failure
    let o = cli_call::run_alias("opt", &words(&[OPT_MODEL, "--json", "--out", &format!("{opt_file}/x.ompr")]));
    assert_eq!(o.code, 3, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("cannot write"), "{}", o.stderr);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn study_failures_use_the_documented_exit_codes() {
    // a model without the setup of the study: failed (1), the message names the way out
    let o = cli_call::run_alias("doe", &words(&[MC_MODEL]));
    assert_eq!(o.code, 1, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("has no optimization/DOE setup"), "{}", o.stderr);
    let o = cli_call::run_alias("opt", &words(&[MC_MODEL]));
    assert_eq!(o.code, 1, "{}{}", o.stdout, o.stderr);
    let o = cli_call::run_alias("mc", &words(&[OPT_MODEL]));
    assert_eq!(o.code, 1, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("has no Monte Carlo setup"), "{}", o.stderr);
    let o = cli_call::run_alias("doe", &words(&["no_such_model.json"]));
    assert_eq!(o.code, 3, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("cannot load 'no_such_model.json'"), "{}", o.stderr);
    let o = cli_call::run_alias("doe", &words(&[OPT_MODEL, "--bogus"]));
    assert_eq!(o.code, 2, "{}{}", o.stdout, o.stderr);
    let o = cli_call::run_alias("mc", &words(&[]));
    assert_eq!(o.code, 2, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("missing required argument 'target'"), "{}", o.stderr);
    let o = cli_call::run_call(&words(&["design_study", &format!("target={OPT_MODEL}"), "kind=sweep"]));
    assert_eq!(o.code, 1, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("use doe or optimization"), "{}", o.stderr);
}

#[test]
fn study_operations_are_command_line_operations_and_not_mcp_tools() {
    for name in ["design_study", "mc_study"] {
        assert!(tool_defs().iter().all(|d| d.name != name), "{name} must not be an MCP tool");
        let l = Local::new();
        let e = call(&l, name, json!({"target": "x"})).unwrap_err();
        assert!(e.contains("command line only"), "{e}");
    }
    let listing = cli_call::run_ops(&[]);
    for text in ["design_study", "[omp-cli doe, opt]", "mc_study", "[omp-cli mc]"] {
        assert!(listing.stdout.contains(text), "{text}: {}", listing.stdout);
    }
}

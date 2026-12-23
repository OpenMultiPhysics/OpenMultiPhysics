//! `omp-cli reliability` and the MCP tool `fatigue_analysis` are one analysis: the report of the command line holds the
//! text of the tool, byte for byte, for the same stored results. Both paths read the same `.ompr` file, so the stored
//! wall-time channels of the run cannot differ between them.
//!
//! Reference: the rainflow count of `life_mean_stress_corrections_rainflow` is the closed-form check of that example
//! (20.5 cycles, largest range 400 MPa, amplitude 200 MPa); the monitor and the tool use the same S-N law, so their damage
//! agrees to the 4 digits the report prints. Exit codes follow the uniform table: a missing file is 3, a bad option is 2,
//! results that are not stored are 1.

use crate::common::mcp::{call, ok};
use omp::mcp::cli_call;
use omp::mcp::tools::{Local, tool_defs};
use serde_json::{Value, json};
use std::path::PathBuf;

const EXAMPLE: &str = "life_mean_stress_corrections_rainflow";
const CHANNEL: &str = "Stress | out";

fn words(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

/// Runs the first case of the example once and stores it: the one input of every comparison below.
fn stored_run(tag: &str) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("omp_ops_rel_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("run.ompr");
    let l = Local::new();
    ok(&l, "load_example", json!({"name": EXAMPLE}));
    ok(&l, "run_study", json!({"cases": [0]}));
    ok(&l, "save_model", json!({"path": file.display().to_string(), "with_results": true}));
    (dir, file)
}

/// The value after `label:` in the first line of the fatigue text that starts with it.
fn value_of(text: &str, label: &str) -> f64 {
    let line = text.lines().find(|l| l.trim_start().starts_with(label)).unwrap_or_else(|| panic!("no '{label}' in {text}"));
    line.split(':').nth(1).unwrap().split_whitespace().next().unwrap().parse().unwrap()
}

#[test]
fn cli_report_holds_the_text_of_the_fatigue_tool_byte_for_byte() {
    let (dir, file) = stored_run("parity");
    let path = file.display().to_string();

    // the tool, on the same file
    let l = Local::new();
    ok(&l, "open_model", json!({"path": path}));
    let tool = ok(&l, "fatigue_analysis", json!({"channel": CHANNEL, "sf": 9.0e8, "b": -0.09, "method": "rainflow"}));

    // the command: JSON form carries the text of the tool as a string, text form after the monitor lines
    let o = cli_call::run_alias("reliability", &words(&[&path, "--channel", CHANNEL, "--sf", "9e8", "--b", "-0.09", "--method", "rainflow", "--json"]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    let rep: Value = serde_json::from_str(&o.stdout).expect("the JSON form is JSON");
    assert_eq!(rep["fatigue_analysis"].as_str(), Some(tool.as_str()), "the fatigue text differs from the tool");
    assert_eq!(rep["target"], json!(path));
    assert_eq!(rep["case"], 0);
    assert!(rep["disclaimer"].as_str().unwrap().contains("Professional Engineer (PE) sign-off"));

    let o = cli_call::run_alias("reliability", &words(&[&path, "--channel", CHANNEL, "--sf", "9e8", "--b", "-0.09", "--method", "rainflow"]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(o.stdout.starts_with(&format!("Reliability Summary: {path} (case 0, 1 life monitor(s), ")), "{}", o.stdout);
    assert!(o.stdout.contains(&format!("\n{tool}")), "the text form must hold the text of the tool:\n{}", o.stdout);
    assert!(o.stdout.trim_end().ends_with("independent physical testing and Professional Engineer (PE) sign-off."));

    // the monitor and the tool agree on the damage (the report prints 4 digits)
    let monitor = &rep["monitors"][0];
    assert_eq!(monitor["kind"], "ctl_life_fatigue");
    let d_monitor = monitor["metrics"].as_array().unwrap().iter().find(|m| m["name"] == "damage").unwrap()["value"].as_f64().unwrap();
    let d_tool = value_of(&tool, "damage:");
    assert!((d_monitor - d_tool).abs() <= 5e-4 * d_monitor, "damage: monitor {d_monitor:e}, tool {d_tool:e}");
    assert!((value_of(&tool, "cycles counted:") - 20.5).abs() < 1e-9, "{tool}");
    assert!((value_of(&tool, "max stress range:") - 4.0e8).abs() < 1.0, "{tool}");

    // without a fatigue option the report is only the monitors
    let o = cli_call::run_alias("reliability", &words(&[&path]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(!o.stdout.contains("fatigue of '"), "{}", o.stdout);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn out_file_gets_the_report_and_stdout_stays_empty() {
    let (dir, file) = stored_run("out");
    let path = file.display().to_string();
    let plain = cli_call::run_alias("reliability", &words(&[&path, "--channel", CHANNEL]));
    assert_eq!(plain.code, 0, "{}{}", plain.stdout, plain.stderr);
    let target = dir.join("sub").join("report.txt");
    let o = cli_call::run_alias("reliability", &words(&[&path, "--channel", CHANNEL, "-o", &target.display().to_string()]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(o.stdout.is_empty(), "{}", o.stdout);
    assert_eq!(std::fs::read_to_string(&target).unwrap(), plain.stdout);
    // the same operation by its name
    let c = cli_call::run_call(&words(&["reliability_report", &format!("target={path}"), &format!("channel={CHANNEL}")]));
    assert_eq!(c.code, 0, "{}{}", c.stdout, c.stderr);
    assert_eq!(c.stdout, plain.stdout);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn reliability_failures_use_the_documented_exit_codes() {
    let (dir, file) = stored_run("codes");
    let path = file.display().to_string();
    let run = |argv: &[&str]| cli_call::run_alias("reliability", &words(argv));

    let o = run(&["no_such_file.ompr"]);
    assert_eq!(o.code, 3, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("cannot load 'no_such_file.ompr'"), "{}", o.stderr);
    let o = run(&[&path, "--bogus"]);
    assert_eq!(o.code, 2, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("unknown option '--bogus'"), "{}", o.stderr);
    let o = run(&[&path, "--case", "x"]);
    assert_eq!(o.code, 2, "{}{}", o.stdout, o.stderr);
    let o = run(&[]);
    assert_eq!(o.code, 2, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("missing required argument 'target'"), "{}", o.stderr);
    // an example has no stored results, and the study is not run for a report
    let o = run(&[EXAMPLE]);
    assert_eq!(o.code, 1, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("no result case found"), "{}", o.stderr);
    // a case that is not stored
    let o = run(&[&path, "--case", "7"]);
    assert_eq!(o.code, 1, "{}{}", o.stdout, o.stderr);
    // a spec that is not JSON fails before the analysis
    let o = run(&[&path, "--spec", "{not json"]);
    assert_eq!(o.code, 1, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("invalid --spec JSON"), "{}", o.stderr);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn reliability_report_is_a_command_line_operation_and_not_an_mcp_tool() {
    assert!(tool_defs().iter().all(|d| d.name != "reliability_report"));
    let l = Local::new();
    let e = call(&l, "reliability_report", json!({"target": "x"})).unwrap_err();
    assert!(e.contains("command line only"), "{e}");
    let listing = cli_call::run_ops(&[]);
    assert!(listing.stdout.contains("reliability_report") && listing.stdout.contains("[omp-cli reliability]"), "{}", listing.stdout);
}

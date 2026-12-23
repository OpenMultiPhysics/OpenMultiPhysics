//! `omp-cli plc` and the MCP tools `plc_inspect_io` / `plc_validate_interlocks` are one analysis: the report of the
//! command line holds the text of the tools byte for byte, for the same model file. A model with validation errors still
//! prints its report, and the command exits with 4 (model invalid); a program source is compiled and counted.
//!
//! Reference: the interlock `run_cmd := estop_ok` follows the healthy input within the scan, so the first two steps of
//! the sequence meet their criterion and the deliberately wrong third step is outside it (as in the tool tests). The
//! report uses "meets criterion", never a pass / fail verdict, and carries the V&V / PE sign-off disclaimer.

use crate::common::mcp::{call, ok};
use omp::mcp::cli_call;
use omp::mcp::tools::{Local, tool_defs};
use serde_json::{Value, json};
use std::path::PathBuf;

const PROGRAM: &str = "safety_ok := estop_ok;\nIF estop_ok THEN\n run_cmd := TRUE;\nELSE\n run_cmd := FALSE;\nEND_IF;";

fn words(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

fn io_map(target: &str) -> String {
    let b = |tag: &str, dir: &str, default: f64, ch: &str| {
        json!({"tag": tag, "dir": dir, "data_type": "Bool", "unit": "-", "default_val": default, "description": "",
               "target_component": target, "target_channel": ch, "scale": 1.0, "offset": 0.0, "threshold": 0.5})
    };
    json!([b("estop_ok", "Di", 1.0, "healthy"), b("run_cmd", "Do", 0.0, "run")]).to_string()
}

fn steps() -> Value {
    json!([
        {"duration_s": 0.05, "inputs": {"estop_ok": 1}, "expect": {"safety_ok": 1, "run_cmd": 1}, "label": "running"},
        {"duration_s": 0.05, "inputs": {"estop_ok": 0}, "expect": {"safety_ok": 0, "run_cmd": 0}, "label": "tripped"},
        {"duration_s": 0.05, "inputs": {"estop_ok": 1}, "expect": {"run_cmd": 0}, "label": "wrong expectation"}
    ])
}

/// A model with one PLC whose tags are bound to `target` (an empty target leaves them standalone: a valid model; a
/// component that does not exist is a validation error), saved to `dir`.
fn model_file(dir: &std::path::Path, name: &str, target: &str) -> String {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "plc"}));
    ok(&l, "add_component", json!({"kind": "ctl_plc", "name": "PLC1", "params": {"scan_ms": 10}}));
    ok(&l, "plc_set_program", json!({"component": "PLC1", "program": PROGRAM, "io_map": io_map(target)}));
    let file = dir.join(name);
    ok(&l, "save_model", json!({"path": file.display().to_string()}));
    file.display().to_string()
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("omp_ops_plc_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn cli_report_holds_the_text_of_the_io_and_interlock_tools_byte_for_byte() {
    let dir = scratch("parity");
    let path = model_file(&dir, "ok.json", "");
    let steps_file = dir.join("steps.json");
    std::fs::write(&steps_file, steps().to_string()).unwrap();
    let steps_path = steps_file.display().to_string();

    // the tools, on the same file
    let l = Local::new();
    ok(&l, "open_model", json!({"path": path}));
    let io = ok(&l, "plc_inspect_io", json!({}));
    let il = ok(&l, "plc_validate_interlocks", json!({"component": "PLC1", "steps": steps()}));
    let rep: Value = serde_json::from_str(&il).unwrap();
    assert_eq!(rep["meets_all_criteria"], false, "the third step is a deliberately wrong expectation: {il}");

    // text form
    let o = cli_call::run_alias("plc", &words(&[&path, "--steps", &steps_path]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(o.stdout.starts_with(&format!("PLC check: {path} (0 error(s), ")), "{}", o.stdout);
    assert!(o.stdout.contains(&format!("I/O summary:\n{io}\n")), "the I/O text differs from plc_inspect_io:\n{}", o.stdout);
    assert!(o.stdout.contains(&format!("Interlock verification:\n{il}\n")), "the interlock text differs:\n{}", o.stdout);
    assert!(o.stdout.contains("Professional Engineer (PE) sign-off"), "{}", o.stdout);
    assert!(!o.stdout.contains("PASS") && !o.stdout.contains("FAIL"), "{}", o.stdout);

    // JSON form: the same values
    let j = cli_call::run_alias("plc", &words(&[&path, "--steps", &steps_path, "--json"]));
    assert_eq!(j.code, 0, "{}{}", j.stdout, j.stderr);
    let v: Value = serde_json::from_str(&j.stdout).unwrap();
    assert_eq!(v["io"], serde_json::from_str::<Value>(&io).unwrap());
    assert_eq!(v["interlocks"], rep);
    assert_eq!(v["validation_errors"], 0);

    // the tool of one PLC by name gives the same I/O
    let o = cli_call::run_alias("plc", &words(&[&path, "--component", "PLC1"]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    let io1 = ok(&l, "plc_inspect_io", json!({"component": "PLC1"}));
    assert!(o.stdout.contains(&format!("I/O summary:\n{io1}\n")), "{}", o.stdout);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_model_with_validation_errors_prints_its_report_and_exits_with_4() {
    let dir = scratch("invalid");
    let path = model_file(&dir, "bad.json", "Line");
    for extra in [vec![], vec!["--json"]] {
        let mut argv = vec![path.as_str()];
        argv.extend(extra.iter().copied());
        let o = cli_call::run_alias("plc", &words(&argv));
        assert_eq!(o.code, 4, "{}{}", o.stdout, o.stderr);
        assert!(o.stdout.contains("target component 'Line' not found"), "{}", o.stdout);
        assert!(o.stderr.contains("reported a failed check"), "{}", o.stderr);
    }
    // --out writes the report and the exit code stays 4
    let report = dir.join("r").join("report.txt");
    let o = cli_call::run_alias("plc", &words(&[&path, "--out", &report.display().to_string()]));
    assert_eq!(o.code, 4, "{}{}", o.stdout, o.stderr);
    assert!(o.stdout.is_empty(), "{}", o.stdout);
    assert!(std::fs::read_to_string(&report).unwrap().contains("[error] PLC tag"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn program_source_is_compiled_and_counted() {
    let dir = scratch("program");
    let src = dir.join("blink.st");
    std::fs::write(&src, format!("{PROGRAM}\n")).unwrap();
    let path = src.display().to_string();
    let o = cli_call::run_alias("plc", &words(&[&path]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(o.stdout.starts_with(&format!("PLC compile check: {path} (Structured Text (ST))\n  program: Main\n  vars: 0, fbs: 0, stmts: 2")), "{}", o.stdout);
    assert!(o.stdout.contains("status: meets criterion"), "{}", o.stdout);
    let j = cli_call::run_alias("plc", &words(&[&path, "--json"]));
    let v: Value = serde_json::from_str(&j.stdout).unwrap();
    assert_eq!((v["lang"].as_str(), v["stmt_count"].as_u64(), v["status"].as_str()), (Some("Structured Text (ST)"), Some(2), Some("meets criterion")));
    // a source that does not compile is a failed command, not a usage error
    std::fs::write(&src, "IF THEN ;;\n").unwrap();
    let o = cli_call::run_alias("plc", &words(&[&path]));
    assert_eq!(o.code, 1, "{}{}", o.stdout, o.stderr);
    // a language the tool does not know
    let o = cli_call::run_alias("plc", &words(&[&path, "--lang", "xx"]));
    assert_eq!(o.code, 1, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("unknown --lang 'xx'"), "{}", o.stderr);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn plc_failures_use_the_documented_exit_codes() {
    let dir = scratch("codes");
    let run = |argv: &[&str]| cli_call::run_alias("plc", &words(argv));
    let o = run(&["no_such_program.st"]);
    assert_eq!(o.code, 3, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("cannot read 'no_such_program.st'"), "{}", o.stderr);
    let o = run(&["no_such_model.json"]);
    assert_eq!(o.code, 3, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("cannot load 'no_such_model.json'"), "{}", o.stderr);
    let path = model_file(&dir, "m.json", "");
    let o = run(&[&path, "--steps", "no_steps.json"]);
    assert_eq!(o.code, 3, "{}{}", o.stdout, o.stderr);
    let o = run(&[&path, "--bogus"]);
    assert_eq!(o.code, 2, "{}{}", o.stdout, o.stderr);
    let o = run(&[]);
    assert_eq!(o.code, 2, "{}{}", o.stdout, o.stderr);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn plc_check_is_a_command_line_operation_and_not_an_mcp_tool() {
    assert!(tool_defs().iter().all(|d| d.name != "plc_check"));
    let l = Local::new();
    let e = call(&l, "plc_check", json!({"target": "x.st"})).unwrap_err();
    assert!(e.contains("command line only"), "{e}");
    let listing = cli_call::run_ops(&[]);
    assert!(listing.stdout.contains("plc_check") && listing.stdout.contains("[omp-cli plc]"), "{}", listing.stdout);
}

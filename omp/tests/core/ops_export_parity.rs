//! `omp-cli export` and the MCP tool `export_results` are one operation: the same arguments give the same file and the
//! same reply text. The study is run once and stored with its results; the command line exports from that file
//! (`--no-run`) and the MCP path opens the same file, because two runs of one model differ in the solver's wall-time
//! channels. The files are compared byte for byte (CSV without the comment header, which carries a time stamp;
//! SPICE) or by content (the model JSON).
//!
//! Exit codes of the command line are checked as well: 0 done, 1 failed, 2 usage, 3 not found / I/O.
//!
//! Model: the RC step example (`el_rc_step`, 5 V step into R = 1 kOhm and C = 1 uF).

use crate::common::mcp::ok;
use omp::mcp::cli_call;
use omp::mcp::tools::Local;
use serde_json::json;
use std::path::PathBuf;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("omp_ops_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn words(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

fn mcp_session() -> Local {
    let l = Local::new();
    ok(&l, "load_example", json!({"name": "el_rc_step"}));
    l
}

#[test]
fn cli_export_and_the_mcp_tool_write_the_same_files_and_say_the_same_thing() {
    let dir = scratch("parity");
    // one run, stored with its results; both paths read this file
    let stored = dir.join("run.ompr").display().to_string();
    let first = mcp_session();
    ok(&first, "run_study", json!({}));
    ok(&first, "save_model", json!({"path": stored, "with_results": true}));
    let l = Local::new();
    ok(&l, "open_model", json!({"path": stored}));
    for (fmt, file) in [("csv", "a.csv"), ("spice", "a.cir")] {
        let (cli_out, mcp_out) = (dir.join(format!("cli_{file}")), dir.join(format!("mcp_{file}")));
        let (c, m) = (cli_out.display().to_string(), mcp_out.display().to_string());
        let mut argv = words(&[&stored, &c, "--format", fmt, "--no-run"]);
        let mut args = json!({"path": m, "format": fmt});
        if fmt == "csv" {
            argv.push("--no-comments".into());
            args["no_comments"] = json!(true);
        }
        let o = cli_call::run_alias("export", &argv);
        assert_eq!(o.code, 0, "{fmt}: {}{}", o.stdout, o.stderr);
        let text = ok(&l, "export_results", args);
        assert_eq!(
            o.stdout.trim().replace(&c, "<out>"),
            text.trim().replace(&m, "<out>"),
            "{fmt}: the reply text differs"
        );
        let (a, b) = (std::fs::read(&cli_out).unwrap(), std::fs::read(&mcp_out).unwrap());
        assert!(!a.is_empty(), "{fmt}: empty file");
        assert_eq!(a, b, "{fmt}: the files differ");
    }

    // the model itself: same name and components, and the file is a model the other commands read back
    let out = dir.join("model.json");
    let o = cli_call::run_alias("export", &words(&["el_rc_step", &out.display().to_string()]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    let m: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(m["name"], "RC step response");
    assert_eq!(m["components"].as_array().unwrap().len(), 4);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn export_fmu_alias_writes_the_same_fmu_description_as_the_mcp_tool() {
    let dir = scratch("fmu");
    let l = mcp_session();
    let (cli_out, mcp_out) = (dir.join("cli.fmu"), dir.join("mcp.fmu"));
    let o = cli_call::run_alias("export-fmu", &words(&["el_rc_step", &cli_out.display().to_string(), "--fmi", "2", "--id", "rc"]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    let text = ok(&l, "export_fmu", json!({"path": mcp_out.display().to_string(), "version": 2, "model_identifier": "rc"}));
    let head = |t: &str, p: &PathBuf| t.lines().next().unwrap().replace(&p.display().to_string(), "<out>");
    assert_eq!(head(&o.stdout, &cli_out), head(&text, &mcp_out));
    assert!(cli_out.is_file() && mcp_out.is_file());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn export_failures_use_the_documented_exit_codes() {
    let dir = scratch("codes");
    let out = dir.join("o.csv").display().to_string();
    let run = |argv: &[&str]| cli_call::run_alias("export", &words(argv));

    // a model that is not there: not found (3), and the message names it
    let o = run(&["nofile.json", &out, "--format", "csv"]);
    assert_eq!(o.code, 3, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("cannot load") && o.stderr.contains("nofile.json"), "{}", o.stderr);

    // an option that does not exist: usage (2)
    let o = run(&["el_rc_step", &out, "--bogus"]);
    assert_eq!(o.code, 2, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("unknown option '--bogus'"), "{}", o.stderr);
    // the destination is missing: usage (2), named by the schema
    let o = run(&["el_rc_step"]);
    assert_eq!(o.code, 2, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("missing required argument 'path'"), "{}", o.stderr);

    // no stored results and no permission to run: failed (1) with the way out
    let o = run(&["el_rc_step", &out, "--format", "csv", "--no-run"]);
    assert_eq!(o.code, 1, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("no stored results") && o.stderr.contains("--no-run"), "{}", o.stderr);
    // an unknown format fails before any run starts
    let o = run(&["el_rc_step", &out, "--format", "bogus"]);
    assert_eq!(o.code, 1, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("unknown export format 'bogus'") && o.stderr.contains("json"), "{}", o.stderr);
    // the destination folder does not exist: not found (3)
    let o = run(&["el_rc_step", &dir.join("no_dir").join("o.csv").display().to_string(), "--format", "spice"]);
    assert_eq!(o.code, 3, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("does not exist"), "{}", o.stderr);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn call_edits_a_model_file_only_with_save_and_batches_operations_on_one_load() {
    let dir = scratch("call");
    let model = dir.join("m.json").display().to_string();
    let o = cli_call::run_alias("export", &words(&["el_rc_step", &model]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    let before = std::fs::read(&model).unwrap();

    // reading: the model is not touched; an edit without --save says so and leaves the file alone
    let o = cli_call::run_call(&words(&["model_summary", "--model", &model]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(o.stdout.contains("RC step response"), "{}", o.stdout);
    let o = cli_call::run_call(&words(&["set_study", "kind=static", "--model", &model]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(o.stdout.contains("not saved (pass --save)"), "{}", o.stdout);
    assert_eq!(std::fs::read(&model).unwrap(), before, "an edit without --save must not write the file");

    // --save writes the model back
    let o = cli_call::run_call(&words(&["set_study", "kind=static", "--model", &model, "--save"]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(o.stdout.contains("saved"), "{}", o.stdout);
    assert_ne!(std::fs::read(&model).unwrap(), before, "--save must change the file");

    // a batch: two operations on one load, one write
    let ops = dir.join("ops.jsonl");
    std::fs::write(
        &ops,
        "{\"op\": \"set_study\", \"args\": {\"kind\": \"transient\"}}\n# a comment\n{\"op\": \"model_summary\"}\n",
    )
    .unwrap();
    let o = cli_call::run_call(&words(&["--batch", &ops.display().to_string(), "--model", &model, "--save"]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(o.stdout.contains("== set_study") && o.stdout.contains("== model_summary"), "{}", o.stdout);
    assert!(o.stdout.contains("saved"), "{}", o.stdout);
    // a failing step stops the batch with its own exit code
    std::fs::write(&ops, "{\"op\": \"nope_not_an_operation\"}\n").unwrap();
    let o = cli_call::run_call(&words(&["--batch", &ops.display().to_string(), "--model", &model]));
    assert_eq!(o.code, 2, "{}{}", o.stdout, o.stderr);
    let _ = std::fs::remove_dir_all(&dir);
}

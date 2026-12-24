//! The operation table: the invariants of the registry, command-line argument parsing against the schemas (the same
//! arguments an MCP client sends), the classification of errors into exit codes, and the envelope keys.
//!
//! The registry is the one definition of every operation; the MCP tool list, `omp-cli call` and the named subcommands
//! (`export`, `export-fmu`) are generated from it. These tests pin what a script or an agent depends on: an alias must
//! not point at an argument that does not exist, the words of the command line must become the JSON of the MCP call,
//! and every failure has one documented exit code.

use crate::common::mcp::{call, ok};
use omp::mcp::cli_call;
use omp::mcp::tools::{Local, registry, tool_defs};
use omp_core::ops::cli::{CallOptions, help_text, ops_listing, parse_args};
use omp_core::ops::{ErrKind, OpError};
use serde_json::json;

fn words(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

#[test]
fn registry_and_tool_list_are_the_same_table_and_aliases_point_at_real_arguments() {
    let reg = registry();
    // the MCP tools come first; the operations of the command line only follow and are not tools
    assert_eq!(reg.mcp_defs().len(), tool_defs().len());
    assert!(reg.defs().len() > tool_defs().len(), "the command-line-only operations are registered");
    for (i, d) in reg.defs().iter().enumerate() {
        assert_eq!(reg.meta(i).cli_only, i >= reg.callable_defs().len(), "{} is in the wrong part of the table", d.name);
        assert_eq!(reg.meta(i).unlisted, (tool_defs().len()..reg.callable_defs().len()).contains(&i), "{}: unlisted", d.name);
    }
    let mut seen = std::collections::BTreeSet::new();
    for d in reg.defs() {
        assert!(seen.insert(d.name), "duplicate operation {}", d.name);
    }
    let aliases = reg.aliases();
    assert!(aliases.iter().any(|(a, _)| a.command == "export"), "the export alias is registered");
    assert!(aliases.iter().any(|(a, _)| a.command == "export-fmu"), "the export-fmu alias is registered");
    let mut commands = std::collections::BTreeSet::new();
    for (alias, idx) in &aliases {
        assert!(commands.insert(alias.command), "duplicate command alias {}", alias.command);
        assert!(reg.index(alias.command).is_none(), "alias {} shadows an operation name", alias.command);
        let def = &reg.defs()[*idx];
        let props = def.schema["properties"].as_object().expect("properties");
        let reachable = |target: &str| props.contains_key(target) || ["model", "results", "out"].contains(&target);
        for (flag, target) in alias.flag_map {
            assert!(flag.starts_with('-'), "{}: flag '{flag}' must start with '-'", alias.command);
            assert!(reachable(*target), "{}: flag {flag} maps to unknown argument '{target}'", alias.command);
        }
        for p in alias.positionals {
            assert!(reachable(*p), "{}: positional '{p}' is not an argument of {}", alias.command, def.name);
        }
        for (k, _) in alias.fixed {
            assert!(props.contains_key(*k), "{}: fixed argument '{k}' is not an argument of {}", alias.command, def.name);
        }
        // every required argument can be given from the command line
        for r in def.schema["required"].as_array().into_iter().flatten().filter_map(|r| r.as_str()) {
            let by_pos = alias.positionals.contains(&r);
            let by_flag = alias.flag_map.iter().any(|(_, t)| *t == r);
            let by_name = props.contains_key(r); // `--<name>` always works
            assert!(by_pos || by_flag || by_name, "{}: required argument '{r}' cannot be given", alias.command);
        }
    }
    // the listing has one line per operation
    assert_eq!(ops_listing(reg).lines().count(), reg.defs().len());
}

#[test]
fn export_command_words_become_the_arguments_of_the_mcp_call() {
    let reg = registry();
    let (idx, alias) = reg.alias("export").expect("export alias");
    let def = &reg.defs()[idx];
    let mut opts = CallOptions::default();
    let argv = words(&[
        "in.json", "out.vtu", "--format", "vtu", "--case", "2", "--all-frames", "--ts-format", "MA", "--channels",
        "a,b", "--no-comments", "--z0=75", "--port2", "p2", "-i", "other.json",
    ]);
    let a = parse_args(def, &argv, Some(alias), &mut opts).expect("parse");
    assert_eq!(
        a,
        json!({"path": "out.vtu", "format": "vtu", "case": 2, "all_frames": true, "ts_format": "MA",
               "channels": ["a", "b"], "no_comments": true, "z0": 75, "port2_probe": "p2"})
    );
    // the model is a command-line concern, not an argument of the operation; a later -i wins
    assert_eq!(opts.model.as_deref(), Some("other.json"));

    // the same call is valid for the registry (names, types)
    reg.prepare("export_results", &a).expect("the parsed arguments pass the schema");

    // unknown options say what exists
    let e = parse_args(def, &words(&["a", "b", "--bogus"]), Some(alias), &mut CallOptions::default()).unwrap_err();
    assert_eq!(e.kind, ErrKind::Usage);
    assert!(e.message.contains("unknown option '--bogus'") && e.message.contains("ts_format"), "{}", e.message);
    // a third positional word is refused
    let e = parse_args(def, &words(&["a", "b", "c"]), Some(alias), &mut CallOptions::default()).unwrap_err();
    assert!(e.message.contains("unexpected argument 'c'"), "{}", e.message);
}

#[test]
fn call_syntax_key_value_json_and_flags() {
    let reg = registry();
    let def = reg.def("run_study").expect("run_study");
    let mut opts = CallOptions::default();
    let a = parse_args(
        def,
        &words(&["cases:=[0,1]", "timeout_s=30", "query=C1", "--model", "m.json", "--save", "--no-run"]),
        None,
        &mut opts,
    )
    .expect("parse");
    assert_eq!(a, json!({"cases": [0, 1], "timeout_s": 30, "query": "C1"}));
    assert_eq!(opts.model.as_deref(), Some("m.json"));
    assert_eq!(opts.save, Some(None));
    assert!(opts.no_run);

    let a = parse_args(def, &words(&["--json", "{\"cases\":[3],\"max_channels\":5}", "query=V"]), None, &mut CallOptions::default())
        .expect("parse");
    assert_eq!(a, json!({"cases": [3], "max_channels": 5, "query": "V"}));

    // a word that is not key=value is refused with the way to give arguments
    let e = parse_args(def, &words(&["plain"]), None, &mut CallOptions::default()).unwrap_err();
    assert!(e.message.contains("key=value"), "{}", e.message);
    // an argument the operation does not have is named with the ones it has
    let e = parse_args(def, &words(&["--nope", "1"]), None, &mut CallOptions::default()).unwrap_err();
    assert!(e.message.contains("timeout_s"), "{}", e.message);

    // generated help: usage, one line per argument, the exit codes
    let h = help_text(reg.def("export_results").unwrap(), reg.alias("export").map(|(_, a)| a));
    assert!(h.contains("usage: omp-cli export <model> <path>"), "{h}");
    assert!(h.contains("--ts-format <string>") && h.contains("(required)") && h.contains("exit codes:"), "{h}");
}

#[test]
fn errors_map_to_one_exit_code_each() {
    let cases = [
        ("cancelled", ErrKind::Cancelled, 130),
        ("cannot run: 2 model error(s):\n  x", ErrKind::ModelInvalid, 4),
        ("folder /x does not exist", ErrKind::NotFound, 3),
        ("the omp-fmu shared library was not found (cargo build --release -p omp-fmu, or set OMP_FMU_LIB)", ErrKind::NotFound, 3),
        ("cannot write /x/y: Permission denied (os error 13)", ErrKind::Io, 3),
        ("no results for case 3; available cases: 0", ErrKind::Failed, 1),
    ];
    for (msg, kind, code) in cases {
        let e = OpError::classify(msg.to_string());
        assert_eq!(e.kind, kind, "{msg}");
        assert_eq!(e.kind.exit_code(), code, "{msg}");
    }
    assert_eq!(ErrKind::Usage.exit_code(), 2);
    assert_eq!(ErrKind::TimedOut.exit_code(), 124);
}

#[test]
fn envelope_keys_are_taken_out_before_the_schema_check() {
    let l = Local::new();
    // `background: false` is the default and is accepted
    ok(&l, "model_summary", json!({"background": false}));
    // a session that is not open is named as such (not "unknown argument"), and the answer says what is open
    let e = call(&l, "model_summary", json!({"session": "s_abc"})).unwrap_err();
    assert!(e.contains("unknown session 's_abc'") && e.contains("no session is open"), "{e}");
    // a quick operation cannot be a background job, and the answer names the ones that can
    let e = call(&l, "model_summary", json!({"background": true})).unwrap_err();
    assert!(e.contains("cannot run in the background") && e.contains("run_study"), "{e}");
    // other unknown arguments still fail with the list of arguments
    let e = call(&l, "model_summary", json!({"nope": 1})).unwrap_err();
    assert!(e.contains("unknown argument 'nope'"), "{e}");
}

#[test]
fn call_and_ops_commands_report_usage_errors_with_code_2() {
    let o = cli_call::run_call(&words(&["no_such_operation"]));
    assert_eq!(o.code, 2, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("unknown operation 'no_such_operation'"), "{}", o.stderr);
    let o = cli_call::run_call(&words(&["model_summary", "oops"]));
    assert_eq!(o.code, 2, "{}", o.stderr);
    let o = cli_call::run_ops(&words(&["--json"]));
    assert_eq!(o.code, 0);
    let list: serde_json::Value = serde_json::from_str(&o.stdout).expect("ops --json is JSON");
    assert_eq!(list.as_array().unwrap().len(), registry().defs().len());
    let o = cli_call::run_ops(&words(&["--emit", "pyi"]));
    assert!(o.stdout.contains("def export_results(self, *, path: str,"), "{}", o.stdout);
    // an operation without arguments has no bare `*`, which Python rejects before `**`
    assert!(!o.stdout.contains("*, **extra"), "{}", o.stdout);
}

//! The PLC tools (`plc_set_program`, `plc_inspect_io`, `plc_validate_interlocks`) through the tool layer.
//!
//! Reference: an IEC 61131-3 controller evaluates its program once per scan period T. A stimulus step of duration d is
//! therefore executed as ceil(d / T) scans, and the simulated time is the number of scans times T. The test program is the
//! interlock `run_cmd := estop_ok` (with `safety_ok := estop_ok`): the output follows the healthy input within the same
//! scan, so after a step with the input low the command is 0 and after a step with the input high it is 1. A deliberately
//! wrong expectation must be reported as outside the criterion (and the report as a whole), and a timed stuck-low fault on
//! the input must keep the command at 0 although the stimulus says healthy. The report carries the V&V / PE sign-off
//! disclaimer and uses "meets criterion", not a pass / fail verdict.

use omp::mcp::tools::{Local, call_tool};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

fn call(l: &Local, tool: &str, args: Value) -> Result<String, String> {
    call_tool(l, tool, &args, &Arc::new(AtomicBool::new(false)))
}

fn ok(l: &Local, tool: &str, args: Value) -> String {
    call(l, tool, args.clone()).unwrap_or_else(|e| panic!("{tool} {args}: {e}"))
}

fn json_of(l: &Local, tool: &str, args: Value) -> Value {
    let t = ok(l, tool, args);
    serde_json::from_str(&t).unwrap_or_else(|e| panic!("{tool}: not JSON ({e}): {t}"))
}

const PROGRAM: &str = "safety_ok := estop_ok;\nIF estop_ok THEN\n run_cmd := TRUE;\nELSE\n run_cmd := FALSE;\nEND_IF;";

fn io_map() -> String {
    let b = |tag: &str, dir: &str, default: f64, ch: &str| {
        json!({"tag": tag, "dir": dir, "data_type": "Bool", "unit": "-", "default_val": default, "description": "",
               "target_component": "Line", "target_channel": ch, "scale": 1.0, "offset": 0.0, "threshold": 0.5})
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

fn plc() -> Local {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "plc"}));
    ok(&l, "add_component", json!({"kind": "ctl_plc", "name": "PLC1", "params": {"scan_ms": 10}}));
    l
}

#[test]
fn program_and_io_map_are_compiled_and_listed() {
    let l = plc();
    // the default program has no bindings; the tool lists the PLC with its language and scan period
    let r = json_of(&l, "plc_inspect_io", json!({}));
    assert_eq!(r["plcs"][0]["component"], "PLC1");
    assert_eq!(r["plcs"][0]["lang"], "Structured Text (ST)");
    assert_eq!(r["plcs"][0]["scan_ms"], 10.0);
    assert_eq!(r["plcs"][0]["bindings"].as_array().unwrap().len(), 0);

    let c = json_of(&l, "plc_set_program", json!({"component": "PLC1", "program": PROGRAM, "io_map": io_map()}));
    assert_eq!((c["compiled"].as_bool(), c["lang"].as_str()), (Some(true), Some("Structured Text (ST)")));
    let r = json_of(&l, "plc_inspect_io", json!({"component": "PLC1"}));
    let b = r["plcs"][0]["bindings"].as_array().unwrap();
    assert_eq!(b.len(), 2);
    assert_eq!((b[0]["tag"].as_str(), b[0]["dir"].as_str()), (Some("estop_ok"), Some("DI")));
    assert_eq!((b[1]["tag"].as_str(), b[1]["dir"].as_str()), (Some("run_cmd"), Some("DO")));
    assert_eq!(b[1]["target_component"], "Line");

    // a language by a part of its name; Ladder rungs are counted
    let c = json_of(
        &l,
        "plc_set_program",
        json!({"component": "PLC1", "lang": "Ladder", "program": "RUNG [estop_ok] -> (run_cmd)"}),
    );
    assert_eq!((c["lang"].as_str(), c["rung_count"].as_u64()), (Some("Ladder Logic (LD)"), Some(1)));

    // timed faults are stored and listed
    ok(
        &l,
        "plc_set_program",
        json!({"component": "PLC1", "faults": r#"[{"tag": "estop_ok", "mode": "stuck_low", "t_start": 0.0, "t_end": 1.0}]"#}),
    );
    let r = json_of(&l, "plc_inspect_io", json!({"component": "PLC1"}));
    assert_eq!(r["plcs"][0]["faults"][0]["mode"], "stuck_low");
    assert_eq!(r["plcs"][0]["faults"][0]["tag"], "estop_ok");

    // bad arguments
    let e = call(&l, "plc_inspect_io", json!({"component": "Nope"})).unwrap_err();
    assert!(e.contains("no ctl_plc component named 'Nope'"), "{e}");
    let e = call(&l, "plc_set_program", json!({"component": "PLC9", "program": PROGRAM})).unwrap_err();
    assert!(e.contains("no ctl_plc component named 'PLC9'"), "{e}");
    let e = call(&l, "plc_set_program", json!({"component": "PLC1", "lang": "Fortran"})).unwrap_err();
    assert!(
        e.contains("unknown PLC lang 'Fortran'")
            && e.contains("Structured Text (ST)")
            && e.contains("Ladder Logic (LD)"),
        "{e}"
    );
    let e = call(
        &l,
        "plc_set_program",
        json!({"component": "PLC1", "lang": "Structured Text (ST)", "program": "IF THEN :="}),
    )
    .unwrap_err();
    assert!(e.contains("ST syntax error at 1:9") && e.contains("THEN"), "{e}");
    let e = call(
        &l,
        "plc_set_program",
        json!({"component": "PLC1", "lang": "Structured Text (ST)", "program": PROGRAM, "io_map": "{bad"}),
    )
    .unwrap_err();
    assert!(e.contains("invalid io_map JSON"), "{e}");
    let e = call(&l, "plc_set_program", json!({"component": "PLC1", "faults": r#"[{"tag": 1}]"#})).unwrap_err();
    assert!(e.contains("invalid faults JSON"), "{e}");
}

#[test]
fn interlock_sequence_counts_scans_and_flags_a_wrong_expectation() {
    let l = plc();
    ok(
        &l,
        "plc_set_program",
        json!({"component": "PLC1", "lang": "Structured Text (ST)", "program": PROGRAM, "io_map": io_map()}),
    );

    // 3 steps of 50 ms at a 10 ms scan: 5 scans each
    let r = json_of(&l, "plc_validate_interlocks", json!({"component": "PLC1", "steps": steps()}));
    assert_eq!(r["total_scans"], 15);
    assert!((r["simulated_s"].as_f64().unwrap() - 0.15).abs() < 1e-9, "{r}");
    let checks = r["checks"].as_array().unwrap();
    assert_eq!(checks.len(), 5);
    let find = |label: &str, tag: &str| {
        checks
            .iter()
            .find(|c| c["label"] == label && c["tag"] == tag)
            .unwrap_or_else(|| panic!("no check {label}/{tag}: {r}"))
    };
    // healthy input: run command and safety flag high; tripped: both low
    for (label, tag, val) in [
        ("running", "run_cmd", 1.0),
        ("running", "safety_ok", 1.0),
        ("tripped", "run_cmd", 0.0),
        ("tripped", "safety_ok", 0.0),
    ] {
        let c = find(label, tag);
        assert_eq!(c["actual"].as_f64().unwrap(), val, "{label}/{tag}: {c}");
        assert_eq!(c["meets_criterion"], true, "{label}/{tag}: {c}");
    }
    // the wrong expectation (command 0 after the input is healthy again) is reported with the actual value
    let w = find("wrong expectation", "run_cmd");
    assert_eq!((w["expected"].as_f64(), w["actual"].as_f64()), (Some(0.0), Some(1.0)), "{w}");
    assert_eq!(w["meets_criterion"], false);
    assert_eq!(r["meets_all_criteria"], false);
    assert_eq!(r["final_safety_ok"], true);
    // neutral V&V wording with the sign-off disclaimer, no pass / fail verdict
    let d = r["disclaimer"].as_str().unwrap();
    assert!(d.contains("not a regulatory certification") && d.contains("Professional Engineer (PE) sign-off"), "{d}");
    assert!(!r.to_string().contains("PASS") && !r.to_string().contains("FAIL"), "{r}");

    // scans are whole periods: at 20 ms a 50 ms step takes ceil(2.5) = 3 scans, 9 scans = 0.18 s in all
    ok(&l, "set_params", json!({"component": "PLC1", "params": {"scan_ms": 20}}));
    let r = json_of(&l, "plc_validate_interlocks", json!({"component": "PLC1", "steps": steps()}));
    assert_eq!(r["total_scans"], 9);
    assert!((r["simulated_s"].as_f64().unwrap() - 0.18).abs() < 1e-9, "{r}");
    ok(&l, "set_params", json!({"component": "PLC1", "params": {"scan_ms": 10}}));

    // a stuck-low fault on the input beats the stimulus: the command stays 0 and the check is outside the criterion
    let sweep =
        json!([{"duration_s": 0.1, "inputs": {"estop_ok": 1}, "expect": {"run_cmd": 1}, "label": "healthy stimulus"}]);
    let f = json_of(
        &l,
        "plc_validate_interlocks",
        json!({"component": "PLC1", "steps": sweep, "faults": [{"tag": "estop_ok", "mode": "stuck_low", "t_start": 0.0, "t_end": 1.0}]}),
    );
    assert_eq!(f["checks"][0]["actual"].as_f64(), Some(0.0), "{f}");
    assert_eq!(f["checks"][0]["meets_criterion"], false);
    assert_eq!(f["final_safety_ok"], false);
    // without the fault the same sweep meets the criterion
    let g = json_of(&l, "plc_validate_interlocks", json!({"component": "PLC1", "steps": sweep}));
    assert_eq!(g["meets_all_criteria"], true);

    // no steps: nothing is simulated
    let z = json_of(&l, "plc_validate_interlocks", json!({"component": "PLC1", "steps": []}));
    assert_eq!((z["total_scans"].as_u64(), z["checks"].as_array().map(Vec::len)), (Some(0), Some(0)));

    // bad arguments
    let e = call(&l, "plc_validate_interlocks", json!({"component": "PLC1", "steps": [{"inputs": {}}]})).unwrap_err();
    assert!(e.contains("invalid steps array") && e.contains("duration_s"), "{e}");
    let e = call(&l, "plc_validate_interlocks", json!({"component": "Nope", "steps": []})).unwrap_err();
    assert!(e.contains("no ctl_plc component named 'Nope'"), "{e}");
    let e = call(&l, "plc_validate_interlocks", json!({"component": "PLC1"})).unwrap_err();
    assert!(e.contains("missing required argument 'steps'"), "{e}");
}

#[test]
fn failed_set_program_leaves_prior_program_and_interlocks_intact() {
    // 1. Fresh PLC (default program): a syntax error must not persist the broken program.
    let l = plc();
    let e = call(
        &l,
        "plc_set_program",
        json!({"component": "PLC1", "lang": "Structured Text (ST)", "program": "IF THEN :="}),
    )
    .unwrap_err();
    assert!(e.contains("ST syntax error"), "{e}");
    let rep = json_of(
        &l,
        "plc_validate_interlocks",
        json!({"component": "PLC1", "steps": [{"duration_s": 0.02, "inputs": {}, "expect": {"safety_ok": 1}, "label": "default_ok"}]}),
    );
    assert_eq!(rep["meets_all_criteria"], true, "{rep}");

    // 2. Install a valid ST program + I/O map, then attempt broken updates (syntax error, wrong lang + syntax, bad io_map).
    ok(
        &l,
        "plc_set_program",
        json!({"component": "PLC1", "lang": "Structured Text (ST)", "program": PROGRAM, "io_map": io_map()}),
    );
    let e = call(
        &l,
        "plc_set_program",
        json!({"component": "PLC1", "lang": "Ladder Logic (LD)", "program": "NOT_A_VALID_RUNG"}),
    )
    .unwrap_err();
    assert!(e.contains("Ladder line 1") && e.contains("missing '->'"), "{e}");
    let e = call(
        &l,
        "plc_set_program",
        json!({"component": "PLC1", "lang": "Structured Text (ST)", "program": "IF THEN :=", "io_map": "[]"}),
    )
    .unwrap_err();
    assert!(e.contains("ST syntax error"), "{e}");
    let e = call(&l, "plc_set_program", json!({"component": "PLC1", "lang": "Ladder Logic (LD)", "program": "RUNG [estop_ok] -> (run_cmd)", "io_map": "{bad"})).unwrap_err();
    assert!(e.contains("invalid io_map JSON"), "{e}");

    // Prior language, I/O bindings, and compiled ST behavior remain intact.
    let info = json_of(&l, "plc_inspect_io", json!({"component": "PLC1"}));
    assert_eq!(info["plcs"][0]["lang"], "Structured Text (ST)");
    assert_eq!(info["plcs"][0]["bindings"].as_array().unwrap().len(), 2);
    let check_steps = json!([
        {"duration_s": 0.02, "inputs": {"estop_ok": 1}, "expect": {"safety_ok": 1, "run_cmd": 1}, "label": "high"},
        {"duration_s": 0.02, "inputs": {"estop_ok": 0}, "expect": {"safety_ok": 0, "run_cmd": 0}, "label": "low"}
    ]);
    let rep = json_of(&l, "plc_validate_interlocks", json!({"component": "PLC1", "steps": check_steps}));
    assert_eq!(rep["meets_all_criteria"], true, "{rep}");
}

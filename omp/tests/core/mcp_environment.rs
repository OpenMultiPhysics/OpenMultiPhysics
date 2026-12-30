//! `environment`: the machine and build report through the tool layer, `omp_call` (compact and full mode) and the
//! command line. It answers from the capabilities report of the library (the data `omp-cli info --json` prints), never
//! starts a helper process by default, and is callable by name but not on the tool list.

use crate::common::mcp::{call, ok};
use omp::capabilities::{SUMMARY_SECTIONS, probe_cached};
use omp::mcp::cli_call;
use omp::mcp::server::{AccessBackend, Backend, serve, serve_with_compact};
use omp::mcp::tools::{Local, registry, tool_defs};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::io::{Cursor, Write};
use std::sync::{Arc, Mutex};

#[derive(Clone, Default)]
struct Sink(Arc<Mutex<Vec<u8>>>);

impl Write for Sink {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn exchange(lines: &[Value], compact: bool) -> Vec<Value> {
    let backend: Arc<dyn Backend> = Arc::new(AccessBackend(Local::new()));
    let sink = Sink::default();
    let input = lines.iter().map(Value::to_string).collect::<Vec<_>>().join("\n") + "\n";
    if compact {
        serve_with_compact(backend, Cursor::new(input.into_bytes()), sink.clone(), true).unwrap();
    } else {
        serve(backend, Cursor::new(input.into_bytes()), sink.clone()).unwrap();
    }
    let out = String::from_utf8(sink.0.lock().unwrap().clone()).unwrap();
    out.lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

fn request(id: i64, method: &str, params: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
}

fn text_of(out: &[Value], id: i64) -> String {
    let r = out.iter().find(|m| m["id"] == json!(id)).unwrap_or_else(|| panic!("no reply {id}: {out:?}"));
    r["result"]["content"][0]["text"].as_str().unwrap_or_else(|| panic!("no text: {r}")).to_string()
}

#[test]
fn default_answer_is_a_short_text_summary() {
    let l = Local::new();
    let t = ok(&l, "environment", json!({}));
    for key in ["platform:", "compute devices:", "cfd:", "chemistry: Cantera", "render:", "helpers:", "versions:", "missing"] {
        assert!(t.contains(key), "no '{key}' in:\n{t}");
    }
    // it is a summary, not the report
    assert!(t.lines().count() < 40 && t.len() < 6000, "{} lines, {} bytes:\n{t}", t.lines().count(), t.len());
    // no helper process is started by default: the devices of the CFD helper are not listed
    assert!(t.contains("helper devices not listed") || t.contains("helper devices:"), "{t}");
    // one part only
    let g = ok(&l, "environment", json!({"section": "chemistry"}));
    assert!(g.starts_with("chemistry: Cantera") && g.lines().count() == 1, "{g}");
    for s in SUMMARY_SECTIONS {
        assert!(!ok(&l, "environment", json!({"section": s})).trim().is_empty(), "section {s}");
    }
}

#[test]
fn json_is_the_capabilities_report() {
    let l = Local::new();
    let v: Value = serde_json::from_str(&ok(&l, "environment", json!({"json": true}))).expect("JSON");
    let lib = probe_cached().to_value(true);
    let keys = |v: &Value| v.as_object().unwrap().keys().cloned().collect::<BTreeSet<_>>();
    assert_eq!(keys(&v), keys(&lib));
    assert_eq!(v["schema"], "omp-capabilities-v1");
    assert_eq!(v["generated"]["level"], "default");
    // a section keeps the schema marker and the groups of that part
    let c: Value = serde_json::from_str(&ok(&l, "environment", json!({"json": true, "section": "chemistry"}))).unwrap();
    assert_eq!(c["schema"], "omp-capabilities-v1");
    assert!(c["groups"].get("cantera").is_some() && c["groups"].get("chrono").is_none(), "{c}");
}

#[test]
fn wrong_section_is_an_error_that_lists_the_sections() {
    let l = Local::new();
    let e = call(&l, "environment", json!({"section": "tpu"})).unwrap_err();
    assert!(e.contains("unknown section 'tpu'"), "{e}");
    for s in SUMMARY_SECTIONS {
        assert!(e.contains(s), "{s} missing from: {e}");
    }
    assert!(call(&l, "environment", json!({"unknown_argument": 1})).is_err());
}

#[test]
fn callable_by_name_but_not_listed() {
    assert!(tool_defs().iter().all(|d| d.name != "environment"));
    let reg = registry();
    let i = reg.index("environment").expect("registered");
    assert!(reg.meta(i).unlisted && !reg.meta(i).cli_only);
    assert!(reg.callable_defs().iter().any(|d| d.name == "environment"));
    assert!(omp_core::ops::cli::ops_listing(reg).lines().any(|l| l.starts_with("environment ")));
    // read-only: no model is touched and nothing is refused while a job runs
    assert_eq!(reg.defs()[i].effect, omp::mcp::tools::Effect::ReadOnly);
}

#[test]
fn reachable_through_omp_call_in_both_modes_and_listed_by_omp_help() {
    for compact in [true, false] {
        let list = exchange(&[request(1, "tools/list", json!({}))], compact);
        let tools = list[0]["result"]["tools"].as_array().unwrap();
        assert!(tools.iter().all(|t| t["name"] != "environment"), "compact={compact}");
        let out = exchange(
            &[
                request(1, "tools/call", json!({"name": "omp_call", "arguments": {"tool": "environment", "arguments": {"section": "host"}}})),
                request(2, "tools/call", json!({"name": "omp_help", "arguments": {"filter": "environment"}})),
                request(3, "tools/call", json!({"name": "environment", "arguments": {"section": "versions"}})),
            ],
            compact,
        );
        assert!(text_of(&out, 1).starts_with("platform:"), "compact={compact}");
        assert!(text_of(&out, 2).contains("environment [unlisted]:") || text_of(&out, 2).contains("environment:"), "compact={compact}");
        assert!(text_of(&out, 3).starts_with("versions:"), "compact={compact}");
    }
}

#[test]
fn command_line_call_gives_exit_code_0() {
    let o = cli_call::run_call(&["environment".to_string()]);
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(o.stdout.contains("platform:") && o.stdout.contains("chemistry:"), "{}", o.stdout);
    let j = cli_call::run_call(&["environment".to_string(), "json=true".to_string()]);
    assert_eq!(j.code, 0, "{}{}", j.stdout, j.stderr);
    assert!(serde_json::from_str::<Value>(j.stdout.trim()).is_ok(), "{}", j.stdout);
}

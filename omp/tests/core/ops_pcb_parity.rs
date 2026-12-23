//! `omp-cli pcb` and the MCP tools `import_pcb` / `review_pcb` run the same evaluation: the command prints the review text
//! of `review_pcb` after a one-line board summary, for the same board and the same fidelity. The command keeps no session,
//! so it does not depend on what the tools did before. Every wall-time and solver-time value is blanked before comparing
//! (the review prints them in its summary and timing lines, the JSON in `wall_time_ms`, `solver_time_ms` and
//! `summary_line`); the rest must be equal. Exit codes follow the table: a missing file is 3, a bad option is 2, a bad
//! value is 1.
//!
//! Board: the built-in four-layer mixed-signal reference board (every evaluation takes about 40 ms).

use crate::common::mcp::{call, ok};
use omp::mcp::cli_call;
use omp::mcp::tools::{Local, tool_defs};
use serde_json::{Value, json};

fn words(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

/// The text with the lines that hold wall or solver times removed.
fn without_times(s: &str) -> String {
    s.lines().filter(|l| !l.contains(" ms wall") && !l.starts_with("Timing:")).collect::<Vec<_>>().join("\n")
}

fn json_without_times(s: &str) -> Value {
    fn walk(v: &mut Value) {
        match v {
            Value::Object(m) => {
                for k in ["wall_time_ms", "solver_time_ms", "summary_line"] {
                    if let Some(x) = m.get_mut(k) {
                        *x = json!(null);
                    }
                }
                m.values_mut().for_each(walk);
            }
            Value::Array(a) => a.iter_mut().for_each(walk),
            _ => {}
        }
    }
    let mut v: Value = serde_json::from_str(s.trim()).unwrap_or_else(|e| panic!("not JSON ({e}): {s}"));
    walk(&mut v);
    v
}

/// The import summary and the review text of the tools for the reference board. The tools keep one board for the whole
/// process, so a call that another test interleaved is repeated.
fn tools_review(fidelity: &str) -> (Value, String) {
    let l = Local::new();
    for _ in 0..8 {
        let summary: Value = serde_json::from_str(&ok(&l, "import_pcb", json!({"preset": "sample_mixed_signal"}))).unwrap();
        let review = ok(&l, "review_pcb", json!({"fidelity": fidelity}));
        if review.contains(summary["board_name"].as_str().unwrap()) {
            return (summary, review);
        }
    }
    panic!("the shared PCB session kept changing under the test");
}

#[test]
fn cli_prints_the_review_text_of_the_tool_after_the_board_summary() {
    for fidelity in ["L0", "L1", "L2"] {
        let (summary, review) = tools_review(fidelity);
        let o = cli_call::run_alias("pcb", &words(&["--fidelity", fidelity]));
        assert_eq!(o.code, 0, "{fidelity}: {}{}", o.stdout, o.stderr);
        let (head, rest) = o.stdout.split_once("\n\n").expect("summary line, blank line, review");
        // the summary line names the same board
        assert!(head.starts_with(&format!("Board: {} (format: {}, hash: {}, ", summary["board_name"].as_str().unwrap(), summary["format"].as_str().unwrap(), summary["board_hash"].as_str().unwrap())), "{head}");
        for key in ["nets", "footprints", "tracks", "vias", "zones"] {
            assert!(head.contains(&format!("{key}: {}", summary[key])), "{key} in {head}");
        }
        assert_eq!(without_times(rest.trim_end()), without_times(review.trim_end()), "{fidelity}: the review text differs from review_pcb");
    }
}

#[test]
fn json_form_equals_the_operation_and_carries_the_same_board() {
    let (summary, _) = tools_review("L0");
    let o = cli_call::run_alias("pcb", &words(&["--fidelity", "L0", "--json"]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    let c = cli_call::run_call(&words(&["pcb_report", "fidelity=L0", "json=true"]));
    assert_eq!(c.code, 0, "{}{}", c.stdout, c.stderr);
    let (a, b) = (json_without_times(&o.stdout), json_without_times(&c.stdout));
    assert_eq!(a, b, "the command and the operation differ");
    assert_eq!(a["board"]["board_hash"], summary["board_hash"]);
    assert_eq!(a["eval"]["fidelity"], "L0");
    assert_eq!(a["board"]["name"], summary["board_name"]);
    // the evaluation is repeatable: a second run gives the same values
    let again = cli_call::run_alias("pcb", &words(&["--fidelity", "L0", "--json"]));
    assert_eq!(json_without_times(&again.stdout), a);
}

#[test]
fn out_file_gets_the_report_and_the_filters_are_accepted() {
    let dir = std::env::temp_dir().join(format!("omp_ops_pcb_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let file = dir.join("sub").join("review.md");
    let plain = cli_call::run_alias("pcb", &words(&["--fidelity", "L0"]));
    let o = cli_call::run_alias("pcb", &words(&["--fidelity", "L0", "-o", &file.display().to_string()]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(o.stdout.is_empty(), "{}", o.stdout);
    assert_eq!(without_times(&std::fs::read_to_string(&file).unwrap()), without_times(&plain.stdout));
    // filters, a board type, the compatibility flag and the budget flag parse
    let o = cli_call::run_alias("pcb", &words(&["sample_mixed_signal", "--fidelity", "L0", "--nets", "GND,3V3", "--board-type", "power", "--review", "--wall-budget", "5"]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pcb_failures_use_the_documented_exit_codes() {
    let run = |argv: &[&str]| cli_call::run_alias("pcb", &words(argv));
    let o = run(&["no_such_board.kicad_pcb"]);
    assert_eq!(o.code, 3, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("failed to read 'no_such_board.kicad_pcb'"), "{}", o.stderr);
    let o = run(&["--intent", "no_such_intent.json"]);
    assert_eq!(o.code, 3, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("failed to read DesignIntent"), "{}", o.stderr);
    let o = run(&["--bogus"]);
    assert_eq!(o.code, 2, "{}{}", o.stdout, o.stderr);
    let o = run(&["a.kicad_pcb", "b.kicad_pcb"]);
    assert_eq!(o.code, 2, "{}{}", o.stdout, o.stderr);
    let o = run(&["--fidelity", "L9"]);
    assert_eq!(o.code, 1, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("unknown fidelity 'L9'"), "{}", o.stderr);
    let o = run(&["--board-type", "xx"]);
    assert_eq!(o.code, 1, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("unknown --board-type 'xx'"), "{}", o.stderr);
    let o = run(&["--wall-budget", "-1"]);
    assert_eq!(o.code, 1, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("--wall-budget must be finite and non-negative"), "{}", o.stderr);
}

#[test]
fn pcb_report_is_a_command_line_operation_and_not_an_mcp_tool() {
    assert!(tool_defs().iter().all(|d| d.name != "pcb_report"));
    let l = Local::new();
    let e = call(&l, "pcb_report", json!({})).unwrap_err();
    assert!(e.contains("command line only"), "{e}");
    let listing = cli_call::run_ops(&[]);
    assert!(listing.stdout.contains("pcb_report") && listing.stdout.contains("[omp-cli pcb]"), "{}", listing.stdout);
}

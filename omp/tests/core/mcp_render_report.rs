//! `render_report` through the tool layer: a Markdown template is filled from the stored results of the RC step example
//! (R = 1 kOhm, C = 1 uF, 5 V step, 5 ms run).
//!
//! Reference: v_C(5 ms) = 5 (1 - exp(-5 ms / 1 ms)) = 4.96631 V, which is also the maximum of the monotone rise. A KPI
//! printed with `fmt=.3f` therefore reads 4.966 (rounding error 5e-4). A check `max < 6` passes (`**PASS**`) and
//! `max < 4` fails (`**FAIL**`). Every report carries the verification & validation / PE sign-off statement.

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

fn run_rc() -> Local {
    let l = Local::new();
    ok(&l, "load_example", json!({"name": "el_rc_step"}));
    ok(&l, "run_study", json!({}));
    l
}

const DISCLAIMER: &str = "Verification & validation benchmark report only; not a regulatory certification or substitute for independent physical testing and Professional Engineer (PE) sign-off.";

#[test]
fn pointers_are_filled_from_the_stored_run() {
    let l = run_rc();
    let tpl =
        "# RC\nFinal: {{channel: C1.voltage | stat=final}} V\nMax: {{kpi: max(\"C1.voltage\") | fmt=.3f unit=V}}\n";
    let t = ok(&l, "render_report", json!({"template": tpl}));
    assert!(t.starts_with("# RC\n"), "{t}");
    let final_v: f64 = t.split("Final: ").nth(1).unwrap().split_whitespace().next().unwrap().parse().unwrap();
    // the same RC step example is held to 1e-3 V of the closed form elsewhere (implicit integration at the output step)
    assert!((final_v - 4.96631).abs() < 1e-3, "{final_v}");
    assert!(t.contains("Max: 4.966 V"), "{t}");
    assert!(t.contains(DISCLAIMER), "{t}");
    assert!(!t.contains("unresolved"), "{t}");
}

#[test]
fn checks_report_whether_the_criterion_is_met() {
    let l = run_rc();
    let tpl = "{{check: max(\"C1.voltage\") < 6 | label=\"below 6 V\"}}\n{{check: max(\"C1.voltage\") < 4 | label=\"below 4 V\"}}\n";
    let t = ok(&l, "render_report", json!({"template": tpl}));
    assert!(t.contains("**PASS** below 6 V: 4.966 < 6"), "{t}");
    assert!(t.contains("**FAIL** below 4 V: 4.966 < 4"), "{t}");
    assert!(t.contains("checks: "), "{t}");
}

#[test]
fn unresolved_pointer_is_marked_or_refused_in_strict_mode() {
    let l = run_rc();
    let tpl = "Bad: {{channel: Nope.x | stat=final}}\n";
    let t = ok(&l, "render_report", json!({"template": tpl}));
    assert!(t.contains("**[unresolved: channel: Nope.x | stat=final]**"), "{t}");
    assert!(t.contains("warning: pointer 'channel: Nope.x | stat=final': channel 'Nope.x' not found"), "{t}");
    let e = call(&l, "render_report", json!({"template": tpl, "strict": true})).unwrap_err();
    assert!(e.contains("channel 'Nope.x' not found"), "{e}");
}

#[test]
fn files_are_written_to_out_dir() {
    let l = run_rc();
    let dir = std::env::temp_dir().join(format!("omp_mcp_report_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let t = ok(
        &l,
        "render_report",
        json!({"template": "# T\n{{channel: C1.voltage | stat=final}}\n", "out_dir": dir.display().to_string(), "name": "rc"}),
    );
    assert!(t.contains("written: "), "{t}");
    let md = std::fs::read_to_string(dir.join("rc.md")).expect("rc.md");
    assert!(md.starts_with("# T") && md.contains("sign-off"), "{md}");
    assert!(dir.join("rc.html").is_file());
}

#[test]
fn bad_arguments_say_what_to_do() {
    let l = run_rc();
    let e = call(&l, "render_report", json!({})).unwrap_err();
    assert!(e.contains("give 'template' or 'template_file'"), "{e}");
    let e = call(&l, "render_report", json!({"template": "x", "case": 4})).unwrap_err();
    assert!(e.contains("no stored result 4: run the study first (run_study)"), "{e}");
    let e = call(&l, "render_report", json!({"template_file": "/nonexistent_dir/none.md"})).unwrap_err();
    assert!(e.contains("cannot read '/nonexistent_dir/none.md'"), "{e}");
    // a drive-cycle report needs a machine in the model
    let e = call(&l, "render_report", json!({"template": "x", "cycle": "wltp"})).unwrap_err();
    assert!(e.contains("the model has no el_pmsm"), "{e}");
}

#[test]
fn drive_cycle_scalars_are_available_as_values() {
    let l = Local::new();
    ok(&l, "load_example", json!({"name": "eff_pmsm_wltp"}));
    let t = ok(&l, "render_report", json!({"template": "{{value: battery_wh}}", "cycle": "wltp"}));
    let wh: f64 = t.trim_start().split_whitespace().next().unwrap().parse().unwrap_or_else(|_| panic!("{t}"));
    // The report and the `drive_cycle` tool simulate the same cycle with the same default map and vehicle, so the
    // battery energy of the report equals the one printed by the tool (both are printed to whole Wh: 1 Wh).
    let summary = ok(&l, "drive_cycle", json!({"cycle": "wltp"}));
    let tool_wh: f64 = summary
        .split_once("battery ")
        .and_then(|(_, rest)| rest.trim_start().split(|c: char| c.is_whitespace() || c == ',').next())
        .and_then(|x| x.parse().ok())
        .unwrap_or_else(|| panic!("battery energy in:\n{summary}"));
    crate::common::measure("report_battery_wh", wh, tool_wh);
    assert!((wh - tool_wh).abs() <= 1.0, "report {wh} Wh vs drive_cycle tool {tool_wh} Wh");
    // plausibility of the value itself: a passenger car needs 100 to 200 Wh/km on the 23.27 km WLTP class 3 cycle
    // (observed 3138 Wh = 135 Wh/km)
    assert!(wh > 100.0 * 23.27 && wh < 200.0 * 23.27, "{wh} Wh for 23.27 km");
    assert!(t.contains(DISCLAIMER), "{t}");
}

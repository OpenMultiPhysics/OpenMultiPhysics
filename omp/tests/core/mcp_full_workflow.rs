//! The whole agent workflow through the tool layer, in one session after another:
//! build an RC circuit, validate it (one deliberate error and its fix), run, read results, edit the model
//! (rename, remove, disconnect, reconnect, move, add and remove a case), save as `.ompr` with the results,
//! reopen in a fresh session, rerun, and compare the channels.
//!
//! Physics: 5 V step into R = 1 kOhm and C = 1 uF, v_C(5 ms) = 5 (1 - exp(-5)) = 4.96631 V (implicit stepping with
//! dt / RC = 0.01: the departure from the closed form stays below 0.01 V, 0.02 V is used).
//! The edits (a name, a position, an extra resistor that is added and removed, a connection removed and restored,
//! a second case) do not change the circuit, so the rerun must reproduce the first run. The solver is
//! deterministic and the result file stores doubles, so the channels are compared to 1e-12 (relative to
//! max(1, |value|)): a lost reference after a rename, a connection dropped by a save / open round trip or a changed
//! default would show as a real difference.

use omp::mcp::tools::{Local, call_tool};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

fn call(l: &Local, tool: &str, args: Value) -> Result<String, String> {
    call_tool(l, tool, &args, &Arc::new(AtomicBool::new(false)))
}

fn ok(l: &Local, tool: &str, args: Value) -> String {
    call(l, tool, args.clone()).unwrap_or_else(|e| panic!("{tool} {args}: {e}"))
}

fn link(a: &str, ia: &str, b: &str, ib: &str) -> Value {
    json!({"a": a, "b": b, "interface_a": ia, "interface_b": ib})
}

/// Header and rows of the first table of a CSV export.
fn read_csv(path: &Path) -> (Vec<String>, Vec<Vec<f64>>) {
    let text = std::fs::read_to_string(path).unwrap();
    let rows: Vec<&str> = text.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
    let header = rows[0].split(',').map(str::to_string).collect();
    let data = rows[1..].iter().map(|r| r.split(',').map(|c| c.parse().unwrap()).collect()).collect();
    (header, data)
}

fn column(csv: &(Vec<String>, Vec<Vec<f64>>), name: &str) -> Vec<f64> {
    let i = csv.0.iter().position(|h| h == name).unwrap_or_else(|| panic!("no column '{name}' in {:?}", csv.0));
    csv.1.iter().map(|r| r[i]).collect()
}

fn same(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: sample counts differ");
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= 1e-12 * x.abs().max(y.abs()).max(1.0), "{what}: sample {k}: {x} vs {y}");
    }
}

fn export(l: &Local, path: &PathBuf) -> (Vec<String>, Vec<Vec<f64>>) {
    ok(l, "export_results", json!({"path": path.display().to_string()}));
    read_csv(path)
}

#[test]
fn build_check_run_edit_save_reopen_rerun() {
    let dir = std::env::temp_dir().join(format!("omp_mcp_workflow_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let l = Local::new();

    // ---- build, without the ground
    assert!(ok(&l, "new_model", json!({"name": "RC workflow"})).contains("RC workflow"));
    ok(
        &l,
        "add_component",
        json!({"kind": "el_vsource", "name": "V1", "x": 80, "y": 120, "params": {"wave": "Pulse", "v1": 0, "v2": 5, "width": 1, "period": 0}}),
    );
    ok(&l, "add_component", json!({"kind": "el_resistor", "name": "R1", "x": 260, "y": 60, "params": {"r": 1000}}));
    ok(&l, "add_component", json!({"kind": "el_capacitor", "name": "C1", "x": 440, "y": 120, "params": {"c": 1e-6}}));
    let r = ok(&l, "connect", json!({"links": [link("V1", "p", "R1", "p"), link("R1", "n", "C1", "p")]}));
    assert!(r.contains("connected V1.p — R1.p") && r.contains("connected R1.n — C1.p"), "{r}");
    ok(&l, "set_study", json!({"kind": "transient", "t_end": 0.005, "dt": 1e-5, "out_dt": 5e-5}));

    // ---- the deliberate error: no reference node
    let v = ok(&l, "validate_model", json!({}));
    assert!(v.contains("1 error(s)") && v.contains("no Electrical Ground"), "{v}");
    let e = call(&l, "run_study", json!({})).unwrap_err();
    assert!(e.contains("cannot run") && e.contains("no Electrical Ground"), "{e}");

    // ---- its fix
    ok(&l, "add_component", json!({"kind": "el_ground", "name": "GND", "x": 260, "y": 220}));
    ok(&l, "connect", json!({"links": [link("C1", "n", "GND", "p"), link("V1", "n", "GND", "p")]}));
    let v = ok(&l, "validate_model", json!({}));
    assert!(v.contains("no issues"), "{v}");

    // ---- run and read
    let s = ok(&l, "run_study", json!({}));
    assert!(s.contains("ok in") && s.contains("101 samples"), "{s}");
    let first = export(&l, &dir.join("first.csv"));
    let (t, vc) = (column(&first, "time [s]"), column(&first, "C1: voltage [V]"));
    let v_end = 5.0 * (1.0 - (-5.0f64).exp());
    assert!((vc[100] - v_end).abs() < 0.02, "v_C(5 ms) = {} vs {v_end}", vc[100]);
    assert!((t[100] - 0.005).abs() < 1e-12);
    let r = ok(&l, "get_results", json!({"query": "C1", "samples": 2}));
    assert!(r.contains("C1 | voltage [V] (t: value)"), "{r}");

    // ---- edit: an extra resistor on the ground node, wired, unwired and removed
    ok(&l, "add_component", json!({"kind": "el_resistor", "name": "Rextra", "x": 260, "y": 300, "params": {"r": 50}}));
    ok(&l, "connect", json!({"a": "Rextra", "b": "GND", "interface_a": "p", "interface_b": "p"}));
    assert!(ok(&l, "model_summary", json!({})).contains("Rextra.p — GND.p"));
    assert_eq!(ok(&l, "disconnect", json!({"a": "Rextra", "b": "GND"})), "disconnected Rextra.p — GND.p");
    let e = call(&l, "disconnect", json!({"a": "Rextra", "b": "GND"})).unwrap_err();
    assert!(e.contains("no such connection"), "{e}");
    assert_eq!(ok(&l, "remove_component", json!({"component": "Rextra"})), "removed Rextra");
    let e = call(&l, "remove_component", json!({"component": "Rextra"})).unwrap_err();
    assert!(e.contains("no component 'Rextra'") && e.contains("V1") && e.contains("GND"), "{e}");

    // ---- edit: rename (names are unique), move, case management
    assert_eq!(ok(&l, "rename_component", json!({"component": "R1", "name": "Rcharge"})), "renamed R1 -> Rcharge");
    let e = call(&l, "rename_component", json!({"component": "C1", "name": "Rcharge"})).unwrap_err();
    assert!(e.contains("exists already"), "{e}");
    assert!(
        ok(&l, "move_component", json!({"component": "Rcharge", "x": 300, "y": 80}))
            .contains("moved 'Rcharge' to (300, 80)")
    );
    assert!(ok(&l, "get_component", json!({"component": "Rcharge"})).contains("at (300, 80)"));
    assert!(ok(&l, "add_case", json!({"name": "Second"})).contains("added case [1] 'Second'"));
    assert!(ok(&l, "model_summary", json!({})).contains("[1] Second"));
    assert!(ok(&l, "remove_case", json!({"case": 1})).contains("removed case 1; 1 case(s) left"));
    let e = call(&l, "remove_case", json!({"case": 0})).unwrap_err();
    assert!(e.contains("last case cannot be removed"), "{e}");

    // ---- edit: take a connection away, see the model check complain, put it back
    assert_eq!(ok(&l, "disconnect", json!({"a": "Rcharge", "b": "C1"})), "disconnected Rcharge.n — C1.p");
    let v = ok(&l, "validate_model", json!({}));
    assert!(v.contains("not connected") && v.contains("Rcharge"), "{v}");
    ok(&l, "connect", json!({"a": "Rcharge", "b": "C1", "interface_a": "n", "interface_b": "p"}));
    assert!(ok(&l, "validate_model", json!({})).contains("no issues"));
    let summary = ok(&l, "model_summary", json!({}));
    assert!(summary.contains("Rcharge") && !summary.contains("R1") && !summary.contains("Rextra"), "{summary}");
    assert!(summary.contains("4 components, 4 connections"), "{summary}");

    // ---- rerun after the edits: the same channels (the resistor channels carry the new name)
    ok(&l, "run_study", json!({}));
    let second = export(&l, &dir.join("second.csv"));
    assert!(
        second.0.iter().any(|h| h.starts_with("Rcharge: voltage")) && !second.0.iter().any(|h| h.starts_with("R1:")),
        "{:?}",
        second.0
    );
    same(&column(&second, "time [s]"), &t, "time after the edits");
    same(&column(&second, "C1: voltage [V]"), &vc, "C1 voltage after the edits");
    same(
        &column(&second, "Rcharge: current [A]"),
        &column(&first, "R1: current [A]"),
        "resistor current under its new name",
    );

    // ---- save as .ompr with the results, reopen in a fresh session
    let path = dir.join("workflow.ompr");
    let r = ok(&l, "save_model", json!({"path": path.display().to_string(), "with_results": true}));
    assert!(r.contains("1 result case(s)"), "{r}");
    let fresh = Local::new();
    let r = ok(&fresh, "open_model", json!({"path": path.display().to_string()}));
    assert!(
        r.contains("'RC workflow'") && r.contains("4 components, 4 connections") && r.contains("1 result case(s)"),
        "{r}"
    );
    let reopened = ok(&fresh, "model_summary", json!({}));
    assert!(reopened.lines().next().unwrap_or("").contains(&format!("; file {}", path.display())), "{reopened}");
    let strip_file = |s: &str| {
        let mut lines = s.lines();
        let first = lines.next().unwrap_or("");
        let first = first.split_once("; file ").map_or(first, |(head, _)| head);
        std::iter::once(first).chain(lines).collect::<Vec<_>>().join("\n")
    };
    assert_eq!(strip_file(&reopened), strip_file(&summary), "the reopened model differs from the saved one");
    assert!(ok(&fresh, "validate_model", json!({})).contains("no issues"));

    // the stored results come back unchanged ...
    let stored = export(&fresh, &dir.join("stored.csv"));
    assert_eq!(stored.0, second.0);
    for name in &second.0 {
        same(&column(&stored, name), &column(&second, name), &format!("stored channel '{name}'"));
    }
    // ... and a rerun of the reopened model reproduces them
    ok(&fresh, "run_study", json!({}));
    let rerun = export(&fresh, &dir.join("rerun.csv"));
    assert_eq!(rerun.0, second.0);
    for name in &second.0 {
        if name.contains("wall time") || name.contains("real-time factor") {
            continue;
        }
        same(&column(&rerun, name), &column(&second, name), &format!("rerun channel '{name}'"));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

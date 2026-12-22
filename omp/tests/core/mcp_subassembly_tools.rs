//! Subassembly tools called through the tool layer: `create_subassembly`, `enter_subassembly`, `expose_param`,
//! `expose_port`, `unexpose`, `exit_subassembly`, `list_subassemblies`, `add_subassembly_instance`,
//! `save_subassembly`, `load_subassembly`, `explode_subassembly` and `delete_subassembly`.
//!
//! Reference: grouping components into a subassembly and ungrouping them again does not change the physics. The RC step
//! (R = 1 kOhm, C = 1 uF, 5 V) is run flat, grouped (channels then carry the prefix "RCStage/"), grouped with the resistor
//! exposed as a parameter and set to 2 kOhm on the instance, and exploded again. Flat and grouped runs build the same
//! circuit, so their channels agree to 1e-12 (relative to max(1, |value|)); the 2 kOhm run is compared with the closed
//! form v_C(t) = 5 (1 - exp(-t / RC)) at t_end = 5 ms (4.5896 V for RC = 2 ms) within 0.01 V (the implicit
//! stepping error with dt = 10 us is below 0.003 V), and the exploded model must reproduce it exactly, which shows that
//! the exposed value was written into the inner resistor.

use omp::mcp::tools::{Local, call_tool};
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

fn call(l: &Local, tool: &str, args: Value) -> Result<String, String> {
    call_tool(l, tool, &args, &Arc::new(AtomicBool::new(false)))
}

fn ok(l: &Local, tool: &str, args: Value) -> String {
    call(l, tool, args.clone()).unwrap_or_else(|e| panic!("{tool} {args}: {e}"))
}

/// Runs the study and returns the column `name` of the CSV export.
fn run_column(l: &Local, dir: &Path, tag: &str, name: &str) -> Vec<f64> {
    ok(l, "run_study", json!({}));
    let path = dir.join(format!("{tag}.csv"));
    ok(l, "export_results", json!({"path": path.display().to_string()}));
    let text = std::fs::read_to_string(&path).unwrap();
    let rows: Vec<&str> = text.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
    let header: Vec<&str> = rows[0].split(',').collect();
    let i = header.iter().position(|h| *h == name).unwrap_or_else(|| panic!("no column '{name}' in {header:?}"));
    rows[1..].iter().map(|r| r.split(',').nth(i).unwrap().parse().unwrap()).collect()
}

fn same(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: sample counts differ");
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= 1e-12 * x.abs().max(y.abs()).max(1.0), "{what}: sample {k}: {x} vs {y}");
    }
}

#[test]
fn group_expose_save_explode_load_keep_the_circuit() {
    let dir = std::env::temp_dir().join(format!("omp_mcp_sub_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let l = Local::new();
    ok(&l, "load_example", json!({"name": "el_rc_step"}));
    assert!(ok(&l, "list_subassemblies", json!({})).contains("no subassemblies in this model"));
    let flat = run_column(&l, &dir, "flat", "C1: voltage [V]");
    let end_flat = *flat.last().unwrap();

    // group the resistor and the capacitor; the two wires that leave the group become ports
    let r = ok(&l, "create_subassembly", json!({"components": ["R1", "C1"], "name": "RCStage"}));
    assert!(r.contains("created subassembly 'RCStage' from 2 components") && r.contains("ports: R1.p, C1.n"), "{r}");
    let list = ok(&l, "list_subassemblies", json!({}));
    assert!(
        list.contains("RCStage: 2 components, 1 connections, 2 ports, 0 parameters, 1 instance(s) at the top level"),
        "{list}"
    );
    let grouped = run_column(&l, &dir, "grouped", "RCStage/C1: voltage [V]");
    same(&grouped, &flat, "grouped against flat");

    // inside: expose the resistance and the capacitance as parameters, then close it again
    let e = call(&l, "delete_subassembly", json!({"subassembly": "RCStage"})).unwrap_err();
    assert!(e.contains("still used by instances"), "{e}");
    assert!(ok(&l, "enter_subassembly", json!({"component": "RCStage"})).contains("inside 'RCStage'"));
    assert!(
        ok(&l, "expose_param", json!({"component": "R1", "key": "r", "name": "R"}))
            .contains("R1.r is now the parameter 'R' of 'RCStage' [Ω]")
    );
    assert!(ok(&l, "expose_param", json!({"component": "C1", "key": "c", "name": "C"})).contains("parameter 'C'"));
    assert!(
        ok(&l, "expose_port", json!({"component": "R1", "interface": "n", "name": "mid"}))
            .contains("R1.n is now the port 'mid'")
    );
    let e = call(&l, "expose_param", json!({"component": "C1", "key": "nokey"})).unwrap_err();
    assert!(e.contains("C1 (el_capacitor) has no attribute 'nokey'"), "{e}");
    let e = call(&l, "expose_port", json!({"component": "R1", "interface": "zz"})).unwrap_err();
    assert!(e.contains("R1 has no interface 'zz'"), "{e}");
    let e = call(&l, "expose_param", json!({"component": "Zed", "key": "r"})).unwrap_err();
    assert!(e.contains("no component 'Zed'") && e.contains("R1"), "{e}");
    assert!(ok(&l, "unexpose", json!({"port_name": "mid"})).contains("removed the port 'mid'"));
    let e = call(&l, "unexpose", json!({"port_name": "mid"})).unwrap_err();
    assert!(e.contains("has no port 'mid'"), "{e}");
    assert!(ok(&l, "exit_subassembly", json!({})).contains("open level: RC step response"));
    let e = call(&l, "exit_subassembly", json!({})).unwrap_err();
    assert!(e.contains("already at the top level"), "{e}");
    let list = ok(&l, "list_subassemblies", json!({}));
    assert!(list.contains("2 parameters") && list.contains("parameter R = 1000 (sets R1.r)"), "{list}");

    // an instance has its own value: 2 kOhm gives RC = 2 ms
    assert_eq!(ok(&l, "set_params", json!({"component": "RCStage", "params": {"R": 2000}})), "RCStage.R = 2000");
    let slow = run_column(&l, &dir, "slow", "RCStage/C1: voltage [V]");
    let exact = 5.0 * (1.0 - (-5e-3f64 / (2000.0 * 1e-6)).exp());
    crate::common::measure("slow_vc_5ms", *slow.last().unwrap(), exact);
    // observed 1.0e-6 V (time-stepping error of the stored step); 2e-6 V is about twice that
    assert!((slow.last().unwrap() - exact).abs() < 2e-6, "v_C(5 ms) = {} vs {exact}", slow.last().unwrap());
    assert!(*slow.last().unwrap() < end_flat - 0.1, "the larger resistance charges slower");

    // a second instance with its own value, then the file round trip
    let r = ok(
        &l,
        "add_subassembly_instance",
        json!({"subassembly": "RCStage", "name": "Second", "params": {"R": 500}, "x": 300, "y": 300}),
    );
    assert!(r.contains("added instance") && r.contains("'Second' of 'RCStage'"), "{r}");
    assert!(ok(&l, "list_subassemblies", json!({})).contains("2 instance(s) at the top level"));
    ok(&l, "remove_component", json!({"component": "Second"}));
    let file = dir.join("rcstage.json");
    let r = ok(&l, "save_subassembly", json!({"subassembly": "RCStage", "path": file.display().to_string()}));
    assert!(r.contains("saved 'RCStage' to"), "{r}");
    assert!(std::fs::metadata(&file).unwrap().len() > 100);

    // ungroup the instance with R = 2 kOhm: the value is written into the inner resistor and the run is the same
    let r = ok(&l, "explode_subassembly", json!({"component": "RCStage"}));
    assert!(
        r.contains("exploded 'RCStage' into 2 components") && r.contains("RCStage/R1") && r.contains("RCStage/C1"),
        "{r}"
    );
    assert!(ok(&l, "get_component", json!({"component": "RCStage/R1"})).contains("r = 2000"));
    let exploded = run_column(&l, &dir, "exploded", "RCStage/C1: voltage [V]");
    same(&exploded, &slow, "exploded against grouped");

    // delete the definition, bring it back from the file: ports and parameters (with their defaults) come with it
    assert_eq!(ok(&l, "delete_subassembly", json!({"subassembly": "RCStage"})), "deleted subassembly 'RCStage'");
    assert!(ok(&l, "list_subassemblies", json!({})).contains("no subassemblies in this model"));
    let r = ok(&l, "load_subassembly", json!({"path": file.display().to_string(), "place": false}));
    assert!(r.contains("added subassembly 'RCStage' from"), "{r}");
    let list = ok(&l, "list_subassemblies", json!({}));
    assert!(list.contains("RCStage: 2 components, 1 connections, 2 ports, 2 parameters"), "{list}");
    assert!(
        list.contains("parameter R = 1000 (sets R1.r)") && list.contains("port R1.p") && list.contains("port C1.n"),
        "{list}"
    );
    // placed on the open level, the second load reuses the definition and adds an instance with a unique name
    let r = ok(&l, "load_subassembly", json!({"path": file.display().to_string(), "x": 100, "y": 300}));
    assert!(r.contains("added subassembly 'RCStage'") && r.contains("instance #"), "{r}");

    // bad arguments
    let e = call(&l, "delete_subassembly", json!({"subassembly": "nope"})).unwrap_err();
    assert!(e.contains("no subassembly 'nope'"), "{e}");
    let e =
        call(&l, "save_subassembly", json!({"subassembly": "Nope", "path": file.display().to_string()})).unwrap_err();
    assert!(e.contains("no subassembly 'Nope'"), "{e}");
    let e = call(&l, "add_subassembly_instance", json!({"subassembly": "Nope"})).unwrap_err();
    assert!(e.contains("no subassembly 'Nope'") && e.contains("subassemblies: RCStage"), "{e}");
    let e = call(&l, "explode_subassembly", json!({"component": "V1"})).unwrap_err();
    assert!(e.contains("V1 is not a subassembly instance"), "{e}");
    let e = call(&l, "load_subassembly", json!({})).unwrap_err();
    assert!(e.contains("give a 'path' or a 'library_name'"), "{e}");
    let e = call(&l, "load_subassembly", json!({"path": dir.join("missing.json").display().to_string()})).unwrap_err();
    assert!(e.contains("missing.json") && e.contains("No such file"), "{e}");
    let e = call(&l, "load_subassembly", json!({"library_name": "definitely_not_in_the_library"})).unwrap_err();
    assert!(e.contains("no subassembly 'definitely_not_in_the_library' in the user library"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

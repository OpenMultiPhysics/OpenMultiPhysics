//! The capabilities report (`omp-capabilities-v1`) keeps its keys: scripts and agents read it, so a key may be added but
//! never renamed or removed. Pins the top-level keys, the seven keys of every backend entry, the group ids, and the
//! invariants (one selected entry in each exclusive group, selected implies available, unavailable implies a reason).

use omp::capabilities::{EXCLUSIVE_GROUPS, Level, probe};
use serde_json::Value;
use std::collections::BTreeSet;

const TOP_KEYS: &[&str] = &[
    "env",
    "generated",
    "gpu_adapters",
    "groups",
    "host",
    "platform",
    "schema",
    "schema_version",
    "threads",
];
const ENTRY_KEYS: &[&str] = &["available", "fallback", "id", "path", "reason", "selected", "version"];
const GROUP_IDS: &[&str] = &[
    "cantera",
    "chrono",
    "dense",
    "ffmpeg",
    "fmu",
    "gpu_pde",
    "gpu_render",
    "gpu_sph",
    "hdf5",
    "helpers",
    "occt",
    "oidn",
    "onnx",
    "sparse_complex",
    "sparse_real",
];

fn keys(v: &Value) -> BTreeSet<String> {
    v.as_object().map(|m| m.keys().cloned().collect()).unwrap_or_default()
}

#[test]
fn capabilities_report_schema_is_stable() {
    let caps = probe(Level::Default);
    let v = caps.to_value(false);
    assert_eq!(v["schema"], "omp-capabilities-v1");
    assert_eq!(v["schema_version"], 1);
    let want: BTreeSet<String> = TOP_KEYS.iter().map(|s| s.to_string()).collect();
    assert_eq!(keys(&v), want, "top-level keys of the report changed");

    let groups = v["groups"].as_object().expect("groups is an object");
    let ids: BTreeSet<&str> = groups.keys().map(String::as_str).collect();
    let want_ids: BTreeSet<&str> = GROUP_IDS.iter().copied().collect();
    assert_eq!(ids, want_ids, "group ids changed");

    let entry_keys: BTreeSet<String> = ENTRY_KEYS.iter().map(|s| s.to_string()).collect();
    for (gid, g) in groups {
        let entries = g["entries"].as_array().unwrap_or_else(|| panic!("group {gid} has no entries array"));
        for e in entries {
            assert_eq!(keys(e), entry_keys, "keys of an entry of {gid} changed: {e}");
            let selected = e["selected"].as_bool().unwrap();
            let available = e["available"].as_bool().unwrap();
            if selected {
                assert!(available, "{gid}/{}: selected but not available", e["id"]);
            }
            if !available {
                assert!(e["reason"].is_string(), "{gid}/{}: unavailable without a reason", e["id"]);
            }
        }
        let selected = entries.iter().filter(|e| e["selected"] == true).count();
        if EXCLUSIVE_GROUPS.contains(&gid.as_str()) {
            assert_eq!(selected, 1, "{gid}: exactly one entry must be selected");
        }
        if gid == "gpu_render" {
            assert!(selected <= 1, "gpu_render: at most one adapter is selected");
        }
    }
}

#[test]
fn redacted_report_drops_the_executable_path() {
    let v = probe(Level::Default).to_value(true);
    assert!(v["generated"]["exe"].is_null(), "redacted report still names the executable");
    assert!(v["generated"]["level"] == "default", "the default level must not probe helpers");
}

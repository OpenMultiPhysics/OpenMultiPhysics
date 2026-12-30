//! Integrity checks for the `cross_solver` agreement suite (`omp/tests/cross_solver/`):
//! 1. Every `data/*.json` reference dataset is valid JSON with proper provenance metadata (`case`,
//!    `date_read`, solver and public source/reference URLs at root or inside case objects).
//! 2. Exact 1-to-1 binding between `omp/tests/cross_solver/data/*.json` and `omp/tests/cross_solver/*.rs`
//!    (no orphan datasets and no ungrounded cross-solver test files).
//! 3. Physics validation modules outside `cross_solver/` never import `cross_solver/data/*.json`
//!    (cross-solver agreement must stay segregated from primary validation).
//! 4. Cross-solver tests never assert on wall-clock timing (published timing is informational only).
//! 5. Zero private or licensed-copy leaks (`_references/`, `docs/`, `todo_`).

use crate::manifest::{collect_integration_test_files, strip_rust_comments, tests_root};
use serde_json::Value;
use std::collections::BTreeSet;
use std::fs;

fn value_has_non_empty_str(v: &Value, keys: &[&str]) -> bool {
    keys.iter().any(|k| v.get(*k).and_then(Value::as_str).is_some_and(|s| !s.trim().is_empty()))
}

fn value_has_non_empty_str_array(v: &Value, keys: &[&str]) -> bool {
    keys.iter().any(|k| {
        v.get(*k)
            .and_then(Value::as_array)
            .is_some_and(|arr| !arr.is_empty() && arr.iter().any(|x| x.as_str().is_some_and(|s| !s.trim().is_empty())))
    })
}

fn value_has_non_empty_str_map(v: &Value, keys: &[&str]) -> bool {
    keys.iter().any(|k| {
        v.get(*k)
            .and_then(Value::as_object)
            .is_some_and(|obj| !obj.is_empty() && obj.values().any(|x| x.as_str().is_some_and(|s| !s.trim().is_empty())))
    })
}

/// Recursively checks whether a dataset JSON tree carries solver identity and public source provenance.
fn has_recursive_provenance(v: &Value, keys: &[&str]) -> bool {
    if value_has_non_empty_str(v, keys)
        || value_has_non_empty_str_array(v, keys)
        || value_has_non_empty_str_map(v, keys)
    {
        return true;
    }
    match v {
        Value::Object(map) => map.values().any(|child| has_recursive_provenance(child, keys)),
        Value::Array(arr) => arr.iter().any(|child| has_recursive_provenance(child, keys)),
        _ => false,
    }
}

/// Extracts dataset stems loaded via `CrossSolverDataset::load("...")`, `load_typed("...")`,
/// `data_path("...")`, or `data/<stem>.json`.
fn extract_loaded_dataset_stems(stripped: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for callee in ["CrossSolverDataset::load", "load_typed", "data_path"] {
        let mut rest = stripped;
        while let Some(pos) = rest.find(callee) {
            let after = &rest[pos + callee.len()..];
            if let Some(lparen) = after.find('(')
                && lparen < 48
            {
                let inside = &after[lparen + 1..];
                if let Some(q1) = inside.find('"')
                    && q1 < 16
                    && let Some(q2) = inside[q1 + 1..].find('"')
                {
                    let stem = inside[q1 + 1..q1 + 1 + q2].trim();
                    let stem = stem.strip_suffix(".json").unwrap_or(stem);
                    if !stem.is_empty() && stem.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
                        out.insert(stem.to_string());
                    }
                }
            }
            rest = after;
        }
    }
    // Also recognize explicit path literals like "data/<stem>.json".
    let mut rest = stripped;
    while let Some(pos) = rest.find("data/") {
        let after = &rest[pos + 5..];
        if let Some(end) = after.find(".json")
            && end > 0
            && end < 80
        {
            let stem = &after[..end];
            if stem.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
                out.insert(stem.to_string());
            }
        }
        rest = after;
    }
    out
}

#[test]
fn cross_solver_datasets_have_provenance_and_one_to_one_test_binding() {
    let cs_dir = tests_root().join("cross_solver");
    let data_dir = cs_dir.join("data");
    let mut data_stems = BTreeSet::new();
    let mut issues = Vec::new();

    let mut json_paths: Vec<_> = fs::read_dir(&data_dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", data_dir.display()))
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    json_paths.sort();

    assert!(json_paths.len() >= 50, "expected >= 50 cross-solver datasets, found {}", json_paths.len());

    for path in &json_paths {
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        data_stems.insert(stem.to_string());
        let raw = fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        for forbidden in ["_references/", "todo_", "AGENTS.md", "CLAUDE.md"] {
            if raw.contains(forbidden) {
                issues.push(format!("{stem}.json: contains forbidden private reference '{forbidden}'"));
            }
        }
        let val: Value = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(e) => {
                issues.push(format!("{stem}.json: invalid JSON: {e}"));
                continue;
            }
        };
        let has_matching_case = val.get("case").and_then(Value::as_str) == Some(stem);
        let is_multi_case_bundle = val.get("cases").and_then(Value::as_object).is_some_and(|m| !m.is_empty());
        if !has_matching_case && !is_multi_case_bundle {
            issues.push(format!(
                "{stem}.json: top-level `case` ({:?}) must equal file stem '{stem}' (or provide a non-empty `cases` map)",
                val.get("case")
            ));
        }
        if !value_has_non_empty_str(&val, &["date_read"]) {
            issues.push(format!("{stem}.json: missing non-empty `date_read`"));
        }
        if !has_recursive_provenance(&val, &["solver", "solvers"]) {
            issues.push(format!("{stem}.json: missing `solver` or `solvers` provenance"));
        }
        if !has_recursive_provenance(
            &val,
            &["source", "sources", "gallery_url", "reference_url", "reference", "references", "url"],
        ) {
            issues.push(format!("{stem}.json: missing public `source` / `sources` / `gallery_url` / `reference` provenance"));
        }
    }

    // Check every cross_solver/*.rs loads at least one dataset and never asserts on wall-clock timing.
    let mut loaded_stems = BTreeSet::new();
    let mut rs_paths: Vec<_> = fs::read_dir(&cs_dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", cs_dir.display()))
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension().and_then(|s| s.to_str()) == Some("rs")
                && p.file_name().and_then(|s| s.to_str()) != Some("main.rs")
        })
        .collect();
    rs_paths.sort();

    for path in &rs_paths {
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let src = fs::read_to_string(path).unwrap_or_default();
        let stripped = strip_rust_comments(&src);
        let stems = extract_loaded_dataset_stems(&stripped);
        if stems.is_empty() {
            issues.push(format!("cross_solver/{name}: does not load any dataset from cross_solver/data/*.json"));
        }
        for st in &stems {
            if !data_stems.contains(st) {
                issues.push(format!("cross_solver/{name}: references missing dataset '{st}.json'"));
            }
            loaded_stems.insert(st.clone());
        }
        // Wall-clock time must never be a pass criterion in cross-solver tests
        // (checking that a loaded dataset records published `r.wall_time_s > 0` is metadata only).
        for (idx, line) in stripped.lines().enumerate() {
            let is_published_metadata_check = line.contains(".wall_time_s > 0") || line.contains(".wall_s > 0");
            if !is_published_metadata_check
                && line.contains("assert")
                && (line.contains(".elapsed()") || line.contains("wall_time") || line.contains("wall_s"))
            {
                issues.push(format!(
                    "cross_solver/{name}:{}: appears to assert on wall-clock time (prohibited in cross_solver)",
                    idx + 1
                ));
            }
        }
    }

    for orphan in data_stems.difference(&loaded_stems) {
        issues.push(format!("cross_solver/data/{orphan}.json: orphaned dataset (loaded by no cross_solver/*.rs test)"));
    }

    // Ensure non-cross_solver physics tests never pull from cross_solver/data/*.json.
    for (rel, path) in collect_integration_test_files() {
        if rel.starts_with("cross_solver/") {
            continue;
        }
        let src = fs::read_to_string(&path).unwrap_or_default();
        let stripped = strip_rust_comments(&src);
        if stripped.contains("CrossSolverDataset::load") || stripped.contains("cross_solver/data/") {
            issues.push(format!(
                "omp/tests/{rel}: non-cross_solver test loads cross_solver/data/ (keep solver comparisons in omp/tests/cross_solver/)"
            ));
        }
    }

    assert!(
        issues.is_empty(),
        "cross-solver reference integrity found {} issue(s):\n{}",
        issues.len(),
        issues.join("\n")
    );
}

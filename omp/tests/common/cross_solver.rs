//! Reusable JSON dataset loader for open public cross-solver reference benchmarks under
//! `omp/tests/cross_solver/data/*.json`.
//!
//! Metadata fields (`case`, `solver`/`solvers`, `version`, `source`, `gallery_url`, `date_read`,
//! `performance`) match the schema consumed by `scripts/omp_dev/telemetry.py::load_cross_solver_metadata()`.
//! Cross-solver comparisons report agreement with another solver (not validation), and published
//! performance figures are informational only and never asserted on.

use serde::de::DeserializeOwned;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};

/// Provenance and published-performance metadata shared across cross-solver datasets.
#[derive(Clone, Debug, Default)]
pub struct CrossSolverMeta {
    pub case: Option<String>,
    pub benchmark: Option<String>,
    pub solver: Option<String>,
    pub solvers: Vec<String>,
    pub version: Option<String>,
    pub source: Option<String>,
    pub gallery_url: Option<String>,
    pub date_read: Option<String>,
    pub performance: Option<Value>,
}

impl CrossSolverMeta {
    /// Extracts metadata fields from a parsed JSON root object without failing on optional fields
    /// or single-solver vs multi-solver variants.
    pub fn from_value(root: &Value) -> Self {
        let s = |k: &str| root.get(k).and_then(Value::as_str).map(str::to_string);
        let solvers = root
            .get("solvers")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().filter_map(Value::as_str).map(str::to_string).collect())
            .unwrap_or_default();
        Self {
            case: s("case"),
            benchmark: s("benchmark"),
            solver: s("solver"),
            solvers,
            version: s("version"),
            source: s("source"),
            gallery_url: s("gallery_url"),
            date_read: s("date_read"),
            performance: root.get("performance").cloned(),
        }
    }

    /// Human-readable solver label (`solver`, joined `solvers`, or `"unspecified"`).
    pub fn solver_label(&self) -> String {
        if let Some(s) = &self.solver {
            return s.clone();
        }
        if !self.solvers.is_empty() {
            return self.solvers.join(", ");
        }
        "unspecified".into()
    }

    /// Returns the published performance text if it is a string, or `"none published"` when absent.
    pub fn performance_text(&self) -> &str {
        self.performance.as_ref().and_then(Value::as_str).unwrap_or("none published")
    }

    /// Asserts the provenance every stored dataset records: `case` equals `stem`, and `date_read`
    /// and `performance` are non-empty strings (`performance` may read "none published").
    pub fn assert_provenance(&self, stem: &str) {
        assert_eq!(self.case.as_deref(), Some(stem), "dataset `case` must equal its file stem");
        assert!(self.date_read.as_deref().is_some_and(|s| !s.is_empty()), "dataset {stem}: `date_read` is empty");
        let performance = self.performance.as_ref().and_then(Value::as_str);
        assert!(performance.is_some_and(|s| !s.is_empty()), "dataset {stem}: `performance` is empty");
    }

    /// Asserts that the single-solver fields `solver`, `version` and `source` are non-empty.
    pub fn assert_solver_source(&self, stem: &str) {
        for (name, field) in [("solver", &self.solver), ("version", &self.version), ("source", &self.source)] {
            assert!(field.as_deref().is_some_and(|s| !s.is_empty()), "dataset {stem}: `{name}` is empty");
        }
    }
}

/// Loaded cross-solver JSON reference dataset combining normalized [`CrossSolverMeta`] with the
/// full JSON payload for flexible field, case, and array access.
#[derive(Clone, Debug)]
pub struct CrossSolverDataset {
    pub stem: String,
    pub meta: CrossSolverMeta,
    pub root: Value,
}

impl CrossSolverDataset {
    /// Loads `omp/tests/cross_solver/data/<stem>.json` (accepting `stem` with or without `.json`).
    pub fn load(stem: &str) -> Self {
        let path = data_path(stem);
        let text = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read cross-solver dataset {}: {e}", path.display()));
        let clean_stem = stem.strip_suffix(".json").unwrap_or(stem);
        Self::from_json_str(clean_stem, &text)
    }

    /// Parses a cross-solver dataset from an in-memory JSON string.
    pub fn from_json_str(stem: &str, json: &str) -> Self {
        let root: Value = serde_json::from_str(json)
            .unwrap_or_else(|e| panic!("invalid JSON in cross-solver dataset {stem}: {e}"));
        let meta = CrossSolverMeta::from_value(&root);
        Self { stem: stem.to_string(), meta, root }
    }

    /// Returns the top-level `"times"` array as `Vec<f64>` if present.
    pub fn times(&self) -> Option<Vec<f64>> {
        as_f64_vec(self.root.get("times")?)
    }

    /// Returns the JSON entry for `cases[name]`.
    pub fn case(&self, name: &str) -> Option<&Value> {
        self.root.get("cases").and_then(|c| c.get(name))
    }

    /// Traverses dot-separated keys (e.g. `"reference.comsol_fsi3.ux_mean_mm"`).
    pub fn get_path(&self, path: &str) -> Option<&Value> {
        let mut cur = &self.root;
        for seg in path.split('.') {
            cur = cur.get(seg)?;
        }
        Some(cur)
    }

    /// Reads an `f64` at a dot-separated JSON path.
    pub fn f64(&self, path: &str) -> Option<f64> {
        self.get_path(path)?.as_f64()
    }

    /// Reads an `f64` array at a dot-separated JSON path.
    pub fn f64_array(&self, path: &str) -> Option<Vec<f64>> {
        as_f64_vec(self.get_path(path)?)
    }

    /// Reads an `f64` array field `key` inside `cases[case_name]`.
    pub fn case_f64_array(&self, case_name: &str, key: &str) -> Option<Vec<f64>> {
        as_f64_vec(self.case(case_name)?.get(key)?)
    }

    /// Deserializes the entire dataset (or a typed subset struct) from `root`.
    pub fn deserialize<T: DeserializeOwned>(&self) -> T {
        serde_json::from_value(self.root.clone())
            .unwrap_or_else(|e| panic!("failed to deserialize cross-solver dataset {}: {e}", self.stem))
    }
}

/// Returns the path to `omp/tests/cross_solver/data/<stem>.json`.
pub fn data_path(stem: &str) -> PathBuf {
    let fname = if stem.ends_with(".json") { stem.to_string() } else { format!("{stem}.json") };
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("cross_solver").join("data").join(fname)
}

/// Loads and deserializes `omp/tests/cross_solver/data/<stem>.json` directly into `T`.
pub fn load_typed<T: DeserializeOwned>(stem: &str) -> T {
    let path = data_path(stem);
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read cross-solver dataset {}: {e}", path.display()));
    serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("failed to deserialize cross-solver dataset {}: {e}", path.display()))
}

/// Deserializes a dataset embedded by the caller, `parse_typed("stem", include_str!("data/stem.json"))`,
/// so that each test keeps compile-time embedding of its own dataset. `stem` is only used in messages.
pub fn parse_typed<T: DeserializeOwned>(stem: &str, json: &str) -> T {
    serde_json::from_str(json).unwrap_or_else(|e| panic!("failed to deserialize cross-solver dataset {stem}: {e}"))
}

/// Like [`parse_typed`], and also checks [`CrossSolverMeta::assert_provenance`] on the same JSON.
pub fn parse_typed_checked<T: DeserializeOwned>(stem: &str, json: &str) -> T {
    let ds = CrossSolverDataset::from_json_str(stem, json);
    ds.meta.assert_provenance(stem);
    ds.deserialize()
}

fn as_f64_vec(v: &Value) -> Option<Vec<f64>> {
    v.as_array()?.iter().map(Value::as_f64).collect()
}

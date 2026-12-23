//! What the report operations (`reliability_report`, `plc_check`) read: a model or results file, an example, or
//! (for the PLC check) a program source. Loading examples needs the example list, which lives above this crate, so the
//! front end registers the loader once.

use crate::model::Project;
use crate::run::CaseResult;
use std::sync::OnceLock;

/// A model with the results that were stored next to it (none for an example).
pub struct Target {
    pub project: Project,
    pub results: Vec<CaseResult>,
    /// the optimization / DOE and Monte Carlo results stored in the file
    pub opt: Option<crate::opt::OptimizationResult>,
    pub mc: Option<crate::opt::MonteCarloResult>,
}

/// Loads a model file, an example number or an example id.
pub type TargetLoader = fn(&str) -> Result<Target, String>;

static LOADER: OnceLock<TargetLoader> = OnceLock::new();

/// Registers the loader of models and examples. Later calls are ignored.
pub fn set_loader(f: TargetLoader) {
    let _ = LOADER.set(f);
}

/// Loads `arg` with the registered loader.
pub fn load(arg: &str) -> Result<Target, String> {
    match LOADER.get() {
        Some(f) => f(arg),
        None => Err(format!("cannot load '{arg}': this front end has no model loader")),
    }
}

/// Pretty-printed JSON with a final newline, the form of the `json` output of the reports.
pub fn pretty_line(v: &serde_json::Value) -> Result<String, String> {
    let mut s = serde_json::to_string_pretty(v).map_err(|e| e.to_string())?;
    s.push('\n');
    Ok(s)
}

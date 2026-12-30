//! Git-native semantic model and KPI diff for OpenMultiPhysics.
//!
//! Compares two OpenMultiPhysics artifacts — `.omp.json` / `.json` models, `.ompr` HDF5 or legacy
//! gzip-JSON saved result bundles, `.vtkhdf` / `.h5` files, or built-in example names / indices —
//! and produces a structured [`ModelDiff`] covering:
//!
//! * Project metadata (`name`, `description`, `format`, subassemblies, optimization / Monte Carlo
//!   configuration)
//! * [`Study`] configuration (`kind`, time stepping, solver, integrator, gravity, contact,
//!   frequency sweep, circuit / DC sweep / chemistry settings)
//! * Components matched by `name` first and then `id` (so re-indexed models diff without spurious
//!   add/remove pairs), including kind changes, renames, attribute `Value` changes, numeric deltas,
//!   function-field expressions (`fn_exprs`), notes, and geometry bindings
//! * Topology connections normalized as `CompA.iface — CompB.iface` (endpoint-order and ID
//!   independent)
//! * Shared [`GeometryAsset`] additions, removals, and structural / mesh changes
//! * [`CaseSetup`] case lists and numeric / choice parameter tables
//! * Result KPIs when both inputs carry [`CaseResult`]s: per-case scalar metrics, channel
//!   `final` / `min` / `max` statistics, modal frequencies (and damping), and spectrum peaks,
//!   flagging regressions whenever `|b - a| > abs_tol && |b - a| > rel_tol * max(|a|, |b|)`.

use crate::geom::GeometryAsset;
use crate::model::{CaseParam, CaseSetup, ChoiceCaseParam, Component, Project, Study, Value, fmt_num};
use crate::run::CaseResult;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

/// Configurable tolerances for result KPI regression detection.
///
/// Two finite scalar KPIs `a` (baseline) and `b` (candidate) agree when:
///
/// `|b - a| <= abs_tol || |b - a| <= rel_tol * max(|a|, |b|)`.
///
/// Any mismatch beyond this tolerance, or any transition between finite and non-finite values, is
/// flagged as a regression.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiffOptions {
    /// Relative tolerance for KPI comparisons (default: `1e-3`, i.e. 0.1%).
    pub rel_tol: f64,
    /// Absolute tolerance near zero (default: `1e-9`).
    pub abs_tol: f64,
}

impl Default for DiffOptions {
    fn default() -> Self {
        Self { rel_tol: 1e-3, abs_tol: 1e-9 }
    }
}

/// Loaded diff endpoint: a model plus any stored simulation case results.
#[derive(Clone, Debug)]
pub struct LoadedTarget {
    pub label: String,
    pub project: Project,
    pub results: Vec<CaseResult>,
}

/// Loads a model or saved result file (`.omp.json`, `.ompr`, `.vtkhdf`, `.h5`, legacy gzip JSON)
/// or a built-in example by ID or numeric index.
pub fn load_target(spec: &str) -> Result<LoadedTarget, String> {
    let path = Path::new(spec);
    if path.is_file() {
        let (mut project, results, _, _) = crate::run::load_file_full(path)?;
        let _ = crate::migrate::migrate(&mut project);
        return Ok(LoadedTarget { label: spec.to_string(), project, results });
    }
    if let Ok(demo) = crate::demo_registry::build_demo(spec) {
        let label = match crate::demo_registry::example_meta(spec) {
            Some((_, id, _, _)) => format!("demo:{id}"),
            None => format!("demo:{spec}"),
        };
        return Ok(LoadedTarget { label, project: demo, results: Vec::new() });
    }
    if spec.parse::<usize>().is_ok() && crate::demo_registry::example_meta("0").is_some() {
        return Err(format!("no built-in example at index {spec}"));
    }
    // Fall back to filesystem load so the caller receives the underlying I/O or parse error.
    let (mut project, results, _, _) = crate::run::load_file_full(path)?;
    let _ = crate::migrate::migrate(&mut project);
    Ok(LoadedTarget { label: spec.to_string(), project, results })
}

/// Generic single-field before/after change.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldChange {
    pub field: String,
    pub before: String,
    pub after: String,
}

/// Summary of an added or removed component.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentSummary {
    pub id: u32,
    pub name: String,
    pub kind: String,
}

/// Change to a component attribute or function-field expression.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParamChange {
    pub key: String,
    pub before: Option<String>,
    pub after: Option<String>,
    /// Numeric difference `after - before` when both sides are scalar numbers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// Relative change `(after - before) / |before|` when `|before| > 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rel_delta: Option<f64>,
}

/// Semantic change to a matched component.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ComponentChange {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub old_name: Option<String>,
    pub kind_before: String,
    pub kind_after: String,
    pub id_before: u32,
    pub id_after: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub params: Vec<ParamChange>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fn_exprs: Vec<ParamChange>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note_changed: Option<(String, String)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geom_changed: Option<(Option<String>, Option<String>)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mag_regions_changed: Option<(bool, bool)>,
}

/// Added, removed, and modified components.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ComponentDiff {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added: Vec<ComponentSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed: Vec<ComponentSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modified: Vec<ComponentChange>,
}

impl ComponentDiff {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.removed.is_empty() && self.modified.is_empty()
    }
}

/// Added and removed topology connections (`CompA.iface — CompB.iface`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConnectionDiff {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed: Vec<String>,
}

impl ConnectionDiff {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.removed.is_empty()
    }
}

/// Change to a matched [`GeometryAsset`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeometryChange {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub old_name: Option<String>,
    pub changes: Vec<FieldChange>,
}

/// Added, removed, and modified geometry assets.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GeometryDiff {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modified: Vec<GeometryChange>,
}

impl GeometryDiff {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.removed.is_empty() && self.modified.is_empty()
    }
}

/// Changes to a parametric case-setup parameter across cases.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CaseParamChange {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_changed: Option<(String, String)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub value_changes: Vec<FieldChange>,
}

/// Changes to [`CaseSetup`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CaseSetupDiff {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added_cases: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed_cases: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub case_status_changes: Vec<FieldChange>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added_params: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed_params: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub param_changes: Vec<CaseParamChange>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added_choice_params: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed_choice_params: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choice_param_changes: Vec<CaseParamChange>,
}

impl CaseSetupDiff {
    pub fn is_empty(&self) -> bool {
        self.added_cases.is_empty()
            && self.removed_cases.is_empty()
            && self.case_status_changes.is_empty()
            && self.added_params.is_empty()
            && self.removed_params.is_empty()
            && self.param_changes.is_empty()
            && self.added_choice_params.is_empty()
            && self.removed_choice_params.is_empty()
            && self.choice_param_changes.is_empty()
    }
}

/// Scalar KPI delta (metric or modal frequency / damping).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KpiDelta {
    pub label: String,
    pub unit: String,
    pub before: f64,
    pub after: f64,
    pub abs_diff: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rel_diff: Option<f64>,
    pub regression: bool,
}

/// Time-history / static channel summary delta (`final`, `min`, `max`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChannelKpiDelta {
    pub label: String,
    pub unit: String,
    pub final_before: f64,
    pub final_after: f64,
    pub final_rel_diff: Option<f64>,
    pub min_before: f64,
    pub min_after: f64,
    pub max_before: f64,
    pub max_after: f64,
    pub max_rel_diff: Option<f64>,
    pub regression: bool,
}

/// Frequency-spectrum peak delta (peak magnitude and peak frequency).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpectrumKpiDelta {
    pub label: String,
    pub unit: String,
    pub peak_before: f64,
    pub peak_after: f64,
    pub peak_rel_diff: Option<f64>,
    pub peak_freq_before: f64,
    pub peak_freq_after: f64,
    pub peak_freq_rel_diff: Option<f64>,
    pub regression: bool,
}

/// Result KPI diff for one matched simulation case.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CaseKpiDiff {
    pub case_name: String,
    pub kind_before: String,
    pub kind_after: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_before: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_after: Option<String>,
    pub error_regression: bool,
    pub wall_time_before: f64,
    pub wall_time_after: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metrics: Vec<KpiDelta>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub channels: Vec<ChannelKpiDelta>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modes: Vec<KpiDelta>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spectra: Vec<SpectrumKpiDelta>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added_metrics: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed_metrics: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added_channels: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed_channels: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added_spectra: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed_spectra: Vec<String>,
}

impl CaseKpiDiff {
    /// Total number of KPI regressions detected in this case.
    pub fn regression_count(&self) -> usize {
        usize::from(self.error_regression)
            + self.metrics.iter().filter(|m| m.regression).count()
            + self.channels.iter().filter(|c| c.regression).count()
            + self.modes.iter().filter(|m| m.regression).count()
            + self.spectra.iter().filter(|s| s.regression).count()
    }

    pub fn has_changes(&self) -> bool {
        self.error_regression
            || self.kind_before != self.kind_after
            || self.error_before != self.error_after
            || !self.added_metrics.is_empty()
            || !self.removed_metrics.is_empty()
            || !self.added_channels.is_empty()
            || !self.removed_channels.is_empty()
            || !self.added_spectra.is_empty()
            || !self.removed_spectra.is_empty()
            || self.metrics.iter().any(|m| m.abs_diff > 0.0 || m.regression)
            || self.channels.iter().any(|c| {
                !is_wall_clock_label(&c.label)
                    && (c.regression
                        || (c.final_after - c.final_before).abs() > 0.0
                        || (c.min_after - c.min_before).abs() > 0.0
                        || (c.max_after - c.max_before).abs() > 0.0)
            })
            || self.modes.iter().any(|m| m.abs_diff > 0.0 || m.regression)
            || self.spectra.iter().any(|s| {
                s.regression
                    || (s.peak_after - s.peak_before).abs() > 0.0
                    || (s.peak_freq_after - s.peak_freq_before).abs() > 0.0
            })
    }
}

/// Results comparison across all cases when both inputs contain stored [`CaseResult`]s.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ResultsDiff {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added_cases: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed_cases: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cases: Vec<CaseKpiDiff>,
    pub regression_count: usize,
}

/// Complete semantic diff between two OpenMultiPhysics models (and optional simulation results).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelDiff {
    pub left_label: String,
    pub right_label: String,
    pub options: DiffOptions,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metadata: Vec<FieldChange>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub study: Vec<FieldChange>,
    pub components: ComponentDiff,
    pub connections: ConnectionDiff,
    pub geometries: GeometryDiff,
    pub cases: CaseSetupDiff,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub results: Option<ResultsDiff>,
}

impl ModelDiff {
    /// True when no structural model differences and no result KPI changes were found.
    pub fn is_empty(&self) -> bool {
        let model_empty = self.metadata.is_empty()
            && self.study.is_empty()
            && self.components.is_empty()
            && self.connections.is_empty()
            && self.geometries.is_empty()
            && self.cases.is_empty();
        let results_empty = match &self.results {
            None => true,
            Some(r) => {
                r.added_cases.is_empty() && r.removed_cases.is_empty() && r.cases.iter().all(|c| !c.has_changes())
            }
        };
        model_empty && results_empty
    }

    /// Number of KPI items exceeding tolerance (plus newly introduced case errors).
    pub fn regression_count(&self) -> usize {
        self.results.as_ref().map(|r| r.regression_count).unwrap_or(0)
    }

    /// True if any KPI regression exceeds tolerance.
    pub fn has_regressions(&self) -> bool {
        self.regression_count() > 0
    }
}

// -------------------------------------------------------------------------------------------------
// Public diff entry points
// -------------------------------------------------------------------------------------------------

/// Computes a semantic diff between two [`Project`] models without simulation results.
pub fn diff_projects(
    left_label: &str,
    left: &Project,
    right_label: &str,
    right: &Project,
    opts: DiffOptions,
) -> ModelDiff {
    diff_full(left_label, left, &[], right_label, right, &[], opts)
}

/// Computes a semantic diff between two [`LoadedTarget`]s (model + results when present on both).
pub fn diff_targets(left: &LoadedTarget, right: &LoadedTarget, opts: DiffOptions) -> ModelDiff {
    diff_full(&left.label, &left.project, &left.results, &right.label, &right.project, &right.results, opts)
}

/// Computes a complete semantic model and KPI diff between two projects and their optional results.
pub fn diff_full(
    left_label: &str,
    left: &Project,
    left_results: &[CaseResult],
    right_label: &str,
    right: &Project,
    right_results: &[CaseResult],
    opts: DiffOptions,
) -> ModelDiff {
    let left_root = left.rooted();
    let right_root = right.rooted();
    let left = left_root.as_ref();
    let right = right_root.as_ref();

    let metadata = diff_metadata(left, right);
    let study = diff_study(&left.study, &right.study);
    let components = diff_components(left, right);
    let connections = diff_connections(left, right);
    let geometries = diff_geometries(&left.geometries, &right.geometries);
    let cases = diff_cases(&left.cases, &right.cases);
    let results = if !left_results.is_empty() && !right_results.is_empty() {
        Some(diff_results(left_results, right_results, opts))
    } else {
        None
    };

    ModelDiff {
        left_label: left_label.to_string(),
        right_label: right_label.to_string(),
        options: opts,
        metadata,
        study,
        components,
        connections,
        geometries,
        cases,
        results,
    }
}

// -------------------------------------------------------------------------------------------------
// Metadata & Study diff
// -------------------------------------------------------------------------------------------------

fn push_change(out: &mut Vec<FieldChange>, field: &str, before: String, after: String) {
    if before != after {
        out.push(FieldChange { field: field.to_string(), before, after });
    }
}

fn push_f64(out: &mut Vec<FieldChange>, field: &str, before: f64, after: f64) {
    if (before - after).abs() > 0.0 && !(before.is_nan() && after.is_nan()) {
        out.push(FieldChange { field: field.to_string(), before: fmt_num(before), after: fmt_num(after) });
    }
}

fn fmt_vec3(v: [f64; 3]) -> String {
    format!("({}, {}, {})", fmt_num(v[0]), fmt_num(v[1]), fmt_num(v[2]))
}

fn diff_metadata(a: &Project, b: &Project) -> Vec<FieldChange> {
    let mut out = Vec::new();
    push_change(&mut out, "name", a.name.clone(), b.name.clone());
    push_change(&mut out, "description", a.description.clone(), b.description.clone());
    if a.format != b.format {
        push_change(&mut out, "format", a.format.to_string(), b.format.to_string());
    }
    let sub_names = |p: &Project| -> String {
        let mut names: Vec<&str> = p.subs.iter().map(|s| s.name.as_str()).collect();
        names.sort_unstable();
        if names.is_empty() { "none".into() } else { names.join(", ") }
    };
    push_change(&mut out, "subassemblies", sub_names(a), sub_names(b));
    if a.opt != b.opt {
        let desc = |o: &Option<crate::opt::schema::OptSetup>| match o {
            None => "none".into(),
            Some(s) => {
                format!("{} var(s), {} obj(s), {} con(s)", s.vars.len(), s.objectives.len(), s.constraints.len())
            }
        };
        let (da, db) = (desc(&a.opt), desc(&b.opt));
        if da == db {
            push_change(&mut out, "opt_setup", format!("{da} (before)"), format!("{db} (modified)"));
        } else {
            push_change(&mut out, "opt_setup", da, db);
        }
    }
    if a.mc != b.mc {
        let desc = |m: &Option<crate::opt::schema::McSetup>| match m {
            None => "none".into(),
            Some(s) => {
                format!("{} sample(s), {} var(s), {} output(s)", s.settings.n_samples, s.vars.len(), s.outputs.len())
            }
        };
        let (da, db) = (desc(&a.mc), desc(&b.mc));
        if da == db {
            push_change(&mut out, "mc_setup", format!("{da} (before)"), format!("{db} (modified)"));
        } else {
            push_change(&mut out, "mc_setup", da, db);
        }
    }
    out
}

fn diff_study(a: &Study, b: &Study) -> Vec<FieldChange> {
    let mut out = Vec::new();
    push_change(&mut out, "kind", a.kind.key().into(), b.kind.key().into());
    push_f64(&mut out, "t_end", a.t_end, b.t_end);
    push_f64(&mut out, "dt", a.dt, b.dt);
    push_f64(&mut out, "out_dt", a.out_dt, b.out_dt);
    push_change(&mut out, "integrator", a.integrator.name().into(), b.integrator.name().into());
    push_change(&mut out, "max_iters", a.max_iters.to_string(), b.max_iters.to_string());
    push_f64(&mut out, "tol", a.tol, b.tol);
    if a.gravity != b.gravity {
        push_change(&mut out, "gravity", fmt_vec3(a.gravity), fmt_vec3(b.gravity));
    }
    push_change(&mut out, "n_modes", a.n_modes.to_string(), b.n_modes.to_string());
    push_change(&mut out, "damped_modal", a.damped_modal.to_string(), b.damped_modal.to_string());
    push_change(&mut out, "modal_preload", a.modal_preload.to_string(), b.modal_preload.to_string());
    push_change(&mut out, "static_nonlinear", a.static_nonlinear.to_string(), b.static_nonlinear.to_string());
    push_change(&mut out, "solver", a.linear_solver().label().into(), b.linear_solver().label().into());
    push_change(&mut out, "contact_method", a.contact_method.name().into(), b.contact_method.name().into());
    push_change(&mut out, "contact_model", a.contact_model.name().into(), b.contact_model.name().into());
    push_change(&mut out, "stiff_contact", a.stiff_contact.to_string(), b.stiff_contact.to_string());
    push_f64(&mut out, "collision_envelope", a.collision_envelope, b.collision_envelope);
    push_f64(&mut out, "collision_margin", a.collision_margin, b.collision_margin);
    push_change(&mut out, "multicore", a.multicore.name().into(), b.multicore.name().into());
    push_change(&mut out, "threads", a.threads.to_string(), b.threads.to_string());
    push_f64(&mut out, "f_min", a.f_min, b.f_min);
    push_f64(&mut out, "f_max", a.f_max, b.f_max);
    push_change(&mut out, "n_freq", a.n_freq.to_string(), b.n_freq.to_string());
    push_change(&mut out, "freq_log", a.freq_log.to_string(), b.freq_log.to_string());
    push_f64(&mut out, "loss_factor", a.loss_factor, b.loss_factor);

    // Circuit settings
    if a.circuit != b.circuit {
        push_change(&mut out, "circuit.method", a.circuit.method.name().into(), b.circuit.method.name().into());
        push_change(&mut out, "circuit.adaptive", a.circuit.adaptive.to_string(), b.circuit.adaptive.to_string());
        push_f64(&mut out, "circuit.step", a.circuit.step, b.circuit.step);
        push_f64(&mut out, "circuit.lte_reltol", a.circuit.lte_reltol, b.circuit.lte_reltol);
        push_f64(&mut out, "circuit.lte_abstol", a.circuit.lte_abstol, b.circuit.lte_abstol);
        push_f64(&mut out, "circuit.reltol", a.circuit.reltol, b.circuit.reltol);
        push_f64(&mut out, "circuit.abstol", a.circuit.abstol, b.circuit.abstol);
        push_change(&mut out, "circuit.max_iter", a.circuit.max_iter.to_string(), b.circuit.max_iter.to_string());
        push_change(&mut out, "circuit.dc_init", a.circuit.dc_init.to_string(), b.circuit.dc_init.to_string());
        push_f64(&mut out, "circuit.t_amb", a.circuit.t_amb, b.circuit.t_amb);
        push_change(
            &mut out,
            "circuit.locate_events",
            a.circuit.locate_events.to_string(),
            b.circuit.locate_events.to_string(),
        );
        push_change(
            &mut out,
            "circuit.continuation",
            a.circuit.continuation.to_string(),
            b.circuit.continuation.to_string(),
        );
        push_change(
            &mut out,
            "circuit.step_halving",
            a.circuit.step_halving.to_string(),
            b.circuit.step_halving.to_string(),
        );
    }

    // DC sweep settings
    if a.dc_sweep != b.dc_sweep {
        push_change(
            &mut out,
            "dc_sweep.primary_comp",
            a.dc_sweep.primary_comp.clone(),
            b.dc_sweep.primary_comp.clone(),
        );
        push_change(
            &mut out,
            "dc_sweep.primary_attr",
            a.dc_sweep.primary_attr.clone(),
            b.dc_sweep.primary_attr.clone(),
        );
        push_f64(&mut out, "dc_sweep.start", a.dc_sweep.start, b.dc_sweep.start);
        push_f64(&mut out, "dc_sweep.stop", a.dc_sweep.stop, b.dc_sweep.stop);
        push_change(&mut out, "dc_sweep.steps", a.dc_sweep.steps.to_string(), b.dc_sweep.steps.to_string());
        push_change(&mut out, "dc_sweep.log", a.dc_sweep.log.to_string(), b.dc_sweep.log.to_string());
        push_change(
            &mut out,
            "dc_sweep.secondary_enabled",
            a.dc_sweep.secondary_enabled.to_string(),
            b.dc_sweep.secondary_enabled.to_string(),
        );
        if a.dc_sweep.secondary_values != b.dc_sweep.secondary_values {
            let fmt_vals = |vs: &[f64]| vs.iter().map(|v| fmt_num(*v)).collect::<Vec<_>>().join(", ");
            push_change(
                &mut out,
                "dc_sweep.secondary_values",
                fmt_vals(&a.dc_sweep.secondary_values),
                fmt_vals(&b.dc_sweep.secondary_values),
            );
        }
    }

    // Chemistry settings
    if a.chem != b.chem {
        push_f64(&mut out, "chem.rtol", a.chem.rtol, b.chem.rtol);
        push_f64(&mut out, "chem.atol", a.chem.atol, b.chem.atol);
        push_f64(&mut out, "chem.ign_rise", a.chem.ign_rise, b.chem.ign_rise);
        push_change(
            &mut out,
            "chem.flame_transport",
            a.chem.flame_transport.name().into(),
            b.chem.flame_transport.name().into(),
        );
        push_f64(&mut out, "chem.flame_ratio", a.chem.flame_ratio, b.chem.flame_ratio);
        push_f64(&mut out, "chem.flame_slope", a.chem.flame_slope, b.chem.flame_slope);
        push_f64(&mut out, "chem.flame_curve", a.chem.flame_curve, b.chem.flame_curve);
    }

    out
}

// -------------------------------------------------------------------------------------------------
// Component diff (match by name first, then by id)
// -------------------------------------------------------------------------------------------------

fn geom_binding_label(p: &Project, c: &Component) -> Option<String> {
    let g = c.geom.as_ref()?;
    let asset_name = p.geometry(g.asset_id).map(|a| a.name.clone()).unwrap_or_else(|| format!("#{}", g.asset_id));
    let mut s = asset_name;
    if let Some(reg) = &g.region {
        let _ = write!(s, " [region={reg}]");
    }
    if let Some(prof) = &g.profile {
        let _ = write!(s, " [profile={prof}]");
    }
    Some(s)
}

fn value_diff(key: &str, a: Option<&Value>, b: Option<&Value>) -> Option<ParamChange> {
    if a == b {
        return None;
    }
    let (delta, rel_delta) = match (a, b) {
        (Some(Value::Num(x)), Some(Value::Num(y))) => {
            let d = y - x;
            let rd = if x.abs() > 1e-15 { Some(d / x.abs()) } else { None };
            (Some(d), rd)
        }
        (Some(Value::Int(x)), Some(Value::Int(y))) => {
            let d = (*y - *x) as f64;
            let rd = if *x != 0 { Some(d / (*x as f64).abs()) } else { None };
            (Some(d), rd)
        }
        _ => (None, None),
    };
    Some(ParamChange {
        key: key.to_string(),
        before: a.map(Value::display),
        after: b.map(Value::display),
        delta,
        rel_delta,
    })
}

fn diff_components(left: &Project, right: &Project) -> ComponentDiff {
    let mut matched_left = vec![false; left.components.len()];
    let mut matched_right = vec![false; right.components.len()];
    let mut pairs: Vec<(usize, usize)> = Vec::new();

    // Pass 1: unique name match (handles re-indexed component IDs cleanly)
    let mut right_by_name: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (j, c) in right.components.iter().enumerate() {
        right_by_name.entry(c.name.as_str()).or_default().push(j);
    }
    let mut left_name_count: BTreeMap<&str, usize> = BTreeMap::new();
    for c in &left.components {
        *left_name_count.entry(c.name.as_str()).or_insert(0) += 1;
    }
    for (i, ca) in left.components.iter().enumerate() {
        if left_name_count.get(ca.name.as_str()).copied().unwrap_or(0) == 1
            && let Some(js) = right_by_name.get(ca.name.as_str())
            && js.len() == 1
        {
            let j = js[0];
            if !matched_right[j] {
                matched_left[i] = true;
                matched_right[j] = true;
                pairs.push((i, j));
            }
        }
    }

    // Pass 2: match remaining components by ID (detects renames cleanly)
    let mut right_by_id: BTreeMap<u32, usize> = BTreeMap::new();
    for (j, c) in right.components.iter().enumerate() {
        if !matched_right[j] {
            right_by_id.insert(c.id, j);
        }
    }
    for (i, ca) in left.components.iter().enumerate() {
        if matched_left[i] {
            continue;
        }
        if let Some(&j) = right_by_id.get(&ca.id)
            && !matched_right[j]
        {
            matched_left[i] = true;
            matched_right[j] = true;
            pairs.push((i, j));
        }
    }

    let mut removed: Vec<ComponentSummary> = left
        .components
        .iter()
        .enumerate()
        .filter(|(i, _)| !matched_left[*i])
        .map(|(_, c)| ComponentSummary { id: c.id, name: c.name.clone(), kind: c.kind.clone() })
        .collect();
    removed.sort_by(|a, b| a.name.cmp(&b.name).then(a.id.cmp(&b.id)));

    let mut added: Vec<ComponentSummary> = right
        .components
        .iter()
        .enumerate()
        .filter(|(j, _)| !matched_right[*j])
        .map(|(_, c)| ComponentSummary { id: c.id, name: c.name.clone(), kind: c.kind.clone() })
        .collect();
    added.sort_by(|a, b| a.name.cmp(&b.name).then(a.id.cmp(&b.id)));

    let mut modified = Vec::new();
    for (i, j) in pairs {
        let ca = &left.components[i];
        let cb = &right.components[j];

        let old_name = (ca.name != cb.name).then(|| ca.name.clone());
        let kind_changed = ca.kind != cb.kind;

        let mut all_keys: BTreeSet<&str> = BTreeSet::new();
        all_keys.extend(ca.params.keys().map(String::as_str));
        all_keys.extend(cb.params.keys().map(String::as_str));
        let mut params = Vec::new();
        for k in all_keys {
            if let Some(ch) = value_diff(k, ca.params.get(k), cb.params.get(k)) {
                params.push(ch);
            }
        }

        let mut fn_keys: BTreeSet<&str> = BTreeSet::new();
        fn_keys.extend(ca.fn_exprs.keys().map(String::as_str));
        fn_keys.extend(cb.fn_exprs.keys().map(String::as_str));
        let mut fn_exprs = Vec::new();
        for k in fn_keys {
            let ea = ca.fn_exprs.get(k);
            let eb = cb.fn_exprs.get(k);
            if ea != eb {
                fn_exprs.push(ParamChange {
                    key: k.to_string(),
                    before: ea.cloned(),
                    after: eb.cloned(),
                    delta: None,
                    rel_delta: None,
                });
            }
        }

        let note_changed = (ca.note != cb.note).then(|| (ca.note.clone(), cb.note.clone()));
        let ga = geom_binding_label(left, ca);
        let gb = geom_binding_label(right, cb);
        let geom_changed = (ga != gb).then_some((ga, gb));
        let mag_regions_changed =
            (ca.mag_regions != cb.mag_regions).then_some((ca.mag_regions.is_some(), cb.mag_regions.is_some()));

        if old_name.is_some()
            || kind_changed
            || !params.is_empty()
            || !fn_exprs.is_empty()
            || note_changed.is_some()
            || geom_changed.is_some()
            || mag_regions_changed.is_some()
        {
            modified.push(ComponentChange {
                name: cb.name.clone(),
                old_name,
                kind_before: ca.kind.clone(),
                kind_after: cb.kind.clone(),
                id_before: ca.id,
                id_after: cb.id,
                params,
                fn_exprs,
                note_changed,
                geom_changed,
                mag_regions_changed,
            });
        }
    }
    modified.sort_by(|a, b| a.name.cmp(&b.name).then(a.id_after.cmp(&b.id_after)));

    ComponentDiff { added, removed, modified }
}

// -------------------------------------------------------------------------------------------------
// Connection diff (canonical `CompA.iface — CompB.iface`)
// -------------------------------------------------------------------------------------------------

fn canonical_connections(p: &Project) -> BTreeSet<String> {
    let comp_name = |id: u32| -> String { p.comp(id).map(|c| c.name.clone()).unwrap_or_else(|| format!("#{id}")) };
    let mut set = BTreeSet::new();
    for cn in &p.connections {
        let ea = format!("{}.{}", comp_name(cn.a.comp), cn.a.interface);
        let eb = format!("{}.{}", comp_name(cn.b.comp), cn.b.interface);
        let key = if ea <= eb { format!("{ea} — {eb}") } else { format!("{eb} — {ea}") };
        set.insert(key);
    }
    set
}

fn diff_connections(left: &Project, right: &Project) -> ConnectionDiff {
    let a = canonical_connections(left);
    let b = canonical_connections(right);
    let added = b.difference(&a).cloned().collect();
    let removed = a.difference(&b).cloned().collect();
    ConnectionDiff { added, removed }
}

// -------------------------------------------------------------------------------------------------
// GeometryAsset diff
// -------------------------------------------------------------------------------------------------

fn diff_geometries(left: &[GeometryAsset], right: &[GeometryAsset]) -> GeometryDiff {
    let mut matched_left = vec![false; left.len()];
    let mut matched_right = vec![false; right.len()];
    let mut pairs: Vec<(usize, usize)> = Vec::new();

    for (i, ga) in left.iter().enumerate() {
        if let Some(j) = right.iter().enumerate().position(|(j, gb)| !matched_right[j] && gb.name == ga.name) {
            matched_left[i] = true;
            matched_right[j] = true;
            pairs.push((i, j));
        }
    }
    for (i, ga) in left.iter().enumerate() {
        if matched_left[i] {
            continue;
        }
        if let Some(j) = right.iter().enumerate().position(|(j, gb)| !matched_right[j] && gb.id == ga.id) {
            matched_left[i] = true;
            matched_right[j] = true;
            pairs.push((i, j));
        }
    }

    let mut removed: Vec<String> = left
        .iter()
        .enumerate()
        .filter(|(i, _)| !matched_left[*i])
        .map(|(_, g)| format!("{} ({})", g.name, g.dim.name()))
        .collect();
    removed.sort();

    let mut added: Vec<String> = right
        .iter()
        .enumerate()
        .filter(|(j, _)| !matched_right[*j])
        .map(|(_, g)| format!("{} ({})", g.name, g.dim.name()))
        .collect();
    added.sort();

    let mut modified = Vec::new();
    for (i, j) in pairs {
        let ga = &left[i];
        let gb = &right[j];
        let mut changes = Vec::new();
        let old_name = (ga.name != gb.name).then(|| ga.name.clone());
        if ga.dim != gb.dim {
            push_change(&mut changes, "dim", ga.dim.name().into(), gb.dim.name().into());
        }
        if ga.plane != gb.plane {
            push_change(&mut changes, "plane", format!("{:?}", ga.plane), format!("{:?}", gb.plane));
        }
        if ga.features != gb.features {
            push_change(
                &mut changes,
                "features",
                format!("{} feature(s)", ga.features.len()),
                format!("{} feature(s) (modified)", gb.features.len()),
            );
        }
        if ga.regions != gb.regions {
            let names = |g: &GeometryAsset| {
                let rs: Vec<&str> = g.regions.iter().map(|r| r.name.as_str()).collect();
                if rs.is_empty() { "default".into() } else { rs.join(", ") }
            };
            push_change(&mut changes, "regions", names(ga), names(gb));
        }
        if ga.interfaces != gb.interfaces {
            let names = |g: &GeometryAsset| {
                let mut ns: Vec<&str> = g.interfaces.iter().map(|x| x.name.as_str()).collect();
                ns.sort_unstable();
                if ns.is_empty() { "none".into() } else { ns.join(", ") }
            };
            let (na, nb) = (names(ga), names(gb));
            if na == nb {
                push_change(&mut changes, "interfaces", format!("{na} (before)"), format!("{nb} (modified)"));
            } else {
                push_change(&mut changes, "interfaces", na, nb);
            }
        }
        if ga.mesh_spec != gb.mesh_spec {
            let fmt_mesh = |m: &Option<crate::geom::MeshSpec>| match m {
                None => "none".into(),
                Some(s) => format!(
                    "{:?} size={} min={} growth={} enabled={}",
                    s.shape,
                    fmt_num(s.size),
                    fmt_num(s.min_size),
                    fmt_num(s.growth),
                    s.enabled
                ),
            };
            push_change(&mut changes, "mesh_spec", fmt_mesh(&ga.mesh_spec), fmt_mesh(&gb.mesh_spec));
        }
        if old_name.is_some() || !changes.is_empty() {
            modified.push(GeometryChange { name: gb.name.clone(), old_name, changes });
        }
    }
    modified.sort_by(|a, b| a.name.cmp(&b.name));

    GeometryDiff { added, removed, modified }
}

// -------------------------------------------------------------------------------------------------
// CaseSetup diff
// -------------------------------------------------------------------------------------------------

fn diff_cases(a: &CaseSetup, b: &CaseSetup) -> CaseSetupDiff {
    let mut out = CaseSetupDiff::default();

    let a_names: BTreeMap<&str, (usize, bool)> =
        a.cases.iter().enumerate().map(|(i, c)| (c.name.as_str(), (i, c.active))).collect();
    let b_names: BTreeMap<&str, (usize, bool)> =
        b.cases.iter().enumerate().map(|(i, c)| (c.name.as_str(), (i, c.active))).collect();

    for c in &b.cases {
        if !a_names.contains_key(c.name.as_str()) {
            out.added_cases.push(c.name.clone());
        }
    }
    for c in &a.cases {
        if !b_names.contains_key(c.name.as_str()) {
            out.removed_cases.push(c.name.clone());
        } else if let Some(&(_, b_act)) = b_names.get(c.name.as_str())
            && c.active != b_act
        {
            out.case_status_changes.push(FieldChange {
                field: c.name.clone(),
                before: if c.active { "active" } else { "inactive" }.into(),
                after: if b_act { "active" } else { "inactive" }.into(),
            });
        }
    }

    // Numeric case parameters
    let a_params: BTreeMap<&str, &CaseParam> = a.params.iter().map(|p| (p.name.as_str(), p)).collect();
    let b_params: BTreeMap<&str, &CaseParam> = b.params.iter().map(|p| (p.name.as_str(), p)).collect();

    for (name, _) in &b_params {
        if !a_params.contains_key(name) {
            out.added_params.push((*name).to_string());
        }
    }
    for (name, pa) in &a_params {
        match b_params.get(name) {
            None => out.removed_params.push((*name).to_string()),
            Some(pb) => {
                let unit_changed = (pa.unit != pb.unit).then(|| (pa.unit.clone(), pb.unit.clone()));
                let mut value_changes = Vec::new();
                // Compare values for matched case names (plus index fallback when case count matches)
                for (cname, &(ia, _)) in &a_names {
                    if let Some(&(ib, _)) = b_names.get(cname) {
                        let va = pa.values.get(ia).copied();
                        let vb = pb.values.get(ib).copied();
                        if va != vb {
                            value_changes.push(FieldChange {
                                field: (*cname).to_string(),
                                before: va.map(fmt_num).unwrap_or_else(|| "-".into()),
                                after: vb.map(fmt_num).unwrap_or_else(|| "-".into()),
                            });
                        }
                    }
                }
                if unit_changed.is_some() || !value_changes.is_empty() {
                    out.param_changes.push(CaseParamChange { name: (*name).to_string(), unit_changed, value_changes });
                }
            }
        }
    }

    // Choice case parameters
    let a_choices: BTreeMap<&str, &ChoiceCaseParam> = a.choice_params.iter().map(|p| (p.name.as_str(), p)).collect();
    let b_choices: BTreeMap<&str, &ChoiceCaseParam> = b.choice_params.iter().map(|p| (p.name.as_str(), p)).collect();

    for (name, _) in &b_choices {
        if !a_choices.contains_key(name) {
            out.added_choice_params.push((*name).to_string());
        }
    }
    for (name, pa) in &a_choices {
        match b_choices.get(name) {
            None => out.removed_choice_params.push((*name).to_string()),
            Some(pb) => {
                let mut value_changes = Vec::new();
                for (cname, &(ia, _)) in &a_names {
                    if let Some(&(ib, _)) = b_names.get(cname) {
                        let va = pa.values.get(ia);
                        let vb = pb.values.get(ib);
                        if va != vb {
                            value_changes.push(FieldChange {
                                field: (*cname).to_string(),
                                before: va.cloned().unwrap_or_else(|| "-".into()),
                                after: vb.cloned().unwrap_or_else(|| "-".into()),
                            });
                        }
                    }
                }
                if !value_changes.is_empty() {
                    out.choice_param_changes.push(CaseParamChange {
                        name: (*name).to_string(),
                        unit_changed: None,
                        value_changes,
                    });
                }
            }
        }
    }

    out
}

// -------------------------------------------------------------------------------------------------
// Result KPI diff
// -------------------------------------------------------------------------------------------------

/// Returns `true` for non-deterministic host wall-clock timing channels (such as
/// `Solver | wall time per step`, `Solver | real-time factor`, and `energy_probe` wall-clock
/// diagnostics) that depend on machine load and are reported as informational timing deltas
/// rather than KPI regressions.
fn is_wall_clock_channel(_comp: &str, name: &str) -> bool {
    matches!(
        name,
        "wall time per step"
            | "real-time factor"
            | "real-time factor (wall time / simulated time)"
            | "real-time factor (Chrono mechanics only)"
            | "performance"
    ) || name.contains("wall time")
        || name.contains("real-time factor")
}

fn is_wall_clock_label(label: &str) -> bool {
    label.split_once(" | ").is_some_and(|(comp, name)| is_wall_clock_channel(comp, name))
}

/// Evaluates whether two scalar KPIs exceed `(rel_tol, abs_tol)`, returning `(abs_diff, rel_diff, regression)`.
fn eval_kpi_delta(before: f64, after: f64, opts: DiffOptions) -> (f64, Option<f64>, bool) {
    if !before.is_finite() || !after.is_finite() {
        let same_nan = before.is_nan() && after.is_nan();
        let same_inf =
            before.is_infinite() && after.is_infinite() && before.is_sign_positive() == after.is_sign_positive();
        let reg = !(same_nan || same_inf);
        return ((after - before).abs(), None, reg);
    }
    let abs_diff = (after - before).abs();
    let scale = before.abs().max(after.abs());
    let rel_diff = if before.abs() > opts.abs_tol {
        Some(abs_diff / before.abs())
    } else if after.abs() > opts.abs_tol {
        Some(abs_diff / after.abs())
    } else {
        Some(0.0)
    };
    let regression = abs_diff > opts.abs_tol && abs_diff > opts.rel_tol * scale;
    (abs_diff, rel_diff, regression)
}

fn channel_stats(data: &[f64]) -> Option<(f64, f64, f64)> {
    let mut fin = None;
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    let mut any = false;
    for &v in data {
        if v.is_finite() {
            any = true;
            fin = Some(v);
            mn = mn.min(v);
            mx = mx.max(v);
        }
    }
    if any {
        Some((fin.unwrap_or(0.0), mn, mx))
    } else if !data.is_empty() {
        Some((f64::NAN, f64::NAN, f64::NAN))
    } else {
        None
    }
}

fn spectrum_peak(freq: &[f64], data: &[f64]) -> Option<(f64, f64)> {
    let mut best: Option<(f64, f64)> = None;
    for (&f, &v) in freq.iter().zip(data.iter()) {
        if !f.is_finite() || !v.is_finite() {
            continue;
        }
        match best {
            None => best = Some((v, f)),
            Some((bv, _)) if v > bv => best = Some((v, f)),
            _ => {}
        }
    }
    best
}

fn diff_case_result(a: &CaseResult, b: &CaseResult, opts: DiffOptions) -> CaseKpiDiff {
    let error_regression = a.error.is_none() && b.error.is_some();

    // 1. Scalar metrics matched by (comp, name)
    let mut a_metrics: BTreeMap<(String, String), (f64, String)> = BTreeMap::new();
    for (comp, name, val, unit) in &a.metrics {
        a_metrics.insert((comp.clone(), name.clone()), (*val, unit.clone()));
    }
    let mut b_metrics: BTreeMap<(String, String), (f64, String)> = BTreeMap::new();
    for (comp, name, val, unit) in &b.metrics {
        b_metrics.insert((comp.clone(), name.clone()), (*val, unit.clone()));
    }
    let mut metrics = Vec::new();
    let mut added_metrics = Vec::new();
    let mut removed_metrics = Vec::new();
    for (k, (vb, unit_b)) in &b_metrics {
        if let Some((va, _)) = a_metrics.get(k) {
            let (abs_diff, rel_diff, regression) = eval_kpi_delta(*va, *vb, opts);
            metrics.push(KpiDelta {
                label: format!("{} | {}", k.0, k.1),
                unit: unit_b.clone(),
                before: *va,
                after: *vb,
                abs_diff,
                rel_diff,
                regression,
            });
        } else {
            added_metrics.push(format!("{} | {}", k.0, k.1));
        }
    }
    for k in a_metrics.keys() {
        if !b_metrics.contains_key(k) {
            removed_metrics.push(format!("{} | {}", k.0, k.1));
        }
    }

    // 2. Channels matched by (comp, name) -> final / min / max
    let mut a_ch: BTreeMap<(String, String), (&str, &[f64])> = BTreeMap::new();
    for (i, c) in a.channels.iter().enumerate() {
        if let Some(d) = a.data.get(i) {
            a_ch.insert((c.comp.clone(), c.name.clone()), (c.unit.as_str(), d.as_slice()));
        }
    }
    let mut b_ch: BTreeMap<(String, String), (&str, &[f64])> = BTreeMap::new();
    for (i, c) in b.channels.iter().enumerate() {
        if let Some(d) = b.data.get(i) {
            b_ch.insert((c.comp.clone(), c.name.clone()), (c.unit.as_str(), d.as_slice()));
        }
    }
    let mut channels = Vec::new();
    let mut added_channels = Vec::new();
    let mut removed_channels = Vec::new();
    for (k, (unit_b, db)) in &b_ch {
        if let Some((_, da)) = a_ch.get(k) {
            if let (Some((fa, mna, mxa)), Some((fb, mnb, mxb))) = (channel_stats(da), channel_stats(db)) {
                let (_, r_fin, reg_fin) = eval_kpi_delta(fa, fb, opts);
                let (_, r_min, reg_min) = eval_kpi_delta(mna, mnb, opts);
                let (_, r_max, reg_max) = eval_kpi_delta(mxa, mxb, opts);
                let max_rel_diff = [r_fin, r_min, r_max]
                    .into_iter()
                    .flatten()
                    .fold(None, |acc: Option<f64>, x| Some(acc.map_or(x, |m| m.max(x))));
                let timing_only = is_wall_clock_channel(&k.0, &k.1);
                channels.push(ChannelKpiDelta {
                    label: format!("{} | {}", k.0, k.1),
                    unit: (*unit_b).to_string(),
                    final_before: fa,
                    final_after: fb,
                    final_rel_diff: r_fin,
                    min_before: mna,
                    min_after: mnb,
                    max_before: mxa,
                    max_after: mxb,
                    max_rel_diff,
                    regression: !timing_only && (reg_fin || reg_min || reg_max),
                });
            }
        } else {
            added_channels.push(format!("{} | {}", k.0, k.1));
        }
    }
    for k in a_ch.keys() {
        if !b_ch.contains_key(k) {
            removed_channels.push(format!("{} | {}", k.0, k.1));
        }
    }

    // 3. Modal frequencies
    let mut modes = Vec::new();
    let n_modes = a.modes.len().min(b.modes.len());
    for i in 0..n_modes {
        let ma = &a.modes[i];
        let mb = &b.modes[i];
        let (abs_diff, rel_diff, regression) = eval_kpi_delta(ma.freq, mb.freq, opts);
        modes.push(KpiDelta {
            label: format!("Mode {} frequency", i + 1),
            unit: "Hz".into(),
            before: ma.freq,
            after: mb.freq,
            abs_diff,
            rel_diff,
            regression,
        });
        if ma.damping.abs() > 0.0 || mb.damping.abs() > 0.0 {
            let (d_abs, d_rel, d_reg) = eval_kpi_delta(ma.damping, mb.damping, opts);
            modes.push(KpiDelta {
                label: format!("Mode {} damping", i + 1),
                unit: "-".into(),
                before: ma.damping,
                after: mb.damping,
                abs_diff: d_abs,
                rel_diff: d_rel,
                regression: d_reg,
            });
        }
    }

    // 4. Spectra matched by (comp, name) -> peak value and peak frequency
    let mut a_sp: BTreeMap<(String, String), (&str, &[f64], &[f64])> = BTreeMap::new();
    for s in &a.spectra {
        a_sp.insert((s.comp.clone(), s.name.clone()), (s.unit.as_str(), s.freq.as_slice(), s.data.as_slice()));
    }
    let mut b_sp: BTreeMap<(String, String), (&str, &[f64], &[f64])> = BTreeMap::new();
    for s in &b.spectra {
        b_sp.insert((s.comp.clone(), s.name.clone()), (s.unit.as_str(), s.freq.as_slice(), s.data.as_slice()));
    }
    let mut spectra = Vec::new();
    let mut added_spectra = Vec::new();
    let mut removed_spectra = Vec::new();
    for (k, (unit_b, fb, db)) in &b_sp {
        if let Some((_, fa, da)) = a_sp.get(k) {
            if let (Some((pa, pfa)), Some((pb, pfb))) = (spectrum_peak(fa, da), spectrum_peak(fb, db)) {
                let (_, r_pk, reg_pk) = eval_kpi_delta(pa, pb, opts);
                let (_, r_pf, reg_pf) = eval_kpi_delta(pfa, pfb, opts);
                spectra.push(SpectrumKpiDelta {
                    label: format!("{} | {}", k.0, k.1),
                    unit: (*unit_b).to_string(),
                    peak_before: pa,
                    peak_after: pb,
                    peak_rel_diff: r_pk,
                    peak_freq_before: pfa,
                    peak_freq_after: pfb,
                    peak_freq_rel_diff: r_pf,
                    regression: reg_pk || reg_pf,
                });
            }
        } else {
            added_spectra.push(format!("{} | {}", k.0, k.1));
        }
    }
    for k in a_sp.keys() {
        if !b_sp.contains_key(k) {
            removed_spectra.push(format!("{} | {}", k.0, k.1));
        }
    }

    CaseKpiDiff {
        case_name: b.case_name.clone(),
        kind_before: a.kind.key().into(),
        kind_after: b.kind.key().into(),
        error_before: a.error.clone(),
        error_after: b.error.clone(),
        error_regression,
        wall_time_before: a.wall_time,
        wall_time_after: b.wall_time,
        metrics,
        channels,
        modes,
        spectra,
        added_metrics,
        removed_metrics,
        added_channels,
        removed_channels,
        added_spectra,
        removed_spectra,
    }
}

fn diff_results(left: &[CaseResult], right: &[CaseResult], opts: DiffOptions) -> ResultsDiff {
    let mut matched_left = vec![false; left.len()];
    let mut matched_right = vec![false; right.len()];
    let mut pairs: Vec<(usize, usize)> = Vec::new();

    // Pass 1: match by case_name
    for (i, ra) in left.iter().enumerate() {
        if let Some(j) = right.iter().enumerate().position(|(j, rb)| !matched_right[j] && rb.case_name == ra.case_name)
        {
            matched_left[i] = true;
            matched_right[j] = true;
            pairs.push((i, j));
        }
    }
    // Pass 2: match remaining by case index
    for (i, ra) in left.iter().enumerate() {
        if matched_left[i] {
            continue;
        }
        if let Some(j) = right.iter().enumerate().position(|(j, rb)| !matched_right[j] && rb.case == ra.case) {
            matched_left[i] = true;
            matched_right[j] = true;
            pairs.push((i, j));
        }
    }

    let removed_cases: Vec<String> =
        left.iter().enumerate().filter(|(i, _)| !matched_left[*i]).map(|(_, r)| r.case_name.clone()).collect();
    let added_cases: Vec<String> =
        right.iter().enumerate().filter(|(j, _)| !matched_right[*j]).map(|(_, r)| r.case_name.clone()).collect();

    let mut cases = Vec::with_capacity(pairs.len());
    let mut regression_count = 0usize;
    for (i, j) in pairs {
        let cdiff = diff_case_result(&left[i], &right[j], opts);
        regression_count += cdiff.regression_count();
        cases.push(cdiff);
    }

    ResultsDiff { added_cases, removed_cases, cases, regression_count }
}

// -------------------------------------------------------------------------------------------------
// Renderers: human-readable text and GitHub-flavored Markdown
// -------------------------------------------------------------------------------------------------

fn fmt_pct(rel: Option<f64>) -> String {
    match rel {
        Some(r) if r.is_finite() => format!("{:.3}%", r * 100.0),
        _ => "n/a".into(),
    }
}

fn fmt_signed_pct(rel: Option<f64>) -> String {
    match rel {
        Some(r) if r.is_finite() => format!("{:+.3}%", r * 100.0),
        _ => "n/a".into(),
    }
}

fn md_escape(s: &str) -> String {
    s.replace('|', "\\|").replace('\n', " ")
}

/// Renders a clean, terminal-friendly semantic diff report.
pub fn format_text(diff: &ModelDiff) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "=== OpenMultiPhysics Model Diff ===");
    let _ = writeln!(out, "  left  (baseline):  {}", diff.left_label);
    let _ = writeln!(out, "  right (candidate): {}", diff.right_label);
    let _ = writeln!(
        out,
        "  KPI tolerances:    rel_tol = {:.2e}, abs_tol = {:.2e}",
        diff.options.rel_tol, diff.options.abs_tol
    );

    if diff.is_empty() {
        let _ = writeln!(out, "\nNo semantic model or KPI differences found.");
        return out;
    }

    if !diff.metadata.is_empty() {
        let _ = writeln!(out, "\n-- Project Metadata --");
        for f in &diff.metadata {
            let _ = writeln!(out, "  ~ {:<18} {} -> {}", f.field, f.before, f.after);
        }
    }

    if !diff.study.is_empty() {
        let _ = writeln!(out, "\n-- Study Parameters --");
        for f in &diff.study {
            let _ = writeln!(out, "  ~ {:<24} {} -> {}", f.field, f.before, f.after);
        }
    }

    if !diff.components.is_empty() {
        let _ = writeln!(
            out,
            "\n-- Components (+{} / -{} / ~{}) --",
            diff.components.added.len(),
            diff.components.removed.len(),
            diff.components.modified.len()
        );
        for c in &diff.components.added {
            let _ = writeln!(out, "  + {} [{}] (id={})", c.name, c.kind, c.id);
        }
        for c in &diff.components.removed {
            let _ = writeln!(out, "  - {} [{}] (id={})", c.name, c.kind, c.id);
        }
        for c in &diff.components.modified {
            let rename_s = c.old_name.as_deref().map(|old| format!(" (renamed from '{old}')")).unwrap_or_default();
            let kind_s = if c.kind_before != c.kind_after {
                format!(" [kind: {} -> {}]", c.kind_before, c.kind_after)
            } else {
                format!(" [{}]", c.kind_after)
            };
            let _ = writeln!(out, "  ~ {}{rename_s}{kind_s}", c.name);
            for p in &c.params {
                let b = p.before.as_deref().unwrap_or("<default>");
                let a = p.after.as_deref().unwrap_or("<removed>");
                let delta_s = match (p.delta, p.rel_delta) {
                    (Some(d), Some(r)) => format!(" (delta {d:+.4e}, {:+.2}%)", r * 100.0),
                    (Some(d), None) => format!(" (delta {d:+.4e})"),
                    _ => String::new(),
                };
                let _ = writeln!(out, "      .{:<20} {b} -> {a}{delta_s}", p.key);
            }
            for p in &c.fn_exprs {
                let b = p.before.as_deref().unwrap_or("<none>");
                let a = p.after.as_deref().unwrap_or("<none>");
                let _ = writeln!(out, "      .fn_expr[{}]  {b} -> {a}", p.key);
            }
            if let Some((na, nb)) = &c.note_changed {
                let _ = writeln!(out, "      .note                {na:?} -> {nb:?}");
            }
            if let Some((ga, gb)) = &c.geom_changed {
                let _ = writeln!(
                    out,
                    "      .geometry            {} -> {}",
                    ga.as_deref().unwrap_or("<none>"),
                    gb.as_deref().unwrap_or("<none>")
                );
            }
            if let Some((ma, mb)) = c.mag_regions_changed {
                let _ = writeln!(out, "      .mag_regions         present={ma} -> present={mb} (modified)");
            }
        }
    }

    if !diff.connections.is_empty() {
        let _ = writeln!(
            out,
            "\n-- Connections (+{} / -{}) --",
            diff.connections.added.len(),
            diff.connections.removed.len()
        );
        for c in &diff.connections.added {
            let _ = writeln!(out, "  + {c}");
        }
        for c in &diff.connections.removed {
            let _ = writeln!(out, "  - {c}");
        }
    }

    if !diff.geometries.is_empty() {
        let _ = writeln!(
            out,
            "\n-- Geometry Assets (+{} / -{} / ~{}) --",
            diff.geometries.added.len(),
            diff.geometries.removed.len(),
            diff.geometries.modified.len()
        );
        for g in &diff.geometries.added {
            let _ = writeln!(out, "  + {g}");
        }
        for g in &diff.geometries.removed {
            let _ = writeln!(out, "  - {g}");
        }
        for g in &diff.geometries.modified {
            let ren = g.old_name.as_deref().map(|o| format!(" (renamed from '{o}')")).unwrap_or_default();
            let _ = writeln!(out, "  ~ {}{ren}", g.name);
            for ch in &g.changes {
                let _ = writeln!(out, "      .{:<16} {} -> {}", ch.field, ch.before, ch.after);
            }
        }
    }

    if !diff.cases.is_empty() {
        let _ = writeln!(out, "\n-- Case Setup --");
        for c in &diff.cases.added_cases {
            let _ = writeln!(out, "  + case '{c}'");
        }
        for c in &diff.cases.removed_cases {
            let _ = writeln!(out, "  - case '{c}'");
        }
        for c in &diff.cases.case_status_changes {
            let _ = writeln!(out, "  ~ case '{}': {} -> {}", c.field, c.before, c.after);
        }
        for p in &diff.cases.added_params {
            let _ = writeln!(out, "  + param [{p}]");
        }
        for p in &diff.cases.removed_params {
            let _ = writeln!(out, "  - param [{p}]");
        }
        for p in &diff.cases.param_changes {
            let _ = writeln!(out, "  ~ param [{}]", p.name);
            if let Some((ua, ub)) = &p.unit_changed {
                let _ = writeln!(out, "      unit: '{ua}' -> '{ub}'");
            }
            for vc in &p.value_changes {
                let _ = writeln!(out, "      {}: {} -> {}", vc.field, vc.before, vc.after);
            }
        }
        for p in &diff.cases.added_choice_params {
            let _ = writeln!(out, "  + choice param [{p}]");
        }
        for p in &diff.cases.removed_choice_params {
            let _ = writeln!(out, "  - choice param [{p}]");
        }
        for p in &diff.cases.choice_param_changes {
            let _ = writeln!(out, "  ~ choice param [{}]", p.name);
            for vc in &p.value_changes {
                let _ = writeln!(out, "      {}: {} -> {}", vc.field, vc.before, vc.after);
            }
        }
    }

    if let Some(res) = &diff.results {
        let _ = writeln!(out, "\n-- Results & KPI Comparison ({} regression(s)) --", res.regression_count);
        for c in &res.added_cases {
            let _ = writeln!(out, "  + result case '{c}'");
        }
        for c in &res.removed_cases {
            let _ = writeln!(out, "  - result case '{c}'");
        }
        for c in &res.cases {
            let _ = writeln!(
                out,
                "\n  Case '{}' ({} -> {}, wall {:.2}s -> {:.2}s, {} regression(s)):",
                c.case_name,
                c.kind_before,
                c.kind_after,
                c.wall_time_before,
                c.wall_time_after,
                c.regression_count()
            );
            if c.error_before != c.error_after {
                let flag = if c.error_regression { " [REGRESSION]" } else { "" };
                let _ = writeln!(out, "    error: {:?} -> {:?}{flag}", c.error_before, c.error_after);
            }
            if !c.metrics.is_empty() {
                let _ = writeln!(out, "    Metrics:");
                for m in &c.metrics {
                    let flag = if m.regression { "REGRESS" } else { "OK" };
                    let _ = writeln!(
                        out,
                        "      [{flag:<7}] {:<38} {:>12} -> {:>12} {:<8} (rel {})",
                        m.label,
                        fmt_num(m.before),
                        fmt_num(m.after),
                        m.unit,
                        fmt_pct(m.rel_diff)
                    );
                }
            }
            if !c.modes.is_empty() {
                let _ = writeln!(out, "    Modes:");
                for m in &c.modes {
                    let flag = if m.regression { "REGRESS" } else { "OK" };
                    let _ = writeln!(
                        out,
                        "      [{flag:<7}] {:<38} {:>12} -> {:>12} {:<8} (rel {})",
                        m.label,
                        fmt_num(m.before),
                        fmt_num(m.after),
                        m.unit,
                        fmt_pct(m.rel_diff)
                    );
                }
            }
            if !c.spectra.is_empty() {
                let _ = writeln!(out, "    Spectra Peaks:");
                for s in &c.spectra {
                    let flag = if s.regression { "REGRESS" } else { "OK" };
                    let _ = writeln!(
                        out,
                        "      [{flag:<7}] {:<34} peak {} -> {} {} ({}) @ {} -> {} Hz ({})",
                        s.label,
                        fmt_num(s.peak_before),
                        fmt_num(s.peak_after),
                        s.unit,
                        fmt_pct(s.peak_rel_diff),
                        fmt_num(s.peak_freq_before),
                        fmt_num(s.peak_freq_after),
                        fmt_pct(s.peak_freq_rel_diff)
                    );
                }
            }
            if !c.channels.is_empty() {
                let changed_or_reg: Vec<&ChannelKpiDelta> = c
                    .channels
                    .iter()
                    .filter(|ch| {
                        ch.regression
                            || ch.max_rel_diff.is_some_and(|r| r > 1e-12)
                            || (ch.final_after - ch.final_before).abs() > 0.0
                    })
                    .collect();
                let unchanged = c.channels.len().saturating_sub(changed_or_reg.len());
                let _ = writeln!(out, "    Channels ({} compared, {} unchanged):", c.channels.len(), unchanged);
                for ch in changed_or_reg {
                    let flag = if ch.regression {
                        "REGRESS"
                    } else if is_wall_clock_label(&ch.label) {
                        "INFO"
                    } else {
                        "OK"
                    };
                    let _ = writeln!(
                        out,
                        "      [{flag:<7}] {:<34} final {} -> {} {} | range [{}, {}] -> [{}, {}] (max rel {})",
                        ch.label,
                        fmt_num(ch.final_before),
                        fmt_num(ch.final_after),
                        ch.unit,
                        fmt_num(ch.min_before),
                        fmt_num(ch.max_before),
                        fmt_num(ch.min_after),
                        fmt_num(ch.max_after),
                        fmt_pct(ch.max_rel_diff)
                    );
                }
            }
            for s in &c.added_metrics {
                let _ = writeln!(out, "      + metric  {s}");
            }
            for s in &c.removed_metrics {
                let _ = writeln!(out, "      - metric  {s}");
            }
            for s in &c.added_channels {
                let _ = writeln!(out, "      + channel {s}");
            }
            for s in &c.removed_channels {
                let _ = writeln!(out, "      - channel {s}");
            }
            for s in &c.added_spectra {
                let _ = writeln!(out, "      + spectrum {s}");
            }
            for s in &c.removed_spectra {
                let _ = writeln!(out, "      - spectrum {s}");
            }
        }
    }

    out
}

/// Renders a GitHub-flavored Markdown diff report suitable for pull-request reviews.
pub fn format_markdown(diff: &ModelDiff) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "## OpenMultiPhysics Semantic Diff\n");
    let _ = writeln!(out, "- **Baseline:** `{}`", diff.left_label);
    let _ = writeln!(out, "- **Candidate:** `{}`", diff.right_label);
    let _ = writeln!(
        out,
        "- **KPI Tolerance:** `rel_tol = {:.2e}`, `abs_tol = {:.2e}`",
        diff.options.rel_tol, diff.options.abs_tol
    );
    if let Some(res) = &diff.results {
        let status = if res.regression_count == 0 {
            "Meets criterion (0 regressions)".to_string()
        } else {
            format!("Outside criterion ({} regression(s))", res.regression_count)
        };
        let _ = writeln!(out, "- **KPI Status:** **{status}**");
    }

    if diff.is_empty() {
        let _ = writeln!(out, "\n_No semantic model or KPI differences found._");
        return out;
    }

    if !diff.metadata.is_empty() {
        let _ = writeln!(out, "\n### Project Metadata\n");
        let _ = writeln!(out, "| Field | Baseline | Candidate |");
        let _ = writeln!(out, "|---|---|---|");
        for f in &diff.metadata {
            let _ = writeln!(out, "| `{}` | {} | {} |", md_escape(&f.field), md_escape(&f.before), md_escape(&f.after));
        }
    }

    if !diff.study.is_empty() {
        let _ = writeln!(out, "\n### Study Parameters\n");
        let _ = writeln!(out, "| Parameter | Baseline | Candidate |");
        let _ = writeln!(out, "|---|---|---|");
        for f in &diff.study {
            let _ =
                writeln!(out, "| `{}` | `{}` | `{}` |", md_escape(&f.field), md_escape(&f.before), md_escape(&f.after));
        }
    }

    if !diff.components.is_empty() {
        let _ = writeln!(
            out,
            "\n### Components (+{} / -{} / ~{})\n",
            diff.components.added.len(),
            diff.components.removed.len(),
            diff.components.modified.len()
        );
        if !diff.components.added.is_empty() || !diff.components.removed.is_empty() {
            let _ = writeln!(out, "| Change | Component | Kind | ID |");
            let _ = writeln!(out, "|---|---|---|---|");
            for c in &diff.components.added {
                let _ = writeln!(out, "| Added | `{}` | `{}` | {} |", md_escape(&c.name), md_escape(&c.kind), c.id);
            }
            for c in &diff.components.removed {
                let _ = writeln!(out, "| Removed | `{}` | `{}` | {} |", md_escape(&c.name), md_escape(&c.kind), c.id);
            }
            let _ = writeln!(out);
        }
        if !diff.components.modified.is_empty() {
            let _ = writeln!(out, "| Component | Attribute | Baseline | Candidate | Delta |");
            let _ = writeln!(out, "|---|---|---|---|---|");
            for c in &diff.components.modified {
                if let Some(old) = &c.old_name {
                    let _ = writeln!(
                        out,
                        "| `{}` | _(renamed)_ | `{}` | `{}` | - |",
                        md_escape(&c.name),
                        md_escape(old),
                        md_escape(&c.name)
                    );
                }
                if c.kind_before != c.kind_after {
                    let _ = writeln!(
                        out,
                        "| `{}` | _(kind)_ | `{}` | `{}` | - |",
                        md_escape(&c.name),
                        md_escape(&c.kind_before),
                        md_escape(&c.kind_after)
                    );
                }
                for p in &c.params {
                    let delta = match (p.delta, p.rel_delta) {
                        (Some(d), Some(r)) => format!("{d:+.4e} ({})", fmt_signed_pct(Some(r))),
                        (Some(d), None) => format!("{d:+.4e}"),
                        _ => "-".into(),
                    };
                    let _ = writeln!(
                        out,
                        "| `{}` | `{}` | `{}` | `{}` | {} |",
                        md_escape(&c.name),
                        md_escape(&p.key),
                        md_escape(p.before.as_deref().unwrap_or("<default>")),
                        md_escape(p.after.as_deref().unwrap_or("<removed>")),
                        delta
                    );
                }
                for p in &c.fn_exprs {
                    let _ = writeln!(
                        out,
                        "| `{}` | `fn_expr[{}]` | `{}` | `{}` | - |",
                        md_escape(&c.name),
                        md_escape(&p.key),
                        md_escape(p.before.as_deref().unwrap_or("<none>")),
                        md_escape(p.after.as_deref().unwrap_or("<none>"))
                    );
                }
                if let Some((ga, gb)) = &c.geom_changed {
                    let _ = writeln!(
                        out,
                        "| `{}` | _(geometry)_ | `{}` | `{}` | - |",
                        md_escape(&c.name),
                        md_escape(ga.as_deref().unwrap_or("<none>")),
                        md_escape(gb.as_deref().unwrap_or("<none>"))
                    );
                }
                if let Some((na, nb)) = &c.note_changed {
                    let _ = writeln!(
                        out,
                        "| `{}` | _(note)_ | {} | {} | - |",
                        md_escape(&c.name),
                        md_escape(na),
                        md_escape(nb)
                    );
                }
                if let Some((ma, mb)) = c.mag_regions_changed {
                    let _ =
                        writeln!(out, "| `{}` | _(mag_regions)_ | `{ma}` | `{mb}` | modified |", md_escape(&c.name));
                }
            }
        }
    }

    if !diff.connections.is_empty() {
        let _ = writeln!(
            out,
            "\n### Connections (+{} / -{})\n",
            diff.connections.added.len(),
            diff.connections.removed.len()
        );
        let _ = writeln!(out, "| Change | Connection |");
        let _ = writeln!(out, "|---|---|");
        for c in &diff.connections.added {
            let _ = writeln!(out, "| Added | `{}` |", md_escape(c));
        }
        for c in &diff.connections.removed {
            let _ = writeln!(out, "| Removed | `{}` |", md_escape(c));
        }
    }

    if !diff.geometries.is_empty() {
        let _ = writeln!(
            out,
            "\n### Geometry Assets (+{} / -{} / ~{})\n",
            diff.geometries.added.len(),
            diff.geometries.removed.len(),
            diff.geometries.modified.len()
        );
        let _ = writeln!(out, "| Asset | Field | Baseline | Candidate |");
        let _ = writeln!(out, "|---|---|---|---|");
        for g in &diff.geometries.added {
            let _ = writeln!(out, "| `{}` | _(added)_ | - | present |", md_escape(g));
        }
        for g in &diff.geometries.removed {
            let _ = writeln!(out, "| `{}` | _(removed)_ | present | - |", md_escape(g));
        }
        for g in &diff.geometries.modified {
            if let Some(old) = &g.old_name {
                let _ = writeln!(
                    out,
                    "| `{}` | _(renamed)_ | `{}` | `{}` |",
                    md_escape(&g.name),
                    md_escape(old),
                    md_escape(&g.name)
                );
            }
            for ch in &g.changes {
                let _ = writeln!(
                    out,
                    "| `{}` | `{}` | `{}` | `{}` |",
                    md_escape(&g.name),
                    md_escape(&ch.field),
                    md_escape(&ch.before),
                    md_escape(&ch.after)
                );
            }
        }
    }

    if !diff.cases.is_empty() {
        let _ = writeln!(out, "\n### Case Setup\n");
        let _ = writeln!(out, "| Item | Detail | Baseline | Candidate |");
        let _ = writeln!(out, "|---|---|---|---|");
        for c in &diff.cases.added_cases {
            let _ = writeln!(out, "| Case `{}` | added | - | present |", md_escape(c));
        }
        for c in &diff.cases.removed_cases {
            let _ = writeln!(out, "| Case `{}` | removed | present | - |", md_escape(c));
        }
        for c in &diff.cases.case_status_changes {
            let _ = writeln!(out, "| Case `{}` | status | {} | {} |", md_escape(&c.field), c.before, c.after);
        }
        for p in &diff.cases.added_params {
            let _ = writeln!(out, "| Param `[{}]` | added | - | present |", md_escape(p));
        }
        for p in &diff.cases.removed_params {
            let _ = writeln!(out, "| Param `[{}]` | removed | present | - |", md_escape(p));
        }
        for p in &diff.cases.param_changes {
            if let Some((ua, ub)) = &p.unit_changed {
                let _ = writeln!(
                    out,
                    "| Param `[{}]` | unit | `{}` | `{}` |",
                    md_escape(&p.name),
                    md_escape(ua),
                    md_escape(ub)
                );
            }
            for vc in &p.value_changes {
                let _ = writeln!(
                    out,
                    "| Param `[{}]` | `{}` | `{}` | `{}` |",
                    md_escape(&p.name),
                    md_escape(&vc.field),
                    md_escape(&vc.before),
                    md_escape(&vc.after)
                );
            }
        }
        for p in &diff.cases.added_choice_params {
            let _ = writeln!(out, "| Choice `[{}]` | added | - | present |", md_escape(p));
        }
        for p in &diff.cases.removed_choice_params {
            let _ = writeln!(out, "| Choice `[{}]` | removed | present | - |", md_escape(p));
        }
        for p in &diff.cases.choice_param_changes {
            for vc in &p.value_changes {
                let _ = writeln!(
                    out,
                    "| Choice `[{}]` | `{}` | `{}` | `{}` |",
                    md_escape(&p.name),
                    md_escape(&vc.field),
                    md_escape(&vc.before),
                    md_escape(&vc.after)
                );
            }
        }
    }

    if let Some(res) = &diff.results {
        let _ = writeln!(out, "\n### Results & KPI Deltas ({} regression(s))\n", res.regression_count);
        for c in &res.cases {
            let _ = writeln!(
                out,
                "#### Case `{}` ({} -> {}, wall {:.2}s -> {:.2}s)\n",
                md_escape(&c.case_name),
                c.kind_before,
                c.kind_after,
                c.wall_time_before,
                c.wall_time_after
            );
            if c.error_before != c.error_after {
                let tag = if c.error_regression { "**REGRESSION**" } else { "changed" };
                let _ = writeln!(out, "- **Run error ({tag}):** `{:?}` -> `{:?}`\n", c.error_before, c.error_after);
            }
            if !c.metrics.is_empty() || !c.modes.is_empty() {
                let _ = writeln!(out, "| Kind | KPI | Unit | Baseline | Candidate | Rel Diff | Status |");
                let _ = writeln!(out, "|---|---|---|---:|---:|---:|---|");
                for m in &c.metrics {
                    let st = if m.regression { "REGRESS" } else { "OK" };
                    let _ = writeln!(
                        out,
                        "| Metric | `{}` | {} | {} | {} | {} | {} |",
                        md_escape(&m.label),
                        md_escape(&m.unit),
                        fmt_num(m.before),
                        fmt_num(m.after),
                        fmt_pct(m.rel_diff),
                        st
                    );
                }
                for m in &c.modes {
                    let st = if m.regression { "REGRESS" } else { "OK" };
                    let _ = writeln!(
                        out,
                        "| Modal | `{}` | {} | {} | {} | {} | {} |",
                        md_escape(&m.label),
                        md_escape(&m.unit),
                        fmt_num(m.before),
                        fmt_num(m.after),
                        fmt_pct(m.rel_diff),
                        st
                    );
                }
                let _ = writeln!(out);
            }
            if !c.spectra.is_empty() {
                let _ = writeln!(out, "| Spectrum | Unit | Peak (Base -> Cand) | Peak Rel | Peak Freq [Hz] | Status |");
                let _ = writeln!(out, "|---|---|---|---:|---|---|");
                for s in &c.spectra {
                    let st = if s.regression { "REGRESS" } else { "OK" };
                    let _ = writeln!(
                        out,
                        "| `{}` | {} | {} -> {} | {} | {} -> {} | {} |",
                        md_escape(&s.label),
                        md_escape(&s.unit),
                        fmt_num(s.peak_before),
                        fmt_num(s.peak_after),
                        fmt_pct(s.peak_rel_diff),
                        fmt_num(s.peak_freq_before),
                        fmt_num(s.peak_freq_after),
                        st
                    );
                }
                let _ = writeln!(out);
            }
            let shown_ch: Vec<&ChannelKpiDelta> = c
                .channels
                .iter()
                .filter(|ch| {
                    ch.regression
                        || ch.max_rel_diff.is_some_and(|r| r > 1e-12)
                        || (ch.final_after - ch.final_before).abs() > 0.0
                })
                .collect();
            if !shown_ch.is_empty() {
                let _ =
                    writeln!(out, "| Channel | Unit | Final (Base -> Cand) | Min -> Max (Cand) | Max Rel | Status |");
                let _ = writeln!(out, "|---|---|---|---|---:|---|");
                for ch in shown_ch {
                    let st = if ch.regression {
                        "REGRESS"
                    } else if is_wall_clock_label(&ch.label) {
                        "INFO"
                    } else {
                        "OK"
                    };
                    let _ = writeln!(
                        out,
                        "| `{}` | {} | {} -> {} | [{}, {}] | {} | {} |",
                        md_escape(&ch.label),
                        md_escape(&ch.unit),
                        fmt_num(ch.final_before),
                        fmt_num(ch.final_after),
                        fmt_num(ch.min_after),
                        fmt_num(ch.max_after),
                        fmt_pct(ch.max_rel_diff),
                        st
                    );
                }
                let _ = writeln!(out);
            }
        }
    }

    out
}

// -------------------------------------------------------------------------------------------------
// Unit tests
// -------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Case, CaseParam, Project, StudyKind, Value};
    use crate::run::{CaseResult, ChannelMeta, Mode};
    use crate::wbm_link::Spectrum;

    fn sample_project() -> Project {
        let mut p = Project { name: "RC Circuit".into(), ..Default::default() };
        let v = p.add("el_vsource", [0.0, 0.0]);
        let r = p.add("el_resistor", [100.0, 0.0]);
        let c = p.add("el_capacitor", [200.0, 0.0]);
        p.rename(v, "V1");
        p.rename(r, "R1");
        p.rename(c, "C1");
        p.set(r, "r", Value::Num(1000.0));
        p.set(c, "c", Value::Num(1e-6));
        p.connect((v, "p"), (r, "p"));
        p.connect((r, "n"), (c, "p"));
        p.study.kind = StudyKind::Transient;
        p.study.t_end = 5e-3;
        p.study.dt = 1e-5;
        p
    }

    fn dummy_result(case_name: &str, v_final: f64, f1: f64, tl_peak: f64, metric_v: f64) -> CaseResult {
        let p = Project::default();
        let mut r = crate::run::empty_result(&p, 0);
        r.case_name = case_name.into();
        r.channels = vec![ChannelMeta { comp: "C1".into(), name: "voltage".into(), unit: "V".into() }];
        r.time = vec![0.0, 1e-3, 5e-3];
        r.data = vec![vec![0.0, 0.632 * v_final, v_final]];
        r.modes = vec![Mode { freq: f1, damping: 0.01, eff_mass: [0.0; 3], frames: vec![] }];
        r.spectra = vec![Spectrum {
            comp: "Source".into(),
            name: "transmission loss".into(),
            unit: "dB".into(),
            freq: vec![100.0, 290.0, 500.0],
            data: vec![2.0, tl_peak, 3.0],
        }];
        r.metrics = vec![("Loop".into(), "COP".into(), metric_v, "-".into())];
        r.wall_time = 0.25;
        r
    }

    #[test]
    fn identical_models_have_empty_diff() {
        let a = sample_project();
        let b = a.clone();
        let d = diff_projects("a.omp.json", &a, "b.omp.json", &b, DiffOptions::default());
        assert!(d.is_empty(), "expected empty diff, got:\n{}", format_text(&d));
        assert!(!d.has_regressions());
    }

    #[test]
    fn reindexed_components_match_by_name_and_normalize_connections() {
        let a = sample_project();
        let mut b = sample_project();
        // Shift every component ID by +100 and flip connection endpoint ordering
        for comp in &mut b.components {
            comp.id += 100;
        }
        for cn in &mut b.connections {
            cn.a.comp += 100;
            cn.b.comp += 100;
            std::mem::swap(&mut cn.a, &mut cn.b);
        }
        // Change R1 resistance from 1000 -> 2000 Ohm
        let r_id = b.components.iter().find(|c| c.name == "R1").unwrap().id;
        b.set(r_id, "r", Value::Num(2000.0));

        let d = diff_projects("base", &a, "reindexed", &b, DiffOptions::default());
        assert!(d.components.added.is_empty());
        assert!(d.components.removed.is_empty());
        assert!(d.connections.is_empty(), "connections should be order/ID invariant: {:?}", d.connections);
        assert_eq!(d.components.modified.len(), 1);
        let m = &d.components.modified[0];
        assert_eq!(m.name, "R1");
        assert!(m.old_name.is_none());
        assert_eq!(m.params.len(), 1);
        assert_eq!(m.params[0].key, "r");
        assert_eq!(m.params[0].delta, Some(1000.0));
        assert_eq!(m.params[0].rel_delta, Some(1.0));
    }

    #[test]
    fn renamed_component_matches_by_id() {
        let a = sample_project();
        let mut b = sample_project();
        let r_id = b.components.iter().find(|c| c.name == "R1").unwrap().id;
        b.rename(r_id, "R_series");

        let d = diff_projects("a", &a, "b", &b, DiffOptions::default());
        assert!(d.components.added.is_empty());
        assert!(d.components.removed.is_empty());
        assert_eq!(d.components.modified.len(), 1);
        assert_eq!(d.components.modified[0].name, "R_series");
        assert_eq!(d.components.modified[0].old_name.as_deref(), Some("R1"));
    }

    #[test]
    fn study_and_case_setup_diffs_are_captured() {
        let mut a = sample_project();
        let mut b = sample_project();
        a.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
        a.cases.params = vec![CaseParam {
            name: "R_val".into(),
            unit: "Ohm".into(),
            description: String::new(),
            values: vec![1000.0],
        }];
        b.cases.cases =
            vec![Case { name: "Nominal".into(), active: true }, Case { name: "HighR".into(), active: true }];
        b.cases.params = vec![CaseParam {
            name: "R_val".into(),
            unit: "Ohm".into(),
            description: String::new(),
            values: vec![1200.0, 2000.0],
        }];
        b.study.dt = 2e-5;

        let d = diff_projects("a", &a, "b", &b, DiffOptions::default());
        assert!(d.study.iter().any(|s| s.field == "dt"));
        assert_eq!(d.cases.added_cases, vec!["HighR"]);
        assert_eq!(d.cases.param_changes.len(), 1);
        assert_eq!(d.cases.param_changes[0].value_changes.len(), 1);
    }

    #[test]
    fn kpi_diff_detects_regressions_and_renders_all_formats() {
        let p = sample_project();
        let ra = vec![dummy_result("Case 1", 5.0, 10.0, 13.2, 2.84)];
        // Within 1e-3 tolerance -> no regression
        let rb_ok = vec![dummy_result("Case 1", 5.002, 10.005, 13.205, 2.841)];
        let d_ok = diff_full("a.ompr", &p, &ra, "b_ok.ompr", &p, &rb_ok, DiffOptions::default());
        assert!(!d_ok.has_regressions(), "unexpected regression:\n{}", format_text(&d_ok));

        // Exceeds 1e-3 tolerance on channel, mode, spectrum, and metric -> 4 regressions
        let rb_bad = vec![dummy_result("Case 1", 5.10, 10.50, 14.0, 2.50)];
        let d_bad = diff_full("a.ompr", &p, &ra, "b_bad.ompr", &p, &rb_bad, DiffOptions::default());
        assert_eq!(d_bad.regression_count(), 4);
        assert!(d_bad.has_regressions());

        let txt = format_text(&d_bad);
        assert!(txt.contains("REGRESS"));
        let md = format_markdown(&d_bad);
        assert!(md.contains("Outside criterion (4 regression(s))"));
        let json = serde_json::to_string_pretty(&d_bad).expect("json serialize");
        assert!(json.contains("\"regression_count\": 4"));
    }

    #[test]
    fn wall_clock_solver_channels_are_informational_and_do_not_trigger_regressions() {
        let p = sample_project();
        let mut ra = dummy_result("Case 1", 5.0, 10.0, 13.2, 2.84);
        let mut rb = dummy_result("Case 1", 5.0, 10.0, 13.2, 2.84);

        for (r, dt_wall, rtf, probe_rtf) in [(&mut ra, 1.0e-4, 0.25, 0.25), (&mut rb, 5.0e-4, 1.50, 1.50)] {
            r.channels.push(ChannelMeta { comp: "Solver".into(), name: "wall time per step".into(), unit: "s".into() });
            r.data.push(vec![dt_wall, dt_wall * 1.1, dt_wall]);
            r.channels.push(ChannelMeta { comp: "Solver".into(), name: "real-time factor".into(), unit: "-".into() });
            r.data.push(vec![rtf, rtf * 1.1, rtf]);
            r.channels.push(ChannelMeta {
                comp: "Energy Monitor".into(),
                name: "real-time factor (wall time / simulated time)".into(),
                unit: "-".into(),
            });
            r.data.push(vec![probe_rtf, probe_rtf * 1.1, probe_rtf]);
        }

        let d_same_phys =
            diff_full("base.ompr", &p, &[ra.clone()], "cand.ompr", &p, &[rb.clone()], DiffOptions::default());
        assert_eq!(d_same_phys.regression_count(), 0);
        assert!(!d_same_phys.has_regressions());
        assert!(
            d_same_phys.is_empty(),
            "wall-clock-only diffs should report empty semantic diff:\n{}",
            format_text(&d_same_phys)
        );
        let case_diff = &d_same_phys.results.as_ref().unwrap().cases[0];
        assert!(case_diff.channels.iter().any(|c| c.label == "Solver | wall time per step" && !c.regression));
        assert!(case_diff.channels.iter().any(|c| c.label == "Solver | real-time factor" && !c.regression));

        // When a real physics channel regresses alongside timing jitter, only the physics channel counts.
        rb.data[0] = vec![0.0, 0.632 * 5.25, 5.25];
        let d_phys_reg = diff_full("base.ompr", &p, &[ra], "cand_reg.ompr", &p, &[rb], DiffOptions::default());
        assert_eq!(d_phys_reg.regression_count(), 1);
        let txt = format_text(&d_phys_reg);
        assert!(txt.contains("[INFO   ] Solver | wall time per step"), "{txt}");
        assert!(txt.contains("[INFO   ] Solver | real-time factor"), "{txt}");
        assert!(txt.contains("[REGRESS] C1 | voltage"), "{txt}");
        let md = format_markdown(&d_phys_reg);
        assert!(md.contains("Outside criterion (1 regression(s))"), "{md}");
        assert!(md.contains("| `Solver \\| wall time per step` |"), "{md}");
    }
}

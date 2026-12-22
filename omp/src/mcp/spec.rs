//! `requirements.json`: a machine-readable specification of what a model must achieve (requirements spec).
//!
//! The schema is documented in `omp/examples/requirements/requirements_schema.json`. This module parses a spec from JSON with
//! messages that name the offending field, checks everything that can be checked without a model (units, bounds,
//! measurement expressions, goals) and derives from it the arguments of the existing optimization tools
//! (`define_optimization`, `run_optimization`) and the acceptance checks evaluated on the results of a run.

use crate::run::CaseResult;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as Json, json};

/// Version of the spec format written by this build.
pub const SCHEMA_VERSION: u32 = 1;

/// Physics areas a spec may name in `physics_scope` (others are accepted with a warning).
pub const KNOWN_SCOPES: &[&str] = &[
    "mechanics",
    "multibody",
    "structural",
    "thermal",
    "electrical",
    "circuit",
    "magnetics",
    "gas",
    "refrigeration",
    "cfd",
    "acoustics",
    "chemistry",
    "control",
    "vehicle",
    "hydraulics",
    "fatigue",
    "cad",
];

const GOALS_TARGET: &[&str] = &["minimize", "maximize", "equal", "at_most", "at_least", "within"];
const GOALS_CONSTRAINT: &[&str] = &["equal", "at_most", "at_least", "within"];
const STUDY_KINDS: &[&str] =
    &["transient", "static", "modal", "frequency", "random_vibration", "dc_sweep", "buckling"];

fn known_scopes() -> Vec<String> {
    let mut out: Vec<String> = KNOWN_SCOPES.iter().map(|s| (*s).to_string()).collect();
    for d in crate::domain_registry::all_domains() {
        let id = norm(d.id);
        if !id.is_empty() && !out.iter().any(|x| x == &id) {
            out.push(id);
        }
    }
    out
}
const METHODS: &[&str] =
    &["auto", "bayesian_opt", "cma_es", "nsga2", "bobyqa", "nelder_mead", "lbfgsb", "multi_fidelity"];

/// Absolute and / or relative tolerance of a criterion; the band is the larger of the two.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Tolerance {
    #[serde(default)]
    pub abs: Option<f64>,
    #[serde(default)]
    pub rel: Option<f64>,
}

impl Tolerance {
    /// Half width of the accepted band around `reference` (in the criterion's unit).
    pub fn band(&self, reference: f64) -> f64 {
        self.abs.unwrap_or(0.0).max(self.rel.unwrap_or(0.0) * reference.abs())
    }
    pub fn is_empty(&self) -> bool {
        self.abs.is_none() && self.rel.is_none()
    }
}

/// A target (what the design should achieve or optimize) or a constraint (what it must respect).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Criterion {
    pub id: String,
    #[serde(default)]
    pub description: String,
    /// measurement expression of the optimization tools, e.g. `final("Mass | temperature")`
    pub expr: String,
    /// unit of `value`, `lower`, `upper` and the tolerance (empty = SI unit of the expression)
    #[serde(default)]
    pub unit: String,
    /// minimize | maximize | equal | at_most | at_least | within (constraints: no minimize / maximize)
    pub goal: String,
    #[serde(default)]
    pub value: Option<f64>,
    #[serde(default)]
    pub lower: Option<f64>,
    #[serde(default)]
    pub upper: Option<f64>,
    #[serde(default)]
    pub tolerance: Tolerance,
    #[serde(default)]
    pub weight: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DesignVarSpec {
    /// case parameter name; attributes reference it as "[name]"
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// component and attribute the variable drives (bound as "[name]" when the spec is applied)
    #[serde(default)]
    pub component: Option<String>,
    #[serde(default)]
    pub attribute: Option<String>,
    #[serde(default)]
    pub unit: String,
    /// continuous (default) | integer | discrete
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub min: Option<f64>,
    #[serde(default)]
    pub max: Option<f64>,
    #[serde(default)]
    pub initial: Option<f64>,
    #[serde(default)]
    pub values: Vec<f64>,
    #[serde(default)]
    pub log_scale: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StudySpec {
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub t_end: Option<f64>,
    #[serde(default)]
    pub dt: Option<f64>,
    #[serde(default)]
    pub out_dt: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BudgetSpec {
    #[serde(default)]
    pub method: Option<String>,
    #[serde(default)]
    pub max_evals: Option<usize>,
    #[serde(default)]
    pub max_wall_s: Option<f64>,
    #[serde(default)]
    pub doe_samples: Option<usize>,
    #[serde(default)]
    pub seed: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VerificationSpec {
    /// worst conservation-audit status that still passes: "pass" or "warn" (default "warn"; a FAIL never passes)
    #[serde(default)]
    pub audit_max_status: Option<String>,
    /// bundle model, results and manifest with `attest_model` when everything passed (`certify` is the former key)
    #[serde(default, alias = "certify")]
    pub attest: bool,
    /// check set(s) of the evidence pack: an id of `omp-cli attest list`, several separated by commas, or "all"
    /// (default "basic")
    #[serde(default)]
    pub check_set: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GeometrySpec {
    /// the design needs authored geometry (cad_* tools) rather than lumped components
    #[serde(default)]
    pub needs_cad: bool,
    #[serde(default)]
    pub notes: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Spec {
    #[serde(default)]
    pub schema_version: Option<u32>,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub physics_scope: Vec<String>,
    #[serde(default)]
    pub study: Option<StudySpec>,
    #[serde(default)]
    pub design_variables: Vec<DesignVarSpec>,
    #[serde(default)]
    pub targets: Vec<Criterion>,
    #[serde(default)]
    pub constraints: Vec<Criterion>,
    #[serde(default)]
    pub budget: Option<BudgetSpec>,
    #[serde(default)]
    pub verification: Option<VerificationSpec>,
    #[serde(default)]
    pub geometry: Option<GeometrySpec>,
    /// free-text hints for the model builder (components, topology, parameters to start from)
    #[serde(default)]
    pub build_hints: Vec<String>,
}

/// Outcome of [`validate`]: the parsed spec (only without errors) and the findings.
#[derive(Debug, Default)]
pub struct SpecReport {
    pub spec: Option<Spec>,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

impl SpecReport {
    pub fn ok(&self) -> bool {
        self.errors.is_empty()
    }
    /// Compact text: verdict, errors, warnings and the size of the spec.
    pub fn text(&self) -> String {
        let mut s = String::new();
        match (&self.spec, self.errors.is_empty()) {
            (Some(sp), true) => {
                s += &format!(
                    "spec '{}' is valid: {} target(s), {} constraint(s), {} design variable(s), scope [{}]\n",
                    sp.name,
                    sp.targets.len(),
                    sp.constraints.len(),
                    sp.design_variables.len(),
                    sp.physics_scope.join(", ")
                );
            }
            _ => s += &format!("spec is not valid: {} error(s)\n", self.errors.len()),
        }
        for e in &self.errors {
            s += &format!("  error: {e}\n");
        }
        for w in &self.warnings {
            s += &format!("  warning: {w}\n");
        }
        s
    }
}

fn norm(s: &str) -> String {
    s.trim().to_lowercase().replace(['-', ' '], "_")
}

fn check_keys(o: &Map<String, Json>, path: &str, allowed: &[&str], errors: &mut Vec<String>) {
    for k in o.keys() {
        if !allowed.contains(&k.as_str()) {
            errors.push(format!("{path}: unknown field '{k}'; fields: {}", allowed.join(", ")));
        }
    }
}

/// An optional number field: `Ok(None)` when absent, an error text when present but not a finite number.
fn num_field(o: &Map<String, Json>, path: &str, key: &str, errors: &mut Vec<String>) -> Option<f64> {
    match o.get(key) {
        None | Some(Json::Null) => None,
        Some(v) => match v.as_f64().filter(|x| x.is_finite()) {
            Some(x) => Some(x),
            None => {
                errors.push(format!("{path}.{key} must be a finite number (got {v})"));
                None
            }
        },
    }
}

fn str_field<'a>(
    o: &'a Map<String, Json>,
    path: &str,
    key: &str,
    required: bool,
    errors: &mut Vec<String>,
) -> Option<&'a str> {
    match o.get(key) {
        None | Some(Json::Null) => {
            if required {
                errors.push(format!("{path}.{key} is required"));
            }
            None
        }
        Some(Json::String(s)) if !s.trim().is_empty() => Some(s.as_str()),
        Some(v) => {
            errors.push(format!("{path}.{key} must be a non-empty string (got {v})"));
            None
        }
    }
}

fn check_unit(unit: &str, path: &str, errors: &mut Vec<String>) {
    if !unit.trim().is_empty()
        && let Err(e) = crate::units::parse_unit(unit)
    {
        errors.push(format!("{path}.unit '{unit}': {e}"));
    }
}

fn check_tolerance(o: &Map<String, Json>, path: &str, errors: &mut Vec<String>) {
    match o.get("tolerance") {
        None | Some(Json::Null) => {}
        Some(Json::Object(t)) => {
            let p = format!("{path}.tolerance");
            check_keys(t, &p, &["abs", "rel"], errors);
            for k in ["abs", "rel"] {
                if let Some(x) = num_field(t, &p, k, errors)
                    && x < 0.0
                {
                    errors.push(format!("{p}.{k} must be >= 0"));
                }
            }
        }
        Some(v) => errors.push(format!("{path}.tolerance must be an object {{abs?, rel?}} (got {v})")),
    }
}

fn check_criterion(
    v: &Json,
    path: &str,
    is_target: bool,
    ids: &mut Vec<String>,
    errors: &mut Vec<String>,
    warnings: &mut Vec<String>,
) {
    let Some(o) = v.as_object() else {
        errors.push(format!("{path} must be an object"));
        return;
    };
    check_keys(
        o,
        path,
        &["id", "description", "expr", "unit", "goal", "value", "lower", "upper", "tolerance", "weight"],
        errors,
    );
    if let Some(id) = str_field(o, path, "id", true, errors) {
        if ids.iter().any(|i| i == id) {
            errors.push(format!("{path}.id '{id}' is used twice; ids are unique across targets and constraints"));
        }
        ids.push(id.to_string());
    }
    if let Some(e) = str_field(o, path, "expr", true, errors)
        && let Err(msg) = crate::opt::kpi::check_measurement_expr(e)
    {
        errors.push(format!("{path}.expr '{e}': {msg} (example: final(\"Mass | temperature\"), max(\"Motor | speed\"), metric(\"Part\", \"stress\"))"));
    }
    if let Some(u) = str_field(o, path, "unit", false, errors) {
        check_unit(u, path, errors);
    }
    let allowed = if is_target { GOALS_TARGET } else { GOALS_CONSTRAINT };
    let goal = str_field(o, path, "goal", true, errors).map(norm);
    let value = num_field(o, path, "value", errors);
    let lower = num_field(o, path, "lower", errors);
    let upper = num_field(o, path, "upper", errors);
    check_tolerance(o, path, errors);
    if let Some(w) = num_field(o, path, "weight", errors)
        && w < 0.0
    {
        errors.push(format!("{path}.weight must be >= 0"));
    }
    let Some(goal) = goal else { return };
    if !allowed.contains(&goal.as_str()) {
        errors.push(format!("{path}.goal '{goal}' is not valid here; use one of: {}", allowed.join(", ")));
        return;
    }
    let has_tol = o.get("tolerance").is_some_and(|t| !t.is_null());
    match goal.as_str() {
        "equal" | "at_most" | "at_least" => {
            if value.is_none() {
                errors.push(format!("{path}: goal '{goal}' needs 'value'"));
            }
            if goal == "equal" && !has_tol {
                warnings.push(format!("{path}: goal 'equal' without tolerance: 1 % relative is assumed"));
            }
        }
        "within" => match (lower, upper) {
            (Some(l), Some(u)) if l < u => {}
            (Some(_), Some(_)) => errors.push(format!("{path}: 'lower' must be below 'upper'")),
            _ => errors.push(format!("{path}: goal 'within' needs 'lower' and 'upper'")),
        },
        _ => {
            if o.contains_key("lower") || o.contains_key("upper") {
                warnings.push(format!("{path}: 'lower' / 'upper' are ignored for goal '{goal}'"));
            }
        }
    }
}

fn check_design_var(
    v: &Json,
    path: &str,
    names: &mut Vec<String>,
    errors: &mut Vec<String>,
    warnings: &mut Vec<String>,
) {
    let Some(o) = v.as_object() else {
        errors.push(format!("{path} must be an object"));
        return;
    };
    check_keys(
        o,
        path,
        &[
            "name",
            "description",
            "component",
            "attribute",
            "unit",
            "kind",
            "min",
            "max",
            "initial",
            "values",
            "log_scale",
        ],
        errors,
    );
    if let Some(n) = str_field(o, path, "name", true, errors) {
        if !n.chars().all(|c| c.is_alphanumeric() || c == '_') || n.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            errors.push(format!(
                "{path}.name '{n}': a case parameter name has letters, digits and '_' and does not start with a digit"
            ));
        }
        if names.iter().any(|x| x == n) {
            errors.push(format!("{path}.name '{n}' is used twice"));
        }
        names.push(n.to_string());
    }
    if let Some(u) = str_field(o, path, "unit", false, errors) {
        check_unit(u, path, errors);
    }
    let comp = str_field(o, path, "component", false, errors).is_some();
    let attr = str_field(o, path, "attribute", false, errors).is_some();
    if comp != attr {
        errors.push(format!(
            "{path}: give 'component' and 'attribute' together (or neither, then bind \"[name]\" by hand)"
        ));
    }
    let (min, max, init) =
        (num_field(o, path, "min", errors), num_field(o, path, "max", errors), num_field(o, path, "initial", errors));
    let kind = str_field(o, path, "kind", false, errors).map(norm).unwrap_or_else(|| "continuous".into());
    let log = o.get("log_scale").is_some_and(|b| b.as_bool().unwrap_or(false));
    match kind.as_str() {
        "continuous" | "integer" => match (min, max) {
            (Some(lo), Some(hi)) => {
                if lo >= hi {
                    errors.push(format!("{path}: 'min' ({lo}) must be below 'max' ({hi})"));
                }
                if log && lo <= 0.0 {
                    errors.push(format!("{path}: log_scale needs min > 0"));
                }
                if kind == "integer" && (lo.fract() != 0.0 || hi.fract() != 0.0) {
                    errors.push(format!("{path}: integer bounds must be integers"));
                }
                if let Some(i) = init
                    && (i < lo || i > hi)
                {
                    errors.push(format!("{path}: 'initial' ({i}) is outside [{lo}, {hi}]"));
                }
            }
            _ => errors.push(format!("{path}: a {kind} variable needs 'min' and 'max' (bounds are required, the optimizer never searches unbounded)")),
        },
        "discrete" => {
            let n = o.get("values").and_then(|x| x.as_array()).map(|a| a.len()).unwrap_or(0);
            if n == 0 {
                errors.push(format!("{path}: a discrete variable needs a non-empty 'values' list"));
            } else if o["values"].as_array().is_some_and(|a| a.iter().any(|x| x.as_f64().is_none_or(|f| !f.is_finite()))) {
                errors.push(format!("{path}.values must be finite numbers"));
            }
            if min.is_some() || max.is_some() {
                warnings.push(format!("{path}: 'min' / 'max' are ignored for a discrete variable"));
            }
        }
        other => errors.push(format!("{path}.kind '{other}': use continuous, integer or discrete")),
    }
}

/// Parses and checks a spec. Errors name the field (`targets[1].expr ...`); the spec is returned only without errors.
pub fn validate(v: &Json) -> SpecReport {
    let (mut errors, mut warnings) = (vec![], vec![]);
    let Some(o) = v.as_object() else {
        return SpecReport {
            spec: None,
            errors: vec!["a spec is a JSON object (see omp/examples/requirements/requirements_schema.json)".into()],
            warnings,
        };
    };
    check_keys(
        o,
        "spec",
        &[
            "$schema",
            "schema_version",
            "name",
            "description",
            "physics_scope",
            "study",
            "design_variables",
            "targets",
            "constraints",
            "budget",
            "verification",
            "geometry",
            "build_hints",
        ],
        &mut errors,
    );
    str_field(o, "spec", "name", true, &mut errors);
    match num_field(o, "spec", "schema_version", &mut errors) {
        Some(x) if x as u32 != SCHEMA_VERSION => {
            errors.push(format!("spec.schema_version {x}: this build reads version {SCHEMA_VERSION}"))
        }
        _ => {}
    }
    match o.get("physics_scope") {
        Some(Json::Array(a)) if !a.is_empty() => {
            let scopes = known_scopes();
            for (i, s) in a.iter().enumerate() {
                match s.as_str() {
                    Some(t) if scopes.iter().any(|k| k == &norm(t)) => {}
                    Some(t) => warnings.push(format!(
                        "spec.physics_scope[{i}] '{t}' is not a known scope ({}); it is passed to the builder as text",
                        scopes.join(", ")
                    )),
                    None => errors.push(format!("spec.physics_scope[{i}] must be a string")),
                }
            }
        }
        _ => errors.push("spec.physics_scope must be a non-empty list of physics areas, e.g. [\"thermal\"]".into()),
    }
    if let Some(s) = o.get("study").filter(|s| !s.is_null()) {
        match s.as_object() {
            Some(so) => {
                check_keys(so, "spec.study", &["kind", "t_end", "dt", "out_dt"], &mut errors);
                if let Some(k) = str_field(so, "spec.study", "kind", false, &mut errors)
                    && !STUDY_KINDS.contains(&norm(k).as_str())
                {
                    errors.push(format!("spec.study.kind '{k}': use {}", STUDY_KINDS.join(", ")));
                }
                for k in ["t_end", "dt", "out_dt"] {
                    if let Some(x) = num_field(so, "spec.study", k, &mut errors)
                        && x <= 0.0
                    {
                        errors.push(format!("spec.study.{k} must be positive"));
                    }
                }
                if let (Some(t), Some(dt)) =
                    (so.get("t_end").and_then(|x| x.as_f64()), so.get("dt").and_then(|x| x.as_f64()))
                    && dt > t
                {
                    errors.push("spec.study.dt must not exceed t_end".into());
                }
            }
            None => errors.push("spec.study must be an object {kind?, t_end?, dt?, out_dt?}".into()),
        }
    }
    let mut var_names = vec![];
    match o.get("design_variables") {
        None | Some(Json::Null) => {}
        Some(Json::Array(a)) => {
            for (i, d) in a.iter().enumerate() {
                check_design_var(d, &format!("spec.design_variables[{i}]"), &mut var_names, &mut errors, &mut warnings);
            }
        }
        Some(_) => errors.push("spec.design_variables must be a list".into()),
    }
    let mut ids = vec![];
    match o.get("targets") {
        Some(Json::Array(a)) if !a.is_empty() => {
            for (i, t) in a.iter().enumerate() {
                check_criterion(t, &format!("spec.targets[{i}]"), true, &mut ids, &mut errors, &mut warnings);
            }
        }
        _ => errors.push(
            "spec.targets must be a non-empty list: what the model has to achieve (goal, expr, unit, value, tolerance)"
                .into(),
        ),
    }
    match o.get("constraints") {
        None | Some(Json::Null) => {}
        Some(Json::Array(a)) => {
            for (i, t) in a.iter().enumerate() {
                check_criterion(t, &format!("spec.constraints[{i}]"), false, &mut ids, &mut errors, &mut warnings);
            }
        }
        Some(_) => errors.push("spec.constraints must be a list".into()),
    }
    if let Some(b) = o.get("budget").filter(|b| !b.is_null()) {
        match b.as_object() {
            Some(bo) => {
                check_keys(
                    bo,
                    "spec.budget",
                    &["method", "max_evals", "max_wall_s", "doe_samples", "seed"],
                    &mut errors,
                );
                if let Some(m) = str_field(bo, "spec.budget", "method", false, &mut errors)
                    && !METHODS.contains(&norm(m).as_str())
                {
                    errors.push(format!("spec.budget.method '{m}': use {}", METHODS.join(", ")));
                }
                if let Some(w) = num_field(bo, "spec.budget", "max_wall_s", &mut errors)
                    && !(w > 0.0 && w <= 300.0)
                {
                    errors.push("spec.budget.max_wall_s must be in (0, 300] s (cap of run_optimization)".into());
                }
                if let Some(n) = num_field(bo, "spec.budget", "max_evals", &mut errors)
                    && !(n >= 1.0 && n <= 2000.0 && n.fract() == 0.0)
                {
                    errors.push("spec.budget.max_evals must be an integer in 1..=2000".into());
                }
            }
            None => errors.push("spec.budget must be an object".into()),
        }
    }
    if let Some(vv) = o.get("verification").filter(|b| !b.is_null()) {
        match vv.as_object() {
            Some(vo) => {
                check_keys(
                    vo,
                    "spec.verification",
                    &["audit_max_status", "attest", "certify", "check_set"],
                    &mut errors,
                );
                if let Some(s) = str_field(vo, "spec.verification", "audit_max_status", false, &mut errors)
                    && !matches!(norm(s).as_str(), "pass" | "warn")
                {
                    errors.push(
                        "spec.verification.audit_max_status must be 'pass' or 'warn' (a FAIL audit never passes)"
                            .into(),
                    );
                }
                if let Some(cs) = str_field(vo, "spec.verification", "check_set", false, &mut errors) {
                    let known = crate::attest::checks::check_sets();
                    for id in cs.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                        if id != "all" && !known.iter().any(|k| k.0 == id) {
                            errors.push(format!(
                                "spec.verification.check_set '{id}' is not a check set (known: all, {})",
                                known.iter().map(|k| k.0.as_str()).collect::<Vec<_>>().join(", ")
                            ));
                        }
                    }
                }
            }
            None => errors.push("spec.verification must be an object".into()),
        }
    }
    if let Some(g) = o.get("geometry").filter(|b| !b.is_null()) {
        match g.as_object() {
            Some(go) => check_keys(go, "spec.geometry", &["needs_cad", "notes"], &mut errors),
            None => errors.push("spec.geometry must be an object".into()),
        }
    }
    if errors.is_empty() {
        match serde_json::from_value::<Spec>(v.clone()) {
            Ok(mut sp) => {
                // normalize the spellings that were accepted
                for c in sp.targets.iter_mut().chain(sp.constraints.iter_mut()) {
                    c.goal = norm(&c.goal);
                }
                for d in &mut sp.design_variables {
                    d.kind = Some(norm(d.kind.as_deref().unwrap_or("continuous")));
                }
                let objective_goals =
                    sp.targets.iter().any(|t| matches!(t.goal.as_str(), "minimize" | "maximize" | "equal" | "within"));
                if !sp.design_variables.is_empty() && !objective_goals {
                    warnings.push("design variables are given but no target to minimize, maximize or hit: the first at_most / at_least target is optimized as the objective".into());
                }
                if sp.design_variables.is_empty()
                    && sp.targets.iter().any(|t| matches!(t.goal.as_str(), "minimize" | "maximize"))
                {
                    warnings.push("a target asks to minimize / maximize but there are no design variables: it is only reported, nothing is optimized".into());
                }
                if sp.geometry.as_ref().is_some_and(|g| g.needs_cad)
                    && !sp.physics_scope.iter().any(|s| norm(s) == "cad")
                {
                    warnings.push(
                        "geometry.needs_cad is set: add \"cad\" to physics_scope so the builder plans the cad_* tools"
                            .into(),
                    );
                }
                return SpecReport { spec: Some(sp), errors, warnings };
            }
            Err(e) => errors.push(format!("spec could not be read: {e}")),
        }
    }
    SpecReport { spec: None, errors, warnings }
}

/// SI value of `v` given in `unit` (offset units such as degC convert as absolute values).
fn to_si(v: f64, unit: &str) -> f64 {
    crate::units::parse_unit(unit).map(|u| v * u.factor + u.offset).unwrap_or(v)
}

/// SI size of a tolerance (a difference) given in `unit`.
fn diff_si(v: f64, unit: &str) -> f64 {
    crate::units::parse_unit(unit).map(|u| v * u.factor).unwrap_or(v)
}

impl Criterion {
    /// Half width of the accepted band at `reference`; an `equal` goal without tolerance gets 1 % relative.
    fn band(&self, reference: f64) -> f64 {
        if self.tolerance.is_empty() && self.goal == "equal" {
            0.01 * reference.abs()
        } else {
            self.tolerance.band(reference)
        }
    }

    /// Checks a measured value (in `self.unit`). Returns pass / fail and a one-line statement of the requirement.
    pub fn check(&self, measured: f64) -> (bool, String) {
        let u = if self.unit.is_empty() { String::new() } else { format!(" {}", self.unit) };
        match self.goal.as_str() {
            "equal" => {
                let v = self.value.unwrap_or(0.0);
                let b = self.band(v);
                ((measured - v).abs() <= b, format!("= {v}{u} +/- {b:.3e}"))
            }
            "at_most" | "minimize" if self.value.is_some() => {
                let v = self.value.unwrap_or(0.0);
                let b = self.band(v);
                (measured <= v + b, format!("<= {v}{u} (+{b:.3e})"))
            }
            "at_least" | "maximize" if self.value.is_some() => {
                let v = self.value.unwrap_or(0.0);
                let b = self.band(v);
                (measured >= v - b, format!(">= {v}{u} (-{b:.3e})"))
            }
            "within" => {
                let (l, h) = (self.lower.unwrap_or(f64::NEG_INFINITY), self.upper.unwrap_or(f64::INFINITY));
                let b = self.band(0.5 * (l + h));
                (measured >= l - b && measured <= h + b, format!("in [{l}, {h}]{u} (+/-{b:.3e})"))
            }
            g => (measured.is_finite(), format!("{g} (reported, no threshold)")),
        }
    }
}

/// Arguments of the existing optimization tools derived from a spec.
pub struct OptPlan {
    /// arguments of `define_optimization`
    pub define: Json,
    /// design variables that name a component and attribute: (case parameter, component, attribute)
    pub bindings: Vec<(String, String, String)>,
    /// arguments of `run_optimization`
    pub run: Json,
    pub notes: Vec<String>,
}

impl Spec {
    pub fn audit_threshold_warn(&self) -> bool {
        self.verification.as_ref().and_then(|v| v.audit_max_status.as_deref()).map(norm).as_deref() != Some("pass")
    }

    pub fn needs_optimization(&self) -> bool {
        !self.design_variables.is_empty()
    }

    /// Everything a model builder needs, as text for the assistant.
    pub fn brief(&self) -> String {
        let mut s = format!(
            "Build a model for '{}'. {}\nphysics scope: {}\n",
            self.name,
            self.description,
            self.physics_scope.join(", ")
        );
        if let Some(st) = &self.study {
            s += &format!("study: {} t_end={:?} dt={:?}\n", st.kind.as_deref().unwrap_or("transient"), st.t_end, st.dt);
        }
        s += "outputs the model must expose (measured by these expressions):\n";
        for t in self.targets.iter().chain(self.constraints.iter()) {
            s += &format!("  {} [{}] {}: {} {}\n", t.id, t.goal, t.description, t.expr, t.unit);
        }
        if !self.design_variables.is_empty() {
            s += "design variables (case parameters, referenced as \"[name]\" in the attribute they drive):\n";
            for d in &self.design_variables {
                let bound = match (&d.component, &d.attribute) {
                    (Some(c), Some(a)) => format!(" drives {c}.{a}"),
                    _ => String::new(),
                };
                s += &format!("  {} [{}] {:?}..{:?}{}\n", d.name, d.unit, d.min, d.max, bound);
            }
        }
        for h in &self.build_hints {
            s += &format!("hint: {h}\n");
        }
        if let Some(g) = &self.geometry
            && g.needs_cad
        {
            s += &format!(
                "geometry: author it with the cad_* tools (cad_create_sketch, cad_add_feature, cad_convert_to_model). {}\n",
                g.notes
            );
        }
        s
    }

    /// `define_optimization` / `run_optimization` arguments. Fails when a design variable cannot be expressed.
    pub fn opt_plan(&self) -> OptPlan {
        let mut notes = vec![];
        let vars: Vec<Json> = self
            .design_variables
            .iter()
            .map(|d| {
                let kind = d.kind.clone().unwrap_or_else(|| "continuous".into());
                let mut v = json!({"param": d.name, "kind": kind, "unit": d.unit});
                if kind == "discrete" {
                    v["values"] = json!(d.values);
                } else {
                    v["lo"] = json!(d.min);
                    v["hi"] = json!(d.max);
                    if kind == "continuous" {
                        v["log_scale"] = json!(d.log_scale);
                    }
                }
                if let Some(i) = d.initial {
                    v["initial"] = json!(i);
                }
                v
            })
            .collect();
        let mut objectives: Vec<Json> = vec![];
        let mut constraints: Vec<Json> = vec![];
        // constraints take their limit in SI (the tool compares the expression's SI value)
        let push_constraint = |t: &Criterion, constraints: &mut Vec<Json>| {
            match t.goal.as_str() {
            "at_most" => constraints.push(json!({"name": t.id, "expr": t.expr, "op": "le", "limit": to_si(t.value.unwrap_or(0.0), &t.unit), "tol": diff_si(t.band(t.value.unwrap_or(0.0)), &t.unit)})),
            "at_least" => constraints.push(json!({"name": t.id, "expr": t.expr, "op": "ge", "limit": to_si(t.value.unwrap_or(0.0), &t.unit), "tol": diff_si(t.band(t.value.unwrap_or(0.0)), &t.unit)})),
            "equal" => constraints.push(json!({"name": t.id, "expr": t.expr, "op": "eq", "limit": to_si(t.value.unwrap_or(0.0), &t.unit), "tol": diff_si(t.band(t.value.unwrap_or(0.0)), &t.unit)})),
            "within" => {
                let (l, h) = (t.lower.unwrap_or(0.0), t.upper.unwrap_or(0.0));
                let b = diff_si(t.band(0.5 * (l + h)), &t.unit);
                constraints.push(json!({"name": format!("{}_lo", t.id), "expr": t.expr, "op": "ge", "limit": to_si(l, &t.unit), "tol": b}));
                constraints.push(json!({"name": format!("{}_hi", t.id), "expr": t.expr, "op": "le", "limit": to_si(h, &t.unit), "tol": b}));
            }
            _ => {}
        }
        };
        for t in &self.targets {
            let w = t.weight.unwrap_or(1.0);
            match t.goal.as_str() {
                "minimize" => objectives.push(json!({"name": t.id, "expr": t.expr, "goal": "minimize", "weight": w, "unit": t.unit})),
                "maximize" => objectives.push(json!({"name": t.id, "expr": t.expr, "goal": "maximize", "weight": w, "unit": t.unit})),
                "equal" => objectives.push(json!({"name": t.id, "expr": t.expr, "goal": "target", "target": t.value, "weight": w, "unit": t.unit})),
                "within" => objectives.push(json!({"name": t.id, "expr": t.expr, "goal": "target", "target": 0.5 * (t.lower.unwrap_or(0.0) + t.upper.unwrap_or(0.0)), "weight": w, "unit": t.unit})),
                _ => {}
            }
            if matches!(t.goal.as_str(), "at_most" | "at_least") {
                push_constraint(t, &mut constraints);
            }
        }
        for c in &self.constraints {
            push_constraint(c, &mut constraints);
        }
        if objectives.is_empty()
            && let Some(t) = self.targets.iter().find(|t| matches!(t.goal.as_str(), "at_most" | "at_least"))
        {
            let goal = if t.goal == "at_most" { "minimize" } else { "maximize" };
            notes.push(format!(
                "no objective in the spec: '{}' is {goal}d as the objective so the search maximizes its margin",
                t.id
            ));
            objectives.push(json!({"name": format!("{}_margin", t.id), "expr": t.expr, "goal": goal, "weight": 1.0, "unit": t.unit}));
        }
        let b = self.budget.clone().unwrap_or_default();
        let mut settings = json!({});
        if let Some(m) = &b.method {
            settings["method"] = json!(norm(m));
        }
        if let Some(n) = b.max_evals {
            settings["max_evals"] = json!(n);
        }
        if let Some(n) = b.doe_samples {
            settings["doe_samples"] = json!(n);
        }
        if let Some(n) = b.seed {
            settings["seed"] = json!(n);
        }
        if let Some(w) = b.max_wall_s {
            settings["max_wall_s"] = json!(w);
        }
        let mut run = json!({});
        for k in ["method", "max_evals", "doe_samples", "seed", "max_wall_s"] {
            if !settings[k].is_null() {
                run[k] = settings[k].clone();
            }
        }
        let bindings = self
            .design_variables
            .iter()
            .filter_map(|d| match (&d.component, &d.attribute) {
                (Some(c), Some(a)) => Some((d.name.clone(), c.clone(), a.clone())),
                _ => None,
            })
            .collect();
        OptPlan {
            define: json!({"vars": vars, "objectives": objectives, "constraints": constraints, "settings": settings, "replace": true}),
            bindings,
            run,
            notes,
        }
    }

    /// Evaluates every target and constraint on one case: (id, expression, measured, passed, requirement).
    pub fn evaluate(&self, res: &CaseResult, params: &[(String, f64)]) -> Vec<CriterionOutcome> {
        self.targets
            .iter()
            .map(|t| (t, "target"))
            .chain(self.constraints.iter().map(|c| (c, "constraint")))
            .map(|(c, role)| match crate::opt::kpi::eval_measurement(&c.expr, res, params, &c.unit) {
                Ok(v) => {
                    let (passed, requirement) = c.check(v);
                    CriterionOutcome { id: c.id.clone(), role, measured: Some(v), passed, requirement, error: None }
                }
                Err(e) => CriterionOutcome {
                    id: c.id.clone(),
                    role,
                    measured: None,
                    passed: false,
                    requirement: String::new(),
                    error: Some(e),
                },
            })
            .collect()
    }
}

/// Result of one criterion on one case.
pub struct CriterionOutcome {
    pub id: String,
    pub role: &'static str,
    pub measured: Option<f64>,
    pub passed: bool,
    pub requirement: String,
    pub error: Option<String>,
}

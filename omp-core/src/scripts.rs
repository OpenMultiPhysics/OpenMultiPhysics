//! Project-level centralized PLC programs, code scripts, expressions, and structured long-form text
//! assets (`ScriptAsset`).
//!
//! Components reference a centralized script by storing `@script:<name>` in any text parameter
//! supported by [`script_field_lang`]. [`crate::model::Project::resolve_choice_params`] resolves
//! every `@script:<name>` reference to the asset's `source` before validation, simulation, or export,
//! so existing solvers and models with inline text keep working unchanged while centralized scripts
//! stay single-source-of-truth across components, copy/paste, and subassemblies.

use crate::model::{Component, Project, Value};
use serde::{Deserialize, Serialize};

/// Prefix stored in a `Value::Text` parameter when it references a project-level [`ScriptAsset`].
pub const SCRIPT_REF_PREFIX: &str = "@script:";

/// Supported languages for the built-in PLC / Code editor and syntax highlighter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScriptLang {
    /// IEC 61131-3 Structured Text (`ctl_plc`).
    #[default]
    StructuredText,
    /// IEC 61131-3 Ladder Logic (`ctl_plc`, ASCII rungs or JSON).
    Ladder,
    /// IEC 61131-3 Sequential Function Chart (`ctl_plc`, text or JSON).
    Sfc,
    /// Structured JSON payload (`io_map`, `faults`, `chain_json`, `path_json`, `device_json`, `rom_data`, `weights_json`, `regions`, `machine_lut`, etc.).
    Json,
    /// Mathematical expression or PDE weak-form integrand (`ctl_math.expr`, `pde_field_2d.*`).
    Expression,
    /// Control finite-state machine rules (`ctl_state_machine` `states` / `transitions`).
    StateMachine,
    /// Structured plain-text / tabular coordinate / layup / matrix definition (`layup`, `waypoints`, `points`, `polygons`, `a_mat`..`d_mat`, `mics`, `obs`).
    PlainText,
}

impl ScriptLang {
    pub const ALL: [ScriptLang; 7] = [
        ScriptLang::StructuredText,
        ScriptLang::Ladder,
        ScriptLang::Sfc,
        ScriptLang::Json,
        ScriptLang::Expression,
        ScriptLang::StateMachine,
        ScriptLang::PlainText,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ScriptLang::StructuredText => "Structured Text (ST)",
            ScriptLang::Ladder => "Ladder Logic (LD)",
            ScriptLang::Sfc => "Sequential Function Chart (SFC)",
            ScriptLang::Json => "JSON",
            ScriptLang::Expression => "Math / Weak Form",
            ScriptLang::StateMachine => "State Machine (FSM)",
            ScriptLang::PlainText => "Plain Text / Data",
        }
    }

    pub fn short(self) -> &'static str {
        match self {
            ScriptLang::StructuredText => "ST",
            ScriptLang::Ladder => "LD",
            ScriptLang::Sfc => "SFC",
            ScriptLang::Json => "JSON",
            ScriptLang::Expression => "EXPR",
            ScriptLang::StateMachine => "FSM",
            ScriptLang::PlainText => "TXT",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            ScriptLang::StructuredText => "st",
            ScriptLang::Ladder => "ld",
            ScriptLang::Sfc => "sfc",
            ScriptLang::Json => "json",
            ScriptLang::Expression => "expr",
            ScriptLang::StateMachine => "fsm",
            ScriptLang::PlainText => "txt",
        }
    }

    pub fn default_source(self) -> &'static str {
        match self {
            ScriptLang::StructuredText => {
                "(* IEC 61131-3 Structured Text *)\nPROGRAM Main\nVAR\n    (* local variables *)\nEND_VAR\n\nsafety_ok := TRUE;\nEND_PROGRAM\n"
            }
            ScriptLang::Ladder => "// IEC 61131-3 Ladder Logic rungs\nRUNG start_btn AND NOT estop -> (motor_run)\n",
            ScriptLang::Sfc => {
                "// Sequential Function Chart\nSTEP idle INITIAL\nTRANS idle -> run WHEN start_btn\nSTEP run\nTRANS run -> idle WHEN stop_btn\n"
            }
            ScriptLang::Json => "[]\n",
            ScriptLang::Expression => "u1",
            ScriptLang::StateMachine => "idle -> active when u1 > 0.5;\nactive -> idle when u1 < 0.2",
            ScriptLang::PlainText => "",
        }
    }

    /// Maps the `ctl_plc` `lang` choice string to the matching [`ScriptLang`].
    pub fn from_plc_choice(choice: &str) -> Self {
        let lower = choice.to_ascii_lowercase();
        if lower.contains("ladder") || lower.contains("(ld)") {
            ScriptLang::Ladder
        } else if lower.contains("sequential") || lower.contains("(sfc)") {
            ScriptLang::Sfc
        } else {
            ScriptLang::StructuredText
        }
    }

    /// Guesses a [`ScriptLang`] from a file extension when importing from disk.
    pub fn from_extension(ext: &str) -> Self {
        match ext.to_ascii_lowercase().as_str() {
            "st" | "scl" | "iec" => ScriptLang::StructuredText,
            "ld" | "lad" => ScriptLang::Ladder,
            "sfc" => ScriptLang::Sfc,
            "json" => ScriptLang::Json,
            "expr" | "math" => ScriptLang::Expression,
            "fsm" => ScriptLang::StateMachine,
            _ => ScriptLang::PlainText,
        }
    }
}

/// One centralized PLC program, script, expression, or long-form text asset stored on a [`Project`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScriptAsset {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub lang: ScriptLang,
    #[serde(default)]
    pub source: String,
}

impl ScriptAsset {
    pub fn new(name: impl Into<String>, lang: ScriptLang, source: impl Into<String>) -> Self {
        Self { name: name.into(), description: String::new(), lang, source: source.into() }
    }
}

/// Returns the referenced script name when `val` is a `@script:<name>` link.
pub fn script_ref(val: &str) -> Option<&str> {
    let name = val.trim().strip_prefix(SCRIPT_REF_PREFIX)?;
    let name = name.trim();
    (!name.is_empty()).then_some(name)
}

/// Formats a `@script:<name>` reference for storage in `Value::Text`.
pub fn make_script_ref(name: &str) -> String {
    format!("{SCRIPT_REF_PREFIX}{}", name.trim())
}

/// Case-insensitive lookup of a [`ScriptAsset`] by name.
pub fn find_script<'a>(scripts: &'a [ScriptAsset], name: &str) -> Option<&'a ScriptAsset> {
    let q = name.trim();
    if q.is_empty() {
        return None;
    }
    scripts.iter().find(|s| s.name.eq_ignore_ascii_case(q))
}

/// Generates a unique script name derived from `base` (sanitized to identifier characters).
pub fn unique_script_name(scripts: &[ScriptAsset], base: &str) -> String {
    let mut clean: String =
        base.trim().chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect();
    while clean.contains("__") {
        clean = clean.replace("__", "_");
    }
    let clean = clean.trim_matches('_');
    let stem = if clean.is_empty() { "script" } else { clean };
    if find_script(scripts, stem).is_none() {
        return stem.to_string();
    }
    for n in 2..10_000 {
        let cand = format!("{stem}_{n}");
        if find_script(scripts, &cand).is_none() {
            return cand;
        }
    }
    format!("{stem}_new")
}

/// Returns the [`ScriptLang`] for a component parameter that supports centralized PLC / Code
/// selection, or `None` for ordinary short text parameters (tags, component names, etc.).
pub fn script_field_lang(comp_kind: &str, key: &str, comp: Option<&Component>) -> Option<ScriptLang> {
    match (comp_kind, key) {
        ("ctl_plc", "program") => {
            let lang_choice = comp
                .and_then(|c| c.params.get("lang"))
                .and_then(|v| match v {
                    Value::Choice(s) | Value::Text(s) => Some(s.as_str()),
                    _ => None,
                })
                .unwrap_or("Structured Text (ST)");
            Some(ScriptLang::from_plc_choice(lang_choice))
        }
        ("ctl_plc", "io_map") | ("ctl_plc", "faults") => Some(ScriptLang::Json),
        ("ctl_state_machine", "transitions") | ("ctl_state_machine", "states") => Some(ScriptLang::StateMachine),
        ("ctl_math", "expr") => Some(ScriptLang::Expression),
        ("pde_field_2d", "weak_form" | "c" | "a" | "f" | "da" | "beta_x" | "beta_y" | "u0") => {
            Some(ScriptLang::Expression)
        }
        ("ctl_state_space", "a_mat" | "b_mat" | "c_mat" | "d_mat" | "x0") => Some(ScriptLang::PlainText),
        (_, "program") => Some(ScriptLang::StructuredText),
        (
            _,
            "io_map" | "faults" | "device_json" | "preset_json" | "machine_lut" | "psi_lut" | "force_lut"
            | "inline_json" | "rom_data" | "weights_json" | "chain_json" | "path_json" | "regions",
        ) => Some(ScriptLang::Json),
        (_, "weak_form") => Some(ScriptLang::Expression),
        (_, "layup" | "waypoints" | "polygons") => Some(ScriptLang::PlainText),
        ("point_spline" | "trajectory", "points") => Some(ScriptLang::PlainText),
        ("wbm_acoustics" | "wbm_source", "mics" | "points") => Some(ScriptLang::PlainText),
        ("rayl_radiator", "obs") => Some(ScriptLang::PlainText),
        (_, "fwh_observers") => Some(ScriptLang::PlainText),
        _ => None,
    }
}

/// Lists human-readable component references (`ComponentName.param_key`) using `script_name`.
pub fn script_usage(project: &Project, script_name: &str) -> Vec<String> {
    let mut out = Vec::new();
    for c in &project.components {
        for (k, v) in &c.params {
            if let Value::Text(s) = v
                && script_ref(s).is_some_and(|n| n.eq_ignore_ascii_case(script_name))
            {
                out.push(format!("{}.{k}", c.name));
            }
        }
    }
    for sub in &project.subs {
        for c in &sub.components {
            for (k, v) in &c.params {
                if let Value::Text(s) = v
                    && script_ref(s).is_some_and(|n| n.eq_ignore_ascii_case(script_name))
                {
                    out.push(format!("{}/{}.{k}", sub.name, c.name));
                }
            }
        }
    }
    out
}

/// Propagates a script rename from `old_name` to `new_name` across all components and subassemblies.
pub fn rename_script(project: &mut Project, old_name: &str, new_name: &str) {
    let new_ref = make_script_ref(new_name);
    for c in &mut project.components {
        for v in c.params.values_mut() {
            if let Value::Text(s) = v
                && script_ref(s).is_some_and(|n| n.eq_ignore_ascii_case(old_name))
            {
                *s = new_ref.clone();
            }
        }
    }
    for sub in &mut project.subs {
        for c in &mut sub.components {
            for v in c.params.values_mut() {
                if let Value::Text(s) = v
                    && script_ref(s).is_some_and(|n| n.eq_ignore_ascii_case(old_name))
                {
                    *s = new_ref.clone();
                }
            }
        }
    }
    if let Some(s) = project.scripts.iter_mut().find(|s| s.name.eq_ignore_ascii_case(old_name)) {
        s.name = new_name.to_string();
    }
}

/// An inline (non-centralized) PLC program, script, JSON payload, or long-form text value found on a component.
#[derive(Clone, Debug)]
pub struct InlineScriptSite {
    pub comp_id: u32,
    pub comp_name: String,
    pub comp_kind: String,
    pub key: String,
    pub label: String,
    pub lang: ScriptLang,
    pub source: String,
}

/// Scans `project.components` for non-empty inline PLC/code/script inputs that are not yet linked
/// to a centralized [`ScriptAsset`].
pub fn inline_script_sites(project: &Project) -> Vec<InlineScriptSite> {
    let mut out = Vec::new();
    for c in &project.components {
        let Some(def) = crate::library::def(&c.kind) else { continue };
        for p in &def.params {
            if !matches!(p.kind, crate::library::ParamKind::Text) {
                continue;
            }
            let Some(lang) = script_field_lang(&c.kind, p.key, Some(c)) else { continue };
            let raw = match c.params.get(p.key).unwrap_or(&p.default) {
                Value::Text(s) => s.as_str(),
                _ => continue,
            };
            if script_ref(raw).is_some() {
                continue;
            }
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed == "[]" || trimmed == "{}" {
                continue;
            }
            // Skip trivial unchanged defaults on non-PLC fields so unrelated untouched parameters don't clutter the list
            let is_plc_prog = c.kind == "ctl_plc" && p.key == "program";
            let is_default = c.params.get(p.key).is_none_or(|v| v == &p.default);
            if !is_plc_prog && is_default && trimmed.len() < 24 && !trimmed.contains('\n') {
                continue;
            }
            out.push(InlineScriptSite {
                comp_id: c.id,
                comp_name: c.name.clone(),
                comp_kind: c.kind.clone(),
                key: p.key.to_string(),
                label: p.label.to_string(),
                lang,
                source: raw.to_string(),
            });
        }
    }
    out
}

/// Promotes one component's inline script/code parameter into a centralized [`ScriptAsset`] on
/// `project.scripts` and replaces the component's parameter with `@script:<name>`.
/// Returns the created script name on success.
pub fn centralize_inline_script(project: &mut Project, comp_id: u32, key: &str) -> Option<String> {
    let ci = project.components.iter().position(|c| c.id == comp_id)?;
    let (comp_name, comp_kind, lang, source) = {
        let c = &project.components[ci];
        let def = crate::library::def(&c.kind)?;
        let pd = def.param(key)?;
        let lang = script_field_lang(&c.kind, key, Some(c))?;
        let raw = match c.params.get(key).unwrap_or(&pd.default) {
            Value::Text(s) => s.clone(),
            _ => return None,
        };
        if script_ref(&raw).is_some() {
            return None;
        }
        (c.name.clone(), c.kind.clone(), lang, raw)
    };
    let base = format!("{comp_name}_{key}");
    let name = unique_script_name(&project.scripts, &base);
    let mut asset = ScriptAsset::new(name.clone(), lang, source);
    asset.description = format!("Centralized from {comp_name} ({comp_kind}.{key})");
    project.scripts.push(asset);
    project.components[ci].params.insert(key.to_string(), Value::Text(make_script_ref(&name)));
    Some(name)
}

/// Promotes all discovered inline scripts in `project` into `project.scripts`. Returns count promoted.
pub fn centralize_all_inline_scripts(project: &mut Project) -> usize {
    let sites = inline_script_sites(project);
    let mut n = 0;
    for s in sites {
        if centralize_inline_script(project, s.comp_id, &s.key).is_some() {
            n += 1;
        }
    }
    n
}

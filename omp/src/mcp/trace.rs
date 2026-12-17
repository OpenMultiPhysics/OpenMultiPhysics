//! Agent Trace: durable, searchable step-by-step engineering records of what an AI assistant or
//! external MCP agent did and why.
//!
//! Each trace captures:
//! * The user prompt, provider/model metadata, tags, and live execution plan ([`PlanStep`]).
//! * Decisions and options considered with engineering rationale ([`TraceDecision`]).
//! * Problems encountered (tool errors, validation errors, failed runs, logged issues) and how
//!   they were resolved ([`TraceProblem`]).
//! * Engineer corrections — either auto-detected via [`ModelSnapshot`] diffs or logged explicitly
//!   ([`EngineerCorrection`]).
//! * Linked models with canonical SHA-256 fingerprints ([`ModelLink`]) and linked simulation /
//!   study runs ([`RunLink`]).
//! * Step-by-step timeline of prompts, reasoning summaries, tool calls, replies, and edits
//!   ([`TraceStep`]).
//!
//! Traces are stored as JSON (`format = "omp-agent-trace-1"`) in [`traces_dir`] (`OMP_TRACES_DIR`
//! or `<config_dir>/traces/`) with atomic writes, full-text search across projects, and Markdown /
//! JSON export.

use super::config;
use super::params::show;
use super::summary::clip;
use super::tools::{Access, Effect, ToolEntry, arg, b_arg, bo, int, obj, s_arg, st, u_arg};
use crate::attest::utc_string;
use crate::hash::sha256_hex;
use crate::model::{Project, StudyKind, fmt_num};
use crate::subassembly;
use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

/// On-disk format tag for saved traces.
pub const FORMAT: &str = "omp-agent-trace-1";

/// Maximum diff lines kept in [`diff_snapshots`] before truncating with a summary line.
const MAX_DIFF_LINES: usize = 24;

// ---------------------------------------------------------------------------------------------
// Data model
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceStatus {
    #[default]
    Active,
    Completed,
    Failed,
    Stopped,
}

impl TraceStatus {
    pub fn label(&self) -> &'static str {
        match self {
            TraceStatus::Active => "Active",
            TraceStatus::Completed => "Completed",
            TraceStatus::Failed => "Failed",
            TraceStatus::Stopped => "Stopped",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanStatus {
    #[default]
    Pending,
    InProgress,
    Done,
    Failed,
    Skipped,
}

impl PlanStatus {
    pub fn parse(s: &str) -> PlanStatus {
        let k: String = s.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>().to_ascii_lowercase();
        match k.as_str() {
            "inprogress" | "running" | "active" | "working" => PlanStatus::InProgress,
            "done" | "completed" | "complete" | "ok" => PlanStatus::Done,
            "failed" | "fail" | "error" | "blocked" => PlanStatus::Failed,
            "skipped" | "skip" | "cancelled" | "canceled" => PlanStatus::Skipped,
            _ => PlanStatus::Pending,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            PlanStatus::Pending => "pending",
            PlanStatus::InProgress => "in_progress",
            PlanStatus::Done => "done",
            PlanStatus::Failed => "failed",
            PlanStatus::Skipped => "skipped",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlanStep {
    pub title: String,
    pub status: PlanStatus,
    pub note: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelLinkRole {
    Initial,
    #[default]
    Modified,
    Run,
    Saved,
    Loaded,
}

impl ModelLinkRole {
    pub fn label(&self) -> &'static str {
        match self {
            ModelLinkRole::Initial => "initial",
            ModelLinkRole::Modified => "modified",
            ModelLinkRole::Run => "run",
            ModelLinkRole::Saved => "saved",
            ModelLinkRole::Loaded => "loaded",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelLink {
    pub timestamp: String,
    pub role: ModelLinkRole,
    pub model_name: String,
    pub model_path: Option<String>,
    pub model_sha256: String,
    pub study_kind: String,
    pub component_count: usize,
    pub geometry_count: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RunLink {
    pub timestamp: String,
    pub tool_name: String,
    pub study_kind: String,
    pub model_name: String,
    pub model_sha256: String,
    pub case_count: usize,
    pub status: String,
    pub duration_ms: u64,
    pub summary: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TraceDecision {
    pub timestamp: String,
    pub title: String,
    pub chosen: String,
    pub alternatives: Vec<String>,
    pub rationale: String,
    pub linked_sha256: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TraceProblem {
    pub timestamp: String,
    pub source: String,
    pub tool_name: Option<String>,
    pub summary: String,
    pub details: String,
    pub resolution: Option<String>,
    pub resolved: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorrectionSource {
    AutoDetected,
    #[default]
    EngineerNote,
    AgentLogged,
}

impl CorrectionSource {
    pub fn label(&self) -> &'static str {
        match self {
            CorrectionSource::AutoDetected => "auto-detected",
            CorrectionSource::EngineerNote => "engineer note",
            CorrectionSource::AgentLogged => "agent logged",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineerCorrection {
    pub timestamp: String,
    pub source: CorrectionSource,
    pub summary: String,
    pub rationale: String,
    pub diff_lines: Vec<String>,
    pub before_sha256: Option<String>,
    pub after_sha256: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceStepKind {
    Prompt,
    Reasoning,
    ToolCall,
    AssistantReply,
    Run,
    EngineerEdit,
    #[default]
    Note,
}

impl TraceStepKind {
    pub fn label(&self) -> &'static str {
        match self {
            TraceStepKind::Prompt => "prompt",
            TraceStepKind::Reasoning => "reasoning",
            TraceStepKind::ToolCall => "tool",
            TraceStepKind::AssistantReply => "reply",
            TraceStepKind::Run => "run",
            TraceStepKind::EngineerEdit => "engineer_edit",
            TraceStepKind::Note => "note",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TraceStep {
    pub seq: u32,
    pub timestamp: String,
    pub kind: TraceStepKind,
    pub title: String,
    pub detail: String,
    pub args_preview: Option<String>,
    pub output_preview: Option<String>,
    pub ok: Option<bool>,
    pub duration_ms: Option<u64>,
    pub model_sha256: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AgentTrace {
    pub format: String,
    pub id: String,
    pub title: String,
    pub created_utc: String,
    pub updated_utc: String,
    pub created_unix: u64,
    pub status: TraceStatus,
    pub provider: String,
    pub prompt: String,
    pub tags: Vec<String>,
    pub pinned: bool,
    pub plan: Vec<PlanStep>,
    pub decisions: Vec<TraceDecision>,
    pub problems: Vec<TraceProblem>,
    pub corrections: Vec<EngineerCorrection>,
    pub model_links: Vec<ModelLink>,
    pub run_links: Vec<RunLink>,
    pub steps: Vec<TraceStep>,
    pub final_summary: String,
}

// ---------------------------------------------------------------------------------------------
// Model snapshots & diffing
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CompSnap {
    pub name: String,
    pub kind: String,
    pub params: BTreeMap<String, String>,
}

impl Default for CompSnap {
    fn default() -> Self {
        CompSnap { name: String::new(), kind: String::new(), params: BTreeMap::new() }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelSnapshot {
    pub model_name: String,
    pub model_path: Option<String>,
    pub sha256: String,
    pub study_kind: String,
    pub study_summary: String,
    pub components: BTreeMap<u32, CompSnap>,
    pub connection_count: usize,
    pub geometry_count: usize,
    pub case_params: BTreeMap<String, String>,
    pub physics_tags: Vec<String>,
}

impl Default for ModelSnapshot {
    fn default() -> Self {
        ModelSnapshot {
            model_name: String::new(),
            model_path: None,
            sha256: String::new(),
            study_kind: String::new(),
            study_summary: String::new(),
            components: BTreeMap::new(),
            connection_count: 0,
            geometry_count: 0,
            case_params: BTreeMap::new(),
            physics_tags: vec![],
        }
    }
}

impl ModelSnapshot {
    /// Captures a canonical snapshot of `project` (with any open subassembly levels rooted) and its
    /// SHA-256 fingerprint.
    pub fn from_project(project: &Project, path: Option<&Path>) -> Self {
        let rooted = subassembly::rooted(project);
        let p = rooted.as_ref();
        let study_kind = p.study.kind.key().to_string();
        let study_summary = format_study_summary(p);

        let mut components = BTreeMap::new();
        let mut tags = BTreeSet::new();
        for c in &p.components {
            let mut params = BTreeMap::new();
            for (k, v) in &c.params {
                params.insert(k.clone(), show(v));
            }
            if let Some(m) = &c.material {
                params.insert("@material".into(), m.clone());
            }
            components.insert(c.id, CompSnap { name: c.name.clone(), kind: c.kind.clone(), params });
            if let Some(tag) = physics_tag_for_kind(&c.kind) {
                tags.insert(tag.to_string());
            }
        }
        if !p.assemblies.is_empty() {
            tags.insert("cad".into());
        }

        let mut case_params = BTreeMap::new();
        for cp in &p.cases.params {
            let vals = cp.values.iter().map(|v| fmt_num(*v)).collect::<Vec<_>>().join(", ");
            let entry = if cp.unit.trim().is_empty() { vals } else { format!("{vals} [{}]", cp.unit.trim()) };
            case_params.insert(cp.name.clone(), entry);
        }
        for cp in &p.cases.choice_params {
            case_params.insert(cp.name.clone(), cp.values.join(", "));
        }

        // Fingerprint the canonical model structure without serializing raw mesh / CAD blobs
        // (avoids multi-second UI freezes on large geometry models).
        let conns: Vec<(u32, &str, u32, &str)> = p
            .connections
            .iter()
            .map(|c| (c.a.comp, c.a.interface.as_str(), c.b.comp, c.b.interface.as_str()))
            .collect();
        let geoms: Vec<(u32, &str, usize, usize, usize, u32)> = p
            .geometries
            .iter()
            .map(|g| (g.id, g.name.as_str(), g.features.len(), g.regions.len(), g.interfaces.len(), g.next_feature_id))
            .collect();
        let asms: Vec<&str> = p.assemblies.iter().map(|a| a.name.as_str()).collect();
        let fp_bytes = serde_json::to_vec(&(
            &p.name,
            &study_kind,
            &study_summary,
            &components,
            &conns,
            &case_params,
            &geoms,
            &asms,
        ))
        .unwrap_or_default();
        let sha256 = sha256_hex(&fp_bytes);

        ModelSnapshot {
            model_name: p.name.clone(),
            model_path: path.map(|x| x.display().to_string()),
            sha256,
            study_kind,
            study_summary,
            components,
            connection_count: p.connections.len(),
            geometry_count: p.geometries.len() + p.assemblies.len(),
            case_params,
            physics_tags: tags.into_iter().collect(),
        }
    }
}

fn format_study_summary(p: &Project) -> String {
    let s = &p.study;
    let g = format!("g=({}, {}, {})", fmt_num(s.gravity[0]), fmt_num(s.gravity[1]), fmt_num(s.gravity[2]));
    match s.kind {
        StudyKind::Transient => format!(
            "Transient t_end={}s dt={}s out_dt={}s solver={} integrator={} {g}",
            fmt_num(s.t_end),
            fmt_num(s.dt),
            fmt_num(s.out_dt),
            s.effective_solver().label(),
            s.integrator.name(),
        ),
        StudyKind::Static => format!(
            "Static nonlinear={} continuation={} solver={} {g}",
            s.static_nonlinear,
            s.static_continuation.name(),
            s.effective_solver().label(),
        ),
        StudyKind::Modal => {
            format!("Modal n_modes={} damped={} preload={} {g}", s.n_modes, s.damped_modal, s.modal_preload)
        }
        StudyKind::Frequency => format!(
            "Frequency {}..{}Hz n={} log={} eta={}",
            fmt_num(s.f_min),
            fmt_num(s.f_max),
            s.n_freq,
            s.freq_log,
            fmt_num(s.loss_factor),
        ),
        StudyKind::RandomVibration => format!(
            "RandomVibration n_modes={} {}..{}Hz n={} zeta={} axis=({},{},{}) pts={} {g}",
            s.n_modes,
            fmt_num(s.psd_f_min),
            fmt_num(s.psd_f_max),
            s.psd_n_freqs,
            fmt_num(s.psd_damping),
            fmt_num(s.psd_axis[0]),
            fmt_num(s.psd_axis[1]),
            fmt_num(s.psd_axis[2]),
            s.psd_points.len(),
        ),
        StudyKind::DcSweep => format!(
            "DcSweep {}.{} {}..{} ({} pts, log={})",
            s.dc_sweep.primary_comp,
            s.dc_sweep.primary_attr,
            fmt_num(s.dc_sweep.start),
            fmt_num(s.dc_sweep.stop),
            s.dc_sweep.steps,
            s.dc_sweep.log,
        ),
        StudyKind::Buckling => format!("Buckling n_modes={} {g}", s.n_modes),
    }
}

fn physics_tag_for_kind(kind: &str) -> Option<&'static str> {
    use crate::library::is_kind_family;
    if is_kind_family(kind, "cfd") || kind.starts_with("fvm_") {
        Some("cfd")
    } else if kind.starts_with("th_") || kind.starts_with("dc_") {
        Some("thermal")
    } else if is_kind_family(kind, "circuit") {
        Some("circuit")
    } else if is_kind_family(kind, "mag") {
        Some("magnetics")
    } else if is_kind_family(kind, "gas") || is_kind_family(kind, "chem") {
        Some("gas")
    } else if is_kind_family(kind, "refrig") {
        Some("refrigeration")
    } else if is_kind_family(kind, "fe")
        || kind.starts_with("bolt_")
        || kind.starts_with("solid_")
        || kind.starts_with("peri_")
    {
        Some("fea")
    } else if kind.starts_with("ac_")
        || kind.starts_with("duct_")
        || kind.starts_with("rayl_")
        || kind.starts_with("vibroacoustic_")
    {
        Some("acoustics")
    } else if is_kind_family(kind, "hyd") {
        Some("hydraulics")
    } else if kind.starts_with("ctl_") || kind.starts_with("sens_") || is_kind_family(kind, "rom") {
        Some("control")
    } else if is_kind_family(kind, "pde") {
        Some("pde")
    } else if kind.starts_with("geom") || kind.starts_with("assembly") {
        Some("cad")
    } else if matches!(
        kind,
        "body"
            | "ground"
            | "revolute"
            | "prismatic"
            | "spherical"
            | "universal"
            | "cylindrical"
            | "planar"
            | "fixed"
            | "lock"
            | "distance"
            | "rack_pinion"
            | "gear"
            | "tsda"
            | "rsda"
            | "bushing"
            | "shaft"
            | "gearbox"
            | "clutch"
            | "brake"
            | "freewheel"
            | "force"
            | "fixed_support"
            | "prescribed_motion"
            | "point_probe"
            | "energy_probe"
            | "torque_source"
    ) || kind.starts_with("shaft_")
        || kind.starts_with("motor_")
        || is_kind_family(kind, "bearing")
        || kind.starts_with("applied_")
        || kind.starts_with("hydro_")
        || kind.starts_with("vehicle")
        || kind.starts_with("tire")
    {
        Some("mechanics")
    } else {
        None
    }
}

/// Concise, human-readable diff lines between two [`ModelSnapshot`] states (capped cleanly).
pub fn diff_snapshots(before: &ModelSnapshot, after: &ModelSnapshot) -> Vec<String> {
    let mut lines: Vec<String> = vec![];

    if before.model_name != after.model_name {
        lines.push(format!("~ model name: {} -> {}", before.model_name, after.model_name));
    }
    if before.study_summary != after.study_summary {
        lines.push(format!("~ study: {} -> {}", before.study_summary, after.study_summary));
    }

    for (id, bc) in &before.components {
        if !after.components.contains_key(id) {
            lines.push(format!("- removed {} ({})", bc.name, bc.kind));
        }
    }
    for (id, ac) in &after.components {
        if !before.components.contains_key(id) {
            lines.push(format!("+ added {} ({})", ac.name, ac.kind));
        }
    }
    for (id, ac) in &after.components {
        let Some(bc) = before.components.get(id) else { continue };
        if bc.name != ac.name {
            lines.push(format!("~ renamed {} -> {}", bc.name, ac.name));
        }
        if bc.kind != ac.kind {
            lines.push(format!("~ {} kind: {} -> {}", ac.name, bc.kind, ac.kind));
        }
        let mut keys = BTreeSet::new();
        keys.extend(bc.params.keys().cloned());
        keys.extend(ac.params.keys().cloned());
        for k in keys {
            match (bc.params.get(&k), ac.params.get(&k)) {
                (Some(bv), Some(av)) if bv != av => {
                    lines.push(format!("~ {}.{k}: {} -> {}", ac.name, clip(bv, 60), clip(av, 60)))
                }
                (None, Some(av)) => lines.push(format!("~ {}.{k}: set to {}", ac.name, clip(av, 60))),
                (Some(bv), None) => lines.push(format!("~ {}.{k}: cleared (was {})", ac.name, clip(bv, 60))),
                _ => {}
            }
        }
    }

    let mut ckeys = BTreeSet::new();
    ckeys.extend(before.case_params.keys().cloned());
    ckeys.extend(after.case_params.keys().cloned());
    for k in ckeys {
        match (before.case_params.get(&k), after.case_params.get(&k)) {
            (Some(bv), Some(av)) if bv != av => lines.push(format!("~ case_param {k}: {bv} -> {av}")),
            (None, Some(av)) => lines.push(format!("+ case_param {k} = {av}")),
            (Some(_), None) => lines.push(format!("- case_param {k}")),
            _ => {}
        }
    }

    if before.connection_count != after.connection_count {
        lines.push(format!("~ connections: {} -> {}", before.connection_count, after.connection_count));
    }
    if before.geometry_count != after.geometry_count {
        lines.push(format!("~ geometries: {} -> {}", before.geometry_count, after.geometry_count));
    }

    if lines.len() > MAX_DIFF_LINES {
        let extra = lines.len() - (MAX_DIFF_LINES - 1);
        lines.truncate(MAX_DIFF_LINES - 1);
        lines.push(format!("... (+{extra} more changes)"));
    }
    lines
}

/// Captures a [`ModelSnapshot`] from a live [`Access`] handle.
pub fn capture_snapshot(acc: &dyn Access) -> Option<ModelSnapshot> {
    acc.edit(
        "trace_snapshot",
        Box::new(|c| {
            let snap = ModelSnapshot::from_project(c.project, c.path.as_deref());
            serde_json::to_value(snap).map_err(|e| e.to_string())
        }),
    )
    .ok()
    .and_then(|v| serde_json::from_value(v).ok())
}

/// Captures both a [`ModelSnapshot`] and the current case count in one [`Access::edit`] round-trip.
pub(super) fn capture_snapshot_and_cases(acc: &dyn Access) -> Option<(ModelSnapshot, usize)> {
    let val = acc
        .edit(
            "trace_snapshot",
            Box::new(|c| {
                let snap = ModelSnapshot::from_project(c.project, c.path.as_deref());
                let cases = c.results.len().max(c.project.cases.cases.iter().filter(|x| x.active).count()).max(1);
                Ok(json!({ "snap": snap, "cases": cases }))
            }),
        )
        .ok()?;
    let snap: ModelSnapshot = serde_json::from_value(val["snap"].clone()).ok()?;
    let cases = val["cases"].as_u64().unwrap_or(1) as usize;
    Some((snap, cases))
}

// ---------------------------------------------------------------------------------------------
// AgentTrace methods
// ---------------------------------------------------------------------------------------------

static NEXT_ID_SEQ: AtomicU64 = AtomicU64::new(1);

fn now_unix_and_utc() -> (u64, String) {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    (secs, utc_string(secs))
}

fn generate_id(secs: u64, utc: &str) -> String {
    // utc is YYYY-MM-DDTHH:MM:SSZ -> YYYYMMDD_HHMMSS
    let stamp: String = utc
        .chars()
        .filter_map(|c| match c {
            '0'..='9' => Some(c),
            'T' => Some('_'),
            _ => None,
        })
        .collect();
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let seq = NEXT_ID_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let seed = format!("{secs}:{nanos}:{seq}:{pid}");
    let hex8 = &sha256_hex(seed.as_bytes())[..8];
    format!("{stamp}_{hex8}")
}

fn derive_title(prompt: &str, initial_model: Option<&ModelSnapshot>) -> String {
    let first_line = prompt.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("");
    if !first_line.is_empty() {
        let clean: String = first_line.split_whitespace().collect::<Vec<_>>().join(" ");
        if clean.chars().count() <= 72 {
            return clean;
        }
        let cut: String = clean.chars().take(69).collect();
        return format!("{cut}...");
    }
    if let Some(m) = initial_model
        && !m.model_name.trim().is_empty()
    {
        return format!("Session on {}", m.model_name.trim());
    }
    "Agent session".into()
}

fn normalize_tag(tag: &str) -> Option<String> {
    let t = tag.trim().to_ascii_lowercase();
    if t.is_empty() { None } else { Some(t) }
}

fn first_nonempty_line(s: &str, max_chars: usize) -> String {
    let line = s.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or(s.trim());
    clip(line, max_chars)
}

impl AgentTrace {
    /// Creates a new trace seeded with timestamp, unique sortable ID, derived title, initial
    /// model link (if provided), physics tags, and an initial [`TraceStepKind::Prompt`] step.
    pub fn new(prompt: &str, provider: &str, initial_model: Option<&ModelSnapshot>) -> Self {
        let (secs, utc) = now_unix_and_utc();
        let id = generate_id(secs, &utc);
        let title = derive_title(prompt, initial_model);
        let mut trace = AgentTrace {
            format: FORMAT.into(),
            id,
            title,
            created_utc: utc.clone(),
            updated_utc: utc,
            created_unix: secs,
            status: TraceStatus::Active,
            provider: provider.trim().to_string(),
            prompt: prompt.trim().to_string(),
            tags: vec![],
            pinned: false,
            plan: vec![],
            decisions: vec![],
            problems: vec![],
            corrections: vec![],
            model_links: vec![],
            run_links: vec![],
            steps: vec![],
            final_summary: String::new(),
        };
        if let Some(snap) = initial_model {
            trace.add_tags(&snap.physics_tags);
            trace.link_model(ModelLinkRole::Initial, snap);
        }
        if !trace.prompt.is_empty() {
            let p = trace.prompt.clone();
            let sha = initial_model.map(|s| s.sha256.clone());
            trace.add_step(TraceStepKind::Prompt, "User prompt", clip(&p, 2000), None, None, None, None, sha);
        }
        trace
    }

    pub fn add_step(
        &mut self,
        kind: TraceStepKind,
        title: impl Into<String>,
        detail: impl Into<String>,
        args_preview: Option<String>,
        output_preview: Option<String>,
        ok: Option<bool>,
        duration_ms: Option<u64>,
        model_sha256: Option<String>,
    ) -> u32 {
        let (_, utc) = now_unix_and_utc();
        let seq = self.steps.last().map_or(0, |s| s.seq) + 1;
        self.steps.push(TraceStep {
            seq,
            timestamp: utc.clone(),
            kind,
            title: title.into(),
            detail: detail.into(),
            args_preview,
            output_preview,
            ok,
            duration_ms,
            model_sha256,
        });
        self.updated_utc = utc;
        seq
    }

    pub fn set_plan(&mut self, steps: Vec<PlanStep>) {
        let (_, utc) = now_unix_and_utc();
        self.plan = steps;
        self.updated_utc = utc;
    }

    pub fn record_decision(
        &mut self,
        title: impl Into<String>,
        chosen: impl Into<String>,
        alternatives: Vec<String>,
        rationale: impl Into<String>,
        linked_sha256: Option<String>,
    ) {
        let (_, utc) = now_unix_and_utc();
        self.decisions.push(TraceDecision {
            timestamp: utc.clone(),
            title: title.into(),
            chosen: chosen.into(),
            alternatives: alternatives.into_iter().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect(),
            rationale: rationale.into(),
            linked_sha256,
        });
        self.updated_utc = utc;
    }

    pub fn record_problem(
        &mut self,
        source: impl Into<String>,
        tool_name: Option<String>,
        summary: impl Into<String>,
        details: impl Into<String>,
    ) {
        let (_, utc) = now_unix_and_utc();
        self.problems.push(TraceProblem {
            timestamp: utc.clone(),
            source: source.into(),
            tool_name,
            summary: summary.into(),
            details: details.into(),
            resolution: None,
            resolved: false,
        });
        self.updated_utc = utc;
    }

    /// Marks the latest matching unresolved problem as resolved, or adds a new resolved problem if
    /// no open problem matches `match_hint`.
    pub fn resolve_problem(&mut self, match_hint: Option<&str>, resolution: impl Into<String>) {
        let (_, utc) = now_unix_and_utc();
        let res = resolution.into();
        let hint = match_hint.map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty());

        let idx = self.problems.iter().rposition(|p| {
            if p.resolved {
                return false;
            }
            match &hint {
                None => true,
                Some(h) => {
                    p.summary.to_ascii_lowercase().contains(h)
                        || p.source.to_ascii_lowercase().contains(h)
                        || p.details.to_ascii_lowercase().contains(h)
                        || p.tool_name.as_deref().is_some_and(|t| t.to_ascii_lowercase().contains(h))
                }
            }
        });

        if let Some(i) = idx {
            self.problems[i].resolution = Some(res);
            self.problems[i].resolved = true;
        } else {
            self.problems.push(TraceProblem {
                timestamp: utc.clone(),
                source: "resolved".into(),
                tool_name: None,
                summary: match_hint.map(str::trim).filter(|s| !s.is_empty()).unwrap_or("Resolved issue").to_string(),
                details: String::new(),
                resolution: Some(res),
                resolved: true,
            });
        }
        self.updated_utc = utc;
    }

    pub fn record_correction(
        &mut self,
        source: CorrectionSource,
        summary: impl Into<String>,
        rationale: impl Into<String>,
        diff_lines: Vec<String>,
        before_sha256: Option<String>,
        after_sha256: Option<String>,
    ) {
        let (_, utc) = now_unix_and_utc();
        let summary_s = summary.into();
        let rationale_s = rationale.into();
        let detail = if diff_lines.is_empty() {
            rationale_s.clone()
        } else if rationale_s.is_empty() {
            diff_lines.join("\n")
        } else {
            format!("{rationale_s}\n{}", diff_lines.join("\n"))
        };
        self.corrections.push(EngineerCorrection {
            timestamp: utc.clone(),
            source,
            summary: summary_s.clone(),
            rationale: rationale_s,
            diff_lines,
            before_sha256,
            after_sha256: after_sha256.clone(),
        });
        self.add_step(TraceStepKind::EngineerEdit, summary_s, detail, None, None, Some(true), None, after_sha256);
    }

    /// Appends a [`ModelLink`], deduplicating consecutive identical `(role, sha256)` entries.
    pub fn link_model(&mut self, role: ModelLinkRole, snap: &ModelSnapshot) {
        if let Some(last) = self.model_links.last()
            && last.role == role
            && last.model_sha256 == snap.sha256
            && last.model_path == snap.model_path
        {
            return;
        }
        let (_, utc) = now_unix_and_utc();
        self.model_links.push(ModelLink {
            timestamp: utc.clone(),
            role,
            model_name: snap.model_name.clone(),
            model_path: snap.model_path.clone(),
            model_sha256: snap.sha256.clone(),
            study_kind: snap.study_kind.clone(),
            component_count: snap.components.len(),
            geometry_count: snap.geometry_count,
        });
        self.add_tags(&snap.physics_tags);
        self.updated_utc = utc;
    }

    pub fn link_run(&mut self, run: RunLink) {
        let (_, utc) = now_unix_and_utc();
        self.run_links.push(run);
        self.updated_utc = utc;
    }

    pub fn add_tags(&mut self, tags: &[String]) {
        for t in tags {
            if let Some(norm) = normalize_tag(t)
                && !self.tags.iter().any(|existing| existing == &norm)
            {
                self.tags.push(norm);
            }
        }
    }

    pub fn finish(&mut self, status: TraceStatus, summary: Option<&str>) {
        let (_, utc) = now_unix_and_utc();
        self.status = status;
        if let Some(s) = summary.map(str::trim).filter(|s| !s.is_empty()) {
            self.final_summary = clip(s, 1200);
        }
        self.updated_utc = utc;
    }

    /// Returns true if any linked model or run matches the given model name, file path, or SHA-256.
    pub fn matches_model(&self, name: Option<&str>, path: Option<&Path>, sha256: Option<&str>) -> bool {
        let sha_q = sha256.map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty());
        let path_q = path.map(|p| p.to_string_lossy().to_ascii_lowercase());
        let name_q = name.map(|n| n.trim().to_ascii_lowercase()).filter(|n| !n.is_empty());

        if sha_q.is_none() && path_q.is_none() && name_q.is_none() {
            return true;
        }

        for m in &self.model_links {
            if let Some(s) = &sha_q
                && !m.model_sha256.is_empty()
                && m.model_sha256.to_ascii_lowercase().starts_with(s.as_str())
            {
                return true;
            }
            if let (Some(pq), Some(mp)) = (&path_q, &m.model_path)
                && mp.to_ascii_lowercase() == *pq
            {
                return true;
            }
            if let Some(nq) = &name_q
                && (m.model_name.to_ascii_lowercase().contains(nq)
                    || m.model_path.as_deref().is_some_and(|mp| mp.to_ascii_lowercase().contains(nq)))
            {
                return true;
            }
        }
        for r in &self.run_links {
            if let Some(s) = &sha_q
                && !r.model_sha256.is_empty()
                && r.model_sha256.to_ascii_lowercase().starts_with(s.as_str())
            {
                return true;
            }
            if let Some(nq) = &name_q
                && r.model_name.to_ascii_lowercase().contains(nq)
            {
                return true;
            }
        }
        false
    }

    /// Lightweight summary card metadata for lists and search hits.
    pub fn summary(&self) -> TraceSummary {
        let mut model_names: Vec<String> = vec![];
        let mut model_paths: Vec<String> = vec![];
        let mut model_sha256s: Vec<String> = vec![];
        for m in &self.model_links {
            if !m.model_name.is_empty() && !model_names.contains(&m.model_name) {
                model_names.push(m.model_name.clone());
            }
            if let Some(p) = &m.model_path
                && !p.is_empty()
                && !model_paths.contains(p)
            {
                model_paths.push(p.clone());
            }
            if !m.model_sha256.is_empty() && !model_sha256s.contains(&m.model_sha256) {
                model_sha256s.push(m.model_sha256.clone());
            }
        }
        for r in &self.run_links {
            if !r.model_name.is_empty() && !model_names.contains(&r.model_name) {
                model_names.push(r.model_name.clone());
            }
            if !r.model_sha256.is_empty() && !model_sha256s.contains(&r.model_sha256) {
                model_sha256s.push(r.model_sha256.clone());
            }
        }
        TraceSummary {
            id: self.id.clone(),
            title: self.title.clone(),
            created_utc: self.created_utc.clone(),
            updated_utc: self.updated_utc.clone(),
            created_unix: self.created_unix,
            status: self.status,
            provider: self.provider.clone(),
            prompt_preview: first_nonempty_line(&self.prompt, 160),
            model_names,
            model_paths,
            model_sha256s,
            tags: self.tags.clone(),
            pinned: self.pinned,
            step_count: self.steps.len(),
            decision_count: self.decisions.len(),
            problem_count: self.problems.len(),
            open_problem_count: self.problems.iter().filter(|p| !p.resolved).count(),
            correction_count: self.corrections.len(),
            run_count: self.run_links.len(),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Persistence & search
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TraceSummary {
    pub id: String,
    pub title: String,
    pub created_utc: String,
    pub updated_utc: String,
    pub created_unix: u64,
    pub status: TraceStatus,
    pub provider: String,
    pub prompt_preview: String,
    pub model_names: Vec<String>,
    pub model_paths: Vec<String>,
    pub model_sha256s: Vec<String>,
    pub tags: Vec<String>,
    pub pinned: bool,
    pub step_count: usize,
    pub decision_count: usize,
    pub problem_count: usize,
    pub open_problem_count: usize,
    pub correction_count: usize,
    pub run_count: usize,
}

#[derive(Clone, Debug, Default)]
pub struct TraceQuery {
    pub query: String,
    pub model_name: Option<String>,
    pub model_path: Option<String>,
    pub model_sha256: Option<String>,
    pub tag: Option<String>,
    pub only_with_problems: bool,
    pub only_with_corrections: bool,
    pub only_with_runs: bool,
    pub only_pinned: bool,
    pub limit: usize,
}

#[derive(Clone, Debug)]
pub struct TraceHit {
    pub summary: TraceSummary,
    pub score: u32,
    pub snippets: Vec<String>,
}

/// Directory where traces are stored: thread-local override (see [`enter_thread_traces_dir`])
/// first, then `OMP_TRACES_DIR` when non-empty, else `<config_dir>/traces`.
pub fn traces_dir() -> PathBuf {
    if let Some(p) = THREAD_TRACES_DIR.with(|c| c.borrow().clone()) {
        return p;
    }
    if let Ok(v) = std::env::var("OMP_TRACES_DIR") {
        let t = v.trim();
        if !t.is_empty() {
            return PathBuf::from(t);
        }
    }
    config::config_dir().join("traces")
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 96 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn sanitize_id(id: &str) -> String {
    let clean: String = id.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').take(96).collect();
    if clean.is_empty() {
        let (secs, utc) = now_unix_and_utc();
        generate_id(secs, &utc)
    } else {
        clean
    }
}

fn trace_file_path(dir: &Path, id: &str) -> Result<PathBuf, String> {
    if !valid_id(id) {
        return Err(format!("invalid trace id '{id}' (must match [A-Za-z0-9_-]+)"));
    }
    Ok(dir.join(format!("{id}.json")))
}

/// Atomically writes `trace` into `dir/<id>.json` and bumps [`trace_revision`].
pub fn save_trace(dir: &Path, trace: &AgentTrace) -> Result<PathBuf, String> {
    let mut normalized = trace.clone();
    if normalized.format.is_empty() {
        normalized.format = FORMAT.into();
    }
    normalized.id = sanitize_id(&normalized.id);
    let dest = trace_file_path(dir, &normalized.id)?;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let bytes = serde_json::to_vec_pretty(&normalized).map_err(|e| format!("serialize trace: {e}"))?;
    let seq = NEXT_ID_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(".{}.{}.{seq}.tmp", normalized.id, std::process::id()));
    std::fs::write(&tmp, &bytes).map_err(|e| format!("{}: {e}", tmp.display()))?;
    if let Err(e) = std::fs::rename(&tmp, &dest) {
        #[cfg(windows)]
        {
            let _ = std::fs::remove_file(&dest);
            std::fs::rename(&tmp, &dest).map_err(|e2| {
                let _ = std::fs::remove_file(&tmp);
                format!("{}: {e2} (after {e})", dest.display())
            })?;
        }
        #[cfg(not(windows))]
        {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("{}: {e}", dest.display()));
        }
    }
    bump_revision();
    Ok(dest)
}

/// Loads a saved trace by ID from `dir`.
pub fn load_trace(dir: &Path, id: &str) -> Result<AgentTrace, String> {
    let path = trace_file_path(dir, id)?;
    let text =
        std::fs::read_to_string(&path).map_err(|e| format!("trace '{id}' not found ({}): {e}", path.display()))?;
    let mut t: AgentTrace = serde_json::from_str(&text).map_err(|e| format!("trace '{id}' JSON error: {e}"))?;
    if t.id.is_empty() {
        t.id = id.to_string();
    }
    if t.format.is_empty() {
        t.format = FORMAT.into();
    }
    Ok(t)
}

/// Deletes a saved trace by ID from `dir`.
pub fn delete_trace(dir: &Path, id: &str) -> Result<(), String> {
    let path = trace_file_path(dir, id)?;
    std::fs::remove_file(&path).map_err(|e| format!("delete trace '{id}': {e}"))?;
    bump_revision();
    Ok(())
}

/// Imports an exported trace JSON file into `dir`, ensuring a valid format tag and unique ID.
pub fn import_trace(dir: &Path, file: &Path) -> Result<AgentTrace, String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let mut trace: AgentTrace =
        serde_json::from_str(&text).map_err(|e| format!("{}: invalid trace JSON: {e}", file.display()))?;
    if trace.format != FORMAT {
        return Err(format!("{}: expected trace format '{}', got '{}'", file.display(), FORMAT, trace.format));
    }
    let mut id = sanitize_id(&trace.id);
    if dir.join(format!("{id}.json")).exists() {
        let (secs, utc) = now_unix_and_utc();
        id = generate_id(secs, &utc);
    }
    trace.id = id;
    save_trace(dir, &trace)?;
    Ok(trace)
}

fn load_all_traces(dir: &Path) -> Vec<AgentTrace> {
    let Ok(rd) = std::fs::read_dir(dir) else { return vec![] };
    let mut out = vec![];
    for entry in rd.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        if path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.')) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        let Ok(mut t) = serde_json::from_str::<AgentTrace>(&text) else { continue };
        if t.format != FORMAT {
            continue;
        }
        if t.id.is_empty()
            && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
        {
            t.id = stem.to_string();
        }
        out.push(t);
    }
    out.sort_by(|a, b| b.created_unix.cmp(&a.created_unix).then_with(|| b.id.cmp(&a.id)));
    out
}

/// Lists all saved traces in `dir`, newest first. Corrupt files are skipped cleanly.
pub fn list_traces(dir: &Path) -> Vec<TraceSummary> {
    load_all_traces(dir).into_iter().map(|t| t.summary()).collect()
}

fn tokenize(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .map(|w| w.trim().to_ascii_lowercase())
        .filter(|w| !w.is_empty())
        .collect()
}

fn field_hits(tokens: &[String], text: &str) -> u32 {
    if text.is_empty() {
        return 0;
    }
    let low = text.to_ascii_lowercase();
    tokens.iter().filter(|tok| low.contains(tok.as_str())).count() as u32
}

/// Searches traces in `dir` with metadata filters and weighted tokenized full-text relevance.
pub fn search_traces(dir: &Path, q: &TraceQuery) -> Vec<TraceHit> {
    let limit = if q.limit == 0 { 20 } else { q.limit };
    let tokens = tokenize(&q.query);
    let tag_filter = q.tag.as_deref().and_then(normalize_tag);
    let path_filter = q.model_path.as_deref().map(Path::new);

    let mut hits: Vec<TraceHit> = vec![];
    for t in load_all_traces(dir) {
        if q.only_pinned && !t.pinned {
            continue;
        }
        if q.only_with_problems && t.problems.is_empty() {
            continue;
        }
        if q.only_with_corrections && t.corrections.is_empty() {
            continue;
        }
        if q.only_with_runs && t.run_links.is_empty() {
            continue;
        }
        if let Some(ref tf) = tag_filter
            && !t.tags.iter().any(|x| x == tf)
        {
            continue;
        }
        if (q.model_name.is_some() || path_filter.is_some() || q.model_sha256.is_some())
            && !t.matches_model(q.model_name.as_deref(), path_filter, q.model_sha256.as_deref())
        {
            continue;
        }

        let mut score: u32 = 0;
        let mut snippets: Vec<String> = vec![];
        let mut matched_tokens: BTreeSet<usize> = BTreeSet::new();

        let record_matches = |text: &str, matched: &mut BTreeSet<usize>| {
            let low = text.to_ascii_lowercase();
            let mut c = 0u32;
            for (i, tok) in tokens.iter().enumerate() {
                if low.contains(tok.as_str()) {
                    matched.insert(i);
                    c += 1;
                }
            }
            c
        };

        if !tokens.is_empty() {
            score += record_matches(&t.title, &mut matched_tokens) * 10;
            score += record_matches(&t.prompt, &mut matched_tokens) * 8;
            for tag in &t.tags {
                score += record_matches(tag, &mut matched_tokens) * 7;
            }
            for m in &t.model_links {
                score += record_matches(&m.model_name, &mut matched_tokens) * 6;
                if let Some(p) = &m.model_path {
                    score += record_matches(p, &mut matched_tokens) * 5;
                }
            }
            for d in &t.decisions {
                let text = format!(
                    "{} | chosen: {} | alternatives: {} | {}",
                    d.title,
                    d.chosen,
                    d.alternatives.join(", "),
                    d.rationale
                );
                let c = record_matches(&text, &mut matched_tokens);
                if c > 0 {
                    score += c * 9;
                    if snippets.len() < 4 {
                        snippets.push(format!("decision: {} -> {}", clip(&d.title, 60), clip(&d.chosen, 80)));
                    }
                }
            }
            for p in &t.problems {
                let text = format!("{} {} {}", p.summary, p.details, p.resolution.as_deref().unwrap_or(""));
                let c = record_matches(&text, &mut matched_tokens);
                if c > 0 {
                    score += c * 9;
                    if snippets.len() < 4 {
                        let res = p.resolution.as_deref().map(|r| format!(" -> {}", clip(r, 70))).unwrap_or_default();
                        snippets.push(format!("problem: {}{res}", clip(&p.summary, 70)));
                    }
                }
            }
            for corr in &t.corrections {
                let text = format!("{} {} {}", corr.summary, corr.rationale, corr.diff_lines.join(" "));
                let c = record_matches(&text, &mut matched_tokens);
                if c > 0 {
                    score += c * 9;
                    if snippets.len() < 4 {
                        snippets.push(format!("correction: {}", clip(&corr.summary, 90)));
                    }
                }
            }
            for r in &t.run_links {
                let text = format!("{} {} {} {}", r.tool_name, r.study_kind, r.model_name, r.summary);
                let c = record_matches(&text, &mut matched_tokens);
                if c > 0 {
                    score += c * 6;
                    if snippets.len() < 4 {
                        snippets.push(format!("run ({}): {}", r.tool_name, clip(&r.summary, 80)));
                    }
                }
            }
            let fc = record_matches(&t.final_summary, &mut matched_tokens);
            if fc > 0 {
                score += fc * 5;
                if snippets.len() < 4 {
                    snippets.push(format!("summary: {}", first_nonempty_line(&t.final_summary, 90)));
                }
            }
            for s in &t.steps {
                let c = record_matches(&s.title, &mut matched_tokens) + field_hits(&tokens, &s.detail).min(2);
                if c > 0 {
                    score += c * 3;
                    if snippets.len() < 4 && !s.title.is_empty() {
                        snippets.push(format!("step #{}: {}", s.seq, clip(&s.title, 80)));
                    }
                }
            }
            if score == 0 {
                continue;
            }
            // Bonus when all query tokens matched somewhere in the trace
            if matched_tokens.len() == tokens.len() {
                score += 15;
            }
        } else {
            score = 1;
            if let Some(d) = t.decisions.last() {
                snippets.push(format!("decision: {} -> {}", clip(&d.title, 60), clip(&d.chosen, 70)));
            }
            if let Some(p) = t.problems.last() {
                let res = p.resolution.as_deref().map(|r| format!(" -> {}", clip(r, 60))).unwrap_or_default();
                snippets.push(format!("problem: {}{res}", clip(&p.summary, 60)));
            }
            if let Some(c) = t.corrections.last() {
                snippets.push(format!("correction: {}", clip(&c.summary, 80)));
            }
        }

        if t.pinned {
            score += 4;
        }
        hits.push(TraceHit { summary: t.summary(), score, snippets });
    }

    hits.sort_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| b.summary.created_unix.cmp(&a.summary.created_unix))
            .then_with(|| b.summary.id.cmp(&a.summary.id))
    });
    hits.truncate(limit);
    hits
}

// ---------------------------------------------------------------------------------------------
// Export & chat context brief
// ---------------------------------------------------------------------------------------------

fn short_sha(s: &str) -> String {
    s.chars().take(12).collect()
}

fn md_cell(s: &str) -> String {
    s.replace('|', "/").replace('\n', " ")
}

/// Renders a complete engineering record of `trace` in Markdown.
pub fn render_markdown(trace: &AgentTrace) -> String {
    let mut s = String::new();
    s += &format!("# Agent Trace: {}\n\n", trace.title);
    s += &format!("- **ID:** `{}`\n", trace.id);
    s += &format!("- **Status:** {}\n", trace.status.label());
    if !trace.provider.is_empty() {
        s += &format!("- **Provider:** {}\n", trace.provider);
    }
    s += &format!("- **Created (UTC):** {}\n", trace.created_utc);
    s += &format!("- **Updated (UTC):** {}\n", trace.updated_utc);
    if !trace.tags.is_empty() {
        s += &format!("- **Tags:** {}\n", trace.tags.join(", "));
    }
    if trace.pinned {
        s += "- **Pinned:** yes\n";
    }
    s += "\n";

    if !trace.prompt.is_empty() {
        s += "## Prompt\n\n";
        s += &trace.prompt;
        s += "\n\n";
    }

    if !trace.model_links.is_empty() {
        s += "## Linked Designs\n\n";
        s += "| Time (UTC) | Role | Model | Study | Components | Geometries | SHA-256 | Path |\n";
        s += "|---|---|---|---|---:|---:|---|---|\n";
        for m in &trace.model_links {
            let sha = short_sha(&m.model_sha256);
            s += &format!(
                "| {} | {} | {} | {} | {} | {} | `{}` | {} |\n",
                md_cell(&m.timestamp),
                m.role.label(),
                md_cell(&m.model_name),
                md_cell(&m.study_kind),
                m.component_count,
                m.geometry_count,
                sha,
                md_cell(m.model_path.as_deref().unwrap_or("-")),
            );
        }
        s += "\n";
    }

    if !trace.run_links.is_empty() {
        s += "## Linked Simulation Runs\n\n";
        s += "| Time (UTC) | Tool | Study | Model | Cases | Status | Duration | Summary |\n";
        s += "|---|---|---|---|---:|---|---:|---|\n";
        for r in &trace.run_links {
            s += &format!(
                "| {} | `{}` | {} | {} | {} | {} | {:.2} s | {} |\n",
                md_cell(&r.timestamp),
                md_cell(&r.tool_name),
                md_cell(&r.study_kind),
                md_cell(&r.model_name),
                r.case_count,
                md_cell(&r.status),
                r.duration_ms as f64 / 1000.0,
                md_cell(&clip(&r.summary, 140)),
            );
        }
        s += "\n";
    }

    if !trace.plan.is_empty() {
        s += "## Execution Plan\n\n";
        for p in &trace.plan {
            let box_mark = match p.status {
                PlanStatus::Done => "x",
                _ => " ",
            };
            let note = if p.note.is_empty() { String::new() } else { format!(" — {}", p.note) };
            s += &format!("- [{box_mark}] **{}** (`{}`){note}\n", p.title, p.status.label());
        }
        s += "\n";
    }

    if !trace.decisions.is_empty() {
        s += "## Decisions & Options Considered\n\n";
        for (i, d) in trace.decisions.iter().enumerate() {
            s += &format!("### {}. {}\n\n", i + 1, d.title);
            s += &format!("- **Chosen:** {}\n", d.chosen);
            if !d.alternatives.is_empty() {
                s += &format!("- **Alternatives considered:** {}\n", d.alternatives.join("; "));
            }
            if !d.rationale.is_empty() {
                s += &format!("- **Rationale:** {}\n", d.rationale);
            }
            if let Some(sha) = &d.linked_sha256 {
                s += &format!("- **Model SHA-256:** `{}`\n", short_sha(sha));
            }
            s += "\n";
        }
    }

    if !trace.problems.is_empty() {
        s += "## Problems & Resolutions\n\n";
        for (i, p) in trace.problems.iter().enumerate() {
            let state = if p.resolved { "resolved" } else { "open" };
            let tool = p.tool_name.as_deref().map(|t| format!(" via `{t}`")).unwrap_or_default();
            s += &format!("{}. **[{}]** ({}{tool}) {}\n", i + 1, state, p.source, p.summary);
            if !p.details.is_empty() {
                s += &format!("   - Details: {}\n", clip(&p.details, 400).replace('\n', " "));
            }
            if let Some(res) = &p.resolution {
                s += &format!("   - Resolution: {res}\n");
            }
        }
        s += "\n";
    }

    if !trace.corrections.is_empty() {
        s += "## Engineer Corrections\n\n";
        for (i, c) in trace.corrections.iter().enumerate() {
            s += &format!("### {}. {} ({})\n\n", i + 1, c.summary, c.source.label());
            if !c.rationale.is_empty() {
                s += &format!("- **Rationale:** {}\n", c.rationale);
            }
            if let (Some(b), Some(a)) = (&c.before_sha256, &c.after_sha256) {
                s += &format!("- **Model fingerprint:** `{}` -> `{}`\n", short_sha(b), short_sha(a));
            }
            if !c.diff_lines.is_empty() {
                s += "\n```text\n";
                for line in &c.diff_lines {
                    s += line;
                    s.push('\n');
                }
                s += "```\n";
            }
            s += "\n";
        }
    }

    if !trace.steps.is_empty() {
        s += "## Timeline\n\n";
        for step in &trace.steps {
            let status = match step.ok {
                Some(true) => " [ok]",
                Some(false) => " [err]",
                None => "",
            };
            let dur = step.duration_ms.map(|d| format!(" ({:.2}s)", d as f64 / 1000.0)).unwrap_or_default();
            s += &format!(
                "{}. `{}` **{}**{} — {}{dur}\n",
                step.seq,
                step.timestamp,
                step.kind.label(),
                status,
                step.title
            );
            if let Some(args) = &step.args_preview
                && !args.is_empty()
            {
                s += &format!("   - Args: `{}`\n", clip(args, 200).replace('\n', " "));
            }
            if !step.detail.is_empty() {
                s += &format!("   - {}\n", clip(&step.detail, 300).replace('\n', " "));
            }
            if let Some(out) = &step.output_preview
                && !out.is_empty()
            {
                s += &format!("   - Output: {}\n", clip(out, 240).replace('\n', " "));
            }
        }
        s += "\n";
    }

    if !trace.final_summary.is_empty() {
        s += "## Final Summary\n\n";
        s += &trace.final_summary;
        s += "\n";
    }

    s
}

/// Concise reusable summary ready to inject as prior context into a new assistant conversation.
pub fn context_brief(trace: &AgentTrace) -> String {
    let mut s = format!(
        "[Prior Agent Trace {} | {} | {} | {}]\n",
        trace.id,
        trace.created_utc,
        trace.status.label(),
        trace.title
    );
    if !trace.prompt.is_empty() {
        s += &format!("Prompt: {}\n", clip(&trace.prompt, 240));
    }
    if let Some(m) = trace.model_links.last() {
        let sha = short_sha(&m.model_sha256);
        s += &format!("Model: {} ({}, {} components, sha256:{sha})\n", m.model_name, m.study_kind, m.component_count);
    }
    if !trace.decisions.is_empty() {
        s += "Key decisions:\n";
        for d in trace.decisions.iter().take(6) {
            let alts = if d.alternatives.is_empty() {
                String::new()
            } else {
                format!(" (alternatives: {})", d.alternatives.join(", "))
            };
            let why = if d.rationale.is_empty() { String::new() } else { format!(" — {}", clip(&d.rationale, 120)) };
            s += &format!("- {}: chose {}{alts}{why}\n", d.title, d.chosen);
        }
    }
    if !trace.problems.is_empty() {
        s += "Problems & resolutions:\n";
        for p in trace.problems.iter().take(6) {
            let res = p
                .resolution
                .as_deref()
                .map(|r| format!(" -> resolved: {}", clip(r, 120)))
                .unwrap_or_else(|| " (unresolved)".into());
            s += &format!("- {}{res}\n", clip(&p.summary, 120));
        }
    }
    if !trace.corrections.is_empty() {
        s += "Engineer corrections:\n";
        for c in trace.corrections.iter().take(6) {
            let why = if c.rationale.is_empty() { String::new() } else { format!(" — {}", clip(&c.rationale, 120)) };
            s += &format!("- {}{why}\n", clip(&c.summary, 120));
            for dl in c.diff_lines.iter().take(4) {
                s += &format!("    {dl}\n");
            }
        }
    }
    if !trace.run_links.is_empty() {
        s += "Linked runs:\n";
        for r in trace.run_links.iter().rev().take(3) {
            s += &format!("- {} ({}, {}): {}\n", r.tool_name, r.study_kind, r.status, clip(&r.summary, 140));
        }
    }
    if !trace.final_summary.is_empty() {
        s += &format!("Outcome: {}\n", clip(&trace.final_summary, 300));
    }
    s
}

// ---------------------------------------------------------------------------------------------
// Active Trace Runtime (thread-safe + thread-local scoped)
// ---------------------------------------------------------------------------------------------

pub type PlanListener = Arc<dyn Fn(Vec<PlanStep>) + Send + Sync>;

type GlobalStackEntry = (u64, String, Option<PlanListener>);

static GLOBAL_ACTIVE: OnceLock<Mutex<Option<String>>> = OnceLock::new();
static GLOBAL_STACK: OnceLock<Mutex<Vec<GlobalStackEntry>>> = OnceLock::new();
static GLOBAL_PLAN_CB: OnceLock<Mutex<Option<PlanListener>>> = OnceLock::new();
static STORE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
static TRACE_REV: AtomicU64 = AtomicU64::new(1);
static NEXT_GUARD_TOKEN: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static THREAD_TRACES_DIR: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
    static THREAD_ACTIVE: RefCell<Option<String>> = const { RefCell::new(None) };
    static THREAD_PLAN_CB: RefCell<Option<PlanListener>> = const { RefCell::new(None) };
}

fn global_active_lock() -> &'static Mutex<Option<String>> {
    GLOBAL_ACTIVE.get_or_init(|| Mutex::new(None))
}

fn global_stack_lock() -> &'static Mutex<Vec<GlobalStackEntry>> {
    GLOBAL_STACK.get_or_init(|| Mutex::new(Vec::new()))
}

fn global_plan_lock() -> &'static Mutex<Option<PlanListener>> {
    GLOBAL_PLAN_CB.get_or_init(|| Mutex::new(None))
}

fn store_lock() -> &'static Mutex<()> {
    STORE_LOCK.get_or_init(|| Mutex::new(()))
}

fn is_thread_isolated() -> bool {
    THREAD_TRACES_DIR.with(|c| c.borrow().is_some())
}

/// RAII guard scoping an isolated traces directory and thread-local active trace state to the
/// current thread (restoring previous values on drop).
pub struct ThreadTraceDirGuard {
    prev_dir: Option<PathBuf>,
    prev_active: Option<String>,
}

impl Drop for ThreadTraceDirGuard {
    fn drop(&mut self) {
        let prev_active = self.prev_active.take();
        let prev_dir = self.prev_dir.take();
        THREAD_ACTIVE.with(|c| *c.borrow_mut() = prev_active);
        THREAD_TRACES_DIR.with(|c| *c.borrow_mut() = prev_dir);
    }
}

/// Scopes [`traces_dir`] to `dir` on the current thread and isolates [`active_trace_id`] from
/// process-global state until the returned guard is dropped.
pub fn enter_thread_traces_dir(dir: PathBuf) -> ThreadTraceDirGuard {
    let prev_dir = THREAD_TRACES_DIR.with(|c| c.borrow_mut().replace(dir));
    let prev_active = THREAD_ACTIVE.with(|c| c.borrow_mut().take());
    ThreadTraceDirGuard { prev_dir, prev_active }
}

/// Sets the process-global active trace ID override (used by the GUI or explicit sessions).
pub fn set_active_trace(id: Option<String>) {
    if let Ok(mut g) = global_active_lock().lock() {
        *g = id;
    }
}

/// Returns the active trace ID for the current thread. When isolated via
/// [`enter_thread_traces_dir`], returns only the thread-local trace ID without falling back to
/// process-global state.
pub fn active_trace_id() -> Option<String> {
    if is_thread_isolated() {
        return THREAD_ACTIVE.with(|c| c.borrow().clone());
    }
    if let Some(tid) = THREAD_ACTIVE.with(|c| c.borrow().clone()) {
        return Some(tid);
    }
    global_active_trace_id()
}

/// Returns the process-global active trace ID (top of the scoped global stack, else any explicit
/// [`set_active_trace`] override).
pub fn global_active_trace_id() -> Option<String> {
    if let Ok(g) = global_stack_lock().lock()
        && let Some((_, id, _)) = g.last()
    {
        return Some(id.clone());
    }
    global_active_lock().lock().ok().and_then(|g| g.clone())
}

/// Registers a global listener notified whenever `trace_plan` updates the plan (for GUI updates).
pub fn set_plan_listener(cb: Option<PlanListener>) {
    if let Ok(mut g) = global_plan_lock().lock() {
        *g = cb;
    }
}

/// Monotonic revision counter bumped on every trace save, mutation, import, or delete.
pub fn trace_revision() -> u64 {
    TRACE_REV.load(Ordering::Relaxed)
}

/// Manually bumps [`trace_revision`].
pub fn bump_revision() {
    TRACE_REV.fetch_add(1, Ordering::Relaxed);
}

/// Notifies active plan listeners (thread-local, active ACP session, and global GUI listener)
/// without holding any RefCell borrows or mutex locks across callbacks.
pub fn notify_plan(steps: &[PlanStep]) {
    let owned = steps.to_vec();
    let local_cb = THREAD_PLAN_CB.with(|c| c.borrow().clone());
    let session_cb = if local_cb.is_none() {
        global_stack_lock().lock().ok().and_then(|g| g.last().and_then(|(_, _, cb)| cb.clone()))
    } else {
        None
    };
    let global_cb = global_plan_lock().lock().ok().and_then(|g| g.clone());

    if let Some(cb) = local_cb {
        cb(owned.clone());
    } else if let Some(cb) = session_cb {
        cb(owned.clone());
    }
    if let Some(cb) = global_cb {
        cb(owned);
    }
}

/// RAII guard restoring thread-local trace ID and plan hook on drop.
pub struct ThreadTraceGuard {
    prev_tid: Option<String>,
    prev_cb: Option<PlanListener>,
}

impl Drop for ThreadTraceGuard {
    fn drop(&mut self) {
        let prev_tid = self.prev_tid.take();
        let prev_cb = self.prev_cb.take();
        THREAD_ACTIVE.with(|c| *c.borrow_mut() = prev_tid);
        THREAD_PLAN_CB.with(|c| *c.borrow_mut() = prev_cb);
    }
}

/// Scopes `trace_id` (and an optional thread-local plan callback) to the current thread.
pub(super) fn enter_thread_trace(trace_id: String, plan_cb: Option<PlanListener>) -> ThreadTraceGuard {
    let prev_tid = THREAD_ACTIVE.with(|c| c.borrow_mut().replace(trace_id));
    let prev_cb = THREAD_PLAN_CB.with(|c| std::mem::replace(&mut *c.borrow_mut(), plan_cb));
    ThreadTraceGuard { prev_tid, prev_cb }
}

/// RAII guard removing only its own token-keyed entry from the global trace stack on drop,
/// remaining safe under out-of-order drops across concurrent ACP sessions.
pub struct GlobalTraceGuard {
    token: u64,
}

impl Drop for GlobalTraceGuard {
    fn drop(&mut self) {
        if let Ok(mut g) = global_stack_lock().lock() {
            g.retain(|(t, _, _)| *t != self.token);
        }
    }
}

/// Pushes a token-keyed `(trace_id, plan_cb)` entry onto the global trace stack for an ACP run.
pub(super) fn enter_global_trace(trace_id: String, plan_cb: Option<PlanListener>) -> GlobalTraceGuard {
    let token = NEXT_GUARD_TOKEN.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut g) = global_stack_lock().lock() {
        g.push((token, trace_id, plan_cb));
    }
    GlobalTraceGuard { token }
}

/// Atomically loads, mutates, and saves trace `id` in [`traces_dir`] under an internal lock.
pub fn update_trace(id: &str, f: impl FnOnce(&mut AgentTrace)) -> Result<AgentTrace, String> {
    let _guard = store_lock().lock().unwrap_or_else(|e| e.into_inner());
    let dir = traces_dir();
    let mut trace = load_trace(&dir, id)?;
    f(&mut trace);
    save_trace(&dir, &trace)?;
    Ok(trace)
}

/// Ensures an external/session trace exists in [`traces_dir`] and returns its ID.
pub fn ensure_external_trace(provider: &str, initial_snap: Option<&ModelSnapshot>) -> String {
    let _guard = store_lock().lock().unwrap_or_else(|e| e.into_inner());
    let dir = traces_dir();
    let prompt = initial_snap
        .filter(|s| !s.model_name.trim().is_empty())
        .map(|s| format!("MCP session on {}", s.model_name.trim()))
        .unwrap_or_else(|| "MCP session".into());
    let trace = AgentTrace::new(&prompt, provider, initial_snap);
    let id = trace.id.clone();
    let _ = save_trace(&dir, &trace);
    id
}

fn compact_args_preview(args: &Json) -> Option<String> {
    let obj = args.as_object()?;
    if obj.is_empty() {
        return None;
    }
    Some(clip(&args.to_string(), 260))
}

fn infer_link_role(tool_name: &str, has_run: bool) -> ModelLinkRole {
    match tool_name {
        "save_model" => ModelLinkRole::Saved,
        "open_model" | "load_example" | "new_model" => ModelLinkRole::Loaded,
        _ if has_run => ModelLinkRole::Run,
        _ => ModelLinkRole::Modified,
    }
}

/// Records a completed tool invocation onto trace `trace_id`: appends a [`TraceStep`], links any
/// post-call [`ModelSnapshot`] or [`RunLink`], auto-records tool/validation/run problems, and
/// persists the updated trace.
pub fn record_tool_call_on(
    trace_id: &str,
    name: &str,
    args: &Json,
    result: &Result<String, String>,
    duration_ms: u64,
    post_snap: Option<&ModelSnapshot>,
    run_info: Option<RunLink>,
) {
    let _ = update_trace(trace_id, |trace| {
        let is_run = run_info.is_some();
        let ok = result.is_ok();
        let output_preview = match result {
            Ok(s) => Some(clip(s, 360)),
            Err(e) => Some(clip(e, 360)),
        };
        let step_kind = if is_run { TraceStepKind::Run } else { TraceStepKind::ToolCall };
        let sha = post_snap.map(|s| s.sha256.clone()).or_else(|| run_info.as_ref().map(|r| r.model_sha256.clone()));

        trace.add_step(
            step_kind,
            name.to_string(),
            String::new(),
            compact_args_preview(args),
            output_preview,
            Some(ok),
            Some(duration_ms),
            sha,
        );

        if (ok || is_run)
            && let Some(snap) = post_snap
        {
            trace.link_model(infer_link_role(name, is_run), snap);
        }

        let mut recorded_run_failure = false;
        if let Some(run) = run_info {
            let failed = run.status.eq_ignore_ascii_case("failed");
            let summary = run.summary.clone();
            trace.link_run(run);
            if failed {
                trace.record_problem(
                    "run_failure",
                    Some(name.to_string()),
                    format!("{name} failed: {}", first_nonempty_line(&summary, 140)),
                    clip(&summary, 600),
                );
                recorded_run_failure = true;
            } else if name == "run_study" && trace.problems.iter().any(|p| !p.resolved && p.source == "run_failure") {
                trace.resolve_problem(Some("run_failure"), "Resolved on subsequent successful run_study");
            }
        }

        match result {
            Err(e) if !recorded_run_failure => {
                trace.record_problem(
                    "tool_error",
                    Some(name.to_string()),
                    format!("{name} error: {}", first_nonempty_line(e, 140)),
                    clip(e, 600),
                );
            }
            Err(_) => {}
            Ok(text) if name == "validate_model" => {
                if text.contains("(errors block a run)") {
                    let err_line = text
                        .lines()
                        .map(str::trim)
                        .find(|l| l.starts_with("ERROR"))
                        .unwrap_or_else(|| text.lines().next().unwrap_or("validation error"));
                    trace.record_problem(
                        "validation",
                        Some("validate_model".into()),
                        clip(err_line, 160),
                        clip(text, 600),
                    );
                } else if trace.problems.iter().any(|p| !p.resolved && p.source == "validation") {
                    trace.resolve_problem(Some("validation"), "Model validation passed with 0 errors");
                }
            }
            Ok(_) => {}
        }
    });
}

// ---------------------------------------------------------------------------------------------
// MCP tool definitions & handlers
// ---------------------------------------------------------------------------------------------

pub(super) fn entries() -> Vec<ToolEntry> {
    use Effect::*;
    vec![
        ToolEntry::direct_access(
            "trace_plan",
            ReadOnly,
            "Post or update the live step-by-step execution plan for the active agent trace (shown in the assistant UI and saved with the trace). Use on multi-step engineering tasks and keep step statuses updated as work progresses.",
            obj(
                json!({
                    "steps": {
                        "type": "array",
                        "description": "ordered checklist of plan steps",
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": st("short description of the step"),
                                "status": st("step status: pending | in_progress | done | failed | skipped (default pending)"),
                                "note": st("optional progress note or key number")
                            },
                            "required": ["title"],
                            "additionalProperties": false
                        }
                    },
                    "title": st("optional concise title for the active trace session")
                }),
                &["steps"],
            ),
            tool_trace_plan,
        ),
        ToolEntry::direct_access(
            "trace_log",
            ReadOnly,
            "Record a structured engineering entry in the active agent trace: a design decision/option with alternatives considered and rationale, a problem encountered and its resolution, an engineer correction, or a note. Automatically links the current model SHA-256 fingerprint.",
            obj(
                json!({
                    "kind": {
                        "type": "string",
                        "enum": ["decision", "option", "problem", "correction", "note"],
                        "description": "entry type: decision (or option), problem, correction, or note"
                    },
                    "title": st("short summary of the decision, problem, correction, or note"),
                    "chosen": st("for decision/option: the chosen approach, component, solver, or parameter value"),
                    "alternatives": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "for decision/option: other alternatives or parameter options considered"
                    },
                    "rationale": st("engineering rationale, calculation, or trade-off justifying the entry"),
                    "resolution": st("for problem: how the issue was resolved (also marks a matching open problem resolved)"),
                    "resolved": bo("for problem: whether the problem is resolved (default true when resolution is given, else false)"),
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "optional search tags (e.g. physics domain, solver, component)"
                    }
                }),
                &["kind", "title"],
            ),
            tool_trace_log,
        ),
        ToolEntry::direct_access(
            "trace_search",
            ReadOnly,
            "Search saved agent traces across projects by keywords, current model, model name, tag, problems, engineer corrections, or simulation runs. Use before repeating a difficult setup, convergence fix, or recurring design.",
            obj(
                json!({
                    "query": st("keywords matched across prompts, titles, decisions, alternatives, problems, resolutions, corrections, runs, and steps"),
                    "this_model": bo("restrict results to traces linked to the currently open model by name, path, or SHA-256 (default false)"),
                    "model": st("optional model name or file path substring filter"),
                    "tag": st("optional tag filter (e.g. thermal, cfd, circuit, fea, mechanics)"),
                    "has_problems": bo("only return traces that recorded problems (default false)"),
                    "has_corrections": bo("only return traces that recorded engineer corrections (default false)"),
                    "has_runs": bo("only return traces linked to simulation runs (default false)"),
                    "limit": int("maximum number of traces to return (default 8, max 25)")
                }),
                &[],
            ),
            tool_trace_search,
        ),
        ToolEntry::direct_args(
            "trace_get",
            ReadOnly,
            "Retrieve full details of a saved agent trace by ID (or 'current' for the active trace): linked designs, runs, plan, decisions with alternatives & rationale, problems & resolutions, engineer corrections, and timeline.",
            obj(
                json!({
                    "id": st("trace ID from trace_search, or 'current' for the active trace (default 'current')"),
                    "include_steps": bo("include the step-by-step tool and reasoning timeline (default true)"),
                    "max_steps": int("maximum timeline steps to show (default 30)")
                }),
                &[],
            ),
            tool_trace_get,
        ),
        ToolEntry::direct_args(
            "trace_export",
            Files,
            "Export an agent trace as a Markdown engineering record or raw JSON, either returning the text directly or writing it to a file path.",
            obj(
                json!({
                    "id": st("trace ID from trace_search, or 'current' for the active trace (default 'current')"),
                    "format": {
                        "type": "string",
                        "enum": ["markdown", "json"],
                        "description": "export format: markdown (default) or json"
                    },
                    "path": st("optional destination file path; omit to return the exported text directly")
                }),
                &[],
            ),
            tool_trace_export,
        ),
    ]
}

fn resolve_or_create_active_trace(acc: &dyn Access, snap: Option<&ModelSnapshot>) -> String {
    if let Some(tid) = active_trace_id() {
        return tid;
    }
    let own_snap;
    let snap_ref = match snap {
        Some(s) => Some(s),
        None => {
            own_snap = capture_snapshot(acc);
            own_snap.as_ref()
        }
    };
    let tid = ensure_external_trace("MCP session", snap_ref);
    if is_thread_isolated() {
        THREAD_ACTIVE.with(|c| *c.borrow_mut() = Some(tid.clone()));
    } else {
        set_active_trace(Some(tid.clone()));
    }
    tid
}

fn resolve_read_trace_id(args: &Json) -> Result<String, String> {
    let raw = s_arg(args, "id").map(str::trim).filter(|s| !s.is_empty()).unwrap_or("current");
    if raw.eq_ignore_ascii_case("current") {
        active_trace_id()
            .ok_or_else(|| "no active trace; call trace_search to list saved traces and pass an explicit id".into())
    } else {
        Ok(raw.to_string())
    }
}

fn tool_trace_plan(acc: &dyn Access, args: &Json) -> Result<String, String> {
    let arr = arg(args, "steps")
        .and_then(|v| v.as_array())
        .ok_or("trace_plan: 'steps' must be an array of {title, status?, note?}")?;
    if arr.is_empty() {
        return Err("trace_plan: 'steps' must contain at least one step".into());
    }
    let mut steps = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let title = item["title"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("trace_plan: steps[{i}] needs a non-empty 'title'"))?;
        let status = item["status"].as_str().map(PlanStatus::parse).unwrap_or(PlanStatus::Pending);
        let note = item["note"].as_str().map(str::trim).unwrap_or("").to_string();
        steps.push(PlanStep { title: title.to_string(), status, note });
    }
    let title_override = s_arg(args, "title").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    let tid = resolve_or_create_active_trace(acc, None);
    let steps_for_cb = steps.clone();
    update_trace(&tid, |t| {
        t.set_plan(steps);
        if let Some(title) = title_override {
            t.title = title;
        }
    })?;
    notify_plan(&steps_for_cb);
    let mut out = format!("trace {tid} plan ({} steps):\n", steps_for_cb.len());
    for (i, s) in steps_for_cb.iter().enumerate() {
        let note = if s.note.is_empty() { String::new() } else { format!(" — {}", s.note) };
        out += &format!("  {}. [{}] {}{note}\n", i + 1, s.status.label(), s.title);
    }
    Ok(out)
}

fn string_list_arg(args: &Json, key: &str) -> Vec<String> {
    arg(args, key)
        .and_then(|v| v.as_array())
        .into_iter()
        .flatten()
        .filter_map(|x| x.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string))
        .collect()
}

fn tool_trace_log(acc: &dyn Access, args: &Json) -> Result<String, String> {
    let kind = s_arg(args, "kind").unwrap_or("").trim().to_ascii_lowercase();
    if !matches!(kind.as_str(), "decision" | "option" | "problem" | "correction" | "note") {
        return Err(format!(
            "trace_log: 'kind' must be one of decision, option, problem, correction, note (got '{kind}')"
        ));
    }
    let title =
        s_arg(args, "title").map(str::trim).filter(|s| !s.is_empty()).ok_or("trace_log: 'title' must be non-empty")?;
    let chosen = s_arg(args, "chosen").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    let alternatives = string_list_arg(args, "alternatives");
    let rationale = s_arg(args, "rationale").map(str::trim).unwrap_or("").to_string();
    let resolution = s_arg(args, "resolution").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    let resolved_arg = b_arg(args, "resolved")?;
    let tags = string_list_arg(args, "tags");

    let snap = capture_snapshot(acc);
    let sha = snap.as_ref().map(|s| s.sha256.clone());
    let tid = resolve_or_create_active_trace(acc, snap.as_ref());

    update_trace(&tid, |t| {
        if let Some(s) = snap.as_ref() {
            t.add_tags(&s.physics_tags);
            if t.model_links.is_empty() {
                t.link_model(ModelLinkRole::Initial, s);
            }
        }
        if !tags.is_empty() {
            t.add_tags(&tags);
        }
        match kind.as_str() {
            "decision" | "option" => {
                let ch = chosen.unwrap_or_else(|| title.to_string());
                t.record_decision(title, ch, alternatives, rationale, sha);
            }
            "problem" => {
                let is_resolved = resolved_arg.unwrap_or_else(|| resolution.is_some());
                if is_resolved {
                    let res_text = resolution
                        .unwrap_or_else(|| if rationale.is_empty() { "resolved".into() } else { rationale.clone() });
                    t.resolve_problem(Some(title), res_text);
                } else {
                    t.record_problem("agent", None, title, rationale);
                }
            }
            "correction" => {
                t.record_correction(CorrectionSource::AgentLogged, title, rationale, vec![], None, sha);
            }
            _ => {
                t.add_step(TraceStepKind::Note, title, rationale, None, None, Some(true), None, sha);
            }
        }
    })?;

    Ok(format!("logged {kind} '{}' to trace {tid}", clip(title, 80)))
}

fn tool_trace_search(acc: &dyn Access, args: &Json) -> Result<String, String> {
    let query = s_arg(args, "query").unwrap_or("").trim().to_string();
    let this_model = b_arg(args, "this_model")?.unwrap_or(false);
    let model = s_arg(args, "model").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    let tag = s_arg(args, "tag").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    let only_with_problems = b_arg(args, "has_problems")?.unwrap_or(false);
    let only_with_corrections = b_arg(args, "has_corrections")?.unwrap_or(false);
    let only_with_runs = b_arg(args, "has_runs")?.unwrap_or(false);
    let limit = u_arg(args, "limit")?.unwrap_or(8).clamp(1, 25);

    let mut q = TraceQuery {
        query,
        model_name: model,
        model_path: None,
        model_sha256: None,
        tag,
        only_with_problems,
        only_with_corrections,
        only_with_runs,
        only_pinned: false,
        limit,
    };

    if this_model && let Some(snap) = capture_snapshot(acc) {
        if q.model_name.is_none() && !snap.model_name.is_empty() {
            q.model_name = Some(snap.model_name);
        }
        q.model_path = snap.model_path;
        q.model_sha256 = Some(snap.sha256);
    }

    let hits = search_traces(&traces_dir(), &q);
    if hits.is_empty() {
        return Ok("no matching traces found".into());
    }

    let mut out = format!("{} matching trace(s):\n", hits.len());
    for h in &hits {
        let s = &h.summary;
        let models = if s.model_names.is_empty() { "-".into() } else { s.model_names.join(", ") };
        let tags = if s.tags.is_empty() { String::new() } else { format!(" [{}]", s.tags.join(", ")) };
        out += &format!(
            "- {} | {} | {} | {} | models: {}{tags}\n  counts: {} decisions, {} problems ({} open), {} corrections, {} runs\n",
            s.id,
            s.created_utc,
            s.status.label(),
            clip(&s.title, 70),
            clip(&models, 60),
            s.decision_count,
            s.problem_count,
            s.open_problem_count,
            s.correction_count,
            s.run_count,
        );
        for sn in h.snippets.iter().take(3) {
            out += &format!("    * {sn}\n");
        }
    }
    out += "Use trace_get with an id for full details.";
    Ok(out)
}

fn tool_trace_get(args: &Json) -> Result<String, String> {
    let id = resolve_read_trace_id(args)?;
    let include_steps = b_arg(args, "include_steps")?.unwrap_or(true);
    let max_steps = u_arg(args, "max_steps")?.unwrap_or(30).min(200);
    let t = load_trace(&traces_dir(), &id)?;

    let mut out = format!(
        "trace {} — {} ({}, {}, created {})\n",
        t.id,
        t.title,
        t.status.label(),
        if t.provider.is_empty() { "unknown provider" } else { &t.provider },
        t.created_utc,
    );
    if !t.tags.is_empty() {
        out += &format!("tags: {}\n", t.tags.join(", "));
    }
    if !t.prompt.is_empty() {
        out += &format!("prompt: {}\n", clip(&t.prompt, 500));
    }
    if !t.model_links.is_empty() {
        out += "linked models:\n";
        for m in &t.model_links {
            let sha = short_sha(&m.model_sha256);
            let path = m.model_path.as_deref().map(|p| format!(" ({p})")).unwrap_or_default();
            out += &format!(
                "  - [{}] {} ({}, {} comps, sha256:{sha}){path}\n",
                m.role.label(),
                m.model_name,
                m.study_kind,
                m.component_count
            );
        }
    }
    if !t.run_links.is_empty() {
        out += "linked runs:\n";
        for r in &t.run_links {
            out += &format!(
                "  - {} ({}, {} case(s), {}, {:.2}s): {}\n",
                r.tool_name,
                r.study_kind,
                r.case_count,
                r.status,
                r.duration_ms as f64 / 1000.0,
                clip(&r.summary, 160)
            );
        }
    }
    if !t.plan.is_empty() {
        out += "plan:\n";
        for (i, p) in t.plan.iter().enumerate() {
            let note = if p.note.is_empty() { String::new() } else { format!(" — {}", p.note) };
            out += &format!("  {}. [{}] {}{note}\n", i + 1, p.status.label(), p.title);
        }
    }
    if !t.decisions.is_empty() {
        out += "decisions:\n";
        for d in &t.decisions {
            out += &format!("  - {}: chose {}", d.title, d.chosen);
            if !d.alternatives.is_empty() {
                out += &format!(" | alternatives: {}", d.alternatives.join("; "));
            }
            if !d.rationale.is_empty() {
                out += &format!(" | rationale: {}", clip(&d.rationale, 200));
            }
            out.push('\n');
        }
    }
    if !t.problems.is_empty() {
        out += "problems:\n";
        for p in &t.problems {
            let state = if p.resolved { "resolved" } else { "open" };
            out += &format!("  - [{state}] ({}) {}", p.source, p.summary);
            if let Some(res) = &p.resolution {
                out += &format!(" -> {res}");
            }
            out.push('\n');
        }
    }
    if !t.corrections.is_empty() {
        out += "engineer corrections:\n";
        for c in &t.corrections {
            out += &format!("  - [{}] {}", c.source.label(), c.summary);
            if !c.rationale.is_empty() {
                out += &format!(" ({})", clip(&c.rationale, 160));
            }
            out.push('\n');
            for dl in c.diff_lines.iter().take(8) {
                out += &format!("      {dl}\n");
            }
        }
    }
    if include_steps && !t.steps.is_empty() {
        out += &format!("timeline ({} step(s), showing up to {max_steps}):\n", t.steps.len());
        let start = t.steps.len().saturating_sub(max_steps);
        for s in &t.steps[start..] {
            let st_s = match s.ok {
                Some(true) => " ok",
                Some(false) => " ERR",
                None => "",
            };
            let dur = s.duration_ms.map(|d| format!(" {:.2}s", d as f64 / 1000.0)).unwrap_or_default();
            out += &format!("  #{:>2} [{}]{st_s}{dur} {}", s.seq, s.kind.label(), s.title);
            if !s.detail.is_empty() {
                out += &format!(": {}", clip(&s.detail, 140).replace('\n', " "));
            }
            out.push('\n');
        }
    }
    if !t.final_summary.is_empty() {
        out += &format!("final summary: {}\n", clip(&t.final_summary, 400));
    }
    Ok(out)
}

fn tool_trace_export(args: &Json) -> Result<String, String> {
    let id = resolve_read_trace_id(args)?;
    let fmt = s_arg(args, "format").unwrap_or("markdown").trim().to_ascii_lowercase();
    if !matches!(fmt.as_str(), "markdown" | "md" | "json") {
        return Err(format!("trace_export: 'format' must be 'markdown' or 'json' (got '{fmt}')"));
    }
    let trace = load_trace(&traces_dir(), &id)?;
    let rendered = if fmt == "json" {
        serde_json::to_string_pretty(&trace).map_err(|e| format!("serialize trace: {e}"))?
    } else {
        render_markdown(&trace)
    };
    if let Some(p) = s_arg(args, "path").map(str::trim).filter(|s| !s.is_empty()) {
        let path = PathBuf::from(p);
        let ext = path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase());
        let ext_ok = if fmt == "json" {
            ext.as_deref() == Some("json")
        } else {
            matches!(ext.as_deref(), Some("md" | "markdown"))
        };
        if !ext_ok {
            let want = if fmt == "json" { ".json" } else { ".md or .markdown" };
            return Err(format!("trace_export: path '{}' must end with {want} for format '{fmt}'", path.display()));
        }
        if let Some(parent) = path.parent().filter(|d| !d.as_os_str().is_empty())
            && !parent.is_dir()
        {
            return Err(format!("trace_export: destination directory '{}' does not exist", parent.display()));
        }
        std::fs::write(&path, rendered.as_bytes()).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(format!(
            "exported trace {} as {} to {} ({} bytes)",
            trace.id,
            if fmt == "json" { "json" } else { "markdown" },
            path.display(),
            rendered.len()
        ))
    } else {
        Ok(rendered)
    }
}

// ---------------------------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Component, Project, StudyKind, Value};

    fn temp_dir(tag: &str) -> PathBuf {
        let seq = NEXT_ID_SEQ.fetch_add(1, Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!("omp_trace_{tag}_{}_{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn sample_project() -> Project {
        let mut p = Project::default();
        p.name = "ThermalHeatsink".into();
        let mut c1 = Component {
            id: 1,
            kind: "th_mass".into(),
            name: "Block".into(),
            pos: [0.0, 0.0],
            params: BTreeMap::from([("mass".into(), Value::Num(1.5)), ("cp".into(), Value::Num(900.0))]),
            note: String::new(),
            legacy_fe: None,
            interface_places: BTreeMap::new(),
            size: None,
            image: None,
            units: BTreeMap::new(),
            fn_exprs: BTreeMap::new(),
            sub: None,
            geom: None,
            mag_regions: None,
            material: None,
            table_links: BTreeMap::new(),
            cad_link: None,
        };
        c1.params.insert("t0".into(), Value::Num(300.0));
        p.components.push(c1);
        p.next_id = 2;
        p
    }

    #[test]
    fn snapshot_and_diff_detect_edits() {
        let mut p = sample_project();
        let before = ModelSnapshot::from_project(&p, Some(Path::new("/tmp/heatsink.json")));
        assert_eq!(before.model_name, "ThermalHeatsink");
        assert_eq!(before.study_kind, "Transient");
        assert_eq!(before.sha256.len(), 64);
        assert!(before.physics_tags.contains(&"thermal".to_string()));

        // Modify attribute, rename, add component, edit study, add case param
        p.components[0].name = "HeatsinkBlock".into();
        p.components[0].params.insert("mass".into(), Value::Num(2.25));
        p.components.push(Component {
            id: 2,
            kind: "th_heat_source".into(),
            name: "Heater".into(),
            pos: [120.0, 0.0],
            params: BTreeMap::from([("q".into(), Value::Num(50.0))]),
            note: String::new(),
            legacy_fe: None,
            interface_places: BTreeMap::new(),
            size: None,
            image: None,
            units: BTreeMap::new(),
            fn_exprs: BTreeMap::new(),
            sub: None,
            geom: None,
            mag_regions: None,
            material: None,
            table_links: BTreeMap::new(),
            cad_link: None,
        });
        p.study.kind = StudyKind::Static;
        p.cases.add_param("power", 50.0);

        let after = ModelSnapshot::from_project(&p, Some(Path::new("/tmp/heatsink.json")));
        assert_ne!(before.sha256, after.sha256);

        let diff = diff_snapshots(&before, &after);
        let joined = diff.join("\n");
        assert!(joined.contains("renamed Block -> HeatsinkBlock"), "{joined}");
        assert!(joined.contains("HeatsinkBlock.mass: 1.5 -> 2.25"), "{joined}");
        assert!(joined.contains("+ added Heater (th_heat_source)"), "{joined}");
        assert!(joined.contains("study:"), "{joined}");
        assert!(joined.contains("+ case_param power = 50"), "{joined}");

        // Removal detected as well
        p.components.retain(|c| c.id != 2);
        let after_rm = ModelSnapshot::from_project(&p, Some(Path::new("/tmp/heatsink.json")));
        let diff2 = diff_snapshots(&after, &after_rm).join("\n");
        assert!(diff2.contains("- removed Heater (th_heat_source)"), "{diff2}");
    }

    #[test]
    fn trace_lifecycle_markdown_and_brief() {
        let p = sample_project();
        let snap = ModelSnapshot::from_project(&p, Some(Path::new("/work/hs.json")));
        let mut t = AgentTrace::new(
            "Size heatsink mass to stay under 340 K at 50 W",
            "Anthropic (claude-sonnet-4-6)",
            Some(&snap),
        );
        assert_eq!(t.format, FORMAT);
        assert_eq!(t.status, TraceStatus::Active);
        assert_eq!(t.model_links.len(), 1);
        assert!(t.tags.contains(&"thermal".to_string()));
        assert!(t.matches_model(Some("ThermalHeatsink"), None, None));
        assert!(t.matches_model(None, None, Some(&snap.sha256[..12])));

        // Deduplicating consecutive identical model link
        t.link_model(ModelLinkRole::Initial, &snap);
        assert_eq!(t.model_links.len(), 1);

        t.set_plan(vec![
            PlanStep {
                title: "Check baseline thermal balance".into(),
                status: PlanStatus::Done,
                note: "T_max = 352 K".into(),
            },
            PlanStep { title: "Increase thermal mass".into(), status: PlanStatus::InProgress, note: String::new() },
        ]);
        t.record_decision(
            "Heatsink alloy",
            "Al 6061-T6 (cp=900 J/kg-K)",
            vec!["Copper C11000 (heavier)".into(), "Magnesium AZ31".into()],
            "Balances thermal capacity and mass budget",
            Some(snap.sha256.clone()),
        );
        t.record_problem(
            "validation",
            Some("validate_model".into()),
            "Missing fixed temperature boundary",
            "Static thermal network requires a fixed reference",
        );
        assert_eq!(t.summary().open_problem_count, 1);
        t.resolve_problem(Some("temperature"), "Added th_temperature at 298.15 K");
        assert_eq!(t.summary().open_problem_count, 0);
        assert!(t.problems[0].resolved);

        t.record_correction(
            CorrectionSource::AutoDetected,
            "Engineer adjusted Block mass",
            "Matched CAD extrusion mass",
            vec!["~ Block.mass: 1.5 -> 2.25".into()],
            Some(snap.sha256.clone()),
            Some("deadbeef0000".into()),
        );
        t.link_run(RunLink {
            timestamp: t.updated_utc.clone(),
            tool_name: "run_study".into(),
            study_kind: "Static".into(),
            model_name: "ThermalHeatsink".into(),
            model_sha256: snap.sha256.clone(),
            case_count: 1,
            status: "ok".into(),
            duration_ms: 420,
            summary: "Block | temperature [K]: 334.2".into(),
        });
        t.finish(TraceStatus::Completed, Some("Peak temperature 334.2 K stays below 340 K target."));

        let md = render_markdown(&t);
        assert!(md.contains("# Agent Trace:"), "{md}");
        assert!(md.contains("## Decisions & Options Considered"), "{md}");
        assert!(md.contains("Copper C11000"), "{md}");
        assert!(md.contains("## Problems & Resolutions"), "{md}");
        assert!(md.contains("Added th_temperature"), "{md}");
        assert!(md.contains("## Engineer Corrections"), "{md}");
        assert!(md.contains("~ Block.mass: 1.5 -> 2.25"), "{md}");
        assert!(md.contains("## Linked Simulation Runs"), "{md}");

        let brief = context_brief(&t);
        assert!(
            brief.contains("Al 6061-T6") && brief.contains("Added th_temperature") && brief.contains("Block.mass"),
            "{brief}"
        );
    }

    #[test]
    fn save_load_list_search_import_and_delete() {
        let dir = temp_dir("store");
        let p = sample_project();
        let snap = ModelSnapshot::from_project(&p, Some(Path::new("/proj/hs.json")));

        let mut t1 = AgentTrace::new("Fix convergence on CFD channel", "ACP (Claude Code)", None);
        t1.add_tags(&["cfd".into(), "convergence".into()]);
        t1.record_problem("run_failure", Some("run_study".into()), "LBM velocity exceeded stability limit", "Ma > 0.3");
        t1.resolve_problem(Some("LBM"), "Halved dt and increased resolution dx");
        t1.pinned = true;
        save_trace(&dir, &t1).unwrap();

        let mut t2 = AgentTrace::new("Optimize heatsink mass", "Anthropic", Some(&snap));
        t2.record_decision(
            "Solver",
            "SparseQR",
            vec!["SparseLU".into()],
            "Handles redundant constraints cleanly",
            Some(snap.sha256.clone()),
        );
        t2.record_correction(
            CorrectionSource::EngineerNote,
            "Lowered ambient to 293 K",
            "Lab spec",
            vec![],
            None,
            None,
        );
        save_trace(&dir, &t2).unwrap();

        // Corrupt file tolerated gracefully
        std::fs::write(dir.join("corrupt.json"), b"{not valid json").unwrap();

        let listed = list_traces(&dir);
        assert_eq!(listed.len(), 2);

        let loaded = load_trace(&dir, &t1.id).unwrap();
        assert_eq!(loaded.id, t1.id);
        assert!(loaded.pinned);

        // Search by keyword in resolution
        let hits = search_traces(&dir, &TraceQuery { query: "LBM resolution".into(), ..Default::default() });
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].summary.id, t1.id);
        assert!(!hits[0].snippets.is_empty());

        // Search by model + corrections filter
        let hits = search_traces(
            &dir,
            &TraceQuery {
                model_name: Some("ThermalHeatsink".into()),
                only_with_corrections: true,
                ..Default::default()
            },
        );
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].summary.id, t2.id);

        // Import creates a unique copy when ID already exists
        let export_file = dir.join("export_copy.json");
        std::fs::write(&export_file, serde_json::to_vec_pretty(&t2).unwrap()).unwrap();
        let imported = import_trace(&dir, &export_file).unwrap();
        assert_ne!(imported.id, t2.id);
        assert_eq!(imported.title, t2.title);

        // Delete works and rejects path traversal
        assert!(load_trace(&dir, "../etc/passwd").is_err());
        delete_trace(&dir, &imported.id).unwrap();
        assert!(load_trace(&dir, &imported.id).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}

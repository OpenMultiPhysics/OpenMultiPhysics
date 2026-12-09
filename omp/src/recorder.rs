//! GUI Action-to-`pyomp` Script Recorder.
//!
//! Records structured modeling, setup, CAD, simulation, and export actions performed in the GUI
//! ([`RecordedAction`]) into an [`ActionRecorder`] session log, and emits either:
//!
//! * A clean, self-contained, reproducible Python script targeting the `pyomp` SDK
//!   ([`ActionRecorder::to_pyomp_script`]), or
//! * Reproducible `omp-cli` shell commands ([`ActionRecorder::to_cli_commands`]).
//!
//! Also provides [`diff_projects_to_actions`] so `app/doc.rs` can record arbitrary GUI edits
//! automatically inside `Doc::commit()` by comparing the previous and new [`Project`] states.

use crate::model::{FnSpec, Project, StudyKind, Value};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

/// One structured user action captured by [`ActionRecorder`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RecordedAction {
    /// Start a new blank project.
    NewProject {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
    },
    /// Open an existing `.omp.json` or `.ompr` project file.
    OpenProject { path: String },
    /// Add a component of library kind `kind` at canvas position `pos`.
    AddComponent {
        id: u32,
        kind: String,
        name: String,
        pos: [f32; 2],
    },
    /// Remove a component by id/name.
    RemoveComponent { id: u32, name: String },
    /// Set a component attribute `key` to `value`.
    SetParam {
        comp_id: u32,
        comp_name: String,
        key: String,
        value: Value,
    },
    /// Wire two component interfaces together.
    Connect {
        a_comp: String,
        a_iface: String,
        b_comp: String,
        b_iface: String,
    },
    /// Remove a connection between two component interfaces.
    Disconnect {
        a_comp: String,
        a_iface: String,
        b_comp: String,
        b_iface: String,
    },
    /// Configure study type and solver / sweep settings (only `Some(...)` fields are emitted).
    SetStudy {
        kind: StudyKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        t_end: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dt: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        out_dt: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gravity: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        n_modes: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        f_min: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        f_max: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        n_freq: Option<usize>,
    },
    /// Add a numeric case-setup parameter.
    AddCaseParam {
        name: String,
        unit: String,
        default_value: f64,
    },
    /// Set a case-setup parameter value for a specific case index.
    SetCaseValue {
        case_index: usize,
        param_name: String,
        value: f64,
    },
    /// Define a material in the project material library.
    AddMaterial {
        name: String,
        properties: BTreeMap<String, f64>,
    },
    /// Assign a named material to a component.
    AssignMaterial {
        comp_name: String,
        material_name: String,
    },
    /// Add a 1D lookup table `(x, y)` to the project.
    AddTable {
        name: String,
        x_label: String,
        y_label: String,
        points: Vec<[f64; 2]>,
    },
    /// Run the active study (all active cases if `cases` is `None`).
    RunStudy {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cases: Option<Vec<usize>>,
    },
    /// Export simulation results or netlist to disk.
    ExportResults {
        format: String,
        path: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        case: Option<usize>,
    },
    /// Perform a CAD / geometry modeling operation on an asset.
    CadOperation {
        asset_name: String,
        op: String,
        params: BTreeMap<String, String>,
    },
}

/// Stateful recorder of GUI user actions that emits reproducible `pyomp` Python scripts and
/// `omp-cli` command lists.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ActionRecorder {
    /// Whether incoming calls to [`record`](Self::record) are stored.
    pub recording: bool,
    /// Ordered log of recorded actions.
    pub actions: Vec<RecordedAction>,
}

impl ActionRecorder {
    /// Creates a new idle recorder (`recording == false`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts recording actions.
    pub fn start(&mut self) {
        self.recording = true;
    }

    /// Stops recording actions without clearing existing entries.
    pub fn stop(&mut self) {
        self.recording = false;
    }

    /// Clears all recorded actions.
    pub fn clear(&mut self) {
        self.actions.clear();
    }

    /// Appends `action` when `self.recording` is `true`, coalescing consecutive edits to the same
    /// component parameter or study block so slider drags stay concise.
    pub fn record(&mut self, action: RecordedAction) {
        if !self.recording {
            return;
        }
        // Coalesce consecutive edits to the same component parameter or case value
        let coalesce = matches!(
            (&action, self.actions.last()),
            (
                RecordedAction::SetParam { comp_id, key, .. },
                Some(RecordedAction::SetParam { comp_id: prev_id, key: prev_key, .. })
            ) if prev_id == comp_id && prev_key == key
        ) || matches!(
            (&action, self.actions.last()),
            (
                RecordedAction::SetCaseValue { case_index, param_name, .. },
                Some(RecordedAction::SetCaseValue { case_index: prev_ci, param_name: prev_pn, .. })
            ) if prev_ci == case_index && prev_pn == param_name
        );
        if coalesce {
            *self.actions.last_mut().unwrap() = action;
            return;
        }
        self.actions.push(action);
    }

    /// Records the semantic delta between `before` and `after` [`Project`] states when recording
    /// is active (intended to be called from `app/doc.rs` inside `Doc::commit()`).
    pub fn record_diff(&mut self, before: &Project, after: &Project) {
        if !self.recording {
            return;
        }
        for act in diff_projects_to_actions(before, after) {
            self.record(act);
        }
    }

    /// Emits a clean, reproducible Python script using the `pyomp` SDK.
    pub fn to_pyomp_script(&self) -> String {
        let mut out = String::with_capacity(self.actions.len() * 80 + 256);
        out.push_str("#!/usr/bin/env python3\n");
        out.push_str("\"\"\"Reproducible OpenMultiPhysics script recorded from GUI actions.\"\"\"\n\n");
        out.push_str("import pyomp\n\n");

        let has_proj_init = self
            .actions
            .first()
            .is_some_and(|a| matches!(a, RecordedAction::NewProject { .. } | RecordedAction::OpenProject { .. }));
        if !has_proj_init {
            out.push_str("proj = pyomp.Project(\"RecordedModel\")\n");
        }

        let mut used_vars: BTreeSet<String> = BTreeSet::new();
        used_vars.insert("proj".into());
        used_vars.insert("results".into());
        let mut comp_vars: HashMap<String, String> = HashMap::new();
        let mut has_results = false;

        for action in &self.actions {
            match action {
                RecordedAction::NewProject { name, description } => {
                    if let Some(desc) = description.as_deref().filter(|d| !d.is_empty()) {
                        let _ = writeln!(
                            out,
                            "proj = pyomp.Project({}, description={})",
                            py_str(name),
                            py_str(desc)
                        );
                    } else {
                        let _ = writeln!(out, "proj = pyomp.Project({})", py_str(name));
                    }
                }
                RecordedAction::OpenProject { path } => {
                    let _ = writeln!(out, "proj = pyomp.open({})", py_str(path));
                }
                RecordedAction::AddComponent { kind, name, pos, .. } => {
                    let var = alloc_py_var(name, &mut used_vars);
                    comp_vars.insert(name.clone(), var.clone());
                    let _ = writeln!(
                        out,
                        "{var} = proj.add_component({}, name={}, pos=({}, {}))",
                        py_str(kind),
                        py_str(name),
                        fmt_py_f64(pos[0] as f64),
                        fmt_py_f64(pos[1] as f64),
                    );
                }
                RecordedAction::RemoveComponent { name, .. } => {
                    let _ = writeln!(out, "proj.remove_component({})", py_str(name));
                    comp_vars.remove(name);
                }
                RecordedAction::SetParam { comp_name, key, value, .. } => {
                    let val_expr = py_value(value);
                    if let Some(var) = comp_vars.get(comp_name) {
                        let _ = writeln!(out, "{var}.set_param({}, {val_expr})", py_str(key));
                    } else {
                        let _ = writeln!(
                            out,
                            "proj.set_param({}, {}, {val_expr})",
                            py_str(comp_name),
                            py_str(key)
                        );
                    }
                }
                RecordedAction::Connect { a_comp, a_iface, b_comp, b_iface } => {
                    let _ = writeln!(
                        out,
                        "proj.connect({}, {}, {}, {})",
                        py_str(a_comp),
                        py_str(a_iface),
                        py_str(b_comp),
                        py_str(b_iface)
                    );
                }
                RecordedAction::Disconnect { a_comp, a_iface, b_comp, b_iface } => {
                    let _ = writeln!(
                        out,
                        "proj.disconnect({}, {}, {}, {})",
                        py_str(a_comp),
                        py_str(a_iface),
                        py_str(b_comp),
                        py_str(b_iface)
                    );
                }
                RecordedAction::SetStudy {
                    kind,
                    t_end,
                    dt,
                    out_dt,
                    gravity,
                    n_modes,
                    f_min,
                    f_max,
                    n_freq,
                } => {
                    let mut kwargs = vec![format!("kind={}", py_str(study_kind_py(*kind)))];
                    if let Some(v) = t_end {
                        kwargs.push(format!("t_end={}", fmt_py_f64(*v)));
                    }
                    if let Some(v) = dt {
                        kwargs.push(format!("dt={}", fmt_py_f64(*v)));
                    }
                    if let Some(v) = out_dt {
                        kwargs.push(format!("out_dt={}", fmt_py_f64(*v)));
                    }
                    if let Some(g) = gravity {
                        kwargs.push(format!(
                            "gravity=({}, {}, {})",
                            fmt_py_f64(g[0]),
                            fmt_py_f64(g[1]),
                            fmt_py_f64(g[2])
                        ));
                    }
                    if let Some(v) = n_modes {
                        kwargs.push(format!("n_modes={v}"));
                    }
                    if let Some(v) = f_min {
                        kwargs.push(format!("f_min={}", fmt_py_f64(*v)));
                    }
                    if let Some(v) = f_max {
                        kwargs.push(format!("f_max={}", fmt_py_f64(*v)));
                    }
                    if let Some(v) = n_freq {
                        kwargs.push(format!("n_freq={v}"));
                    }
                    let _ = writeln!(out, "proj.set_study({})", kwargs.join(", "));
                }
                RecordedAction::AddCaseParam { name, unit, default_value } => {
                    let _ = writeln!(
                        out,
                        "proj.add_case_param({}, default={}, unit={})",
                        py_str(name),
                        fmt_py_f64(*default_value),
                        py_str(unit)
                    );
                }
                RecordedAction::SetCaseValue { case_index, param_name, value } => {
                    let _ = writeln!(
                        out,
                        "proj.set_case_value({case_index}, {}, {})",
                        py_str(param_name),
                        fmt_py_f64(*value)
                    );
                }
                RecordedAction::AddMaterial { name, properties } => {
                    let props: Vec<String> = properties
                        .iter()
                        .map(|(k, v)| format!("{}: {}", py_str(k), fmt_py_f64(*v)))
                        .collect();
                    let _ = writeln!(
                        out,
                        "proj.add_material({}, {{{}}})",
                        py_str(name),
                        props.join(", ")
                    );
                }
                RecordedAction::AssignMaterial { comp_name, material_name } => {
                    let _ = writeln!(
                        out,
                        "proj.assign_material({}, {})",
                        py_str(comp_name),
                        py_str(material_name)
                    );
                }
                RecordedAction::AddTable { name, x_label, y_label, points } => {
                    let pts: Vec<String> = points
                        .iter()
                        .map(|p| format!("({}, {})", fmt_py_f64(p[0]), fmt_py_f64(p[1])))
                        .collect();
                    let _ = writeln!(
                        out,
                        "proj.add_table({}, [{}], x_label={}, y_label={})",
                        py_str(name),
                        pts.join(", "),
                        py_str(x_label),
                        py_str(y_label)
                    );
                }
                RecordedAction::RunStudy { cases } => {
                    out.push('\n');
                    if let Some(cs) = cases {
                        let list: Vec<String> = cs.iter().map(ToString::to_string).collect();
                        let _ = writeln!(out, "results = proj.run(cases=[{}])", list.join(", "));
                    } else {
                        out.push_str("results = proj.run()\n");
                    }
                    has_results = true;
                }
                RecordedAction::ExportResults { format, path, case } => {
                    let target = if has_results { "results" } else { "proj" };
                    if let Some(c) = case {
                        let _ = writeln!(
                            out,
                            "{target}.export({}, format={}, case={c})",
                            py_str(path),
                            py_str(format)
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "{target}.export({}, format={})",
                            py_str(path),
                            py_str(format)
                        );
                    }
                }
                RecordedAction::CadOperation { asset_name, op, params } => {
                    let kv: Vec<String> = params
                        .iter()
                        .map(|(k, v)| format!("{}={}", py_ident(k), py_str(v)))
                        .collect();
                    if kv.is_empty() {
                        let _ = writeln!(out, "proj.cad_op({}, {})", py_str(asset_name), py_str(op));
                    } else {
                        let _ = writeln!(
                            out,
                            "proj.cad_op({}, {}, {})",
                            py_str(asset_name),
                            py_str(op),
                            kv.join(", ")
                        );
                    }
                }
            }
        }
        out
    }

    /// Emits a reproducible shell script using `omp-cli` commands matching the recorded session.
    pub fn to_cli_commands(&self) -> String {
        let mut out = String::new();
        out.push_str("#!/usr/bin/env bash\n");
        out.push_str("set -euo pipefail\n\n");
        let mut model_ref = String::from("model.omp.json");
        let mut results_ref = String::from("results.ompr");
        let mut has_model_edits = false;

        for action in &self.actions {
            match action {
                RecordedAction::NewProject { name, .. } => {
                    let slug = py_ident(name);
                    model_ref = format!("{slug}.omp.json");
                    results_ref = format!("{slug}.ompr");
                    let _ = writeln!(out, "# New project '{name}' (build via pyomp and save to {model_ref})");
                }
                RecordedAction::OpenProject { path } => {
                    model_ref = path.clone();
                    let _ = writeln!(out, "# Loaded model: {path}");
                }
                RecordedAction::AddComponent { kind, name, .. } => {
                    has_model_edits = true;
                    let _ = writeln!(out, "# edit: add component '{name}' ({kind})");
                }
                RecordedAction::RemoveComponent { name, .. } => {
                    has_model_edits = true;
                    let _ = writeln!(out, "# edit: remove component '{name}'");
                }
                RecordedAction::SetParam { comp_name, key, value, .. } => {
                    has_model_edits = true;
                    let _ = writeln!(out, "# edit: {comp_name}.{key} = {}", value.display());
                }
                RecordedAction::Connect { a_comp, a_iface, b_comp, b_iface } => {
                    has_model_edits = true;
                    let _ = writeln!(out, "# edit: connect {a_comp}.{a_iface} -- {b_comp}.{b_iface}");
                }
                RecordedAction::Disconnect { a_comp, a_iface, b_comp, b_iface } => {
                    has_model_edits = true;
                    let _ = writeln!(out, "# edit: disconnect {a_comp}.{a_iface} -- {b_comp}.{b_iface}");
                }
                RecordedAction::SetStudy { kind, .. } => {
                    has_model_edits = true;
                    let _ = writeln!(out, "# edit: set study {:?}", kind);
                }
                RecordedAction::AddCaseParam { name, unit, default_value } => {
                    has_model_edits = true;
                    let _ = writeln!(out, "# edit: add case parameter '{name}' = {default_value} [{unit}]");
                }
                RecordedAction::SetCaseValue { case_index, param_name, value } => {
                    has_model_edits = true;
                    let _ = writeln!(out, "# edit: case {case_index}: {param_name} = {value}");
                }
                RecordedAction::AddMaterial { name, .. } => {
                    has_model_edits = true;
                    let _ = writeln!(out, "# edit: add material '{name}'");
                }
                RecordedAction::AssignMaterial { comp_name, material_name } => {
                    has_model_edits = true;
                    let _ = writeln!(out, "# edit: assign material '{material_name}' to '{comp_name}'");
                }
                RecordedAction::AddTable { name, points, .. } => {
                    has_model_edits = true;
                    let _ = writeln!(out, "# edit: add table '{name}' ({} points)", points.len());
                }
                RecordedAction::CadOperation { asset_name, op, .. } => {
                    has_model_edits = true;
                    let _ = writeln!(out, "# edit: CAD op '{op}' on '{asset_name}'");
                }
                RecordedAction::RunStudy { cases } => {
                    if has_model_edits {
                        let _ = writeln!(out, "omp-cli check {}", sh_quote(&model_ref));
                        has_model_edits = false;
                    }
                    match cases {
                        Some(cs) if !cs.is_empty() => {
                            for c in cs {
                                let _ = writeln!(
                                    out,
                                    "omp-cli run {} --case {c} --save {}",
                                    sh_quote(&model_ref),
                                    sh_quote(&results_ref)
                                );
                            }
                        }
                        _ => {
                            let _ = writeln!(
                                out,
                                "omp-cli run {} --save {}",
                                sh_quote(&model_ref),
                                sh_quote(&results_ref)
                            );
                        }
                    }
                }
                RecordedAction::ExportResults { format, path, case } => {
                    let input = if format.eq_ignore_ascii_case("spice") {
                        &model_ref
                    } else {
                        &results_ref
                    };
                    if let Some(c) = case {
                        let _ = writeln!(
                            out,
                            "omp-cli export --format {} --input {} --output {} --case {c}",
                            sh_quote(format),
                            sh_quote(input),
                            sh_quote(path)
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "omp-cli export --format {} --input {} --output {}",
                            sh_quote(format),
                            sh_quote(input),
                            sh_quote(path)
                        );
                    }
                }
            }
        }
        out
    }
}

// --------------------------------------------------------------------------- Project diff -> RecordedActions

/// Computes a concise sequence of [`RecordedAction`]s describing the difference between `before`
/// and `after` [`Project`] snapshots (components added/removed, parameter updates, connections
/// added/removed, study changes, and case parameter updates).
pub fn diff_projects_to_actions(before: &Project, after: &Project) -> Vec<RecordedAction> {
    let mut actions = Vec::new();

    let before_by_id: HashMap<u32, &crate::model::Component> =
        before.components.iter().map(|c| (c.id, c)).collect();
    let after_by_id: HashMap<u32, &crate::model::Component> =
        after.components.iter().map(|c| (c.id, c)).collect();

    // 1. Removed components
    for bc in &before.components {
        if !after_by_id.contains_key(&bc.id) {
            actions.push(RecordedAction::RemoveComponent {
                id: bc.id,
                name: bc.name.clone(),
            });
        }
    }

    // 2. Added components (and any non-default parameters on them)
    for ac in &after.components {
        if !before_by_id.contains_key(&ac.id) {
            actions.push(RecordedAction::AddComponent {
                id: ac.id,
                kind: ac.kind.clone(),
                name: ac.name.clone(),
                pos: ac.pos,
            });
            for (k, v) in &ac.params {
                actions.push(RecordedAction::SetParam {
                    comp_id: ac.id,
                    comp_name: ac.name.clone(),
                    key: k.clone(),
                    value: v.clone(),
                });
            }
        } else if let Some(bc) = before_by_id.get(&ac.id) {
            for (k, v) in &ac.params {
                if bc.params.get(k) != Some(v) {
                    actions.push(RecordedAction::SetParam {
                        comp_id: ac.id,
                        comp_name: ac.name.clone(),
                        key: k.clone(),
                        value: v.clone(),
                    });
                }
            }
        }
    }

    // 3. Connections added / removed (normalized endpoint pair)
    let conn_key = |c: &crate::model::Connection, map: &HashMap<u32, &crate::model::Component>| {
        let a_name = map.get(&c.a.comp).map(|x| x.name.clone()).unwrap_or_else(|| c.a.comp.to_string());
        let b_name = map.get(&c.b.comp).map(|x| x.name.clone()).unwrap_or_else(|| c.b.comp.to_string());
        let a = (a_name, c.a.interface.clone());
        let b = (b_name, c.b.interface.clone());
        if a <= b { (a, b) } else { (b, a) }
    };
    let before_conns: BTreeSet<_> = before.connections.iter().map(|c| conn_key(c, &before_by_id)).collect();
    let after_conns: BTreeSet<_> = after.connections.iter().map(|c| conn_key(c, &after_by_id)).collect();

    for ((ac, ai), (bc, bi)) in before_conns.difference(&after_conns) {
        actions.push(RecordedAction::Disconnect {
            a_comp: ac.clone(),
            a_iface: ai.clone(),
            b_comp: bc.clone(),
            b_iface: bi.clone(),
        });
    }
    for ((ac, ai), (bc, bi)) in after_conns.difference(&before_conns) {
        actions.push(RecordedAction::Connect {
            a_comp: ac.clone(),
            a_iface: ai.clone(),
            b_comp: bc.clone(),
            b_iface: bi.clone(),
        });
    }

    // 4. Study changes
    let (bs, as_) = (&before.study, &after.study);
    if bs.kind != as_.kind
        || bs.t_end != as_.t_end
        || bs.dt != as_.dt
        || bs.out_dt != as_.out_dt
        || bs.gravity != as_.gravity
        || bs.n_modes != as_.n_modes
        || bs.f_min != as_.f_min
        || bs.f_max != as_.f_max
        || bs.n_freq != as_.n_freq
    {
        actions.push(RecordedAction::SetStudy {
            kind: as_.kind,
            t_end: (bs.t_end != as_.t_end || bs.kind != as_.kind).then_some(as_.t_end),
            dt: (bs.dt != as_.dt).then_some(as_.dt),
            out_dt: (bs.out_dt != as_.out_dt).then_some(as_.out_dt),
            gravity: (bs.gravity != as_.gravity).then_some(as_.gravity),
            n_modes: (bs.n_modes != as_.n_modes).then_some(as_.n_modes),
            f_min: (bs.f_min != as_.f_min).then_some(as_.f_min),
            f_max: (bs.f_max != as_.f_max).then_some(as_.f_max),
            n_freq: (bs.n_freq != as_.n_freq).then_some(as_.n_freq),
        });
    }

    // 5. Case parameters added / values modified
    let before_params: HashMap<&str, &crate::model::CaseParam> =
        before.cases.params.iter().map(|p| (p.name.as_str(), p)).collect();
    for ap in &after.cases.params {
        match before_params.get(ap.name.as_str()) {
            None => {
                let def = ap.values.first().copied().unwrap_or(0.0);
                actions.push(RecordedAction::AddCaseParam {
                    name: ap.name.clone(),
                    unit: ap.unit.clone(),
                    default_value: def,
                });
                for (ci, &v) in ap.values.iter().enumerate().skip(1) {
                    if (v - def).abs() > 0.0 {
                        actions.push(RecordedAction::SetCaseValue {
                            case_index: ci,
                            param_name: ap.name.clone(),
                            value: v,
                        });
                    }
                }
            }
            Some(bp) => {
                for (ci, &v) in ap.values.iter().enumerate() {
                    if bp.values.get(ci).copied() != Some(v) {
                        actions.push(RecordedAction::SetCaseValue {
                            case_index: ci,
                            param_name: ap.name.clone(),
                            value: v,
                        });
                    }
                }
            }
        }
    }

    actions
}

// --------------------------------------------------------------------------- Python & shell formatting helpers

fn study_kind_py(kind: StudyKind) -> &'static str {
    match kind {
        StudyKind::Transient => "transient",
        StudyKind::Static => "static",
        StudyKind::Modal => "modal",
        StudyKind::Frequency => "frequency",
        StudyKind::DcSweep => "dc_sweep",
        StudyKind::Buckling => "buckling",
    }
}

fn py_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn sh_quote(s: &str) -> String {
    if !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/' | ':' | '='))
    {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

fn py_ident(raw: &str) -> String {
    let mut s = String::new();
    let mut prev_us = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            s.push(ch.to_ascii_lowercase());
            prev_us = false;
        } else if !prev_us && !s.is_empty() {
            s.push('_');
            prev_us = true;
        }
    }
    while s.ends_with('_') {
        s.pop();
    }
    if s.is_empty() {
        s.push_str("item");
    }
    if s.as_bytes()[0].is_ascii_digit() {
        s.insert_str(0, "c_");
    }
    // Avoid Python keywords
    if matches!(
        s.as_str(),
        "and" | "as" | "assert" | "break" | "class" | "continue" | "def" | "del" | "elif" | "else"
            | "except" | "false" | "finally" | "for" | "from" | "global" | "if" | "import" | "in"
            | "is" | "lambda" | "none" | "nonlocal" | "not" | "or" | "pass" | "raise" | "return"
            | "true" | "try" | "while" | "with" | "yield"
    ) {
        s.push_str("_comp");
    }
    s
}

fn alloc_py_var(name: &str, used: &mut BTreeSet<String>) -> String {
    let base = py_ident(name);
    if used.insert(base.clone()) {
        return base;
    }
    let mut k = 2usize;
    loop {
        let cand = format!("{base}_{k}");
        if used.insert(cand.clone()) {
            return cand;
        }
        k += 1;
    }
}

fn fmt_py_f64(v: f64) -> String {
    if v.is_nan() {
        return "float(\"nan\")".into();
    }
    if v.is_infinite() {
        return if v.is_sign_positive() {
            "float(\"inf\")".into()
        } else {
            "float(\"-inf\")".into()
        };
    }
    if v == 0.0 {
        return "0.0".into();
    }
    let s = format!("{v}");
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        format!("{s}.0")
    } else {
        s
    }
}

fn py_fn_spec(f: &FnSpec) -> String {
    match f {
        FnSpec::Const { v } => format!("pyomp.fn.const({})", fmt_py_f64(*v)),
        FnSpec::Ramp { y0, slope } => {
            format!("pyomp.fn.ramp(y0={}, slope={})", fmt_py_f64(*y0), fmt_py_f64(*slope))
        }
        FnSpec::Sine { amp, freq, phase, offset } => format!(
            "pyomp.fn.sine(amp={}, freq={}, phase={}, offset={})",
            fmt_py_f64(*amp),
            fmt_py_f64(*freq),
            fmt_py_f64(*phase),
            fmt_py_f64(*offset)
        ),
        FnSpec::Step { t0, y0, t1, y1 } => format!(
            "pyomp.fn.step(t0={}, y0={}, t1={}, y1={})",
            fmt_py_f64(*t0),
            fmt_py_f64(*y0),
            fmt_py_f64(*t1),
            fmt_py_f64(*y1)
        ),
        FnSpec::Pulse { t_on, t_off, value } => format!(
            "pyomp.fn.pulse(t_on={}, t_off={}, value={})",
            fmt_py_f64(*t_on),
            fmt_py_f64(*t_off),
            fmt_py_f64(*value)
        ),
        FnSpec::Table { pts } => {
            let ps: Vec<String> = pts
                .iter()
                .map(|p| format!("({}, {})", fmt_py_f64(p[0]), fmt_py_f64(p[1])))
                .collect();
            format!("pyomp.fn.table([{}])", ps.join(", "))
        }
        FnSpec::Poly { c } => {
            let cs: Vec<String> = c.iter().map(|&v| fmt_py_f64(v)).collect();
            format!("pyomp.fn.poly([{}])", cs.join(", "))
        }
        FnSpec::File { path, x_col, y_col, scale, .. } => format!(
            "pyomp.fn.file({}, x_col={x_col}, y_col={y_col}, scale={})",
            py_str(path),
            fmt_py_f64(*scale)
        ),
    }
}

fn py_value(v: &Value) -> String {
    match v {
        Value::Num(x) => fmt_py_f64(*x),
        Value::Int(i) => i.to_string(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Vec3(a) => format!(
            "({}, {}, {})",
            fmt_py_f64(a[0]),
            fmt_py_f64(a[1]),
            fmt_py_f64(a[2])
        ),
        Value::Choice(s) | Value::Text(s) => py_str(s),
        Value::Param(expr) => format!("pyomp.expr({})", py_str(expr)),
        Value::Func(f) => py_fn_spec(f),
    }
}

// --------------------------------------------------------------------------- unit tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recorder_pyomp_script_and_cli_generation_roundtrip() {
        let mut rec = ActionRecorder::new();
        // Ignored while stopped
        rec.record(RecordedAction::NewProject { name: "Ignored".into(), description: None });
        assert!(rec.actions.is_empty());

        rec.start();
        rec.record(RecordedAction::NewProject {
            name: "SpringMass".into(),
            description: Some("1-DOF oscillator".into()),
        });
        rec.record(RecordedAction::AddComponent {
            id: 1,
            kind: "mech_body".into(),
            name: "Mass 1".into(),
            pos: [100.0, 200.0],
        });
        rec.record(RecordedAction::AddComponent {
            id: 2,
            kind: "mech_spring".into(),
            name: "Spring".into(),
            pos: [250.0, 200.0],
        });
        // Two consecutive edits to the same param should coalesce to the latest value
        rec.record(RecordedAction::SetParam {
            comp_id: 1,
            comp_name: "Mass 1".into(),
            key: "m".into(),
            value: Value::Num(1.0),
        });
        rec.record(RecordedAction::SetParam {
            comp_id: 1,
            comp_name: "Mass 1".into(),
            key: "m".into(),
            value: Value::Num(2.5),
        });
        rec.record(RecordedAction::Connect {
            a_comp: "Mass 1".into(),
            a_iface: "cg".into(),
            b_comp: "Spring".into(),
            b_iface: "a".into(),
        });
        rec.record(RecordedAction::SetStudy {
            kind: StudyKind::Transient,
            t_end: Some(5.0),
            dt: Some(1e-3),
            out_dt: Some(1e-2),
            gravity: Some([0.0, 0.0, -9.81]),
            n_modes: None,
            f_min: None,
            f_max: None,
            n_freq: None,
        });
        rec.record(RecordedAction::AddCaseParam {
            name: "k".into(),
            unit: "N/m".into(),
            default_value: 100.0,
        });
        rec.record(RecordedAction::SetCaseValue {
            case_index: 0,
            param_name: "k".into(),
            value: 150.0,
        });
        rec.record(RecordedAction::RunStudy { cases: Some(vec![0]) });
        rec.record(RecordedAction::ExportResults {
            format: "glb".into(),
            path: "out/oscillator.glb".into(),
            case: Some(0),
        });
        rec.stop();

        // Coalescing kept only the second mass assignment
        let m_sets = rec
            .actions
            .iter()
            .filter(|a| matches!(a, RecordedAction::SetParam { key, .. } if key == "m"))
            .count();
        assert_eq!(m_sets, 1);

        // JSON serde roundtrip
        let json = serde_json::to_string(&rec).unwrap();
        let rec2: ActionRecorder = serde_json::from_str(&json).unwrap();
        assert_eq!(rec, rec2);

        let py = rec.to_pyomp_script();
        assert!(py.contains("import pyomp"));
        assert!(py.contains("proj = pyomp.Project(\"SpringMass\", description=\"1-DOF oscillator\")"));
        assert!(py.contains("mass_1 = proj.add_component(\"mech_body\", name=\"Mass 1\""));
        assert!(py.contains("mass_1.set_param(\"m\", 2.5)"));
        assert!(!py.contains("mass_1.set_param(\"m\", 1.0)"));
        assert!(py.contains("proj.connect(\"Mass 1\", \"cg\", \"Spring\", \"a\")"));
        assert!(py.contains("proj.set_study(kind=\"transient\", t_end=5.0, dt=0.001, out_dt=0.01, gravity=(0.0, 0.0, -9.81))"));
        assert!(py.contains("proj.add_case_param(\"k\", default=100.0, unit=\"N/m\")"));
        assert!(py.contains("results = proj.run(cases=[0])"));
        assert!(py.contains("results.export(\"out/oscillator.glb\", format=\"glb\", case=0)"));

        let sh = rec.to_cli_commands();
        assert!(sh.contains("omp-cli check springmass.omp.json"));
        assert!(sh.contains("omp-cli run springmass.omp.json --case 0 --save springmass.ompr"));
        assert!(sh.contains("omp-cli export --format glb --input springmass.ompr --output out/oscillator.glb --case 0"));
    }

    #[test]
    fn diff_projects_captures_edits() {
        let before = Project::default();
        let mut after = before.clone();
        let id = after.add("el_resistor", [10.0, 20.0]);
        after.comp_mut(id).unwrap().name = "R1".into();
        after.comp_mut(id).unwrap().params.insert("r".into(), Value::Num(1e3));
        after.study.kind = StudyKind::Static;

        let mut rec = ActionRecorder::new();
        rec.start();
        rec.record_diff(&before, &after);
        let py = rec.to_pyomp_script();
        assert!(py.contains("r1 = proj.add_component(\"el_resistor\", name=\"R1\""));
        assert!(py.contains("r1.set_param(\"r\", 1000.0)"));
        assert!(py.contains("proj.set_study(kind=\"static\""));
    }
}

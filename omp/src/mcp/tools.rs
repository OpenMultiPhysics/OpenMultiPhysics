//! The tool layer: what an assistant (or any MCP client) can do to an OpenMultiPhysics model.
//!
//! Every tool works on a [`Ctx`] (the model, its file and the last results) that an [`Access`]
//! hands out: in the headless server it is an in-memory session ([`Local`]), in the GUI it is the
//! live model of the open window (edits run on the UI thread, through the normal change / undo
//! path). Components, interfaces and attributes come from the component library, so a new library
//! component is available here without any change. Results are compact text.

use super::params::{self, kind_str, match_choice, num_of, parse_value, show};
use super::summary::{self, clip};
use super::{cad_tools, geom_tools, mat_tools, post_tools};
use crate::library::{self, CompDef, Dim, ParamDef};
use crate::model::*;
use crate::run::{self, CaseResult};
use crate::validate;
use serde_json::{Map, Value as Json, json};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Longest tool result handed back (characters).
pub const MAX_OUT: usize = 14_000;

/// The live model a tool edits. The flags tell a GUI what to refresh.
pub struct Ctx<'a> {
    pub project: &'a mut Project,
    pub path: &'a mut Option<PathBuf>,
    pub results: &'a mut Vec<CaseResult>,
    pub results_name: &'a mut String,
    pub opt_result: &'a mut Option<crate::opt::OptimizationResult>,
    pub mc_result: &'a mut Option<crate::opt::MonteCarloResult>,
    pub surrogates: &'a mut std::collections::BTreeMap<String, crate::opt::surrogate::SurrogateModel>,
    pub design_log: &'a mut Vec<crate::opt::DesignLogEntry>,
    /// the model was edited (re-validate, refresh the preview, record an undo step)
    pub touched: bool,
    /// another model was loaded in place of the current one
    pub replaced: bool,
    /// `results` changed
    pub results_changed: bool,
    /// `opt_result` or `mc_result` changed
    pub opt_mc_changed: bool,
    /// the model was written to `path` (it is no longer "unsaved")
    pub saved_now: bool,
}

impl<'a> Ctx<'a> {
    pub fn new(
        project: &'a mut Project,
        path: &'a mut Option<PathBuf>,
        results: &'a mut Vec<CaseResult>,
        results_name: &'a mut String,
        opt_result: &'a mut Option<crate::opt::OptimizationResult>,
        mc_result: &'a mut Option<crate::opt::MonteCarloResult>,
        surrogates: &'a mut std::collections::BTreeMap<String, crate::opt::surrogate::SurrogateModel>,
        design_log: &'a mut Vec<crate::opt::DesignLogEntry>,
    ) -> Self {
        Ctx {
            project,
            path,
            results,
            results_name,
            opt_result,
            mc_result,
            surrogates,
            design_log,
            touched: false,
            replaced: false,
            results_changed: false,
            opt_mc_changed: false,
            saved_now: false,
        }
    }
}

/// Work to do on the live model.
pub type EditFn = Box<dyn FnOnce(&mut Ctx<'_>) -> Result<Json, String> + Send>;

/// Where the live model is: runs an edit against it (and waits for it).
pub trait Access: Send + Sync {
    /// `label` names the tool call for logs.
    fn edit(&self, label: &str, f: EditFn) -> Result<Json, String>;
}

/// An in-memory model session (the headless MCP server).
pub struct Local(Mutex<LocalState>);

struct LocalState {
    project: Project,
    path: Option<PathBuf>,
    results: Vec<CaseResult>,
    results_name: String,
    opt_result: Option<crate::opt::OptimizationResult>,
    mc_result: Option<crate::opt::MonteCarloResult>,
    surrogates: std::collections::BTreeMap<String, crate::opt::surrogate::SurrogateModel>,
    design_log: Vec<crate::opt::DesignLogEntry>,
}

impl Local {
    pub fn new() -> Self {
        Local(Mutex::new(LocalState {
            project: Project::default(),
            path: None,
            results: vec![],
            results_name: String::new(),
            opt_result: None,
            mc_result: None,
            surrogates: std::collections::BTreeMap::new(),
            design_log: vec![],
        }))
    }
}

impl Default for Local {
    fn default() -> Self {
        Self::new()
    }
}

impl Access for Local {
    fn edit(&self, _label: &str, f: EditFn) -> Result<Json, String> {
        let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let st = &mut *g;
        let mut c = Ctx::new(
            &mut st.project,
            &mut st.path,
            &mut st.results,
            &mut st.results_name,
            &mut st.opt_result,
            &mut st.mc_result,
            &mut st.surrogates,
            &mut st.design_log,
        );
        f(&mut c)
    }
}

/// What a tool does, for approval hints (MCP annotations).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Effect {
    ReadOnly,
    /// changes the model
    Edits,
    /// replaces the open model (load / new)
    Replaces,
    /// reads or writes files
    Files,
    /// runs a simulation
    Runs,
}

pub struct ToolDef {
    pub name: &'static str,
    pub effect: Effect,
    pub description: &'static str,
    pub schema: Json,
}

impl ToolDef {
    /// MCP `tools/list` entry.
    pub fn mcp(&self) -> Json {
        let ro = self.effect == Effect::ReadOnly;
        json!({
            "name": self.name,
            "title": self.name.replace('_', " "),
            "description": self.description,
            "inputSchema": self.schema,
            "annotations": {"readOnlyHint": ro, "destructiveHint": matches!(self.effect, Effect::Replaces | Effect::Files), "idempotentHint": ro, "openWorldHint": false},
        })
    }
}

/// A string that lives as long as the program (tool descriptions that are built from the library once).
fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

/// Time-stepping and numerics settings of the circuit engine (separate objects: the `set_study` schema is near the macro recursion limit).
fn circuit_step_props() -> Json {
    json!({
        "circuit_adaptive": bo("adaptive circuit step with local error control"),
        "circuit_locate_events": bo("land circuit steps on switching instants (PWM edges, diode / comparator crossings)"),
        "circuit_lte_reltol": nu("relative local error tolerance of the adaptive circuit step"),
        "circuit_lte_abstol": nu("absolute local error tolerance of the adaptive circuit step"),
        "circuit_min_step": nu("smallest adaptive circuit step [s], 0 = automatic, else at least 1e-15"),
        "circuit_max_step": nu("largest adaptive circuit step [s], 0 = automatic"),
        "circuit_sparse_threshold": int("unknown-count threshold at or above which faer sparse LU replaces dense LU (default 40)"),
        "circuit_continuation": bo("enable Gmin / source-stepping / pseudo-transient continuation fallback in DC operating point (default true)"),
        "circuit_step_halving": bo("enable Newton non-convergence rollback and step-halving in transient runs (default true)"),
        "circuit_logic_vdd_default": nu("default logic rail supply voltage when gates use internal rails [V] (default 1.8)"),
        "circuit_logic_vil_frac": nu("default normalized low-input logic threshold V_IL / (V_DD - V_SS) in (0, 1) (default 0.3)"),
        "circuit_logic_vih_frac": nu("default normalized high-input logic threshold V_IH / (V_DD - V_SS) in (0, 1) (default 0.7)"),
        "record_net_voltages": bo("automatically record all circuit net voltages (default false)")
    })
}

/// Settings for `StudyKind::DcSweep` (`set_study` helper keeping `json!` nesting shallow).
fn dc_sweep_props() -> Json {
    json!({
        "dc_sweep_primary_comp": comp_ref("DC sweep primary component name or id (e.g. 'Vin')"),
        "dc_sweep_primary_attr": st("DC sweep primary attribute key (e.g. 'dc' for el_vsource / el_isource)"),
        "dc_sweep_start": nu("DC sweep start value [SI unit of primary_attr]"),
        "dc_sweep_stop": nu("DC sweep stop value [SI unit of primary_attr]"),
        "dc_sweep_steps": int("DC sweep number of points (>= 2)"),
        "dc_sweep_log": bo("logarithmic spacing for primary DC sweep (requires positive start and stop)"),
        "dc_sweep_secondary_enabled": bo("enable nested secondary parameter family sweep (e.g. Vgs curves)"),
        "dc_sweep_secondary_comp": comp_ref("nested secondary family component name or id"),
        "dc_sweep_secondary_attr": st("nested secondary family attribute key (e.g. 'dc')"),
        "dc_sweep_secondary_values": json!({"type": "array", "items": {"type": "number"}, "description": "values of the nested secondary parameter family"})
    })
}

/// Per-physics multi-rate time-step settings (`set_study` helper keeping `json!` nesting shallow).
fn multirate_props() -> Json {
    json!({
        "stepping_mode": st_enum("co-simulation stepping mode: fixed (legacy) | auto_adaptive | custom_multi_rate", &["fixed", "auto_adaptive", "custom_multi_rate"]),
        "accuracy_preset": st_enum("adaptive tolerance tier: draft (dT=5 K, v_imp=0.10 m/s, eps_E=0.02) | standard (2 K, 0.05 m/s, 0.005) | tight (0.5 K, 0.01 m/s, 0.001)", &["draft", "standard", "tight"]),
        "adaptive_mech": bo("enable activity-aware adaptive mechanics stepping, contact TOI gating, and FEA hibernation (automatically on in auto_adaptive)"),
        "adaptive_thermal": bo("enable Söderlind H211b adaptive thermal stepping for Arrhenius reactions and PCM mushy zones (automatically on in auto_adaptive)"),
        "async_cfd": bo("enable pipelined asynchronous CPU-Chrono / GPU-LBM overlap when weakly coupled (automatically on in auto_adaptive)"),
        "power_bond_monitor": bo("enable Sadjina power-bond interface energy residual monitor and ZOH order-drop guardrail (automatically on in auto_adaptive)"),
        "mech_dt": nu("per-physics Chrono mechanics / contact / DEM / FEA time step [s] (0 = follow Study dt; smaller than dt sub-steps Chrono inside each macro step)"),
        "cfd_dt": nu("per-physics CFD LBM exchange interval [s] (0 = follow Study dt; larger than dt runs CFD at a coarser cadence, smaller sub-steps CFD)"),
        "thermal_dt": nu("per-physics lumped thermal network time step [s] (0 = follow Study dt; smaller sub-steps, larger runs coarser)"),
        "gas_dt": nu("per-physics 1D gas network time step [s] (0 = follow Study dt; smaller sub-steps, larger runs coarser)"),
        "hyd_dt": nu("per-physics hydraulics / liquid network time step [s] (0 = follow Study dt; smaller sub-steps, larger runs coarser)"),
        "refrig_dt": nu("per-physics refrigerant loop time step [s] (0 = follow Study dt; smaller sub-steps, larger runs coarser)"),
        "mag_dt": nu("per-physics magnetics transient time step [s] (0 = follow Study dt; smaller sub-steps, larger runs coarser)"),
        "control_dt": nu("per-physics control blocks & PID sampling interval [s] (0 = follow Study dt; larger runs at a coarser sampling cadence)"),
        "sph_dt": nu("per-physics SPH particle domain exchange interval [s] (0 = follow Study dt)"),
        "mpm_dt": nu("per-physics MPM material-point domain exchange interval [s] (0 = follow Study dt)")
    })
}

/// Random-vibration PSD, Newmark parameters, and stress-tensor storage settings (`set_study` helper keeping `json!` nesting shallow).
fn psd_and_numerics_props() -> Json {
    json!({
        "psd_f_min": nu("random_vibration: sweep start frequency [Hz] (> 0)"),
        "psd_f_max": nu("random_vibration: sweep end frequency [Hz] (>= psd_f_min)"),
        "psd_n_freqs": int("random_vibration: number of frequency grid points (>= 2)"),
        "psd_damping": nu("random_vibration: modal damping ratio ζ [-] (>= 0)"),
        "psd_axis": json!({"type": "array", "items": {"type": "number"}, "description": "random_vibration: base-acceleration unit direction vector [ax, ay, az]"}),
        "psd_points": json!({"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "random_vibration: base-acceleration ASD breakpoints [[freq_hz, psd_value], ...]"}),
        "psd_unit": st_enum("random_vibration: ordinate unit of psd_points ('g2_per_hz' | 'accel_si2_per_hz')", &["g2_per_hz", "accel_si2_per_hz"]),
        "store_stress_tensor": bo("store full 6-component elemental Cauchy stress tensors (null/omit = auto)"),
        "newmark_gamma": nu("Newmark integrator parameter γ (default 0.5 for energy-conserving average acceleration)"),
        "newmark_beta": nu("Newmark integrator parameter β (default 0.25 with γ=0.5)")
    })
}

trait WithProps {
    fn with_props(self, extra: Json) -> Json;
}

impl WithProps for Json {
    fn with_props(mut self, extra: Json) -> Json {
        if let (Some(p), Some(e)) = (self.get_mut("properties").and_then(|p| p.as_object_mut()), extra.as_object()) {
            for (k, v) in e {
                p.insert(k.clone(), v.clone());
            }
        }
        self
    }
}

pub(super) fn st(d: &str) -> Json {
    json!({"type": "string", "description": d})
}
pub(super) fn st_enum(d: &str, values: &[&str]) -> Json {
    json!({"type": "string", "enum": values, "description": d})
}
pub(super) fn nu(d: &str) -> Json {
    json!({"type": "number", "description": d})
}
pub(super) fn int(d: &str) -> Json {
    json!({"type": "integer", "description": d})
}
pub(super) fn bo(d: &str) -> Json {
    json!({"type": "boolean", "description": d})
}
pub(super) fn any(d: &str) -> Json {
    json!({"description": d})
}
pub(super) fn obj(props: Json, required: &[&str]) -> Json {
    json!({"type": "object", "properties": props, "required": required, "additionalProperties": false})
}
pub(super) fn comp_ref(d: &str) -> Json {
    json!({"type": ["string", "integer"], "description": d})
}
pub(super) fn geom_ref(d: &str) -> Json {
    json!({"type": ["string", "integer"], "description": d})
}

fn canonical_tool_name(name: &str) -> &str {
    match name {
        "add_geom_feature" => "add_geometry_feature",
        "define_geom_interface" => "define_geometry_interface",
        // pre-rename name, kept as a deprecated alias for one release
        "cad_solidcraft_command" => "cad_brep_command",
        // pre-rename name (evidence packs), kept as a deprecated alias for one release
        "certify_model" => "attest_model",
        _ => name,
    }
}

/// How a tool executes when invoked by [`call_tool`].
#[derive(Clone, Copy)]
pub(super) enum ToolHandler {
    /// Runs inside `acc.edit(...)` with mutable [`Ctx`].
    EditCtx(fn(&mut Ctx<'_>, &Json) -> Result<String, String>),
    /// Runs inside `acc.edit(...)` with shared [`Ctx`].
    ReadCtx(fn(&Ctx<'_>, &Json) -> Result<String, String>),
    /// Runs inside `acc.edit(...)` with mutable [`Project`].
    EditProject(fn(&mut Project, &Json) -> Result<String, String>),
    /// Runs inside `acc.edit(...)` with shared [`Project`].
    ReadProject(fn(&Project, &Json) -> Result<String, String>),
    /// Runs inside `acc.edit(...)` with arguments only.
    EditArgs(fn(&Json) -> Result<String, String>),
    /// Runs directly outside `acc.edit(...)` with [`Access`], arguments, and cancellation flag.
    Direct(fn(&dyn Access, &Json, &Arc<AtomicBool>) -> Result<String, String>),
    /// Runs directly outside `acc.edit(...)` with [`Access`] and arguments.
    DirectAccess(fn(&dyn Access, &Json) -> Result<String, String>),
    /// Runs directly outside `acc.edit(...)` with arguments only.
    DirectArgs(fn(&Json) -> Result<String, String>),
}

impl ToolHandler {
    #[cfg(test)]
    fn is_direct(self) -> bool {
        matches!(self, Self::Direct(_) | Self::DirectAccess(_) | Self::DirectArgs(_))
    }

    fn invoke(
        self,
        acc: &dyn Access,
        name: &str,
        args: &Json,
        effect: Effect,
        cancel: &Arc<AtomicBool>,
    ) -> Result<String, String> {
        match self {
            Self::Direct(f) => f(acc, args, cancel),
            Self::DirectAccess(f) => f(acc, args),
            Self::DirectArgs(f) => f(args),
            Self::EditCtx(_) | Self::ReadCtx(_) | Self::EditProject(_) | Self::ReadProject(_) | Self::EditArgs(_) => {
                let a = args.clone();
                acc.edit(name, Box::new(move |c| self.invoke_edit(c, &a, effect).map(Json::String)))
                    .map(|j| j.as_str().unwrap_or("").to_string())
            }
        }
    }

    fn invoke_edit(self, c: &mut Ctx<'_>, a: &Json, effect: Effect) -> Result<String, String> {
        let r = match self {
            Self::EditCtx(f) => f(c, a),
            Self::ReadCtx(f) => f(c, a),
            Self::EditProject(f) => f(c.project, a),
            Self::ReadProject(f) => f(c.project, a),
            Self::EditArgs(f) => f(a),
            Self::Direct(_) | Self::DirectAccess(_) | Self::DirectArgs(_) => {
                unreachable!("direct tool dispatched through invoke_edit")
            }
        }?;
        if effect != Effect::ReadOnly {
            c.touched = true;
        }
        Ok(r)
    }
}

/// Declarative registration binding a tool's schema/metadata to its execution handler.
pub(super) struct ToolEntry {
    pub def: ToolDef,
    pub handler: ToolHandler,
    /// Record a [`super::trace::RunLink`] (and post-run snapshot) when an agent trace is active.
    pub trace_run: bool,
    /// Capture a model snapshot in an active agent trace even when `def.effect` is `Files`/`ReadOnly`.
    pub trace_snapshot: bool,
}

impl ToolEntry {
    fn new(name: &'static str, effect: Effect, description: &'static str, schema: Json, handler: ToolHandler) -> Self {
        Self { def: ToolDef { name, effect, description, schema }, handler, trace_run: false, trace_snapshot: false }
    }

    pub(super) fn edit_ctx(
        name: &'static str,
        effect: Effect,
        description: &'static str,
        schema: Json,
        handler: fn(&mut Ctx<'_>, &Json) -> Result<String, String>,
    ) -> Self {
        Self::new(name, effect, description, schema, ToolHandler::EditCtx(handler))
    }

    pub(super) fn read_ctx(
        name: &'static str,
        effect: Effect,
        description: &'static str,
        schema: Json,
        handler: fn(&Ctx<'_>, &Json) -> Result<String, String>,
    ) -> Self {
        Self::new(name, effect, description, schema, ToolHandler::ReadCtx(handler))
    }

    pub(super) fn edit_project(
        name: &'static str,
        effect: Effect,
        description: &'static str,
        schema: Json,
        handler: fn(&mut Project, &Json) -> Result<String, String>,
    ) -> Self {
        Self::new(name, effect, description, schema, ToolHandler::EditProject(handler))
    }

    pub(super) fn read_project(
        name: &'static str,
        effect: Effect,
        description: &'static str,
        schema: Json,
        handler: fn(&Project, &Json) -> Result<String, String>,
    ) -> Self {
        Self::new(name, effect, description, schema, ToolHandler::ReadProject(handler))
    }

    pub(super) fn edit_args(
        name: &'static str,
        effect: Effect,
        description: &'static str,
        schema: Json,
        handler: fn(&Json) -> Result<String, String>,
    ) -> Self {
        Self::new(name, effect, description, schema, ToolHandler::EditArgs(handler))
    }

    pub(super) fn direct(
        name: &'static str,
        effect: Effect,
        description: &'static str,
        schema: Json,
        handler: fn(&dyn Access, &Json, &Arc<AtomicBool>) -> Result<String, String>,
    ) -> Self {
        Self::new(name, effect, description, schema, ToolHandler::Direct(handler))
    }

    pub(super) fn direct_access(
        name: &'static str,
        effect: Effect,
        description: &'static str,
        schema: Json,
        handler: fn(&dyn Access, &Json) -> Result<String, String>,
    ) -> Self {
        Self::new(name, effect, description, schema, ToolHandler::DirectAccess(handler))
    }

    pub(super) fn direct_args(
        name: &'static str,
        effect: Effect,
        description: &'static str,
        schema: Json,
        handler: fn(&Json) -> Result<String, String>,
    ) -> Self {
        Self::new(name, effect, description, schema, ToolHandler::DirectArgs(handler))
    }

    pub(super) fn with_trace_run(mut self) -> Self {
        self.trace_run = true;
        self
    }

    pub(super) fn with_trace_snapshot(mut self) -> Self {
        self.trace_snapshot = true;
        self
    }
}

struct ToolDispatch {
    handler: ToolHandler,
    trace_run: bool,
    trace_snapshot: bool,
}

struct ToolTable {
    defs: Vec<ToolDef>,
    dispatch: Vec<ToolDispatch>,
    by_name: std::collections::HashMap<&'static str, usize>,
}

/// Ordered registry of tool modules. Adding a tool to an existing module only edits that module's `entries()`.
const TOOL_MODULES: &[fn() -> Vec<ToolEntry>] = &[
    core_entries,
    geom_tools::entries,
    cad_tools::entries,
    mat_tools::entries,
    post_tools::entries,
    super::sub::entries,
    super::opt::entries,
    super::daq::entries,
    super::render::entries,
    super::platform::entries,
    super::pcb::entries,
    super::trace::entries,
    super::topopt::entries,
];

fn build_table() -> ToolTable {
    let mut defs = Vec::new();
    let mut dispatch = Vec::new();
    let mut by_name = std::collections::HashMap::new();
    for module in TOOL_MODULES {
        for entry in module() {
            let idx = defs.len();
            let prev = by_name.insert(entry.def.name, idx);
            assert!(prev.is_none(), "duplicate MCP tool registration '{}'", entry.def.name);
            defs.push(entry.def);
            dispatch.push(ToolDispatch {
                handler: entry.handler,
                trace_run: entry.trace_run,
                trace_snapshot: entry.trace_snapshot,
            });
        }
    }
    ToolTable { defs, dispatch, by_name }
}

fn tool_table() -> &'static ToolTable {
    static TABLE: OnceLock<ToolTable> = OnceLock::new();
    TABLE.get_or_init(build_table)
}

/// All tools, with their JSON schemas.
pub fn tool_defs() -> &'static [ToolDef] {
    &tool_table().defs
}

pub fn tool_def(name: &str) -> Option<&'static ToolDef> {
    let table = tool_table();
    let name = canonical_tool_name(name);
    table.by_name.get(name).map(|&i| &table.defs[i])
}

fn core_entries() -> Vec<ToolEntry> {
    use Effect::*;
    vec![
        ToolEntry::edit_args("list_components", ReadOnly, "Search the component library. Without arguments lists every kind grouped by dimension and category (kind ids only); with a query or filter lists matching kinds with a one-line description. Use describe_component for interfaces, attributes, the physics a component couples and its result channels.",
            crate::mcp_tool_args! {
                query: string => "words that must all occur in the kind id, name, description or physics object such as a Chrono class or Cantera reactor (e.g. 'revolute joint', 'beam', 'torque', 'IdealGasReactor')",
                dim: string => "0D, 1D, 2D or 3D",
                category: string => &format!("a word of the category name: {}", category_words()),
                physics: string => &format!("physics type: {}", physics_words()),
                limit: integer => "most results (default 40)",
            }, list_components),
        ToolEntry::edit_args("describe_component", ReadOnly, "Everything needed to use a library component kind: interface names with domain (only interfaces of the same domain connect) and owner / connector role, a 'couples' line for kinds that bridge two physics (shaft<->3D body, motor<->circuit, heat<->electric ...), the result channels it produces (names and units, for the default attributes), and every attribute key with type, unit, choices, default and the full help.",
            crate::mcp_tool_args! {
                req kind: string => "component kind id from list_components, e.g. 'body' or 'revolute'",
            }, describe_component),
        ToolEntry::read_ctx("model_summary", ReadOnly, "The open model in compact form: study, cases and case parameters, every component (id, name, kind, attributes that differ from the defaults), every connection and the number of model-check issues.",
            crate::mcp_tool_args! {}, model_summary_tool),
        ToolEntry::read_ctx("get_component", ReadOnly, "All attributes (with current values), interfaces and connections of one component.",
            crate::mcp_tool_args! {
                req component: comp_ref => "component id or name",
            }, get_component),
        ToolEntry::edit_ctx("add_component", Edits, "Place a component of a library kind on the model map. Optionally set attributes and connect it to another component in the same call (interfaces are chosen automatically when the pair is obvious). When x/y are omitted and connect_to is given, places the new component aligned beside or below connect_to so wires start horizontal/vertical. Returns the new id and the interfaces.",
            crate::mcp_tool_args! {
                req kind: string => "component kind id (list_components)",
                name: string => "unique name (default: generated)",
                params: object => "attributes to set, key -> value (see set_params for value formats)",
                connect_to: comp_ref => "existing component to connect to",
                interface: string => "interface of the new component for connect_to",
                connect_interface: string => "interface of connect_to",
                x: number => "map x of the box centre, canvas units (default: aligned with connect_to if given, else next free grid slot; boxes are 76 x 60; x grows right). arrange_layout replaces it",
                y: number => "map y of the box centre, canvas units (grows down)",
            }, add_component),
        ToolEntry::edit_ctx("remove_component", Edits, "Delete a component and its connections.",
            crate::mcp_tool_args! {
                req component: comp_ref => "component id or name",
            }, remove_component_tool),
        ToolEntry::edit_ctx("rename_component", Edits, "Rename a component (names are unique).",
            crate::mcp_tool_args! {
                req component: comp_ref => "component id or name",
                req name: string => "new name",
            }, rename_component_tool),
        ToolEntry::edit_project("move_component", Edits, "Move a component box to (x, y) canvas coordinates (box centre; x grows right, y grows down) and optionally resize it (w, h). Use to nudge a component when arrange_layout reports a remaining overlap or line-through-box, to fine-tune alignment, or to match w on vertically stacked facing components / h on horizontally adjacent facing components so parallel wires stay straight vertical or horizontal without short Z-jog segments.",
            crate::mcp_tool_args! {
                req component: comp_ref => "component id or name",
                x: number => "new box centre x [canvas units, grows right]",
                y: number => "new box centre y [canvas units, grows down]",
                w: number => "optional box width [canvas units, default 76, range 30..600]",
                h: number => "optional box height [canvas units, default 60, range 24..500]",
                reset_size: boolean => "reset box size to default (76 x 60)",
            }, move_component),
        ToolEntry::edit_ctx("set_params", Edits, "Set one or more attributes of a component. Values: numbers (SI units unless the attribute says otherwise), vec3 as [x, y, z], booleans, choice names (case-insensitive), \"[param]\" to reference a case parameter, functions of time as a number (constant), \"sine(amp, freq_hz)\", {\"type\":\"sine\",\"amp\":1,\"freq\":2}, {\"type\":\"step\",\"t0\":0,\"y0\":0,\"t1\":1,\"y1\":5}, {\"type\":\"pulse\",\"t_on\":0,\"t_off\":0.1,\"value\":1}, {\"type\":\"ramp\",\"y0\":0,\"slope\":1}, {\"type\":\"poly\",\"c\":[0,1]} or a table [[x, y], …]. All values are checked before any is applied.",
            crate::mcp_tool_args! {
                req component: comp_ref => "component id or name",
                req params: object => "attribute key (or label) -> value",
            }, set_params_tool),
        ToolEntry::edit_ctx("set_param", Edits, "Set a single attribute (same value formats as set_params).",
            crate::mcp_tool_args! {
                req component: comp_ref => "component id or name",
                req key: string => "attribute key",
                req value: any => "new value",
            }, set_param_tool),
        ToolEntry::edit_project("connect", Edits, "Wire interfaces together. Interfaces may be omitted when the pair is unambiguous (otherwise the compatible pairs are listed). Only interfaces of the same domain connect; the model rules are checked. Optionally pass 'points' ([[x, y], ...]) for explicit 90° orthogonal routing. Use 'links' for several connections at once.",
            crate::mcp_tool_args! {
                a: comp_ref => "first component",
                b: comp_ref => "second component",
                interface_a: string => "interface of a",
                interface_b: string => "interface of b",
                points: array(array(number)) => "optional bend points [[x, y], ...] in canvas units for 90° orthogonal routing",
                links: array(object) => "several connections: [{a, b, interface_a?, interface_b?, points?}, …]",
            }, connect),
        ToolEntry::edit_project("disconnect", Edits, "Remove the connections between two components (or, with only 'a', all connections of that component; with interface_a, of that interface).",
            crate::mcp_tool_args! {
                req a: comp_ref => "component",
                b: comp_ref => "other component (optional)",
                interface_a: string => "only connections at this interface of a",
                interface_b: string => "only connections at this interface of b",
            }, disconnect),
        ToolEntry::edit_project("set_connection_points", Edits, "Set explicit polyline bend points [[x, y], ...] on an existing connection to route it with clean 90° horizontal/vertical turns around boxes or crossings. Pass an empty list [] to clear bend points back to a direct line.",
            crate::mcp_tool_args! {
                req a: comp_ref => "first component",
                req b: comp_ref => "second component",
                interface_a: string => "interface of a (optional when only one connection joins a and b)",
                interface_b: string => "interface of b (optional when only one connection joins a and b)",
                req points: array(array(number)) => "ordered bend points [[x, y], ...] in canvas units from a toward b (empty [] clears bend points)",
            }, set_connection_points),
        ToolEntry::edit_project("set_study", Edits, "Study and solver settings: kind (transient, static, modal, frequency = Steady State / AC sweep / time-harmonic MQS, random_vibration = modal base-acceleration PSD random vibration, dc_sweep = DC parametric sweep with optional nested family, buckling = linear buckling load factors and modes of the applied loads), time range and step (down to 1e-15 s for pure electrical / thermal / magnetic models without Chrono mechanics, else >= 1e-8 s), multi-rate and adaptive stepping (stepping_mode, accuracy_preset, adaptive_mech, adaptive_thermal, async_cfd, power_bond_monitor, mech_dt, cfd_dt, thermal_dt, gas_dt, hyd_dt, refrig_dt, mag_dt, control_dt), output interval, integrator, solver, gravity, modal / frequency / dc_sweep settings, contact settings, electrical circuit engine settings (circuit_*), chemistry numerics (chem_*, ignition_rise, flame_*), explicit-integrator mass lumping (explicit_lumping, explicit_ck, explicit_cr), periodic steady-state auto-stop (auto_stop_periodic, periodic_*), state checkpoint restart_file / save_checkpoint_file. The Run Setup of the app shows only the settings of the physics in the model. Only the given fields change.",
            crate::mcp_tool_args! {
                kind: enum ["transient", "static", "modal", "frequency", "random_vibration", "dc_sweep", "buckling"] => "transient | static | modal | frequency | random_vibration | dc_sweep | buckling (frequency is the app's \"Steady State (Frequency Domain)\": a harmonic sweep, AC sweep of a circuit, and time-harmonic MQS; random_vibration runs modal PSD random vibration; static solves equilibrium, steady heat, magnetostatics, and circuit DC operating point; dc_sweep sweeps a circuit source/attribute with optional nested family). Modal ignores circuits, magnetics, heat, gas and refrigerant; Static ignores gas networks; CFD runs in transient only",
                t_end: number => "end time [s]",
                dt: number => "time step [s], at least 1e-8 with Chrono mechanics or 1e-15 for pure electrical / thermal / magnetic models (scientific notation such as 1e-12 is fine)",
                out_dt: number => "output interval [s], at least 1e-8 (or 1e-15 without Chrono mechanics)",
                integrator: enum ["euler_linearized", "euler_implicit", "hht", "newmark", "leapfrog", "euler_explicit", "euler_semi_implicit"] => "euler_linearized | euler_implicit | hht | newmark | leapfrog | euler_explicit | euler_semi_implicit",
                solver: enum ["sparse_qr", "sparse_lu", "pardiso", "mumps", "admm", "bb", "apgd", "psor"] => "sparse_qr | sparse_lu | pardiso | mumps | admm | bb | apgd | psor",
                gravity: array(number) => "[gx, gy, gz] m/s²",
                max_iters: integer => "Newton iterations",
                tol: number => "solver tolerance",
                n_modes: integer => "number of modes (modal) or of buckling load factors (buckling)",
                damped_modal: boolean => "damped modes",
                modal_preload: boolean => "static pre-load before the modal analysis",
                static_nonlinear: boolean => "nonlinear static",
                static_continuation: enum ["load_control", "arc_length"] => "load_control | arc_length (static: arc-length / Riks continuation past limit points; the applied loads and gravity are scaled by a load factor from 0 to arc_lambda_end, channel 'study / load factor')",
                arc_lambda_end: number => "arc-length: final load factor (default 1)",
                arc_dlambda: number => "arc-length: load factor increment of the first step (default 0.1)",
                arc_steps: integer => "arc-length: maximum number of steps (default 100)",
                f_min: number => "sweep start [Hz]",
                explicit_lumping: boolean => "explicit integrators (leapfrog, explicit Euler, semi-implicit Euler): diagonal mass lumping",
                explicit_ck: number => "diagonal lumping penalty stiffness ck [N/m] (> 0, default 1000; rotations ck/4 N·m/rad) of every joint, attachment and partially fixed single-node support: much larger than the stiffness it holds, below 4·m/dt² for the lightest mass it acts on; fully fixed nodes are exact",
                explicit_cr: number => "diagonal lumping penalty damping cr [N·s/m] (>= 0, default 0) on the constraint velocity",
                auto_stop_periodic: boolean => "transient: stop once the channels repeat from cycle to cycle (needs periodic_period)",
                periodic_period: number => "cycle period T [s] for the periodic steady-state stop (> 0)",
                periodic_tol: number => "max relative cycle-to-cycle change (default 1e-3)",
                periodic_min_cycles: integer => "cycles to complete before the stop may trigger (default 3)",
                restart_file: string => "path of a .omps state checkpoint to start from ('' clears)",
                save_checkpoint_file: string => "path to write a .omps state checkpoint at the end of the run ('' clears)",
                f_max: number => "sweep end [Hz]",
                n_freq: integer => "sweep points",
                freq_log: boolean => "logarithmic spacing",
                loss_factor: number => "structural loss factor η",
                contact_method: enum ["smc", "nsc"] => "smc | nsc",
                contact_model: enum ["hertz", "hooke", "flores", "coulomb"] => "hertz | hooke | flores | coulomb",
                multicore: enum ["auto", "on", "off"] => "auto | on | off",
                threads: integer => "OpenMP threads (0 = all)",
                collision_envelope: number => "m (0 = automatic: NSC half the smallest half dimension of each body, at most 0.03; SMC none)",
                collision_margin: number => "m (0 = automatic: 2 % of the smallest half dimension of each body, at most 0.01)",
                stiff_contact: boolean => "SMC contact Jacobians in the implicit integration (stable for stiff contacts at large steps; needs a direct solver; impacts lose restitution through numerical damping at coarse steps)",
                circuit_method: enum ["tr_bdf2", "trapezoidal", "bdf2", "backward_euler"] => "tr_bdf2 | trapezoidal | bdf2 | backward_euler (circuit integration rule)",
                circuit_step: number => "circuit time step [s], 0 = automatic, else at least 1e-15",
                circuit_sw_points: number => "circuit steps per switching period",
                circuit_max_iter: integer => "circuit iterations per step",
                circuit_reltol: number => "circuit relative tolerance",
                circuit_abstol: number => "circuit absolute tolerance",
                circuit_dc_init: boolean => "start the transient circuit from its DC operating point",
                ambient_temperature: number => "ambient temperature of the circuit self-heating models [°C]",
                chem_rtol: number => "Cantera reactor relative tolerance (0 = default)",
                chem_atol: number => "Cantera reactor absolute tolerance (0 = default)",
                ignition_rise: number => "temperature rise [K] that marks an ignition",
                flame_transport: enum ["mixture_averaged", "multicomponent", "unity_lewis"] => "mixture_averaged | multicomponent | unity_lewis",
                flame_ratio: number => "flame grid refinement ratio",
                flame_slope: number => "flame grid refinement slope",
                flame_curve: number => "flame grid refinement curve",
            }.with_props(circuit_step_props()).with_props(dc_sweep_props()).with_props(multirate_props()).with_props(psd_and_numerics_props()), set_study),
        ToolEntry::edit_ctx("set_model_info", Edits, "Rename the model or change its description.",
            crate::mcp_tool_args! {
                name: string => "model name",
                description: string => "description",
            }, set_model_info_tool),
        ToolEntry::edit_project("set_case_param", Edits, "Create or change a numeric or choice case parameter (a named value with one entry per case). Attributes refer to it as \"[name]\". 'values' with more entries than there are cases adds cases; a single 'value' applies to every case. Pass strings (and optional 'options') for a choice parameter.",
            crate::mcp_tool_args! {
                req name: string => "parameter name",
                values: raw(json!({"type": "array", "items": {"type": ["number", "string"]}, "description": "one numeric or choice string value per case"})),
                value: raw(json!({"type": ["number", "string"], "description": "same numeric or choice string value in every case"})),
                options: array(string) => "allowed option strings for a choice parameter",
                unit: string => "unit text",
                description: string => "description",
            }, set_case_param),
        ToolEntry::edit_ctx("remove_case_param", Edits, "Delete a case parameter.",
            crate::mcp_tool_args! {
                req name: string => "parameter name",
            }, remove_case_param_tool),
        ToolEntry::edit_ctx("update_case", Edits, "Rename a case or activate / deactivate it (only active cases run).",
            crate::mcp_tool_args! {
                req case: integer => "case index (see model_summary)",
                name: string => "new name",
                active: boolean => "run this case",
            }, update_case_tool),
        ToolEntry::edit_ctx("add_case", Edits, "Add a case (it copies the parameter values of the last case).",
            crate::mcp_tool_args! {
                name: string => "case name",
            }, add_case_tool),
        ToolEntry::edit_ctx("remove_case", Edits, "Delete a case.",
            crate::mcp_tool_args! {
                req case: integer => "case index (see model_summary)",
            }, remove_case_tool),
        ToolEntry::edit_project("arrange_layout", Edits, "Tidy the whole model map so people can follow it: components go into aligned lanes by physics (controllers on top, then electrical, magnetic, refrigerant, gas, CFD, shaft, 3D mechanics, acoustics, heat at the bottom) with the energy / signal flow left to right, grounds and boundary conditions beside what they act on, box sizes by role (central parts and devices larger, grounds and probes compact; matching facing widths/heights where needed so parallel wires stay straight without short Z-jogs), and 90° orthogonal bend points for clean routing around boxes. Replaces every position, box size and bend point, so call it after wiring (and again after structural edits) on models you built, and not on a map the user arranged by hand unless asked. Returns a summary line plus JSON diagnostics (ok, box_overlaps, lines_through_boxes, line_crossings, label_collisions, total_length, overlapping_boxes, lines_through_boxes_detail, components, advice) so you can fix any remaining issue with move_component or set_connection_points.",
            crate::mcp_tool_args! {}, arrange_layout_entry),
        ToolEntry::read_project("validate_model", ReadOnly, "Run the model checks and list errors and warnings (errors block a run).",
            crate::mcp_tool_args! {}, validate_model_tool),
        ToolEntry::direct("run_study", Runs, "Validate and run the study on the active cases (or the given case indices); returns compact results: per channel final / min / max, modes, spectrum peaks, metrics, error and log tail. Can take minutes for large models; the results also open in the app's Results view. Use get_results for more.",
            crate::mcp_tool_args! {
                cases: array(integer) => "case indices to run (default: all active cases)",
                query: string => "only report channels / spectra whose component or name contains this text",
                max_channels: integer => "most channels reported per case (default 24)",
                timeout_s: number => "stop after this many seconds (default 900)",
            }, run_study)
            .with_trace_run(),
        ToolEntry::read_ctx("get_results", ReadOnly, "Results of the last run: the same summary as run_study for a case or filter, or with 'samples' the time series of the matching channels (at most 6 channels, 60 samples).",
            crate::mcp_tool_args! {
                case: integer => "case index (default: all)",
                query: string => "filter channels / spectra by component or name text",
                samples: integer => "return this many evenly spaced samples of each matching channel",
                max_channels: integer => "most channels (default 24)",
            }, get_results),
        ToolEntry::read_ctx("fatigue_analysis", ReadOnly, "Fatigue life of any channel of the last run (or per-element FE stress-tensor fatigue map when method = 'fe_map' or 'part' is set). Channel mode treats the channel as a stress history [Pa] (stress = scale * channel + offset) and returns damage, life and cycle statistics via 'rainflow' (ASTM E1049 + S-N + Palmgren-Miner), 'dirlik', 'narrow_band', 'tovo_benasciutti' (spectral), or 'steinberg' (three-band random vibration). FE map mode ('fe_map') runs rainflow + Basquin/Miner with optional mean-stress correction per element over stored StressTensorFrames and identifies the critical element and [x, y, z] hot-spot.",
            crate::mcp_tool_args! {
                req channel: string => "'Component | channel' of the signal, e.g. 'Cantilever | force' (or part name / '' when using method='fe_map' with 'part')",
                part: string => "fe_map: optional FE part name filter in CaseResult::stress_tensors",
                case: integer => "case index (default: the first case with results)",
                method: string => "rainflow (default), dirlik, narrow_band, tovo_benasciutti, steinberg, or fe_map",
                stress_metric: string => "fe_map: signed_von_mises (default), max_principal, or abs_max_principal",
                scale: number => "stress [Pa] per channel unit (default 1)",
                offset: number => "stress offset [Pa] (default 0)",
                t_skip: number => "ignore the first t_skip seconds (default 0)",
                gate: number => "rainflow hysteresis gate [Pa] (default 0)",
                sf: number => "Basquin fatigue strength coefficient [Pa] (default 900e6)",
                b: number => "Basquin exponent, negative (default -0.09)",
                su: number => "ultimate strength [Pa] (for Goodman / Gerber correction)",
                sy: number => "yield strength [Pa] (for Soderberg correction)",
                se: number => "endurance limit [Pa] (0 = none)",
                k_marin: number => "fe_map: combined Marin derating factor (default 1.0)",
                haibach_below_se: boolean => "fe_map: use Haibach slope 2k-1 below endurance limit (default false)",
                mean_correction: string => "none (default), goodman, gerber, soderberg, morrow, or walker",
                psd_segments: integer => "Welch segments for the spectral methods (default 8)",
                f_min: number => "lower band limit [Hz]",
                f_max: number => "upper band limit [Hz]",
                z_allow: number => "Steinberg allowable amplitude Z [signal unit * scale] (default 1e-3)",
                n_ref: number => "Steinberg reference cycles (default 2e7)",
                steinberg_b: number => "Steinberg exponent (default 6.4)",
                natural_frequency: number => "Steinberg natural frequency [Hz]",
            }, fatigue_analysis),
        ToolEntry::edit_args("map_field", Files, "Map nodal fields between two non-matching volume meshes (.vtu from export_results, or .msh/.inp/.vtk): nearest | consistent (shape-function, exact for linear fields) | conservative_l2 | conservative_lumped (exact tet-tet supermesh; integral conserved to round-off) | rbf (Wendland C2 + linear polynomial). Reports integrals before/after, conservation error, uncovered volumes; optional output .vtu on the target mesh.",
            crate::mcp_tool_args! {
                req source: string => "source .vtu (mesh with point data)",
                req target: string => "target mesh file",
                field: string => "field to map (default: all scalar and vector point arrays)",
                method: string => "nearest | consistent | conservative_l2 (default) | conservative_lumped | rbf",
                rbf_radius: number => "RBF support radius [m]",
                output: string => "write the mapped fields on the target mesh to this .vtu",
            }, crate::post3d::tools::map_field),
        ToolEntry::edit_args("field_calculator", Files, "Evaluate an expression over the fields of a .vtu (scalar, vector, tensor point arrays; cell arrays averaged to nodes): + - * / ^, grad, div, curl, laplacian, mag, dot, cross, u.x, T.xy, trace, det, sym, dev, i1..i3, vonmises, eig1..3, qcrit, lambda2, constants pi, x, y, z. Returns statistics; optional output .vtu.",
            crate::mcp_tool_args! {
                req path: string => ".vtu file",
                req expression: string => "e.g. mag(curl(u)) or qcrit(grad(u))",
                name: string => "result name (default result)",
                output: string => "write all fields plus the result to this .vtu",
            }, crate::post3d::tools::field_calculator),
        ToolEntry::read_ctx("vortex_cores", Files, "Q-criterion and lambda-2 vortex identification. From a .vtu with a velocity vector (exact per-tet gradients, mode elements | nodes) or, with source 'cfd', from the 3D volume frame of a CFD domain of the last results (solid cells ignored). Returns Q and lambda-2 ranges, vorticity, core volume and fraction.",
            crate::mcp_tool_args! {
                path: string => ".vtu file (omit for source cfd)",
                source: string => "'cfd' to use the last run's CFD volume output",
                case: integer => "case index (cfd)",
                domain: string => "CFD domain name filter",
                frame: integer => "CFD frame (default last with a volume)",
                velocity: string => "vector array name (default velocity | u | U | vel)",
                mode: string => "elements (default) | nodes",
                q_threshold: number => "core threshold [1/s^2]",
                q_fraction: number => "threshold as fraction of max Q",
                output: string => "write Q, lambda2, vorticity, vortex_core to this .vtu",
            }, vortex_cores_tool),
        ToolEntry::edit_args("probe_line", ReadOnly, "Sample a scalar field (or a vector component such as u.y) of a .vtu along a line; with exact (default) also the exact piecewise-linear line integral through the mesh.",
            crate::mcp_tool_args! {
                req path: string => ".vtu file",
                req field: string => "array name or u.x",
                req start: array(number) => "[x, y, z] m",
                req end: array(number) => "[x, y, z] m",
                n: integer => "samples (default 50, max 2000)",
                exact: boolean => "also the exact line integral (default true)",
            }, crate::post3d::tools::probe_line_tool),
        ToolEntry::edit_args("diff_cases", Files, "Difference of the fields of two .vtu cases on the mesh of A (B is mapped first if its mesh differs; identical meshes give an exact node-wise difference). Reports L1, L2, Linf, relative L2 and the location of the maximum per field.",
            crate::mcp_tool_args! {
                req a: string => "case A .vtu",
                req b: string => "case B .vtu",
                field: string => "field (default: all common scalars)",
                method: string => "mapping when the meshes differ (default consistent)",
                output: string => "write <field>_diff on the mesh of A to this .vtu",
            }, crate::post3d::tools::diff_cases),
        ToolEntry::read_ctx("get_mag_field_summary", ReadOnly, "Structured JSON magnetics summary of the last run: peak |B|, stored energy / co-energy, winding flux linkages and inductances, core / eddy / copper losses, electromagnetic forces and torques, permanent-magnet demagnetization margins, 0D reluctance branch operating points, harmonic MQS spectrum peaks, and per-region field statistics (2D planar, axisymmetric, and 3D domains).",
            crate::mcp_tool_args! {
                case: integer => "case index (default: all cases with magnetics results)",
                domain: string => "optional substring filter on domain / component name",
                frame: integer => "optional frame index (default: last frame)",
            }, get_mag_field_summary),
        ToolEntry::edit_args("list_examples", ReadOnly, leak(format!("Search the built-in example models, which are grouped by physics ({}; an example belongs to every physics it simulates) and then by problem type (topic). Without a query or physics lists the groups and topics; with a query (words matched against id, name, topic, physics, dimension, Chrono demo) and/or a physics filter lists matching examples. Filter by complexity (simple, intermediate, advanced, flagship) and dim (0D, 1D, 2D, 3D).", physics_words())),
            crate::mcp_tool_args! {
                query: string => "search words",
                physics: string => &format!("only examples of this physics: {}", physics_words()),
                limit: integer => "most results (default 25)",
                complexity: string => "only examples of this complexity: simple | intermediate | advanced | flagship",
                dim: string => "only examples with this model dimension: 0D | 1D | 2D | 3D (an example may have several, e.g. 0D+3D)",
            }, list_examples),
        ToolEntry::edit_ctx("load_example", Replaces, "Open a built-in example model (replaces the open model; the app can undo it).",
            crate::mcp_tool_args! {
                req name: string => "example id, number or part of its name (list_examples)",
            }, load_example),
        ToolEntry::edit_ctx("new_model", Replaces, "Start an empty model.",
            crate::mcp_tool_args! {
                name: string => "model name",
            }, new_model_tool),
        ToolEntry::edit_ctx("open_model", Files, "Open a model file (.json, .ompr, .vtkhdf, .h5, or .hdf5, with results if it has any); replaces the open model.",
            crate::mcp_tool_args! {
                req path: string => "file path",
            }, open_model)
            .with_trace_snapshot(),
        ToolEntry::edit_ctx("save_model", Files, "Save the model to a .json file, or to a compressed HDF5/VTKHDF .ompr file together with the last results (with_results).",
            crate::mcp_tool_args! {
                path: string => "file path (default: the file the model came from)",
                with_results: boolean => "store the results too (.ompr)",
            }, save_model)
            .with_trace_snapshot(),
        ToolEntry::read_ctx("export_results", Files, "Export simulation results or circuit netlists directly to disk in scientific / EDA / 3D formats without truncation: CSV time-series / curves / spectra ('csv'), VTK UnstructuredGrid for ParaView / PyVista ('vtu'), compressed VTKHDF 2.1 HDF5 ('hdf5' / 'vtkhdf', .vtkhdf/.h5/.hdf5), Touchstone v1.1 RF/SI/PI network parameters ('touchstone', .s1p/.s2p), standard SPICE3 netlist ('spice', .cir; does not require running the study first), binary glTF 2.0 3D scene ('glb', .glb; KHR transmission / IOR / emissive strength and textures of the component materials), self-contained offline WebGL2 HTML 3D viewer ('html3d', .html), or animated OpenUSD text scene for Omniverse / Blender / Houdini ('usda', .usda; time-sampled meshes, UsdPreviewSurface materials, camera; also works for a model without results). Texture files of 'glb' / 'usda' must lie inside the model's folder.",
            crate::mcp_tool_args! {
                req path: string => "destination file path (extension .csv, .vtu, .pvd, .vtkhdf, .h5, .hdf5, .s1p, .s2p, .cir, .glb, .html, or .usda)",
                format: string => "export format: 'csv', 'vtu', 'hdf5', 'touchstone', 'spice', 'glb', 'html3d', or 'usda' (optional: inferred from path extension)",
                case: integer => "case index (CSV default: all cases; VTU / Touchstone / SPICE / GLB / HTML3D default: 0)",
                channels: array(string) => "CSV: optional channel/curve/spectrum name filters",
                source: string => "VTU: spatial field source ('auto', 'fe', 'mag3d', 'mag2d', 'cfd', 'field', 'pde' = pde_field_2d)",
                frame: integer => "VTU / GLB / HTML3D: frame or frequency index (default: last frame, or 0 for complex fields)",
                domain: string => "VTU: optional component / domain name filter",
                all_frames: boolean => "VTU: export all frames as <stem>_NNNN.vtu plus a ParaView .pvd collection (default false)",
                z0: number => "Touchstone: reference impedance Z0 in Ohms (default 50)",
                param: string => "Touchstone: network parameter kind ('S', 'Z', or 'Y', default 'S')",
                ts_format: string => "Touchstone: complex data format ('RI', 'MA', or 'DB', default 'RI')",
                freq_unit: string => "Touchstone: frequency unit ('HZ', 'KHZ', 'MHZ', or 'GHZ', default 'HZ')",
                ports: integer => "Touchstone: 1 (.s1p) or 2 (.s2p) (default: inferred from extension or probes)",
                probe: string => "Touchstone: Port 1 impedance probe or response channel name",
                port2_probe: string => "Touchstone: Port 2 impedance probe name (2-port mode)",
                s21_channel: string => "Touchstone: forward transfer channel for S21 (2-port mode)",
                ref_channel: string => "Touchstone: reference denominator channel so H = out / ref",
                reciprocal: boolean => "Touchstone: assume S12 = S21 in 2-port mode (default false)",
                include_analysis: boolean => "SPICE: emit .OP/.TRAN/.AC/.DC study directive (default true)",
                include_node_map: boolean => "SPICE: emit node-connectivity header comments (default true)",
                animate: boolean => "GLB / HTML3D: embed morph-target keyframe animation across frames (default false)",
                max_frames: integer => "GLB / HTML3D: maximum animation frames when animate=true (default 24)",
                frames: raw(json!({"type": ["string", "integer", "object"], "description": "USDA: 'all' (default), 'last', a frame index, or {first, last, step} (indices, inclusive)"})),
                camera: any => "USDA: the camera of the scene, as render_view: 'fit' (default), or an object {eye, target, up, fov, ortho}",
                width: integer => "USDA: image width [px] that gives the aspect of the camera (default 1600)",
                height: integer => "USDA: image height [px] (default 900)",
                fps: number => "USDA: time codes per second (default: from the frame times, else 24)",
                lights: boolean => "USDA: write a dome and a distant light (default true)",
                displacement_scale: number => "GLB / HTML3D: deformation amplification factor (default 1.0)",
                colormap: string => "GLB / HTML3D: scalar field colormap ('default', 'turbo', 'viridis', 'diverging', 'phase', 'coolwarm', 'plasma')",
                viewer_mode: string => "HTML3D: 'interactive' (default: Three.js + lazy MuTracer ray tracing + offline fallback), 'raytraced' (auto-start MuTracer), or 'offline' (zero-CDN glTF WebGL2)",
                initial_field: string => "HTML3D: optional initial scalar field key to activate on load",
                quantities: array(string) => "HTML3D: optional allow-list of result quantities to embed (exact keys such as 'fe:stress', 'cfd:speed', 'mag3d:b_mag', 'mag2d:az', 'nozzle:mach', 'wbm:spl', 'modes', 'harmonics', domain wildcards such as 'cfd:*', or short names such as 'stress', 'speed'); omit for all quantities, or pass [] / ['none'] for geometry only",
                title: string => "HTML3D: optional viewer page title (default: project name)",
            }, export_results),
        ToolEntry::direct_access("export_fmu", Files, "Write the open model as a Co-Simulation FMU (a .fmu file, FMI 2.0 or 3.0) that other tools can import: the live controls of the model (actuators, sources, heat sources, set-points, ...: the inputs of the real-time mode) become input variables, its result channels ('Component | channel', as in get_results) become outputs, and its case parameters become parameters (a drop-down case parameter becomes a String parameter). The FMU advances the model by the study step of the transient study per internal step; communication steps must be multiples of it. The model must have a Transient study. The FMU also needs the omp-fmu shared library (cargo build --release -p omp-fmu, or OMP_FMU_LIB): without it the file holds the description and resources only, and the result says so.",
            crate::mcp_tool_args! {
                req path: string => "destination file, ending in .fmu (the folder must exist)",
                version: raw(json!({"type": ["string", "integer"], "description": "FMI version: 2 or 3 (default 2)"})),
                case: integer => "case of the model to export (default 0): its case-parameter values are the start values of the FMU's parameters",
                inputs: raw(json!({"type": ["array", "string"], "items": {"type": "string"}, "description": "live controls to expose as inputs, named 'Component | label' as in the real-time mode (default: all). A list, or one text with ';' between the names"})),
                outputs: raw(json!({"type": ["array", "string"], "items": {"type": "string"}, "description": "result channels to expose as outputs, named 'Component | channel' (default: all, at most 1000). A list, or one text with ';' between the names"})),
                params: raw(json!({"type": ["array", "string"], "items": {"type": "string"}, "description": "case parameters to expose as parameters (default: all; an empty list exposes none)"})),
                model_identifier: string => "modelIdentifier = the file name of the library inside the FMU (default: the model name made of letters, digits and _)",
            }, export_fmu),
        ToolEntry::read_project("get_mag_regions", ReadOnly, "Read Component::mag_regions (inline multi-region JSON) on a magnetic domain component (mag_domain_2d, mag_domain_axi, mag_domain_3d).",
            crate::mcp_tool_args! {
                req component: comp_ref => "magnetic domain component id or name",
            }, get_mag_regions),
        ToolEntry::edit_project("set_mag_regions", Edits, "Write or clear Component::mag_regions (inline multi-region JSON) on a magnetic domain component (mag_domain_2d, mag_domain_axi, mag_domain_3d). Accepts a JSON array of region objects, {\"regions\": [...]}, a JSON string, or null to clear.",
            crate::mcp_tool_args! {
                req component: comp_ref => "magnetic domain component id or name",
                req regions: any => "JSON array [{\"name\", \"material\", \"features\": [{\"op\": \"Union|Subtract|Intersect\", \"shape\": {...}}], \"sigma\"?, \"j_src\"?, \"pm_dir\"?, \"bh_points\"?, \"use_total_potential\"?}, ...], {\"regions\": [...]}, JSON string, or null to clear",
            }, set_mag_regions),
        ToolEntry::edit_project("ensure_stdcell", Edits, "Ensure a built-in CMOS standard-cell subassembly definition is loaded into the model (cmos_inv, cmos_nand2, cmos_nor2, cmos_tg, cmos_sram6t, cmos_dff, cmos_ha, cmos_fa), and optionally place an instance on the open level.",
            crate::mcp_tool_args! {
                req name: string => "built-in standard cell name: cmos_inv | cmos_nand2 | cmos_nor2 | cmos_tg | cmos_sram6t | cmos_dff | cmos_ha | cmos_fa",
                place: boolean => "also place an instance on the open level (default false)",
                instance_name: string => "instance name when place is true (default: cell name, made unique)",
                params: object => "optional exposed parameter overrides when place is true (e.g. wn, wp, l, tp_lh, tp_hl)",
                x: number => "map x of the placed instance centre",
                y: number => "map y of the placed instance centre",
            }, ensure_stdcell_tool),
        ToolEntry::edit_ctx("import_robot", Files, "Turnkey unified robot importer for MJCF (.xml/.mjcf), URDF (.urdf), and OpenUSD UsdPhysics (.usda) files: replaces the open model with a validated OMP Project, optionally attaching leaf contact wrench sensors (sensor_contact) and an IK (ctl_ik) or placeholder ONNX/MLP (ctl_onnx) controller.",
            crate::mcp_tool_args! {
                req path: string => "path to .xml (MJCF), .urdf (URDF), or .usda (UsdPhysics) robot file on disk",
                controller: string => "optional controller scaffold: none | ik | onnx (default none)",
                add_contact_sensors: boolean => "attach sensor_contact components to leaf colliding bodies (default false)",
                model_name: string => "optional override name for the imported model",
            }, import_robot_tool),
        ToolEntry::read_ctx("plc_inspect_io", ReadOnly, "Inspect configured DI/DO/AI/AO tag bindings, active fault injections, and latest simulated channel values of ctl_plc component(s).",
            crate::mcp_tool_args! {
                component: string => "optional ctl_plc component name (omit to list all PLCs)",
            }, plc_inspect_io_tool),
        ToolEntry::edit_project("plc_set_program", Edits, "Compile and update a ctl_plc component's IEC 61131-3 language (ST, Ladder, SFC, or Modbus-TCP SIL), program source, and optional io_map / faults JSON.",
            crate::mcp_tool_args! {
                req component: string => "target ctl_plc component name",
                lang: string => "language / mode: 'Structured Text (ST)', 'Ladder Logic (LD)', 'Sequential Function Chart (SFC)', or 'Modbus-TCP SIL (127.0.0.1)'",
                program: string => "PLC program text (ST source, Ladder JSON/ASCII, or SFC JSON/text)",
                io_map: string => "optional JSON array of IoBinding entries",
                faults: string => "optional JSON array of timed FaultSpec entries",
            }, plc_set_program_tool),
        ToolEntry::read_project("plc_validate_interlocks", ReadOnly, "Execute a rapid standalone interlock & fault-recovery verification sequence directly against a ctl_plc component without 3D physics.",
            crate::mcp_tool_args! {
                req component: string => "target ctl_plc component name",
                req steps: array(object) => "sequence of {duration_s, inputs, expect, label} steps",
                faults: array(object) => "optional additional FaultSpec overrides for this verification sweep",
            }, plc_validate_interlocks_tool),
        ToolEntry::direct_access(
            "rom_compile",
            Files,
            "Inspect or explicitly compile slow physics subsystems of the open model into fast real-time surrogates / reduced-order models without mutating the source unless 'load_compiled' is true: 2D sliding-band FE electric motors (mag_domain_2d -> el_pmsm + MachineLut), 3D thermal FE solids (fe_solid -> passive SPD rom_thermal), CFD rotors/bodies (cfd_domain -> AeroForceSurrogate + FieldRom / rom_shaft), and optional 1D gas engines (gas_cylinder -> MVEM, opt-in via allow_mvem_gas=true). action='inspect' lists eligible candidates, estimated speedups, and acoustic/fidelity notes. action='compile' bakes the selected domains, computes held-out full-order relative RMS and max errors with passivity checks, optionally writes the compiled model to 'output_path' (.json) and/or loads it into the session ('load_compiled'), and returns a JSON validation report with V&V disclaimer.",
            crate::mcp_tool_args! {
                req action: enum ["inspect", "compile"] => "inspect (list compilable slow subsystems without mutating or running) | compile (bake surrogates/ROMs and return held-out validation error report)",
                output_path: string => "compile: optional file path (.json) to write the compiled real-time project",
                load_compiled: boolean => "compile: replace the open session model with the compiled real-time project (default false; source stays untouched unless true)",
                bake_motor_lut: boolean => "compile: bake 2D sliding-band FE motors into el_pmsm + MachineLut (default true)",
                bake_thermal_rom: boolean => "compile: bake thermal FE solids into passive SPD rom_thermal (default true)",
                bake_cfd_surrogate: boolean => "compile: bake CFD rotors/bodies into AeroForceSurrogate + FieldRom / rom_shaft (default true)",
                allow_mvem_gas: boolean => "compile: opt in to replacing 1D compressible gas engine networks with a Mean-Value Engine Model (default false; setting true removes exhaust wave acoustics)",
                id_points: integer => "compile: d-axis current grid points for motor MachineLut sweep (>= 3, default 7)",
                iq_points: integer => "compile: q-axis current grid points for motor MachineLut sweep (>= 3, default 7)",
                theta_points: integer => "compile: electrical-period angle points for motor MachineLut sweep (>= 3, default 9)",
                rom_rank: integer => "compile: target reduced rank for thermal ROM and CFD FieldRom (>= 2, default 8)",
                max_rel_error: number => "compile: held-out relative error warning threshold (default 0.05 = 5%)",
                verify_passivity: boolean => "compile: verify continuous and discrete passivity of coupled ROMs and reject non-passive systems (default true)",
            },
            rom_compile_tool,
        ),
        ToolEntry::edit_project(
            "manage_scripts",
            Edits,
            "Manage project-level centralized scripts/programs (Project::scripts, referenced from component text params as '@script:<name>'): list, get, set, or remove.",
            crate::mcp_tool_args! {
                req action: enum ["list", "get", "set", "remove"] => "list | get | set | remove",
                name: string => "script asset name (required for get, set, remove)",
                lang: enum ["structured_text", "ladder", "sfc", "json", "expression", "state_machine", "plain_text"] => "language for set: structured_text | ladder | sfc | json | expression | state_machine | plain_text",
                source: string => "script source text (required for set)",
                description: string => "optional description for set",
            },
            manage_scripts_tool,
        ),
        ToolEntry::edit_args(
            "run_scorecard",
            Runs,
            "Run the built-in Open V&V Accuracy Scorecard (19 fast physics benchmarks) and return a JSON summary using 'meets' / 'outside' verdicts with the V&V / PE sign-off disclaimer.",
            crate::mcp_tool_args! {
                domains: array(string) => "optional case-insensitive filter matched against domain, id, or demo_id",
                timeout_s: number => "per-benchmark wall-time bound [s] (default 60)",
            },
            run_scorecard_tool,
        ),
        ToolEntry::edit_args(
            "diff_models",
            Files,
            "Compute a semantic model and optional KPI diff between two model/result files (.json, .ompr, .h5) using crate::diff. Returns text, markdown, or JSON summary.",
            crate::mcp_tool_args! {
                req left: string => "left (baseline) model/result path or target spec",
                req right: string => "right (candidate) model/result path or target spec",
                format: enum ["text", "markdown", "json"] => "output format: text | markdown | json (default text)",
                rel_tol: number => "relative tolerance for KPI comparisons (default 1e-3)",
                abs_tol: number => "absolute tolerance near zero (default 1e-9)",
            },
            diff_models_tool,
        ),
    ]
}

/// Unwraps a JSON-encoded string (up to 2 levels for double-encoded tool arguments)
/// when the parsed value satisfies `pred`.
fn parse_json_str(s: &str, pred: impl Fn(&Json) -> bool) -> Option<Json> {
    let parsed: Json = serde_json::from_str(s.trim()).ok()?;
    if pred(&parsed) {
        return Some(parsed);
    }
    if let Json::String(inner) = parsed {
        let p2: Json = serde_json::from_str(inner.trim()).ok()?;
        if pred(&p2) {
            return Some(p2);
        }
    }
    None
}

/// Models sometimes send object or array tool arguments as JSON-encoded strings
/// (for example `"params": "{\"dx\": 0.02}"` or `"points": "[[0, 0], [10, 10]]"`).
/// Decode those strings according to the tool's JSON schema before validation and dispatch.
fn coerce_args(schema: &Json, v: &mut Json) {
    if let Json::String(s) = v {
        let types: Vec<&str> = match &schema["type"] {
            Json::String(t) => vec![t.as_str()],
            Json::Array(a) => a.iter().filter_map(|t| t.as_str()).collect(),
            _ => vec![],
        };
        if !types.contains(&"string") {
            let want_obj = types.contains(&"object");
            let want_arr = types.contains(&"array");
            if (want_obj || want_arr)
                && let Some(parsed) = parse_json_str(s, |j| (want_obj && j.is_object()) || (want_arr && j.is_array()))
            {
                *v = parsed;
            }
        }
    }
    match v {
        Json::Object(map) => {
            if let Some(props) = schema["properties"].as_object() {
                for (k, val) in map.iter_mut() {
                    if let Some(ps) = props.get(k) {
                        coerce_args(ps, val);
                    }
                }
            }
        }
        Json::Array(arr) => {
            if schema["items"].is_object() {
                for item in arr.iter_mut() {
                    coerce_args(&schema["items"], item);
                }
            }
        }
        _ => {}
    }
}

/// Checks `args` against a tool's schema: object, required keys, no unknown keys, types, enums.
pub fn check_args(def: &ToolDef, args: &Json) -> Result<(), String> {
    let Some(a) = args.as_object() else { return Err(format!("arguments of {} must be an object", def.name)) };
    let props = def.schema["properties"].as_object().cloned().unwrap_or_default();
    for r in def.schema["required"].as_array().into_iter().flatten().filter_map(|r| r.as_str()) {
        let allows_null = props.get(r).is_some_and(|p| {
            p.get("type").is_none()
                || p.get("type").and_then(|t| t.as_str()) == Some("null")
                || p.get("type")
                    .and_then(|t| t.as_array())
                    .is_some_and(|arr| arr.iter().any(|x| x.as_str() == Some("null")))
        });
        match a.get(r) {
            None => return Err(format!("{}: missing required argument '{r}'", def.name)),
            Some(v) if v.is_null() && !allows_null => {
                return Err(format!("{}: missing required argument '{r}'", def.name));
            }
            _ => {}
        }
    }
    for (k, v) in a {
        let Some(p) = props.get(k) else {
            if def.name == "create_geometry" && matches!(k.as_str(), "import_path" | "import_kind") {
                return Err("create_geometry does not read files from disk; use import_geometry instead".into());
            }
            let keys: Vec<&String> = props.keys().collect();
            return Err(format!(
                "{}: unknown argument '{k}'; arguments: {}",
                def.name,
                keys.iter().map(|k| k.as_str()).collect::<Vec<_>>().join(", ")
            ));
        };
        if v.is_null() {
            continue;
        }
        let types: Vec<&str> = match &p["type"] {
            Json::String(s) => vec![s.as_str()],
            Json::Array(a) => a.iter().filter_map(|t| t.as_str()).collect(),
            _ => vec![],
        };
        if types.is_empty() {
            continue;
        }
        let ok = types.iter().any(|t| match *t {
            "string" => v.is_string(),
            // models often send numbers and flags as text
            "number" | "integer" => num_of(v).is_some_and(|x| *t == "number" || x.fract() == 0.0),
            "boolean" => params::bool_of(v).is_some(),
            "array" => v.is_array(),
            "object" => v.is_object(),
            _ => true,
        });
        if !ok {
            return Err(format!(
                "{}: argument '{k}' must be of type {} (got {})",
                def.name,
                types.join(" or "),
                clip(&v.to_string(), 60)
            ));
        }
    }
    Ok(())
}

/// Arguments under their former names are still accepted: they are renamed before the schema check. A new name that
/// is given as well wins. "port" became "interface" in every tool (also inside the items of `links`); `update_case`
/// and `remove_case` took the case as `index` (now `case`, as in `get_results`) and `run_study` filtered with
/// `channels` (now `query`, as in `get_results`).
fn former_names(tool: &str, schema: &Json, mut args: Json) -> Json {
    const RENAMED: [(&str, &str); 4] = [
        ("port_a", "interface_a"),
        ("port_b", "interface_b"),
        ("connect_port", "connect_interface"),
        ("port", "interface"),
    ];
    const LINK_RENAMED: [(&str, &str); 6] = [
        ("port_a", "interface_a"),
        ("port_b", "interface_b"),
        ("connect_port", "connect_interface"),
        ("port", "interface"),
        ("pts", "points"),
        ("bend_points", "points"),
    ];
    // (tool, former name, name)
    const TOOL_RENAMED: [(&str, &str, &str); 21] = [
        ("update_case", "index", "case"),
        ("remove_case", "index", "case"),
        ("run_study", "channels", "query"),
        ("import_geometry", "import_path", "path"),
        ("get_geometry", "asset_id", "asset"),
        ("inspect_geometry_topology", "asset_id", "asset"),
        ("cad_export", "asset_id", "asset"),
        ("import_geometry", "asset_id", "asset"),
        ("delete_geometry", "asset_id", "asset"),
        ("rename_geometry", "asset_id", "asset"),
        ("duplicate_geometry", "asset_id", "asset"),
        ("add_geometry_feature", "asset_id", "asset"),
        ("define_geometry_interface", "asset_id", "asset"),
        ("mesh_geometry", "asset_id", "asset"),
        ("bind_component_geometry", "asset_id", "asset"),
        ("bind_component_geometry", "geometry", "asset"),
        ("connect", "pts", "points"),
        ("connect", "bend_points", "points"),
        ("set_connection_points", "pts", "points"),
        ("set_connection_points", "bend_points", "points"),
        ("synthesize_from_spec", "certify", "attest"),
    ];
    fn rename(o: &mut serde_json::Map<String, Json>, pairs: &[(&str, &str)]) {
        for (old, new) in pairs {
            if let Some(v) = o.remove(*old)
                && !o.contains_key(*new)
            {
                o.insert(new.to_string(), v);
            }
        }
    }
    let schema_props = schema.get("properties").and_then(|p| p.as_object());
    let canon = canonical_tool_name(tool);
    let own: Vec<(&str, &str)> =
        TOOL_RENAMED.iter().filter(|(t, _, _)| *t == canon).map(|(_, old, new)| (*old, *new)).collect();
    if let Some(o) = args.as_object_mut() {
        let generic: Vec<(&str, &str)> = RENAMED
            .iter()
            .copied()
            .filter(|(old, _)| !schema_props.is_some_and(|props| props.contains_key(*old)))
            .collect();
        rename(o, &generic);
        rename(o, &own);
        for l in o.get_mut("links").and_then(|l| l.as_array_mut()).into_iter().flatten() {
            if let Some(lo) = l.as_object_mut() {
                rename(lo, &LINK_RENAMED);
            }
        }
    }
    args
}

/// Runs a tool and returns its text result, or the error text. Model edits go through `acc`.
pub fn call_tool(acc: &dyn Access, name: &str, args: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let raw_name = name;
    let name = canonical_tool_name(raw_name);
    let table = tool_table();
    let idx = *table.by_name.get(name).ok_or_else(|| {
        format!(
            "unknown tool '{raw_name}'; tools: {}",
            table.defs.iter().map(|d| d.name).collect::<Vec<_>>().join(", ")
        )
    })?;
    let def = &table.defs[idx];
    let disp = &table.dispatch[idx];
    let mut args = if args.is_null() { json!({}) } else { args.clone() };
    if let Json::String(s) = &args
        && let Some(obj) = parse_json_str(s, |v| v.is_object())
    {
        args = obj;
    }
    let mut args = former_names(name, &def.schema, args);
    coerce_args(&def.schema, &mut args);
    let args = former_names(name, &def.schema, args);
    check_args(def, &args)?;
    let started = std::time::Instant::now();
    let out = disp.handler.invoke(acc, name, &args, def.effect, cancel);
    let elapsed_ms = started.elapsed().as_millis() as u64;
    let clipped = out.map(|s| clip(&s, MAX_OUT)).map_err(|e| clip(&e, 3000));
    if !name.starts_with("trace_")
        && let Some(tid) = super::trace::active_trace_id()
    {
        let is_run_tool = disp.trace_run;
        let want_snap =
            is_run_tool || disp.trace_snapshot || matches!(def.effect, Effect::Edits | Effect::Replaces | Effect::Runs);
        let (post_snap, run_info) = if want_snap {
            if is_run_tool {
                if let Some((snap, case_count)) = super::trace::capture_snapshot_and_cases(acc) {
                    let (status, summary_text) = match &clipped {
                        Ok(t) => {
                            let failed = t.contains(": FAILED") || t.contains("FAILED in ");
                            let st = if failed { "failed" } else { "ok" };
                            let brief: String = t
                                .lines()
                                .map(str::trim)
                                .filter(|l| !l.is_empty())
                                .take(3)
                                .collect::<Vec<_>>()
                                .join(" | ");
                            (st.to_string(), clip(&brief, 240))
                        }
                        Err(e) => ("failed".to_string(), clip(e, 240)),
                    };
                    let ts = crate::attest::utc_string(
                        std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_secs())
                            .unwrap_or(0),
                    );
                    let run = super::trace::RunLink {
                        timestamp: ts,
                        tool_name: name.to_string(),
                        study_kind: snap.study_kind.clone(),
                        model_name: snap.model_name.clone(),
                        model_sha256: snap.sha256.clone(),
                        case_count,
                        status,
                        duration_ms: elapsed_ms,
                        summary: summary_text,
                    };
                    (Some(snap), Some(run))
                } else {
                    (None, None)
                }
            } else {
                (super::trace::capture_snapshot(acc), None)
            }
        } else {
            (None, None)
        };
        super::trace::record_tool_call_on(&tid, name, &args, &clipped, elapsed_ms, post_snap.as_ref(), run_info);
    }
    clipped
}

// ---------------------------------------------------------------------------------------------
// argument helpers
// ---------------------------------------------------------------------------------------------

pub(super) fn arg<'a>(a: &'a Json, k: &str) -> Option<&'a Json> {
    a.get(k).filter(|v| !v.is_null())
}
pub(super) fn s_arg<'a>(a: &'a Json, k: &str) -> Option<&'a str> {
    arg(a, k).and_then(|v| v.as_str())
}
pub(super) fn f_arg(a: &Json, k: &str) -> Result<Option<f64>, String> {
    match arg(a, k) {
        None => Ok(None),
        Some(v) => num_of(v).map(Some).ok_or_else(|| format!("'{k}' must be a number")),
    }
}
fn pos_arg(a: &Json, k: &str) -> Result<Option<f64>, String> {
    match f_arg(a, k)? {
        Some(x) if x <= 0.0 => Err(format!("'{k}' must be positive")),
        o => Ok(o),
    }
}
/// A time step / interval argument: finite and at least `min_dt` (`1e-15 s` for pure
/// electrical/thermal/magnetic models, `1e-8 s` when Chrono mechanics are present).
fn step_arg(a: &Json, k: &str, min_dt: f64) -> Result<Option<f64>, String> {
    match f_arg(a, k)? {
        Some(x) if x < 0.0 => Err(format!("'{k}' must not be negative")),
        Some(x) if !x.is_finite() || x < min_dt => {
            let hint = if min_dt > crate::model::MIN_CIRCUIT_STEP {
                " (pure electrical, thermal, or magnetic models without Chrono mechanics allow down to 1e-15 s; add those components before lowering dt)"
            } else {
                ""
            };
            Err(format!("'{k}' must be at least {} s{hint}", fmt_num(min_dt)))
        }
        o => Ok(o),
    }
}
pub(super) fn b_arg(a: &Json, k: &str) -> Result<Option<bool>, String> {
    match arg(a, k) {
        None => Ok(None),
        Some(v) => params::bool_of(v).map(Some).ok_or_else(|| format!("'{k}' must be true or false")),
    }
}
pub(super) fn u_arg(a: &Json, k: &str) -> Result<Option<usize>, String> {
    match f_arg(a, k)? {
        None => Ok(None),
        Some(x) if x >= 0.0 && x.fract() == 0.0 => Ok(Some(x as usize)),
        Some(_) => Err(format!("'{k}' must be a non-negative integer")),
    }
}

pub(super) fn norm(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect()
}

/// The component a name / id refers to.
pub(super) fn find(p: &Project, v: &Json) -> Result<u32, String> {
    let miss = |what: String| {
        let names: Vec<String> = p.components.iter().take(14).map(|c| format!("{} (#{})", c.name, c.id)).collect();
        format!(
            "no component {what}; components: {}{}",
            if names.is_empty() { "(none)".into() } else { names.join(", ") },
            if p.components.len() > 14 { ", …" } else { "" }
        )
    };
    match v {
        Json::Number(n) => {
            let id = n.as_u64().unwrap_or(u64::MAX);
            p.components.iter().find(|c| c.id as u64 == id).map(|c| c.id).ok_or_else(|| miss(format!("#{id}")))
        }
        Json::String(s) => {
            let t = s.trim();
            if let Some(c) = p.components.iter().find(|c| c.name == t) {
                return Ok(c.id);
            }
            if let Some(c) = p.components.iter().find(|c| c.name.to_lowercase() == t.to_lowercase()) {
                return Ok(c.id);
            }
            if let Ok(id) = t.trim_start_matches('#').parse::<u32>()
                && let Some(c) = p.comp(id)
            {
                return Ok(c.id);
            }
            let n = norm(t);
            let hits: Vec<&Component> = p.components.iter().filter(|c| norm(&c.name) == n).collect();
            if hits.len() == 1 {
                return Ok(hits[0].id);
            }
            Err(miss(format!("'{t}'")))
        }
        _ => Err("a component is given by its id or name".into()),
    }
}

pub(super) fn find_arg(p: &Project, a: &Json, k: &str) -> Result<u32, String> {
    find(p, arg(a, k).ok_or_else(|| format!("missing '{k}'"))?)
}

pub(super) fn name_of(p: &Project, id: u32) -> String {
    p.comp(id).map(|c| c.name.clone()).unwrap_or_else(|| format!("#{id}"))
}

fn dom(d: library::Domain) -> &'static str {
    match d {
        library::Domain::Mech => "3D",
        library::Domain::Shaft => "shaft",
        library::Domain::Vehicle => "vehicle",
        library::Domain::Acoustic => "acoustic",
        library::Domain::Duct => "duct",
        #[allow(unreachable_patterns)]
        other => other.name(),
    }
}

pub(super) fn interfaces_str(interfaces: &[library::InterfaceDef]) -> String {
    interfaces
        .iter()
        .map(|x| format!("{} ({}, {})", x.name, dom(x.domain), if x.owner { "owner" } else { "connector" }))
        .collect::<Vec<_>>()
        .join("; ")
}

fn interface_of(p: &Project, id: u32, want: &str) -> Result<String, String> {
    let interfaces = p.interfaces(id);
    if let Some(x) = interfaces.iter().find(|x| x.name == want) {
        return Ok(x.name.clone());
    }
    let n = norm(want);
    let hits: Vec<_> = interfaces.iter().filter(|x| norm(&x.name) == n).collect();
    if hits.len() == 1 {
        return Ok(hits[0].name.clone());
    }
    Err(format!("{} has no interface '{want}'; interfaces: {}", name_of(p, id), interfaces_str(&interfaces)))
}

fn def_of(p: &Project, id: u32) -> Result<&'static CompDef, String> {
    let c = p.comp(id).ok_or("no such component")?;
    library::def(&c.kind).ok_or_else(|| format!("{}: kind '{}' is not in the library", c.name, c.kind))
}

/// Spellings that name the same quantity under different attribute keys of different kinds (the
/// library keeps both keys for compatibility): the first group member the kind has is used.
const KEY_ALIASES: &[&[&str]] = &[
    &["rho", "density", "mass_density"],
    &["pos", "position", "center", "centre", "origin", "location"],
    &["d", "diameter"],
    &["E", "youngs_modulus", "elastic_modulus"],
    &["nu", "poisson", "poisson_ratio"],
    &["k", "stiffness"],
];

fn alias_param<'a>(def: &'a CompDef, key: &str) -> Option<&'a ParamDef> {
    let low = key.to_lowercase();
    let group = KEY_ALIASES.iter().find(|g| g.iter().any(|a| a.to_lowercase() == low))?;
    group.iter().find_map(|a| def.param(a))
}

fn lookup_param<'a>(def: &'a CompDef, key: &str) -> Result<&'a ParamDef, String> {
    let n = norm(key);
    def.param(key)
        .or_else(|| def.params.iter().find(|p| p.key.to_lowercase() == key.to_lowercase()))
        .or_else(|| def.params.iter().find(|p| norm(p.label) == n))
        .or_else(|| alias_param(def, key))
        .ok_or_else(|| {
            let mut near: Vec<&str> = def
                .params
                .iter()
                .filter(|p| norm(p.key).contains(&n) || norm(p.label).contains(&n) || n.contains(&norm(p.key)))
                .map(|p| p.key)
                .collect();
            near.truncate(6);
            let all: Vec<&str> = def.params.iter().map(|p| p.key).collect();
            format!(
                "'{}' has no attribute '{key}'{}; attributes: {}",
                def.kind,
                if near.is_empty() { String::new() } else { format!(" (did you mean {}?)", near.join(", ")) },
                all.join(", ")
            )
        })
}

// ---------------------------------------------------------------------------------------------
// core tool entry wrappers
// ---------------------------------------------------------------------------------------------

fn model_summary_tool(c: &Ctx<'_>, _a: &Json) -> Result<String, String> {
    Ok(model_summary(c))
}

fn remove_component_tool(c: &mut Ctx<'_>, a: &Json) -> Result<String, String> {
    let id = find_arg(c.project, a, "component")?;
    let n = name_of(c.project, id);
    c.project.remove(id);
    Ok(format!("removed {n}"))
}

fn rename_component_tool(c: &mut Ctx<'_>, a: &Json) -> Result<String, String> {
    let id = find_arg(c.project, a, "component")?;
    let new = s_arg(a, "name").unwrap_or("").trim().to_string();
    if new.is_empty() {
        return Err("'name' is empty".into());
    }
    if c.project.components.iter().any(|x| x.name == new && x.id != id) {
        return Err(format!("a component named '{new}' exists already"));
    }
    let old = name_of(c.project, id);
    c.project.rename(id, &new);
    Ok(format!("renamed {old} -> {new}"))
}

fn set_params_tool(c: &mut Ctx<'_>, a: &Json) -> Result<String, String> {
    let id = find_arg(c.project, a, "component")?;
    let m = arg(a, "params").and_then(|p| p.as_object()).ok_or("'params' must be an object {key: value}")?;
    set_params(c.project, id, m)
}

fn set_param_tool(c: &mut Ctx<'_>, a: &Json) -> Result<String, String> {
    let id = find_arg(c.project, a, "component")?;
    let mut m = Map::new();
    m.insert(s_arg(a, "key").ok_or("missing 'key'")?.to_string(), arg(a, "value").cloned().ok_or("missing 'value'")?);
    set_params(c.project, id, &m)
}

fn set_model_info_tool(c: &mut Ctx<'_>, a: &Json) -> Result<String, String> {
    if let Some(n) = s_arg(a, "name") {
        c.project.name = n.to_string();
    }
    if let Some(d) = s_arg(a, "description") {
        c.project.description = d.to_string();
    }
    Ok(format!("model '{}'", c.project.name))
}

fn remove_case_param_tool(c: &mut Ctx<'_>, a: &Json) -> Result<String, String> {
    let n = s_arg(a, "name").unwrap_or("");
    let len = c.project.cases.params.len() + c.project.cases.choice_params.len();
    c.project.cases.params.retain(|p| p.name != n);
    c.project.cases.choice_params.retain(|p| p.name != n);
    if c.project.cases.params.len() + c.project.cases.choice_params.len() == len {
        Err(format!("no case parameter '{n}'"))
    } else {
        Ok(format!("removed case parameter {n}"))
    }
}

fn update_case_tool(c: &mut Ctx<'_>, a: &Json) -> Result<String, String> {
    let i = u_arg(a, "case")?.unwrap_or(0);
    let n = c.project.cases.cases.len();
    let cs =
        c.project.cases.cases.get_mut(i).ok_or_else(|| format!("no case {i} (cases 0..{})", n.saturating_sub(1)))?;
    if let Some(nm) = s_arg(a, "name") {
        cs.name = nm.to_string();
    }
    if let Some(ac) = b_arg(a, "active")? {
        cs.active = ac;
    }
    Ok(format!("case [{i}] '{}' {}", cs.name, if cs.active { "active" } else { "inactive" }))
}

fn add_case_tool(c: &mut Ctx<'_>, a: &Json) -> Result<String, String> {
    c.project.cases.add_case();
    let i = c.project.cases.cases.len() - 1;
    if let Some(nm) = s_arg(a, "name") {
        c.project.cases.cases[i].name = nm.to_string();
    }
    Ok(format!("added case [{i}] '{}'", c.project.cases.cases[i].name))
}

fn remove_case_tool(c: &mut Ctx<'_>, a: &Json) -> Result<String, String> {
    let i = u_arg(a, "case")?.unwrap_or(0);
    if c.project.cases.cases.len() <= 1 {
        return Err("the last case cannot be removed".into());
    }
    if i >= c.project.cases.cases.len() {
        return Err(format!("no case {i} (cases 0..{})", c.project.cases.cases.len() - 1));
    }
    c.project.cases.remove_case(i);
    Ok(format!("removed case {i}; {} case(s) left", c.project.cases.cases.len()))
}

fn arrange_layout_entry(p: &mut Project, _a: &Json) -> Result<String, String> {
    arrange_layout_tool(p)
}

fn validate_model_tool(p: &Project, _a: &Json) -> Result<String, String> {
    Ok(validate_text(p))
}

fn vortex_cores_tool(c: &Ctx<'_>, a: &Json) -> Result<String, String> {
    if s_arg(a, "source") == Some("cfd") {
        let case = u_arg(a, "case")?;
        c.results
            .iter()
            .find(|r| case.is_none_or(|i| r.case == i))
            .ok_or_else(|| "no results yet; run_study first".to_string())
            .and_then(|r| crate::post3d::tools::cfd_vortex_cores(r, a))
    } else {
        crate::post3d::tools::vortex_cores(a)
    }
}

fn new_model_tool(c: &mut Ctx<'_>, a: &Json) -> Result<String, String> {
    *c.project = Project::default();
    if let Some(n) = s_arg(a, "name") {
        c.project.name = n.to_string();
    }
    *c.path = None;
    c.results.clear();
    *c.opt_result = None;
    *c.mc_result = None;
    c.surrogates.clear();
    c.design_log.clear();
    c.results_changed = true;
    c.opt_mc_changed = true;
    c.replaced = true;
    Ok(format!("new empty model '{}'", c.project.name))
}

fn import_robot_tool(c: &mut Ctx<'_>, a: &Json) -> Result<String, String> {
    let path = s_arg(a, "path").ok_or_else(|| "missing required 'path'".to_string())?;
    let controller = match s_arg(a, "controller") {
        Some(s) => crate::robotics::RobotControllerKind::parse(s)?,
        None => crate::robotics::RobotControllerKind::None,
    };
    let opts = crate::robotics::RobotImportOptions {
        controller,
        add_contact_sensors: b_arg(a, "add_contact_sensors")?.unwrap_or(false),
        model_name: s_arg(a, "model_name").map(str::to_string),
    };
    let (proj, rep) = crate::robotics::import_robot_from_path(std::path::Path::new(path), &opts)?;
    *c.project = proj;
    *c.path = None;
    c.results.clear();
    *c.opt_result = None;
    *c.mc_result = None;
    c.surrogates.clear();
    c.design_log.clear();
    c.results_changed = true;
    c.opt_mc_changed = true;
    c.replaced = true;
    Ok(serde_json::to_string_pretty(&rep).unwrap_or_default())
}

fn plc_inspect_io_tool(c: &Ctx<'_>, a: &Json) -> Result<String, String> {
    let name = s_arg(a, "component").map(str::trim).filter(|s| !s.is_empty());
    let j = crate::plc::mcp_inspect_io(c.project, c.results, name)?;
    Ok(serde_json::to_string_pretty(&j).unwrap_or_default())
}

fn plc_set_program_tool(p: &mut Project, a: &Json) -> Result<String, String> {
    let comp = s_arg(a, "component").ok_or("missing 'component'")?;
    let j = crate::plc::mcp_set_program(
        p,
        comp,
        s_arg(a, "lang"),
        s_arg(a, "program"),
        s_arg(a, "io_map"),
        s_arg(a, "faults"),
    )?;
    Ok(serde_json::to_string_pretty(&j).unwrap_or_default())
}

fn plc_validate_interlocks_tool(p: &Project, a: &Json) -> Result<String, String> {
    let comp = s_arg(a, "component").ok_or("missing 'component'")?;
    let steps = arg(a, "steps").ok_or("missing 'steps'")?;
    let j = crate::plc::mcp_validate_interlocks(p, comp, steps, arg(a, "faults"))?;
    Ok(serde_json::to_string_pretty(&j).unwrap_or_default())
}

// ---------------------------------------------------------------------------------------------
// library
// ---------------------------------------------------------------------------------------------

fn list_components(a: &Json) -> Result<String, String> {
    let q = s_arg(a, "query").unwrap_or("").to_lowercase();
    let dim = s_arg(a, "dim").map(|d| d.to_uppercase());
    let cat = s_arg(a, "category").map(|c| c.to_lowercase());
    let phys = match s_arg(a, "physics") {
        Some(p) => {
            Some(library::Physics::parse(p).ok_or_else(|| format!("physics must be one of: {}", physics_words()))?)
        }
        None => None,
    };
    let limit = u_arg(a, "limit")?.unwrap_or(40).max(1);
    if let Some(d) = &dim
        && !Dim::ALL.iter().any(|x| x.short() == d.as_str())
    {
        return Err("dim must be 0D, 1D, 2D or 3D".into());
    }
    let words: Vec<&str> = q.split_whitespace().collect();
    let hit = |d: &&CompDef| {
        if let Some(x) = &dim
            && !Dim::ALL.iter().any(|dd| dd.short() == x.as_str() && d.in_dim(*dd))
        {
            return false;
        }
        if let Some(cn) = &cat
            && !d.cat.name().to_lowercase().contains(cn.as_str())
        {
            return false;
        }
        if let Some(ph) = phys
            && !d.physics().contains(&ph)
        {
            return false;
        }
        let hay = format!(
            "{} {} {} {} {} {}",
            d.kind,
            d.name,
            d.description,
            d.physics_lib(),
            d.physics_object(),
            d.cat.name()
        )
        .to_lowercase();
        words.iter().all(|w| hay.contains(w))
    };
    let lib = library::library();
    let mut s = String::new();
    if q.is_empty() && dim.is_none() && cat.is_none() && phys.is_none() {
        s += &format!(
            "{} component kinds (describe_component for interfaces and attributes; list_components with a query for descriptions)\n",
            lib.len()
        );
        for dm in Dim::ALL {
            for ct in library::Cat::ALL {
                let kinds: Vec<&str> = lib.iter().filter(|d| d.dim == dm && d.cat == ct).map(|d| d.kind).collect();
                if !kinds.is_empty() {
                    s += &format!("{} {}: {}\n", dm.short(), ct.name(), kinds.join(", "));
                }
            }
        }
        return Ok(s);
    }
    let hits: Vec<&CompDef> = lib.iter().filter(hit).collect();
    s += &format!(
        "{} match(es){}\n",
        hits.len(),
        if hits.len() > limit { format!(", first {limit}") } else { String::new() }
    );
    for d in hits.iter().take(limit) {
        s += &format!(
            "{} | {} | {} {} | {}\n",
            d.kind,
            d.name,
            d.dim.short(),
            d.cat.name(),
            clip(d.description.lines().next().unwrap_or(""), 110)
        );
    }
    Ok(s)
}

fn kind_or_suggest(kind: &str) -> Result<&'static CompDef, String> {
    if let Some(d) = library::def(kind) {
        return Ok(d);
    }
    let n = norm(kind);
    if let Some(d) = library::library().iter().find(|d| norm(d.kind) == n || norm(d.name) == n) {
        return Ok(d);
    }
    let near: Vec<&str> = library::library()
        .iter()
        .filter(|d| norm(d.kind).contains(&n) || norm(d.name).contains(&n) || n.contains(&norm(d.kind)))
        .map(|d| d.kind)
        .take(8)
        .collect();
    Err(format!(
        "unknown component kind '{kind}'{}; use list_components to search",
        if near.is_empty() { String::new() } else { format!(" (did you mean {}?)", near.join(", ")) }
    ))
}

/// Words that select a library category in `list_components` (first word of each category name).
fn category_words() -> String {
    library::Cat::ALL
        .iter()
        .map(|c| c.name().split(|ch: char| !ch.is_alphanumeric()).next().unwrap_or("").to_lowercase())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Words that select a physics type in `list_components` / `list_examples`.
fn physics_words() -> String {
    library::Physics::ALL
        .iter()
        .map(|p| p.name().split(|ch: char| !ch.is_alphanumeric()).next().unwrap_or("").to_lowercase())
        .collect::<Vec<_>>()
        .join(", ")
}

/// "Couples …" line of a kind with interfaces in two or more domains: where it bridges physics.
fn couples_line(d: &CompDef) -> Option<String> {
    let mut groups: Vec<(library::Domain, Vec<&str>)> = vec![];
    for p in &d.interfaces {
        match groups.iter_mut().find(|g| g.0 == p.domain) {
            Some(g) => g.1.push(p.name.as_str()),
            None => groups.push((p.domain, vec![p.name.as_str()])),
        }
    }
    if groups.len() < 2 {
        return None;
    }
    let parts: Vec<String> = groups.iter().map(|(dm, ps)| format!("{} ({})", dm.name(), ps.join(", "))).collect();
    Some(format!(
        "couples: {}; each interface connects only to interfaces of its own domain, so this component is the bridge between them",
        parts.join(" | ")
    ))
}

fn describe_component(a: &Json) -> Result<String, String> {
    let d = kind_or_suggest(s_arg(a, "kind").unwrap_or(""))?;
    let mut s = format!(
        "{} — {} ({} {}; {})\n{}\n",
        d.kind,
        d.name,
        d.dim.short(),
        d.cat.name(),
        d.physics_ref(),
        d.description
    );
    s += &format!("interfaces: {}\n", interfaces_str(&d.interfaces));
    if let Some(c) = couples_line(d) {
        s += &format!("{c}\n");
    }
    if d.is_family("fe") {
        s += "(finite element parts also get one owner interface per geometry interface on their bound GeometryAsset; use get_geometry / create_geometry / import_geometry / add_geometry_feature / define_geometry_interface / mesh_geometry / bind_component_geometry)\n";
    } else if is_mag_domain(d.kind) {
        s += "(bind a multi-region GeometryAsset via bind_component_geometry or author inline regions via set_mag_regions / get_mag_regions / 'mag_regions')\n";
    } else if matches!(d.kind, "cfd_liquid" | "cfd_particles") {
        s +=
            "(supports optional 2D/3D GeometryAsset binding via bind_component_geometry when using 'Geometry asset')\n";
    } else if crate::geom::convert::default_asset_for(d.kind).is_some() {
        s += "(places a default GeometryAsset bound to the component; customize with get_geometry / add_geometry_feature / define_geometry_interface / bind_component_geometry)\n";
        if d.kind == "cfd_domain" {
            s += "(free_surface = true adds 'liquid mass' [kg], 'liquid volume' [m³], 'interface cells' [-], and extra field 'fill fraction φ'; supports static/moving rigid cfd_body, wave-maker cfd_inlet, contact_angle, and porous cfd_body; incompatible with thermal, passive_t, species, reactions, gas-jet cfd_inlet, cfd_rotor, fsi_iter > 1, detailed IBM / FE parts, and two-way coupled cfd_particles)\n";
        }
    }
    match super::channels::channels_of(d.kind) {
        Some(ch) => {
            s += &format!(
                "result channels (default attributes; each is reported as 'component name | channel'): {}\n",
                ch.iter()
                    .map(|(n, u)| if u.is_empty() || u == "-" { n.clone() } else { format!("{n} [{u}]") })
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
        None => s += &format!("result channels: {}\n", super::channels::note(d.kind)),
    }
    s += "attributes (key: type, default; * = shown only under a condition):\n";
    for p in &d.params {
        let cond = if p.show.is_some() { "*" } else { "" };
        let help = crate::docs::param_help(d.kind, p.key).replace("\n\n", " ").replace('\n', " ");
        s += &format!(
            "  {}{}: {}, default {}{}\n",
            p.key,
            cond,
            kind_str(&p.kind),
            show(&p.default),
            if help.is_empty() { String::new() } else { format!(" — {}", clip(&help, 350)) }
        );
    }
    // The attribute help names the GUI action "import a CSV file"; say what the same step is over MCP.
    let csv_funcs: Vec<&str> = d
        .params
        .iter()
        .filter(|p| matches!(p.kind, crate::library::ParamKind::Func(..)))
        .filter(|p| {
            d.description.contains("CSV") || crate::docs::param_help(d.kind, p.key).contains("CSV")
        })
        .map(|p| p.key)
        .collect();
    if !csv_funcs.is_empty() {
        s += &format!(
            "CSV import for function attributes ({}): the app's import button is not available here; call manage_tables with action 'import_csv' (name, csv text or path, csv_mode '1d', x_col, y_col), then manage_tables with action 'link_param' (component, param = the attribute key, name = the table), or give the history inline as [[x, y], ...] pairs.\n",
            csv_funcs.join(", ")
        );
    }
    Ok(s)
}

// ---------------------------------------------------------------------------------------------
// model
// ---------------------------------------------------------------------------------------------

fn conn_str(p: &Project, c: &Connection) -> String {
    format!("{}.{} — {}.{}", name_of(p, c.a.comp), c.a.interface, name_of(p, c.b.comp), c.b.interface)
}

fn study_str(s: &Study) -> String {
    let mut t = format!("study: {}", s.kind.name());
    match s.kind {
        StudyKind::Transient => {
            t += &format!(
                ", t_end={} s, dt={} s, out_dt={} s, {}",
                fmt_num(s.t_end),
                fmt_num(s.dt),
                fmt_num(s.out_dt),
                s.integrator.name()
            );
            if !s.substeps.is_default() {
                let mut parts: Vec<String> = Vec::new();
                if s.substeps.mode != crate::model::SteppingMode::Fixed {
                    parts.push(format!("mode={}", s.substeps.mode.name()));
                    parts.push(format!("accuracy={}", s.substeps.accuracy.name()));
                }
                for (flag, name) in [
                    (s.substeps.adaptive_mech, "adaptive_mech"),
                    (s.substeps.adaptive_thermal, "adaptive_thermal"),
                    (s.substeps.async_cfd, "async_cfd"),
                    (s.substeps.power_bond_monitor, "power_bond_monitor"),
                ] {
                    if flag {
                        parts.push(name.to_string());
                    }
                }
                for (k, v) in [
                    ("mech_dt", s.substeps.mech_dt),
                    ("cfd_dt", s.substeps.cfd_dt),
                    ("thermal_dt", s.substeps.thermal_dt),
                    ("gas_dt", s.substeps.gas_dt),
                    ("hyd_dt", s.substeps.hyd_dt),
                    ("refrig_dt", s.substeps.refrig_dt),
                    ("mag_dt", s.substeps.mag_dt),
                    ("control_dt", s.substeps.control_dt),
                    ("sph_dt", s.substeps.sph_dt),
                    ("mpm_dt", s.substeps.mpm_dt),
                ] {
                    if v > 0.0 {
                        parts.push(format!("{k}={} s", fmt_num(v)));
                    }
                }
                if !parts.is_empty() {
                    t += &format!("; multi-rate: {}", parts.join(", "));
                }
            }
        }
        StudyKind::Static if s.static_continuation == crate::model::StaticContinuation::ArcLength => {
            t += &format!(
                ", arc-length continuation to load factor {} (first increment {}, at most {} steps)",
                fmt_num(s.arc_lambda_end),
                fmt_num(s.arc_dlambda),
                s.arc_steps
            )
        }
        StudyKind::Static => t += &format!(", {}", if s.static_nonlinear { "nonlinear" } else { "linear" }),
        StudyKind::Buckling => t += &format!(", {} load factors", s.n_modes),
        StudyKind::Modal => {
            t += &format!(
                ", {} modes{}{}",
                s.n_modes,
                if s.damped_modal { ", damped" } else { "" },
                if s.modal_preload { ", with static pre-load" } else { "" }
            )
        }
        StudyKind::Frequency => {
            t += &format!(
                ", {}–{} Hz, {} points{}, loss factor {}",
                fmt_num(s.f_min),
                fmt_num(s.f_max),
                s.n_freq,
                if s.freq_log { " (log)" } else { "" },
                fmt_num(s.loss_factor)
            )
        }
        StudyKind::RandomVibration => {
            let unit = match s.psd_unit {
                crate::model::PsdInputUnit::G2PerHz => "g²/Hz",
                crate::model::PsdInputUnit::AccelSi2PerHz => "(m/s²)²/Hz",
            };
            t += &format!(
                ", {} modes, {}–{} Hz ({} pts), ζ={}, axis=[{}, {}, {}], {} PSD breakpoints ({unit})",
                s.n_modes,
                fmt_num(s.psd_f_min),
                fmt_num(s.psd_f_max),
                s.psd_n_freqs,
                fmt_num(s.psd_damping),
                fmt_num(s.psd_axis[0]),
                fmt_num(s.psd_axis[1]),
                fmt_num(s.psd_axis[2]),
                s.psd_points.len(),
            )
        }
        StudyKind::DcSweep => {
            let ds = &s.dc_sweep;
            t += &format!(
                ", sweep {}.{} = {}..{} ({} pts{})",
                if ds.primary_comp.is_empty() { "<unset>" } else { ds.primary_comp.as_str() },
                ds.primary_attr,
                fmt_num(ds.start),
                fmt_num(ds.stop),
                ds.steps,
                if ds.log { ", log" } else { "" }
            );
            if ds.secondary_enabled {
                t += &format!(
                    "; family {}.{} = [{}]",
                    if ds.secondary_comp.is_empty() { "<unset>" } else { ds.secondary_comp.as_str() },
                    ds.secondary_attr,
                    ds.secondary_values.iter().map(|v| fmt_num(*v)).collect::<Vec<_>>().join(", ")
                );
            }
        }
    }
    t += &format!(
        "; solver {}; gravity ({}, {}, {})",
        s.linear_solver().name().split(' ').next().unwrap_or(""),
        fmt_num(s.gravity[0]),
        fmt_num(s.gravity[1]),
        fmt_num(s.gravity[2])
    );
    t
}

fn model_summary(c: &Ctx) -> String {
    let p = &*c.project;
    let issues = crate::subassembly::validate(p);
    let ne = issues.iter().filter(|i| i.error).count();
    let mut s = format!(
        "model '{}'{}: {} components, {} connections",
        p.name,
        if p.description.is_empty() { String::new() } else { format!(" ({})", clip(&p.description, 120)) },
        p.components.len(),
        p.connections.len()
    );
    if let Some(f) = c.path.as_ref() {
        s += &format!("; file {}", f.display());
    }
    if !p.nav.is_empty() {
        s += &format!(
            "\nopen level: inside the subassembly {} (the components and connections listed are those inside; exit_subassembly goes back)",
            crate::subassembly::breadcrumb(p).join(" > ")
        );
    }
    if !p.subs.is_empty() {
        s += &format!(
            "\nsubassemblies: {} (list_subassemblies for ports and parameters)",
            p.subs.iter().map(|d| d.name.as_str()).collect::<Vec<_>>().join(", ")
        );
    }
    s += &format!("\n{}\n", study_str(&p.study));
    s += &format!(
        "cases: {}\n",
        p.cases
            .cases
            .iter()
            .enumerate()
            .map(|(i, c)| format!("[{i}] {}{}", c.name, if c.active { "" } else { " (inactive)" }))
            .collect::<Vec<_>>()
            .join(", ")
    );
    for cp in &p.cases.params {
        s += &format!(
            "  case param {}{}: {}\n",
            cp.name,
            if cp.unit.is_empty() { String::new() } else { format!(" [{}]", cp.unit) },
            cp.values.iter().map(|v| fmt_num(*v)).collect::<Vec<_>>().join(", ")
        );
    }
    for cp in &p.cases.choice_params {
        s += &format!(
            "  case choice param {}: {}\n",
            cp.name,
            cp.values.iter().map(|v| format!("\"{v}\"")).collect::<Vec<_>>().join(", ")
        );
    }
    let folded = summary::folded_default_assets(p);
    s += "components (id name [kind] changed attributes):\n";
    for comp in p.components.iter().take(150) {
        let def = library::def(&comp.kind);
        let mut ch: Vec<String> = comp
            .params
            .iter()
            .filter(|(k, v)| def.and_then(|d| d.param(k)).is_none_or(|pd| &&pd.default != v))
            .map(|(k, v)| format!("{k}={}", clip(&show(v), 40)))
            .collect();
        let more = ch.len().saturating_sub(10);
        ch.truncate(10);
        let geom_tag = match &comp.geom {
            Some(gr) if folded.contains(&gr.asset_id) => format!(" geom=#{} (default)", gr.asset_id),
            Some(gr) => {
                let mut g = format!(" geom=#{}", gr.asset_id);
                if let Some(r) = &gr.region {
                    g += &format!(":{r}");
                }
                if let Some(pr) = &gr.profile {
                    g += &format!("[{pr}]");
                }
                g
            }
            None => String::new(),
        };
        let mag_tag = if let Some(raw) = comp.mag_regions.as_deref().filter(|s| !s.trim().is_empty()) {
            match serde_json::from_str::<Vec<crate::mag::link::MagInlineRegion>>(raw) {
                Ok(v) => format!(" mag_regions({})", v.len()),
                Err(_) => " mag_regions".to_string(),
            }
        } else {
            String::new()
        };
        s += &format!(
            "  #{} {} [{}]{}{}{}{}\n",
            comp.id,
            comp.name,
            comp.kind,
            geom_tag,
            mag_tag,
            if ch.is_empty() { String::new() } else { format!(" {}", ch.join(", ")) },
            if more > 0 { format!(", … +{more}") } else { String::new() }
        );
    }
    if p.components.len() > 150 {
        s += &format!("  … {} more\n", p.components.len() - 150);
    }
    s += &summary::geometries_section(p);
    s += "connections:\n";
    for cn in p.connections.iter().take(200) {
        s += &format!("  {}\n", conn_str(p, cn));
    }
    if p.connections.len() > 200 {
        s += &format!("  … {} more\n", p.connections.len() - 200);
    }
    s += &format!(
        "model check: {ne} error(s), {} warning(s){}\n",
        issues.len() - ne,
        if issues.is_empty() { String::new() } else { " (validate_model lists all)".into() }
    );
    let mut first: Vec<&validate::Issue> = issues.iter().filter(|i| i.error).collect();
    first.extend(issues.iter().filter(|i| !i.error));
    for i in first.iter().take(3) {
        s += &format!("  {} {}\n", if i.error { "ERROR  " } else { "warning" }, clip(&i.text(p), 200));
    }
    s
}

fn get_component(c: &Ctx, a: &Json) -> Result<String, String> {
    let p = &*c.project;
    let id = find_arg(p, a, "component")?;
    let comp = p.comp(id).ok_or("no such component")?;
    let def = library::def(&comp.kind);
    let [bw, bh] = comp.size.unwrap_or(library::MAP_BOX);
    let mut s = format!(
        "#{} {} [{}] at ({:.0}, {:.0}), size {:.0}x{:.0}\n",
        comp.id, comp.name, comp.kind, comp.pos[0], comp.pos[1], bw, bh
    );
    if let Some(r) = &comp.sub {
        s += &format!(
            "instance of the subassembly '{}' (enter_subassembly opens its inside); the attributes are its exposed parameters\n",
            r.def
        );
    }
    if !comp.note.is_empty() {
        s += &format!("note: {}\n", clip(&comp.note, 200));
    }
    if let Some(gr) = &comp.geom {
        let mut extra = String::new();
        if let Some(r) = &gr.region {
            extra += &format!(", region='{r}'");
        }
        if let Some(pr) = &gr.profile {
            extra += &format!(", profile='{pr}'");
        }
        match p.geometry(gr.asset_id) {
            Some(a) => {
                s += &format!("geometry: asset #{} '{}' ({}{})\n", a.id, a.name, geom_tools::dim_label(a.dim), extra)
            }
            None => s += &format!("geometry: missing asset #{}{}\n", gr.asset_id, extra),
        }
    }
    if is_mag_domain(&comp.kind) || comp.mag_regions.is_some() {
        s += &format!(
            "mag_regions: {}\n",
            comp.mag_regions.as_deref().filter(|t| !t.trim().is_empty()).unwrap_or("(none)")
        );
    }
    s += "attributes:\n";
    if let Some(d) = def {
        for pd in &d.params {
            let v = comp.params.get(pd.key).unwrap_or(&pd.default);
            let vis = pd.visible_in_cases(comp, Some(p.study.kind), Some(&p.cases));
            s += &format!(
                "  {} = {}{}\n",
                pd.key,
                show(v),
                if vis { "" } else { "   (inactive under the current settings)" }
            );
        }
    } else {
        for (k, v) in &comp.params {
            s += &format!("  {k} = {}\n", show(v));
        }
    }
    s += "interfaces:\n";
    for pt in p.interfaces(id) {
        let to: Vec<String> = p
            .connections
            .iter()
            .filter_map(|cn| {
                if cn.a.comp == id && cn.a.interface == pt.name {
                    Some(format!("{}.{}", name_of(p, cn.b.comp), cn.b.interface))
                } else if cn.b.comp == id && cn.b.interface == pt.name {
                    Some(format!("{}.{}", name_of(p, cn.a.comp), cn.a.interface))
                } else {
                    None
                }
            })
            .collect();
        s += &format!(
            "  {} ({}, {}){}\n",
            pt.name,
            dom(pt.domain),
            if pt.owner { "owner" } else { "connector" },
            if to.is_empty() { " — not connected".into() } else { format!(" — {}", to.join(", ")) }
        );
    }
    Ok(s)
}

pub(super) fn free_slot(p: &Project) -> [f32; 2] {
    let mut n = p.components.len();
    loop {
        let pos = [(n % 6) as f32 * 150.0, (n / 6) as f32 * 120.0];
        if !p.components.iter().any(|c| (c.pos[0] - pos[0]).abs() < 60.0 && (c.pos[1] - pos[1]).abs() < 50.0) {
            return pos;
        }
        n += 1;
    }
}

/// Whether `kind` is a ground, support, load, boundary condition or probe that naturally sits
/// directly below/above the component it attaches to.
fn is_ground_or_bc_kind(k: &str) -> bool {
    matches!(
        k,
        "ground"
            | "el_ground"
            | "shaft_ground"
            | "mag_ground"
            | "fixed_support"
            | "force"
            | "applied_torque"
            | "torque_source"
            | "pressure"
            | "temperature_bc"
            | "heat_flux_bc"
            | "convection_bc"
            | "voltage_bc"
            | "space_charge"
            | "surface_charge"
            | "dielectric_region"
            | "th_temperature"
            | "th_heat_source"
            | "point_probe"
            | "energy_probe"
            | "beam_stress"
            | "el_voltmeter"
            | "el_ammeter"
            | "el_zprobe"
            | "mag_field_probe"
            | "mag_magnet"
            | "gas_mic"
            | "ac_mic"
            | "cfd_probe"
            | "cfd_liquid"
            | "cfd_particles"
            | "ac_plane_wave"
            | "ac_source"
            | "gas_source"
            | "gas_setup"
            | "vehicle_driver"
            | "vehicle_terrain"
            | "vehicle_metrics"
            | "motor_speed"
            | "motor_angle"
            | "prescribed_motion"
            | "gas_fuel_injector"
            | "gas_spark_plug"
    )
}

fn slot_clear(p: &Project, pos: [f32; 2]) -> bool {
    let [nw, nh] = library::MAP_BOX;
    let margin = 24.0;
    !p.components.iter().any(|c| {
        let [cw, ch] = c.size.unwrap_or(library::MAP_BOX);
        (c.pos[0] - pos[0]).abs() < (cw + nw) * 0.5 + margin && (c.pos[1] - pos[1]).abs() < (ch + nh) * 0.5 + margin
    })
}

/// Picks an axis-aligned slot near `target_id` so the initial connection is horizontal or vertical
/// even before `arrange_layout` runs.
fn smart_pos_near(p: &Project, target_id: u32, kind: &str) -> [f32; 2] {
    let Some(t) = p.comp(target_id) else {
        return free_slot(p);
    };
    let [tw, th] = t.size.unwrap_or(library::MAP_BOX);
    let [nw, nh] = library::MAP_BOX;
    let dx = ((tw + nw) * 0.5 + 80.0).max(160.0);
    let dy = ((th + nh) * 0.5 + 60.0).max(120.0);
    let [tx, ty] = t.pos;
    let candidates: [[f32; 2]; 8] = if is_ground_or_bc_kind(kind) {
        [
            [tx, ty + dy],
            [tx, ty - dy],
            [tx + dx, ty + dy],
            [tx - dx, ty + dy],
            [tx, ty + 2.0 * dy],
            [tx + dx, ty],
            [tx - dx, ty],
            [tx, ty - 2.0 * dy],
        ]
    } else {
        [
            [tx + dx, ty],
            [tx + 2.0 * dx, ty],
            [tx, ty + dy],
            [tx, ty - dy],
            [tx - dx, ty],
            [tx + dx, ty + dy],
            [tx + dx, ty - dy],
            [tx + 3.0 * dx, ty],
        ]
    };
    for cand in candidates {
        if slot_clear(p, cand) {
            return cand;
        }
    }
    free_slot(p)
}

/// Stores the `"[expression]"` fields of a function value in `Component::fn_exprs` (replacing the earlier ones of the attribute).
fn omp_expr_names(text: &str) -> Vec<String> {
    crate::model::expr_params(text)
}

fn store_fn_exprs(p: &mut Project, id: u32, key: &str, json: &Json, v: &Value) {
    let Some(c) = p.comp_mut(id) else { return };
    let prefix = format!("{key}.");
    c.fn_exprs.retain(|k, _| !k.starts_with(&prefix));
    if let Value::Func(f) = v {
        for (k, t) in params::fn_expr_entries(key, json, f) {
            c.fn_exprs.insert(k, t);
        }
    }
}

fn add_component(c: &mut Ctx, a: &Json) -> Result<String, String> {
    let def = kind_or_suggest(s_arg(a, "kind").unwrap_or(""))?;
    let p = &mut *c.project;
    // validate everything before changing the model
    let target = match arg(a, "connect_to") {
        Some(v) => Some(find(p, v)?),
        None => None,
    };
    let mut vals = vec![];
    let mut jsons: Vec<&Json> = vec![];
    let mut mag_regions_val: Option<Option<String>> = None;
    if let Some(m) = arg(a, "params") {
        for (k, v) in m.as_object().ok_or("'params' must be an object")? {
            if k == "mag_regions" {
                if !is_mag_domain(def.kind) {
                    return Err(format!(
                        "'{}' does not support 'mag_regions' (only mag_domain_2d, mag_domain_axi, mag_domain_3d)",
                        def.kind
                    ));
                }
                mag_regions_val = Some(parse_mag_regions_payload(v)?);
                continue;
            }
            let pd = lookup_param(def, k)?;
            vals.push((pd.key, parse_value(pd, v)?));
            jsons.push(v);
        }
    }
    let name = s_arg(a, "name").map(|n| n.trim().to_string()).filter(|n| !n.is_empty());
    if let Some(n) = &name
        && p.components.iter().any(|x| &x.name == n)
    {
        return Err(format!("a component named '{n}' exists already"));
    }
    let pos = match (f_arg(a, "x")?, f_arg(a, "y")?) {
        (Some(x), Some(y)) => [x as f32, y as f32],
        (Some(x), None) => {
            let y = target
                .and_then(|t| p.comp(t).map(|c| c.pos[1]))
                .filter(|&ty| slot_clear(p, [x as f32, ty]))
                .unwrap_or_else(|| free_slot(p)[1]);
            [x as f32, y]
        }
        (None, Some(y)) => {
            let x = target
                .and_then(|t| p.comp(t).map(|c| c.pos[0]))
                .filter(|&tx| slot_clear(p, [tx, y as f32]))
                .unwrap_or_else(|| free_slot(p)[0]);
            [x, y as f32]
        }
        (None, None) => match target {
            Some(t) => smart_pos_near(p, t, def.kind),
            None => free_slot(p),
        },
    };
    let id = p.add(def.kind, pos);
    if let Some(n) = name {
        p.rename(id, &n);
    }
    if let Some(mr) = mag_regions_val
        && let Some(comp) = p.comp_mut(id)
    {
        comp.mag_regions = mr;
    }
    for ((k, v), j) in vals.into_iter().zip(jsons) {
        store_fn_exprs(p, id, k, j, &v);
        p.set(id, k, v);
    }
    let geom_note = match p.comp(id).and_then(|comp| comp.geom.as_ref()) {
        Some(gr) => match p.geometry(gr.asset_id) {
            Some(a) => format!("; geometry #{} '{}' ({})", a.id, a.name, geom_tools::dim_label(a.dim)),
            None => format!("; geometry #{}", gr.asset_id),
        },
        None => String::new(),
    };
    let mut s = format!(
        "added #{id} '{}' [{}]{geom_note}; interfaces: {}",
        name_of(p, id),
        def.kind,
        interfaces_str(&p.interfaces(id))
    );
    if let Some(t) = target {
        match connect_ids(p, t, id, s_arg(a, "connect_interface"), s_arg(a, "interface"), None) {
            Ok(m) => s += &format!("\n{m}"),
            Err(e) => s += &format!("\nnot connected: {e}"),
        }
    }
    Ok(s)
}

fn move_component(p: &mut Project, a: &Json) -> Result<String, String> {
    let id = find_arg(p, a, "component")?;
    let x = f_arg(a, "x")?;
    let y = f_arg(a, "y")?;
    let w = f_arg(a, "w")?;
    let h = f_arg(a, "h")?;
    let reset_size = b_arg(a, "reset_size")?.unwrap_or(false);
    if x.is_none() && y.is_none() && w.is_none() && h.is_none() && !reset_size {
        return Err("give at least one of 'x', 'y', 'w', 'h', or 'reset_size'".into());
    }
    for (k, v) in [("x", x), ("y", y), ("w", w), ("h", h)] {
        if let Some(val) = v
            && !val.is_finite()
        {
            return Err(format!("'{k}' must be a finite number"));
        }
    }
    if let Some(wv) = w
        && !(30.0..=600.0).contains(&wv)
    {
        return Err("'w' must be between 30 and 600 canvas units".into());
    }
    if let Some(hv) = h
        && !(24.0..=500.0).contains(&hv)
    {
        return Err("'h' must be between 24 and 500 canvas units".into());
    }
    let comp = p.comp_mut(id).ok_or("no such component")?;
    if let Some(xv) = x {
        comp.pos[0] = xv as f32;
    }
    if let Some(yv) = y {
        comp.pos[1] = yv as f32;
    }
    if reset_size {
        comp.size = None;
    } else if w.is_some() || h.is_some() {
        let mut sz = comp.size.unwrap_or(library::MAP_BOX);
        if let Some(wv) = w {
            sz[0] = wv as f32;
        }
        if let Some(hv) = h {
            sz[1] = hv as f32;
        }
        comp.size = Some(sz);
    }
    let [bw, bh] = comp.size.unwrap_or(library::MAP_BOX);
    Ok(format!("moved '{}' to ({:.0}, {:.0}), size {:.0}x{:.0}", comp.name, comp.pos[0], comp.pos[1], bw, bh))
}

fn parse_points(v: &Json) -> Result<Vec<[f32; 2]>, String> {
    let arr = v.as_array().ok_or("'points' must be an array of [x, y] pairs")?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let pair =
            item.as_array().filter(|a| a.len() == 2).ok_or_else(|| format!("points[{i}] must be a [x, y] pair"))?;
        let x = num_of(&pair[0])
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("points[{i}][0] must be a finite number"))?;
        let y = num_of(&pair[1])
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("points[{i}][1] must be a finite number"))?;
        out.push([x as f32, y as f32]);
    }
    Ok(out)
}

fn set_params(p: &mut Project, id: u32, m: &Map<String, Json>) -> Result<String, String> {
    if m.is_empty() {
        return Err("'params' is empty".into());
    }
    // an instance of a subassembly: its exposed parameters
    if p.comp(id).is_some_and(|c| c.sub.is_some()) {
        return super::sub::set_instance_params(p, id, m);
    }
    let def = def_of(p, id)?;
    let mut vals = vec![];
    let mut jsons: Vec<&Json> = vec![];
    let mut mag_regions_val: Option<Option<String>> = None;
    for (k, v) in m {
        if k == "mag_regions" {
            if !is_mag_domain(def.kind) {
                return Err(format!(
                    "'{}' does not support 'mag_regions' (only mag_domain_2d, mag_domain_axi, mag_domain_3d)",
                    def.kind
                ));
            }
            mag_regions_val = Some(parse_mag_regions_payload(v)?);
            continue;
        }
        let pd = lookup_param(def, k)?;
        vals.push((pd, parse_value(pd, v)?));
        jsons.push(v);
    }
    let kind = p.study.kind;
    let mut notes = vec![];
    let mut undefined: Vec<String> = vec![];
    if let Some(mr) = &mag_regions_val
        && let Some(c) = p.comp_mut(id)
    {
        c.mag_regions = mr.clone();
    }
    for ((pd, v), j) in vals.iter().zip(&jsons) {
        // an attribute text can be an expression: every parameter it names must exist
        if let Value::Param(n) = v {
            let whole = n.trim().to_string();
            if p.cases.has_param(&whole) {
                // a defined name taken as it is
            } else if pd.kind.is_choice() {
                undefined.push(whole);
            } else {
                undefined
                    .extend(omp_expr_names(n).into_iter().filter(|u| !p.cases.params.iter().any(|x| &x.name == u)));
            }
        }
        // "[expression]" fields of a function value
        store_fn_exprs(p, id, pd.key, j, v);
        if let Some(c) = p.comp(id) {
            for t in c.fn_exprs.values() {
                undefined
                    .extend(omp_expr_names(t).into_iter().filter(|u| !p.cases.params.iter().any(|x| &x.name == u)));
            }
        }
        p.set(id, pd.key, v.clone());
    }
    let comp = p.comp(id).ok_or("no such component")?;
    let mut items: Vec<String> = vals.iter().map(|(pd, v)| format!("{}={}", pd.key, clip(&show(v), 60))).collect();
    if let Some(mr) = &mag_regions_val {
        items.push(match mr {
            Some(raw) => format!("mag_regions={}", clip(raw, 60)),
            None => "mag_regions=(cleared)".to_string(),
        });
    }
    let mut s = format!("{}: set {}", comp.name, items.join(", "));
    for (pd, _) in &vals {
        if !pd.visible_in_cases(comp, Some(kind), Some(&p.cases)) {
            let cond = |d: &Option<(&'static str, &'static [&'static str])>| {
                d.map(|(k, v)| {
                    format!("{k} = {}", v.iter().map(|x| format!("\"{x}\"")).collect::<Vec<_>>().join(" or "))
                })
            };
            let need: Vec<String> =
                [cond(&pd.show), cond(&pd.show2)].into_iter().flatten().filter(|c| !c.starts_with('@')).collect();
            notes.push(format!(
                "'{}' has no effect under the current settings of this component or study{}",
                pd.key,
                if need.is_empty() {
                    String::new()
                } else {
                    format!(": it applies when {} (set that attribute first)", need.join(" and "))
                }
            ));
        }
    }
    undefined.sort();
    undefined.dedup();
    for u in undefined {
        notes.push(format!("case parameter [{u}] is not defined yet (set_case_param)"));
    }
    for n in notes {
        s += &format!("\nnote: {n}");
    }
    Ok(s)
}

/// Why two components cannot be connected: the model rule that refuses each candidate interface pair, or,
/// when no interfaces share a domain, the library kinds that bridge the two domains.
fn explain_no_pair(p: &Project, ia: u32, ib: u32, pa: Option<&str>, pb: Option<&str>) -> String {
    let (na, nb) = (name_of(p, ia), name_of(p, ib));
    let (interfaces_a, interfaces_b) = (p.interfaces(ia), p.interfaces(ib));
    let cand_a: Vec<&library::InterfaceDef> = interfaces_a.iter().filter(|x| pa.is_none_or(|n| n == x.name)).collect();
    let cand_b: Vec<&library::InterfaceDef> = interfaces_b.iter().filter(|x| pb.is_none_or(|n| n == x.name)).collect();
    let mut reasons: Vec<String> = vec![];
    let mut same_domain = false;
    for x in &cand_a {
        for y in &cand_b {
            if x.domain != y.domain
                && !crate::thermal_net::heat_fe_pair(
                    p.comp(ia).map(|c| c.kind.as_str()).unwrap_or(""),
                    x,
                    p.comp(ib).map(|c| c.kind.as_str()).unwrap_or(""),
                    y,
                )
            {
                continue;
            }
            same_domain = true;
            let (ra, rb) = (
                InterfaceRef { comp: ia, interface: x.name.clone() },
                InterfaceRef { comp: ib, interface: y.name.clone() },
            );
            let why = if p.connections.iter().any(|c| (c.a == ra && c.b == rb) || (c.a == rb && c.b == ra)) {
                "already connected".to_string()
            } else {
                validate::check_connection(p, &ra, &rb).err().unwrap_or_else(|| "no free interface".into())
            };
            let line = format!("{na}.{} — {nb}.{}: {why}", x.name, y.name);
            if !reasons.contains(&line) {
                reasons.push(line);
            }
        }
    }
    if same_domain {
        return format!(
            "cannot connect {na} and {nb}: {}",
            reasons.iter().take(4).cloned().collect::<Vec<_>>().join("; ")
        );
    }
    let doms = |v: &[&library::InterfaceDef]| {
        let mut d: Vec<library::Domain> = vec![];
        for x in v {
            if !d.contains(&x.domain) {
                d.push(x.domain);
            }
        }
        d
    };
    let (da, db) = (doms(&cand_a), doms(&cand_b));
    let names = |d: &[library::Domain]| d.iter().map(|x| x.name()).collect::<Vec<_>>().join(" / ");
    let mut bridges: Vec<&str> = vec![];
    for k in library::library() {
        let bridges_pair = da.iter().any(|x| k.interfaces.iter().any(|q| q.domain == *x))
            && db.iter().any(|y| k.interfaces.iter().any(|q| q.domain == *y));
        if bridges_pair && !bridges.contains(&k.kind) {
            bridges.push(k.kind);
        }
    }
    format!(
        "cannot connect {na} and {nb}: their interfaces are in different domains ({na}: {}; {nb}: {}) and only interfaces of the same domain connect{}. Interfaces of {na}: {}; interfaces of {nb}: {}",
        names(&da),
        names(&db),
        if bridges.is_empty() {
            ". No single component bridges them: chain through a middle domain (for example a motor to a 1D shaft, then shaft_body to a 3D body)".to_string()
        } else {
            format!(". Components that bridge them: {} (describe_component shows how)", bridges.join(", "))
        },
        interfaces_str(&interfaces_a),
        interfaces_str(&interfaces_b)
    )
}

fn connect_ids(
    p: &mut Project,
    ia: u32,
    ib: u32,
    pa: Option<&str>,
    pb: Option<&str>,
    pts: Option<Vec<[f32; 2]>>,
) -> Result<String, String> {
    if ia == ib {
        return Err("a component cannot be connected to itself".into());
    }
    let pa = pa.map(|x| interface_of(p, ia, x)).transpose()?;
    let pb = pb.map(|x| interface_of(p, ib, x)).transpose()?;
    let (xa, xb) = match (&pa, &pb) {
        (Some(x), Some(y)) => (x.clone(), y.clone()),
        _ => match validate::obvious_pair(p, ia, pa.as_deref(), ib, pb.as_deref()) {
            Some(v) => v,
            None => {
                let pairs = validate::interface_pairs(p, ia, pa.as_deref(), ib, pb.as_deref());
                return Err(if pairs.is_empty() {
                    explain_no_pair(p, ia, ib, pa.as_deref(), pb.as_deref())
                } else {
                    format!(
                        "ambiguous: give interface_a / interface_b. Valid pairs (a.interface — b.interface): {}",
                        pairs.iter().take(10).map(|(x, y)| format!("{x} — {y}")).collect::<Vec<_>>().join("; ")
                    )
                });
            }
        },
    };
    let (ra, rb) = (InterfaceRef { comp: ia, interface: xa.clone() }, InterfaceRef { comp: ib, interface: xb.clone() });
    validate::check_connection(p, &ra, &rb)?;
    if !p.connect_auto((ia, &xa), (ib, &xb)) {
        return Err(format!("{}.{xa} — {}.{xb} are connected already", name_of(p, ia), name_of(p, ib)));
    }
    if let Some(bend) = pts
        && let Some(cn) = p.connections.last_mut()
    {
        cn.pts = bend;
    }
    Ok(format!("connected {}.{xa} — {}.{xb}", name_of(p, ia), name_of(p, ib)))
}

fn connect(p: &mut Project, a: &Json) -> Result<String, String> {
    let mut links: Vec<Json> = vec![];
    if let Some(l) = arg(a, "links") {
        links.extend(l.as_array().ok_or("'links' must be a list")?.iter().cloned());
    }
    if arg(a, "a").is_some() || arg(a, "b").is_some() {
        links.push(a.clone());
    }
    if links.is_empty() {
        return Err("give 'a' and 'b' (or 'links')".into());
    }
    let mut out = vec![];
    let mut fails = 0;
    for l in &links {
        let r = (|| {
            let (ia, ib) = (find_arg(p, l, "a")?, find_arg(p, l, "b")?);
            let pts = arg(l, "points").map(parse_points).transpose()?;
            connect_ids(p, ia, ib, s_arg(l, "interface_a"), s_arg(l, "interface_b"), pts)
        })();
        match r {
            Ok(m) => out.push(m),
            Err(e) => {
                fails += 1;
                out.push(format!("FAILED: {e}"));
            }
        }
    }
    if fails == links.len() { Err(out.join("\n")) } else { Ok(out.join("\n")) }
}

fn set_connection_points(p: &mut Project, a: &Json) -> Result<String, String> {
    let ia = find_arg(p, a, "a")?;
    let ib = find_arg(p, a, "b")?;
    let pa = s_arg(a, "interface_a").map(|x| interface_of(p, ia, x)).transpose()?;
    let pb = s_arg(a, "interface_b").map(|x| interface_of(p, ib, x)).transpose()?;
    let mut pts = parse_points(arg(a, "points").ok_or("missing 'points'")?)?;
    // (connection index, true if stored as b -> a relative to caller's a -> b)
    let mut hits: Vec<(usize, bool)> = vec![];
    for (idx, cn) in p.connections.iter().enumerate() {
        if cn.a.comp == ia
            && cn.b.comp == ib
            && pa.as_ref().is_none_or(|q| &cn.a.interface == q)
            && pb.as_ref().is_none_or(|q| &cn.b.interface == q)
        {
            hits.push((idx, false));
        } else if cn.a.comp == ib
            && cn.b.comp == ia
            && pa.as_ref().is_none_or(|q| &cn.b.interface == q)
            && pb.as_ref().is_none_or(|q| &cn.a.interface == q)
        {
            hits.push((idx, true));
        }
    }
    if hits.is_empty() {
        return Err(format!(
            "no connection between '{}' and '{}' matching the given interfaces",
            name_of(p, ia),
            name_of(p, ib)
        ));
    }
    if hits.len() > 1 {
        let list: Vec<String> = hits.iter().map(|(i, _)| conn_str(p, &p.connections[*i])).collect();
        return Err(format!(
            "multiple connections between '{}' and '{}'; specify interface_a / interface_b: {}",
            name_of(p, ia),
            name_of(p, ib),
            list.join("; ")
        ));
    }
    let (idx, reversed) = hits[0];
    if reversed {
        pts.reverse();
    }
    let npts = pts.len();
    p.connections[idx].pts = pts;
    if p.connections[idx].ends.is_none() {
        p.connections[idx].auto_sides = true;
    }
    let label = conn_str(p, &p.connections[idx]);
    if npts == 0 {
        Ok(format!("cleared bend points on {label}"))
    } else {
        Ok(format!("set {npts} bend point(s) on {label}"))
    }
}

/// Self-contained canvas-geometry diagnostics for `arrange_layout` so actionable details
/// (`overlapping_boxes`, `lines_through_boxes_detail`, `components`) are independent of internal
/// layout helper refactors.
fn arrange_layout_tool(p: &mut Project) -> Result<String, String> {
    *p = crate::demos::layout::arrange(p.clone());
    let q = crate::demos::layout_flow::quality(p);
    let n = p.components.len();

    #[derive(Clone, Copy)]
    struct BoxR {
        cx: f32,
        cy: f32,
        w: f32,
        h: f32,
    }
    impl BoxR {
        fn l(self) -> f32 {
            self.cx - self.w * 0.5
        }
        fn r(self) -> f32 {
            self.cx + self.w * 0.5
        }
        fn t(self) -> f32 {
            self.cy - self.h * 0.5
        }
        fn b(self) -> f32 {
            self.cy + self.h * 0.5
        }
        fn overlaps(self, o: BoxR) -> bool {
            self.l() < o.r() && o.l() < self.r() && self.t() < o.b() && o.t() < self.b()
        }
    }
    fn seg_hits_box(a: [f32; 2], b: [f32; 2], r: BoxR, m: f32) -> bool {
        let (l, rr, t, bt) = (r.l() + m, r.r() - m, r.t() + m, r.b() - m);
        if l >= rr || t >= bt {
            return false;
        }
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let (mut t0, mut t1) = (0.0f32, 1.0f32);
        for (pp, qq) in [(-dx, a[0] - l), (dx, rr - a[0]), (-dy, a[1] - t), (dy, bt - a[1])] {
            if pp == 0.0 {
                if qq < 0.0 {
                    return false;
                }
            } else {
                let tt = qq / pp;
                if pp < 0.0 {
                    if tt > t1 {
                        return false;
                    }
                    t0 = t0.max(tt);
                } else {
                    if tt < t0 {
                        return false;
                    }
                    t1 = t1.min(tt);
                }
            }
        }
        t0 < t1 - 1e-6 && (t1 - t0) * (dx * dx + dy * dy).sqrt() > 2.0
    }
    fn facing_side(a: BoxR, b: BoxR) -> u8 {
        let (dx, dy) = (b.cx - a.cx, b.cy - a.cy);
        if dx.abs() / (a.w + b.w).max(1e-6) >= dy.abs() / (a.h + b.h).max(1e-6) {
            if dx >= 0.0 { 1 } else { 0 } // R : L
        } else if dy >= 0.0 {
            3 // B
        } else {
            2 // T
        }
    }
    fn side_point(r: BoxR, s: u8, o: f32) -> [f32; 2] {
        match s {
            0 => [r.l(), r.t() + o * r.h],
            1 => [r.r(), r.t() + o * r.h],
            2 => [r.l() + o * r.w, r.t()],
            _ => [r.l() + o * r.w, r.b()],
        }
    }

    let rects: Vec<BoxR> = p
        .components
        .iter()
        .map(|c| {
            let [w, h] = c.size.unwrap_or(library::MAP_BOX);
            BoxR { cx: c.pos[0], cy: c.pos[1], w, h }
        })
        .collect();
    let labels: Vec<BoxR> = p
        .components
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let r = rects[i];
            let lw = 6.3 * c.name.chars().count() as f32 + 4.0;
            BoxR { cx: r.cx, cy: r.b() + 11.0, w: lw, h: 16.0 }
        })
        .collect();

    let mut overlapping_boxes: Vec<[String; 2]> = vec![];
    for i in 0..rects.len() {
        for j in i + 1..rects.len() {
            if rects[i].overlaps(rects[j]) && overlapping_boxes.len() < 20 {
                overlapping_boxes.push([p.components[i].name.clone(), p.components[j].name.clone()]);
            }
        }
    }

    let rect_map: std::collections::HashMap<u32, BoxR> =
        p.components.iter().enumerate().map(|(i, c)| (c.id, rects[i])).collect();
    let nc = p.connections.len();
    let mut ends: Vec<Option<[[f32; 2]; 2]>> = vec![None; nc];
    let mut sides: Vec<Option<(u8, u8)>> = vec![None; nc];
    let mut groups: std::collections::BTreeMap<(u32, u8), Vec<(usize, usize, f32)>> = std::collections::BTreeMap::new();
    for (i, cn) in p.connections.iter().enumerate() {
        let (Some(&ra), Some(&rb)) = (rect_map.get(&cn.a.comp), rect_map.get(&cn.b.comp)) else {
            continue;
        };
        let pt_r = |q: &[f32; 2]| BoxR { cx: q[0], cy: q[1], w: 0.0, h: 0.0 };
        let ta = cn.pts.first().map(pt_r).unwrap_or(rb);
        let tb = cn.pts.last().map(pt_r).unwrap_or(ra);
        let sa = facing_side(ra, ta);
        let sb = facing_side(rb, tb);
        sides[i] = Some((sa, sb));
        let key = |s: u8, o: BoxR| if s == 0 || s == 1 { o.cy } else { o.cx };
        groups.entry((cn.a.comp, sa)).or_default().push((i, 0, key(sa, ta)));
        groups.entry((cn.b.comp, sb)).or_default().push((i, 1, key(sb, tb)));
        ends[i] = Some([[ra.cx, ra.cy], [rb.cx, rb.cy]]);
    }
    for ((comp, _), mut v) in groups {
        v.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
        let m = v.len();
        let r = rect_map[&comp];
        for (k, (i, end, _)) in v.into_iter().enumerate() {
            let Some((sa, sb)) = sides[i] else { continue };
            let s = if end == 0 { sa } else { sb };
            let pt = side_point(r, s, (k as f32 + 1.0) / (m as f32 + 1.0));
            if let Some(e) = ends[i].as_mut() {
                e[end] = pt;
            }
        }
    }

    let mut lines_through_boxes_detail: Vec<Json> = vec![];
    for (k, cn) in p.connections.iter().enumerate() {
        let Some(e) = ends[k] else { continue };
        let mut poly = Vec::with_capacity(cn.pts.len() + 2);
        poly.push(e[0]);
        poly.extend(cn.pts.iter().copied());
        poly.push(e[1]);
        for (j, comp) in p.components.iter().enumerate() {
            if comp.id == cn.a.comp || comp.id == cn.b.comp {
                continue;
            }
            if poly
                .windows(2)
                .any(|w| seg_hits_box(w[0], w[1], rects[j], 1.0) || seg_hits_box(w[0], w[1], labels[j], 0.0))
            {
                if lines_through_boxes_detail.len() < 25 {
                    lines_through_boxes_detail.push(json!({
                        "from": name_of(p, cn.a.comp),
                        "to": name_of(p, cn.b.comp),
                        "hits": comp.name,
                    }));
                }
            }
        }
    }

    let r1 = |v: f32| (v * 10.0).round() / 10.0;
    let components_summary: Vec<Json> = p
        .components
        .iter()
        .take(80)
        .map(|c| {
            let [w, h] = c.size.unwrap_or(library::MAP_BOX);
            json!({
                "name": c.name,
                "x": r1(c.pos[0]),
                "y": r1(c.pos[1]),
                "w": r1(w),
                "h": r1(h),
            })
        })
        .collect();

    let ok = q.overlap == 0 && q.line_box == 0 && q.label == 0;
    let advice = if ok && q.line_line == 0 {
        "Layout is clean.".to_string()
    } else if ok {
        format!(
            "No overlaps or lines through boxes; {} line crossing(s) remain. Optionally nudge a component with move_component or route a wire with 90° bend points via set_connection_points.",
            q.line_line
        )
    } else {
        let mut steps = vec![];
        if q.overlap > 0 {
            steps.push("separate overlapping_boxes with move_component");
        }
        if q.line_box > 0 {
            steps.push("route lines_through_boxes_detail around hit boxes using set_connection_points (90° bend points) or move_component");
        }
        if q.label > 0 {
            steps.push("increase spacing with move_component or shorten component names to clear label_collisions");
        }
        format!("Action needed: {}.", steps.join("; "))
    };

    let report = json!({
        "ok": ok,
        "box_overlaps": q.overlap,
        "lines_through_boxes": q.line_box,
        "line_crossings": q.line_line,
        "label_collisions": q.label,
        "total_length": r1(q.length),
        "overlapping_boxes": overlapping_boxes,
        "lines_through_boxes_detail": lines_through_boxes_detail,
        "components": components_summary,
        "advice": advice,
    });
    let header = format!(
        "model map arranged ({n} components): {} box overlaps, {} lines through boxes, {} line crossings, {} label collisions",
        q.overlap, q.line_box, q.line_line, q.label
    );
    Ok(format!("{header}\n{}", serde_json::to_string(&report).unwrap_or_default()))
}

fn disconnect(p: &mut Project, a: &Json) -> Result<String, String> {
    let ia = find_arg(p, a, "a")?;
    let ib = match arg(a, "b") {
        Some(v) => Some(find(p, v)?),
        None => None,
    };
    let (pa, pb) = (
        s_arg(a, "interface_a").map(|x| interface_of(p, ia, x)).transpose()?,
        match (ib, s_arg(a, "interface_b")) {
            (Some(b), Some(x)) => Some(interface_of(p, b, x)?),
            _ => None,
        },
    );
    let before = p.connections.len();
    let mut removed = vec![];
    let all = std::mem::take(&mut p.connections);
    for cn in all {
        let (x, y) = if cn.a.comp == ia {
            (&cn.a, &cn.b)
        } else if cn.b.comp == ia {
            (&cn.b, &cn.a)
        } else {
            p.connections.push(cn);
            continue;
        };
        let m = pa.as_ref().is_none_or(|q| &x.interface == q)
            && ib.is_none_or(|b| y.comp == b)
            && pb.as_ref().is_none_or(|q| &y.interface == q);
        if m {
            removed.push(format!(
                "{}.{} — {}.{}",
                name_of(p, cn.a.comp),
                cn.a.interface,
                name_of(p, cn.b.comp),
                cn.b.interface
            ));
        } else {
            p.connections.push(cn);
        }
    }
    if p.connections.len() == before {
        return Err("no such connection".into());
    }
    Ok(format!("disconnected {}", removed.join("; ")))
}

pub(super) fn resolve_comp_name(p: &Project, v: &Json) -> Result<String, String> {
    if let Ok(id) = find(p, v) {
        return Ok(name_of(p, id));
    }
    match v {
        Json::String(s) => Ok(s.trim().to_string()),
        _ => Err("component reference must be a component name or id".into()),
    }
}

fn set_study(p: &mut Project, a: &Json) -> Result<String, String> {
    let min_dt = crate::scope::min_dt_for(p);
    let mut next = p.study.clone();
    if let Some(k) = s_arg(a, "kind") {
        let n = norm(k);
        next.kind = if n.contains("transient") || n.contains("dynamic") || n.contains("time") {
            StudyKind::Transient
        } else if n == "dcsweep" || n == "dc" || n == "sweep" || n.contains("dcsweep") {
            StudyKind::DcSweep
        } else if n.contains("buckl") {
            StudyKind::Buckling
        } else if n.contains("static") {
            StudyKind::Static
        } else if n.contains("modal") || n.contains("modes") || n.contains("eigen") {
            StudyKind::Modal
        } else if n.contains("freq") || n.contains("harmonic") || n.contains("steadystate") {
            StudyKind::Frequency
        } else if n.contains("random") || n.contains("psd") {
            StudyKind::RandomVibration
        } else {
            return Err("kind must be transient, static, modal, frequency, random_vibration, dc_sweep or buckling".into());
        };
    }
    if let Some(v) = pos_arg(a, "t_end")? {
        next.t_end = v;
    }
    if let Some(v) = step_arg(a, "dt", min_dt)? {
        next.dt = v;
    }
    if let Some(v) = step_arg(a, "out_dt", min_dt)? {
        next.out_dt = v;
    }
    if let Some(v) = s_arg(a, "stepping_mode") {
        next.substeps.mode = crate::model::SteppingMode::parse(v)
            .ok_or_else(|| "stepping_mode must be fixed, auto_adaptive, or custom_multi_rate".to_string())?;
    }
    if let Some(v) = s_arg(a, "accuracy_preset") {
        next.substeps.accuracy = crate::model::AccuracyPreset::parse(v)
            .ok_or_else(|| "accuracy_preset must be draft, standard, or tight".to_string())?;
    }
    if let Some(v) = b_arg(a, "adaptive_mech")? {
        next.substeps.adaptive_mech = v;
    }
    if let Some(v) = b_arg(a, "adaptive_thermal")? {
        next.substeps.adaptive_thermal = v;
    }
    if let Some(v) = b_arg(a, "async_cfd")? {
        next.substeps.async_cfd = v;
    }
    if let Some(v) = b_arg(a, "power_bond_monitor")? {
        next.substeps.power_bond_monitor = v;
    }
    for (key, floor, slot) in [
        ("mech_dt", crate::model::MIN_TIME_STEP, &mut next.substeps.mech_dt),
        ("cfd_dt", crate::model::MIN_CIRCUIT_STEP, &mut next.substeps.cfd_dt),
        ("thermal_dt", crate::model::MIN_CIRCUIT_STEP, &mut next.substeps.thermal_dt),
        ("gas_dt", crate::model::MIN_CIRCUIT_STEP, &mut next.substeps.gas_dt),
        ("hyd_dt", crate::model::MIN_CIRCUIT_STEP, &mut next.substeps.hyd_dt),
        ("refrig_dt", crate::model::MIN_CIRCUIT_STEP, &mut next.substeps.refrig_dt),
        ("mag_dt", crate::model::MIN_CIRCUIT_STEP, &mut next.substeps.mag_dt),
        ("control_dt", crate::model::MIN_CIRCUIT_STEP, &mut next.substeps.control_dt),
        ("sph_dt", crate::model::MIN_TIME_STEP, &mut next.substeps.sph_dt),
        ("mpm_dt", crate::model::MIN_TIME_STEP, &mut next.substeps.mpm_dt),
    ] {
        if let Some(v) = f_arg(a, key)? {
            if v < 0.0 || (v != 0.0 && (!v.is_finite() || v < floor)) {
                return Err(format!("'{key}' must be 0 (follow Study dt) or at least {} s", fmt_num(floor)));
            }
            *slot = v;
        }
    }
    if let Some(v) = s_arg(a, "integrator") {
        next.integrator = match norm(v).as_str() {
            "eulerimplicitlinearized" | "linearized" | "eulerlinearized" | "eulerimplicitlinear" => Integrator::EulerImplicitLinearized,
            "eulerimplicit" | "euler" | "newton" | "eulerimplicitnewton" => Integrator::EulerImplicit,
            "hht" | "hhtalpha" | "hhtα" => Integrator::Hht,
            "newmark" => Integrator::Newmark,
            "leapfrog" => Integrator::Leapfrog,
            "eulerexplicit" | "eulerexplicitii" | "explicit" => Integrator::EulerExplicitII,
            "eulersemiimplicit" | "semiimplicit" | "symplecticeuler" => Integrator::EulerSemiImplicit,
            _ => return Err("integrator must be euler_linearized, euler_implicit, hht, newmark, leapfrog, euler_explicit or euler_semi_implicit".into()),
        };
    }
    if let Some(v) = s_arg(a, "solver") {
        let sv = match norm(v).as_str() {
            "sparselu" | "lu" => LinearSolver::SparseLU,
            "sparseqr" | "qr" => LinearSolver::SparseQR,
            "pardiso" | "pardisomkl" | "mkl" | "accelerate" => LinearSolver::PardisoMkl,
            "mumps" => LinearSolver::Mumps,
            "admm" => LinearSolver::Admm,
            "bb" | "barzilaiborwein" => LinearSolver::BarzilaiBorwein,
            "apgd" => LinearSolver::Apgd,
            "psor" => LinearSolver::Psor,
            _ => return Err("solver must be sparse_qr, sparse_lu, pardiso, mumps, admm, bb, apgd or psor".into()),
        };
        next.solver = Some(sv);
    }
    if let Some(g) = arg(a, "gravity") {
        next.gravity = params::vec3_of(g).ok_or("gravity must be [gx, gy, gz]")?;
    }
    if let Some(v) = u_arg(a, "max_iters")? {
        next.max_iters = v as i32;
    }
    if let Some(v) = f_arg(a, "tol")? {
        next.tol = v.max(0.0);
    }
    if let Some(v) = u_arg(a, "n_modes")? {
        if v == 0 {
            return Err("n_modes must be at least 1".into());
        }
        next.n_modes = v;
    }
    if let Some(v) = b_arg(a, "damped_modal")? {
        next.damped_modal = v;
    }
    if let Some(v) = b_arg(a, "modal_preload")? {
        next.modal_preload = v;
    }
    if let Some(v) = b_arg(a, "static_nonlinear")? {
        next.static_nonlinear = v;
    }
    if let Some(c) = s_arg(a, "static_continuation") {
        let c = norm(c);
        next.static_continuation = if c.contains("arc") || c.contains("riks") {
            crate::model::StaticContinuation::ArcLength
        } else if c.contains("load") || c == "none" || c.is_empty() {
            crate::model::StaticContinuation::LoadControl
        } else {
            return Err("static_continuation must be load_control or arc_length".into());
        };
    }
    if let Some(v) = f_arg(a, "arc_lambda_end")? {
        if !v.is_finite() || v == 0.0 {
            return Err("arc_lambda_end must be a nonzero load factor".into());
        }
        next.arc_lambda_end = v;
    }
    if let Some(v) = pos_arg(a, "arc_dlambda")? {
        next.arc_dlambda = v;
    }
    if let Some(v) = u_arg(a, "arc_steps")? {
        if v == 0 {
            return Err("arc_steps must be at least 1".into());
        }
        next.arc_steps = v;
    }
    if let Some(v) = pos_arg(a, "f_min")? {
        next.f_min = v;
    }
    if let Some(v) = pos_arg(a, "f_max")? {
        next.f_max = v;
    }
    if next.f_max < next.f_min {
        return Err("f_max must not be below f_min".into());
    }
    if let Some(v) = u_arg(a, "n_freq")? {
        if v == 0 {
            return Err("n_freq must be at least 1".into());
        }
        next.n_freq = v;
    }
    if let Some(v) = b_arg(a, "freq_log")? {
        next.freq_log = v;
    }
    if let Some(v) = f_arg(a, "loss_factor")? {
        next.loss_factor = v.max(0.0);
    }
    if let Some(v) = b_arg(a, "explicit_lumping")? {
        next.explicit_lumping = v;
    }
    if let Some(v) = pos_arg(a, "explicit_ck")? {
        next.explicit_ck = v;
    }
    if let Some(v) = f_arg(a, "explicit_cr")? {
        if !v.is_finite() || v < 0.0 {
            return Err("explicit_cr must be >= 0".into());
        }
        next.explicit_cr = v;
    }
    if let Some(v) = b_arg(a, "auto_stop_periodic")? {
        next.auto_stop_periodic = v;
    }
    if let Some(v) = f_arg(a, "periodic_period")? {
        if !v.is_finite() || v < 0.0 {
            return Err("periodic_period must be >= 0 s (0 keeps the automatic stop off)".into());
        }
        next.periodic_period = v;
    }
    if let Some(v) = pos_arg(a, "periodic_tol")? {
        next.periodic_tol = v;
    }
    if let Some(v) = u_arg(a, "periodic_min_cycles")? {
        if v == 0 {
            return Err("periodic_min_cycles must be at least 1".into());
        }
        next.periodic_min_cycles = v;
    }
    if let Some(v) = s_arg(a, "restart_file") {
        next.restart_file = v.trim().to_string();
    }
    if let Some(v) = s_arg(a, "save_checkpoint_file") {
        next.save_checkpoint_file = v.trim().to_string();
    }
    if let Some(v) = s_arg(a, "contact_method") {
        next.contact_method = match norm(v).as_str() {
            "smc" => ContactMethod::Smc,
            "nsc" => ContactMethod::Nsc,
            _ => return Err("contact_method must be smc or nsc".into()),
        };
    }
    if let Some(v) = s_arg(a, "contact_model") {
        next.contact_model = match match_choice(&["hertz", "hooke", "flores", "coulomb"], v)?.as_str() {
            "hertz" => ContactModel::Hertz,
            "hooke" => ContactModel::Hooke,
            "flores" => ContactModel::Flores,
            _ => ContactModel::PlainCoulomb,
        };
    }
    if let Some(v) = s_arg(a, "multicore") {
        next.multicore = match norm(v).as_str() {
            "auto" => MulticoreMode::Auto,
            "on" | "true" => MulticoreMode::On,
            "off" | "false" => MulticoreMode::Off,
            _ => return Err("multicore must be auto, on or off".into()),
        };
    }
    if let Some(v) = u_arg(a, "threads")? {
        next.threads = v;
    }
    if let Some(v) = f_arg(a, "collision_envelope")? {
        next.collision_envelope = v.max(0.0);
    }
    if let Some(v) = f_arg(a, "collision_margin")? {
        next.collision_margin = v.max(0.0);
    }
    if let Some(v) = b_arg(a, "stiff_contact")? {
        next.stiff_contact = v;
    }
    if let Some(v) = s_arg(a, "circuit_method") {
        next.circuit.method = crate::model::CircuitMethod::parse(v)
            .ok_or("circuit_method must be tr_bdf2, trapezoidal, bdf2 or backward_euler")?;
    }
    if let Some(v) = b_arg(a, "circuit_adaptive")? {
        next.circuit.adaptive = v;
    }
    if let Some(v) = b_arg(a, "circuit_locate_events")? {
        next.circuit.locate_events = v;
    }
    if let Some(v) = pos_arg(a, "circuit_lte_reltol")? {
        next.circuit.lte_reltol = v;
    }
    if let Some(v) = pos_arg(a, "circuit_lte_abstol")? {
        next.circuit.lte_abstol = v;
    }
    if let Some(v) = f_arg(a, "circuit_min_step")? {
        if v < 0.0 || (v != 0.0 && (!v.is_finite() || v < crate::model::MIN_CIRCUIT_STEP)) {
            return Err(format!(
                "'circuit_min_step' must be 0 (automatic) or at least {} s",
                fmt_num(crate::model::MIN_CIRCUIT_STEP)
            ));
        }
        next.circuit.min_step = v;
    }
    if let Some(v) = f_arg(a, "circuit_max_step")? {
        if v < 0.0 {
            return Err("'circuit_max_step' must not be negative".into());
        }
        next.circuit.max_step = v;
    }
    if next.circuit.min_step > 0.0 && next.circuit.max_step > 0.0 && next.circuit.max_step < next.circuit.min_step {
        return Err("'circuit_max_step' must not be below 'circuit_min_step'".into());
    }
    if let Some(v) = f_arg(a, "circuit_step")? {
        if v != 0.0 && !(v.is_finite() && v >= crate::model::MIN_CIRCUIT_STEP) {
            return Err(format!(
                "'circuit_step' must be 0 (automatic) or at least {} s",
                fmt_num(crate::model::MIN_CIRCUIT_STEP)
            ));
        }
        next.circuit.step = v;
    }
    if let Some(v) = pos_arg(a, "circuit_sw_points")? {
        next.circuit.sw_points = v.max(1.0);
    }
    if let Some(v) = u_arg(a, "circuit_max_iter")? {
        next.circuit.max_iter = v.max(5);
    }
    if let Some(v) = pos_arg(a, "circuit_reltol")? {
        next.circuit.reltol = v;
    }
    if let Some(v) = pos_arg(a, "circuit_abstol")? {
        next.circuit.abstol = v;
    }
    if let Some(v) = b_arg(a, "circuit_dc_init")? {
        next.circuit.dc_init = v;
    }
    if let Some(v) = f_arg(a, "ambient_temperature")? {
        next.circuit.t_amb = v;
    }
    if let Some(v) = u_arg(a, "circuit_sparse_threshold")? {
        next.circuit.sparse_threshold = v;
    }
    if let Some(v) = b_arg(a, "circuit_continuation")? {
        next.circuit.continuation = v;
    }
    if let Some(v) = b_arg(a, "circuit_step_halving")? {
        next.circuit.step_halving = v;
    }
    if let Some(v) = pos_arg(a, "circuit_logic_vdd_default")? {
        next.circuit.logic_vdd_default = v;
    }
    if let Some(v) = f_arg(a, "circuit_logic_vil_frac")? {
        if !(0.0 < v && v < 1.0) {
            return Err("'circuit_logic_vil_frac' must be in (0, 1)".into());
        }
        next.circuit.logic_vil_frac = v;
    }
    if let Some(v) = f_arg(a, "circuit_logic_vih_frac")? {
        if !(0.0 < v && v < 1.0) {
            return Err("'circuit_logic_vih_frac' must be in (0, 1)".into());
        }
        next.circuit.logic_vih_frac = v;
    }
    if next.circuit.logic_vil_frac >= next.circuit.logic_vih_frac {
        return Err("'circuit_logic_vil_frac' must be smaller than 'circuit_logic_vih_frac'".into());
    }
    if let Some(v) = arg(a, "dc_sweep_primary_comp") {
        next.dc_sweep.primary_comp = resolve_comp_name(p, v)?;
    }
    if let Some(v) = s_arg(a, "dc_sweep_primary_attr") {
        next.dc_sweep.primary_attr = v.trim().to_string();
    }
    if let Some(v) = f_arg(a, "dc_sweep_start")? {
        next.dc_sweep.start = v;
    }
    if let Some(v) = f_arg(a, "dc_sweep_stop")? {
        next.dc_sweep.stop = v;
    }
    if let Some(v) = u_arg(a, "dc_sweep_steps")? {
        if v < 2 {
            return Err("'dc_sweep_steps' must be at least 2".into());
        }
        next.dc_sweep.steps = v;
    }
    if let Some(v) = b_arg(a, "dc_sweep_log")? {
        next.dc_sweep.log = v;
    }
    if let Some(v) = b_arg(a, "dc_sweep_secondary_enabled")? {
        next.dc_sweep.secondary_enabled = v;
    }
    if let Some(v) = arg(a, "dc_sweep_secondary_comp") {
        next.dc_sweep.secondary_comp = resolve_comp_name(p, v)?;
    }
    if let Some(v) = s_arg(a, "dc_sweep_secondary_attr") {
        next.dc_sweep.secondary_attr = v.trim().to_string();
    }
    if let Some(v) = arg(a, "dc_sweep_secondary_values") {
        let arr = v.as_array().ok_or("'dc_sweep_secondary_values' must be a list of numbers")?;
        let mut vals = Vec::with_capacity(arr.len());
        for x in arr {
            vals.push(num_of(x).ok_or("'dc_sweep_secondary_values' entries must be finite numbers")?);
        }
        next.dc_sweep.secondary_values = vals;
    }
    if let Some(v) = f_arg(a, "chem_rtol")? {
        next.chem.rtol = v.max(0.0);
    }
    if let Some(v) = f_arg(a, "chem_atol")? {
        next.chem.atol = v.max(0.0);
    }
    if let Some(v) = pos_arg(a, "ignition_rise")? {
        next.chem.ign_rise = v;
    }
    if let Some(v) = s_arg(a, "flame_transport") {
        next.chem.flame_transport = match norm(v).as_str() {
            "mixtureaveraged" | "mixture" => FlameTransport::MixtureAveraged,
            "multicomponent" | "multi" => FlameTransport::Multicomponent,
            "unitylewis" | "unitylewisnumber" => FlameTransport::UnityLewis,
            _ => return Err("flame_transport must be mixture_averaged, multicomponent or unity_lewis".into()),
        };
    }
    if let Some(v) = pos_arg(a, "flame_ratio")? {
        next.chem.flame_ratio = v;
    }
    if let Some(v) = pos_arg(a, "flame_slope")? {
        next.chem.flame_slope = v;
    }
    if let Some(v) = f_arg(a, "flame_curve")? {
        next.chem.flame_curve = v;
    }
    if let Some(v) = b_arg(a, "record_net_voltages")? {
        next.circuit.record_net_voltages = v;
    }
    if let Some(v) = b_arg(a, "store_stress_tensor")? {
        next.store_stress_tensor = Some(v);
    }
    if let Some(v) = f_arg(a, "newmark_gamma")? {
        if !v.is_finite() || v < 0.0 || v > 1.5 {
            return Err("'newmark_gamma' must be finite and in [0, 1.5]".into());
        }
        next.newmark_gamma = Some(v);
    }
    if let Some(v) = f_arg(a, "newmark_beta")? {
        if !v.is_finite() || v < 0.0 || v > 1.0 {
            return Err("'newmark_beta' must be finite and in [0, 1.0]".into());
        }
        next.newmark_beta = Some(v);
    }
    if let Some(v) = pos_arg(a, "psd_f_min")? {
        next.psd_f_min = v;
    }
    if let Some(v) = pos_arg(a, "psd_f_max")? {
        next.psd_f_max = v;
    }
    if next.psd_f_max < next.psd_f_min {
        return Err("psd_f_max must not be below psd_f_min".into());
    }
    if let Some(v) = u_arg(a, "psd_n_freqs")? {
        if v < 2 {
            return Err("psd_n_freqs must be at least 2".into());
        }
        next.psd_n_freqs = v;
    }
    if let Some(v) = f_arg(a, "psd_damping")? {
        if !v.is_finite() || v < 0.0 {
            return Err("psd_damping must be finite and >= 0".into());
        }
        next.psd_damping = v;
    }
    if let Some(ax) = arg(a, "psd_axis") {
        next.psd_axis = params::vec3_of(ax).ok_or("psd_axis must be [ax, ay, az]")?;
    }
    if let Some(pts) = arg(a, "psd_points") {
        let arr = pts.as_array().ok_or("psd_points must be an array of [freq_hz, psd_value] pairs")?;
        let mut parsed = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let pair = item
                .as_array()
                .ok_or_else(|| format!("psd_points[{i}] must be [freq_hz, psd_value]"))?;
            if pair.len() != 2 {
                return Err(format!("psd_points[{i}] must have exactly 2 elements"));
            }
            let f = num_of(&pair[0]).ok_or_else(|| format!("psd_points[{i}][0] must be a finite number"))?;
            let val = num_of(&pair[1]).ok_or_else(|| format!("psd_points[{i}][1] must be a finite number"))?;
            if f <= 0.0 || val < 0.0 {
                return Err(format!("psd_points[{i}] requires freq_hz > 0 and psd_value >= 0"));
            }
            parsed.push([f, val]);
        }
        next.psd_points = parsed;
    }
    if let Some(u) = s_arg(a, "psd_unit") {
        next.psd_unit = match norm(u).as_str() {
            "g2perhz" | "g2hz" => crate::model::PsdInputUnit::G2PerHz,
            "accelsi2perhz" | "ms22perhz" | "si" => crate::model::PsdInputUnit::AccelSi2PerHz,
            _ => return Err("psd_unit must be g2_per_hz or accel_si2_per_hz".into()),
        };
    }
    let mut warn = String::new();
    if !next.linear_solver().available() {
        warn = format!("\nnote: solver {} is not available in this build", next.linear_solver().name());
    }
    if next.kind == StudyKind::Transient && next.out_dt < next.dt {
        warn += "\nnote: out_dt is smaller than dt (output is written every step)";
    }
    if next.kind == StudyKind::DcSweep && next.dc_sweep.log && (next.dc_sweep.start <= 0.0 || next.dc_sweep.stop <= 0.0)
    {
        warn += "\nnote: logarithmic DC sweep requires positive start and stop values";
    }
    p.study = next;
    Ok(format!("{}{warn}", study_str(&p.study)))
}

fn is_mag_domain(kind: &str) -> bool {
    matches!(kind, "mag_domain_2d" | "mag_domain_axi" | "mag_domain_3d")
}

fn parse_mag_regions_payload(v: &Json) -> Result<Option<String>, String> {
    if v.is_null() {
        return Ok(None);
    }
    let parsed: Json = match v {
        Json::String(s) => {
            let t = s.trim();
            if t.is_empty() {
                return Ok(None);
            }
            serde_json::from_str(t).map_err(|e| format!("invalid mag_regions JSON: {e}"))?
        }
        Json::Array(_) | Json::Object(_) => v.clone(),
        _ => return Err("'regions' must be a JSON array, {\"regions\": [...]}, JSON string, or null".into()),
    };
    let arr = if let Some(a) = parsed.as_array() {
        a.clone()
    } else if let Some(a) = parsed.get("regions").and_then(|r| r.as_array()) {
        a.clone()
    } else {
        return Err("mag_regions must be a JSON array [...] or object {\"regions\": [...]}".into());
    };
    let regs: Vec<crate::mag::link::MagInlineRegion> =
        serde_json::from_value(Json::Array(arr)).map_err(|e| format!("invalid mag_regions entry: {e}"))?;
    serde_json::to_string(&regs).map(Some).map_err(|e| e.to_string())
}

fn get_mag_regions(p: &Project, a: &Json) -> Result<String, String> {
    let id = find_arg(p, a, "component")?;
    let comp = p.comp(id).ok_or("no such component")?;
    if !is_mag_domain(&comp.kind) {
        return Err(format!(
            "{} [{}] has no mag_regions (only mag_domain_2d, mag_domain_axi, mag_domain_3d)",
            comp.name, comp.kind
        ));
    }
    if let Some(raw) = comp.mag_regions.as_deref().filter(|s| !s.trim().is_empty()) {
        Ok(format!("{} [{}] mag_regions:\n{raw}", comp.name, comp.kind))
    } else if let Some(Value::Text(t)) = comp.params.get("regions")
        && !t.trim().is_empty()
    {
        Ok(format!("{} [{}] mag_regions: (none; fallback 'regions' attribute is set):\n{t}", comp.name, comp.kind))
    } else {
        Ok(format!("{} [{}] mag_regions: (none)", comp.name, comp.kind))
    }
}

fn set_mag_regions(p: &mut Project, a: &Json) -> Result<String, String> {
    let id = find_arg(p, a, "component")?;
    let comp = p.comp(id).ok_or("no such component")?;
    if !is_mag_domain(&comp.kind) {
        return Err(format!(
            "{} [{}] does not support mag_regions (only mag_domain_2d, mag_domain_axi, mag_domain_3d)",
            comp.name, comp.kind
        ));
    }
    let val = arg(a, "regions").unwrap_or(&Json::Null);
    let parsed = parse_mag_regions_payload(val)?;
    let summary = match &parsed {
        Some(raw) => {
            let regs: Vec<crate::mag::link::MagInlineRegion> = serde_json::from_str(raw).unwrap_or_default();
            let names: Vec<String> = regs.iter().map(|r| format!("{} ({})", r.name, r.material)).collect();
            format!("set mag_regions on {} ({} region(s): {})", comp.name, regs.len(), names.join(", "))
        }
        None => format!("cleared mag_regions on {}", comp.name),
    };
    if let Some(cm) = p.comp_mut(id) {
        cm.mag_regions = parsed;
    }
    Ok(summary)
}

fn ensure_stdcell_tool(p: &mut Project, a: &Json) -> Result<String, String> {
    let raw = s_arg(a, "name").unwrap_or("").trim();
    let canonical = crate::circuit::stdcells::STDCELL_NAMES
        .iter()
        .find(|n| n.eq_ignore_ascii_case(raw))
        .copied()
        .ok_or_else(|| {
            format!("unknown standard cell '{raw}'; available: {}", crate::circuit::stdcells::STDCELL_NAMES.join(", "))
        })?;
    let place = b_arg(a, "place")?.unwrap_or(false);
    let inst_params = match arg(a, "params") {
        Some(Json::Object(m)) => Some(m.clone()),
        Some(_) => return Err("'params' must be an object".into()),
        None => None,
    };
    let pos = if place {
        let f = free_slot(p);
        Some([f_arg(a, "x")?.map(|v| v as f32).unwrap_or(f[0]), f_arg(a, "y")?.map(|v| v as f32).unwrap_or(f[1])])
    } else {
        None
    };
    let cell = crate::circuit::stdcells::ensure_stdcell(p, canonical)?;
    let (ports_str, params_str) = match crate::subassembly::def(p, &cell) {
        Some(d) => (
            d.ports.iter().map(|pt| pt.name.as_str()).collect::<Vec<_>>().join(", "),
            d.params.iter().map(|sp| sp.name.as_str()).collect::<Vec<_>>().join(", "),
        ),
        None => (String::new(), String::new()),
    };
    let mut msg = format!("ensured standard cell '{cell}' (ports: {ports_str}; params: {params_str})");
    if let Some(pos) = pos {
        let inst_id = crate::subassembly::add_instance(p, &cell, pos, s_arg(a, "instance_name"))?;
        if let Some(m) = inst_params
            && !m.is_empty()
            && let Err(e) = super::sub::set_instance_params(p, inst_id, &m)
        {
            p.remove(inst_id);
            return Err(e);
        }
        msg += &format!(
            "; placed instance #{inst_id} '{}' (interfaces: {})",
            name_of(p, inst_id),
            interfaces_str(&p.interfaces(inst_id))
        );
    }
    Ok(msg)
}

fn set_case_param(p: &mut Project, a: &Json) -> Result<String, String> {
    let name = s_arg(a, "name").unwrap_or("").trim().to_string();
    if name.is_empty() || name.contains(['[', ']', ',']) {
        return Err("a parameter name is plain text without brackets or commas".into());
    }
    let is_choice = arg(a, "options").is_some()
        || arg(a, "value").is_some_and(|v| v.is_string())
        || arg(a, "values").and_then(|v| v.as_array()).is_some_and(|arr| arr.iter().any(|x| x.is_string()))
        || p.cases.choice_params.iter().any(|x| x.name == name);
    if is_choice {
        let str_values: Option<Vec<String>> = match arg(a, "values") {
            Some(v) => Some(
                v.as_array()
                    .ok_or("'values' must be a list of option strings")?
                    .iter()
                    .map(|x| x.as_str().map(|s| s.to_string()).ok_or("'values' must be strings for a choice parameter"))
                    .collect::<Result<_, _>>()?,
            ),
            None => None,
        };
        let single_str = s_arg(a, "value").map(|s| s.to_string());
        let opts_arg: Option<Vec<String>> = match arg(a, "options") {
            Some(v) => Some(
                v.as_array()
                    .ok_or("'options' must be a list of strings")?
                    .iter()
                    .map(|x| x.as_str().map(|s| s.to_string()).ok_or("'options' must be strings"))
                    .collect::<Result<_, _>>()?,
            ),
            None => None,
        };
        let ncase = p.cases.cases.len();
        let new_vals: Option<Vec<String>> = match (str_values, single_str) {
            (Some(v), _) if v.is_empty() => return Err("'values' is empty".into()),
            (Some(v), _) if v.len() == 1 => Some(vec![v[0].clone(); ncase]),
            (Some(v), _) if v.len() < ncase => {
                return Err(format!("{} values for {ncase} cases: give one per case (or a single 'value')", v.len()));
            }
            (Some(v), _) => {
                while p.cases.cases.len() < v.len() {
                    p.cases.add_case();
                }
                Some(v)
            }
            (None, Some(x)) => Some(vec![x; ncase]),
            (None, None) => None,
        };
        let mut opts = opts_arg.unwrap_or_default();
        if opts.is_empty() {
            if let Some(site) = p.choice_param_sites().into_iter().find(|s| s.param_name == name) {
                opts = site.options;
            } else if let Some(vals) = &new_vals {
                for v in vals {
                    if !opts.contains(v) {
                        opts.push(v.clone());
                    }
                }
            }
        }
        let init =
            new_vals.as_ref().and_then(|v| v.first().cloned()).or_else(|| opts.first().cloned()).unwrap_or_default();
        if !p.cases.choice_params.iter().any(|x| x.name == name) {
            if p.cases.params.iter().any(|x| x.name == name) {
                return Err(format!(
                    "'{name}' is already defined as a numeric case parameter (remove it first to redefine as a choice parameter)"
                ));
            }
            p.cases.add_choice_param(&name, opts.clone(), &init);
        }
        let n = p.cases.cases.len();
        let cp = p.cases.choice_params.iter_mut().find(|x| x.name == name).ok_or("choice parameter not created")?;
        if !opts.is_empty() {
            cp.options = opts;
        }
        if let Some(v) = new_vals {
            cp.values = v;
        }
        let fallback = cp.values.last().cloned().or_else(|| cp.options.first().cloned()).unwrap_or_default();
        cp.values.resize(n, fallback);
        if let Some(d) = s_arg(a, "description") {
            cp.description = d.to_string();
        }
        return Ok(format!(
            "case choice param {name} = [{}] over {n} case(s)",
            cp.values.iter().map(|v| format!("\"{v}\"")).collect::<Vec<_>>().join(", ")
        ));
    }
    let values: Option<Vec<f64>> = match arg(a, "values") {
        Some(v) => Some(
            v.as_array()
                .ok_or("'values' must be a list of numbers")?
                .iter()
                .map(|x| num_of(x).ok_or("'values' must be numbers"))
                .collect::<Result<_, _>>()?,
        ),
        None => None,
    };
    let single = f_arg(a, "value")?;
    let ncase = p.cases.cases.len();
    let new_vals: Option<Vec<f64>> = match (values, single) {
        (Some(v), _) if v.is_empty() => return Err("'values' is empty".into()),
        (Some(v), _) if v.len() == 1 => Some(vec![v[0]; ncase]),
        (Some(v), _) if v.len() < ncase => {
            return Err(format!("{} values for {ncase} cases: give one per case (or a single 'value')", v.len()));
        }
        (Some(v), _) => {
            while p.cases.cases.len() < v.len() {
                p.cases.add_case();
            }
            Some(v)
        }
        (None, Some(x)) => Some(vec![x; ncase]),
        (None, None) => None,
    };
    if !p.cases.params.iter().any(|x| x.name == name) {
        p.cases.add_param(&name, new_vals.as_ref().and_then(|v| v.first().copied()).unwrap_or(0.0));
    }
    let n = p.cases.cases.len();
    let cp = p.cases.params.iter_mut().find(|x| x.name == name).ok_or("parameter not created")?;
    if let Some(v) = new_vals {
        cp.values = v;
    }
    cp.values.resize(n, cp.values.last().copied().unwrap_or(0.0));
    if let Some(u) = s_arg(a, "unit") {
        cp.unit = u.to_string();
    }
    if let Some(d) = s_arg(a, "description") {
        cp.description = d.to_string();
    }
    Ok(format!(
        "case param {name} = [{}] over {n} case(s)",
        cp.values.iter().map(|v| fmt_num(*v)).collect::<Vec<_>>().join(", ")
    ))
}

pub(super) fn validate_text(p: &Project) -> String {
    let mut issues = crate::subassembly::validate(p);
    issues.sort_by_key(|i| !i.error);
    if issues.is_empty() {
        return "model check: no issues; ready to run".into();
    }
    let ne = issues.iter().filter(|i| i.error).count();
    let mut s = format!(
        "model check: {ne} error(s), {} warning(s){}\n",
        issues.len() - ne,
        if ne > 0 { " (errors block a run)" } else { "" }
    );
    for i in issues.iter().take(40) {
        s += &format!("{} {}\n", if i.error { "ERROR  " } else { "warning" }, i.text(p));
    }
    if issues.len() > 40 {
        s += &format!("… {} more\n", issues.len() - 40);
    }
    s
}

// ---------------------------------------------------------------------------------------------
// examples and files
// ---------------------------------------------------------------------------------------------

fn list_examples(a: &Json) -> Result<String, String> {
    let q = s_arg(a, "query").unwrap_or("").to_lowercase();
    let limit = u_arg(a, "limit")?.unwrap_or(25).max(1);
    let phys_f = match s_arg(a, "physics").filter(|p| !p.trim().is_empty()) {
        Some(p) => {
            Some(library::Physics::parse(p).ok_or_else(|| format!("physics must be one of: {}", physics_words()))?)
        }
        None => None,
    };
    let cx_f = match s_arg(a, "complexity").map(str::trim).filter(|c| !c.is_empty()) {
        Some(c) => Some(
            crate::demos::Complexity::ALL
                .into_iter()
                .find(|x| x.name().eq_ignore_ascii_case(c))
                .ok_or("complexity must be simple, intermediate, advanced or flagship")?,
        ),
        None => None,
    };
    let dim_f = match s_arg(a, "dim").map(str::trim).filter(|d| !d.is_empty()) {
        Some(d) => {
            let d = d.to_uppercase();
            if !["0D", "1D", "2D", "3D"].contains(&d.as_str()) {
                return Err("dim must be 0D, 1D, 2D or 3D".into());
            }
            Some(d)
        }
        None => None,
    };
    let demos = crate::demos::demos();
    let phys = crate::demos::demo_physics();
    let pnames = |i: usize| phys[i].iter().map(|p| p.name()).collect::<Vec<_>>().join(", ");
    if q.trim().is_empty() && phys_f.is_none() && cx_f.is_none() && dim_f.is_none() {
        let mut s = format!(
            "{} examples, grouped by physics (an example belongs to every physics it simulates), then by problem type (topic: count):\n",
            demos.len()
        );
        for ph in library::Physics::ALL {
            let n = phys.iter().filter(|v| v.contains(&ph)).count();
            let topics = crate::demos::topics_in(&demos, phys, Some(ph));
            s += &format!(
                "- {} ({n}): {}\n",
                ph.name(),
                topics.iter().map(|(t, n)| format!("{t}: {n}")).collect::<Vec<_>>().join("; ")
            );
        }
        s += "Filter with physics (e.g. 'chemistry') and/or search with a query, e.g. 'pendulum', 'modal beam', 'vehicle', 'plate frequency'.";
        return Ok(s);
    }
    let words: Vec<&str> = q.split_whitespace().collect();
    let hits: Vec<(usize, &crate::demos::Demo)> = demos
        .iter()
        .enumerate()
        .filter(|(i, d)| {
            if phys_f.is_some_and(|p| !phys[*i].contains(&p)) {
                return false;
            }
            if cx_f.is_some_and(|c| d.complexity != c) || dim_f.as_deref().is_some_and(|x| !d.has_dim(x)) {
                return false;
            }
            let hay = format!("{} {} {} {} {} {}", d.id, d.name, d.topic, d.dim, d.chrono, pnames(*i)).to_lowercase();
            words.iter().all(|w| hay.contains(w))
        })
        .collect();
    let mut s = format!(
        "{} match(es){}\n",
        hits.len(),
        if hits.len() > limit { format!(", first {limit}") } else { String::new() }
    );
    for (i, d) in hits.iter().take(limit) {
        s += &format!("{} | {} | {} {} | {} (#{i})\n", d.id, d.name, d.dim, d.topic, pnames(*i));
    }
    Ok(s)
}

fn load_example(c: &mut Ctx, a: &Json) -> Result<String, String> {
    let q = s_arg(a, "name").unwrap_or("").trim().to_string();
    let demos = crate::demos::demos();
    let ql = q.to_lowercase();
    let idx = if let Ok(i) = q.parse::<usize>() {
        (i < demos.len()).then_some(i).ok_or_else(|| format!("no example number {i}"))?
    } else if let Some(i) = demos.iter().position(|d| d.id == q) {
        i
    } else {
        let n = norm(&q);
        let hits: Vec<usize> = demos
            .iter()
            .enumerate()
            .filter(|(_, d)| norm(d.id).contains(&n) || d.name.to_lowercase().contains(&ql))
            .map(|(i, _)| i)
            .collect();
        match hits.len() {
            1 => hits[0],
            0 => return Err(format!("no example matches '{q}'; use list_examples")),
            _ => {
                return Err(format!(
                    "'{q}' matches several examples: {}",
                    hits.iter().take(10).map(|i| demos[*i].id).collect::<Vec<_>>().join(", ")
                ));
            }
        }
    };
    let d = &demos[idx];
    *c.project = (d.build)();
    *c.path = None;
    c.results.clear();
    *c.opt_result = None;
    *c.mc_result = None;
    c.surrogates.clear();
    c.design_log.clear();
    c.results_changed = true;
    c.opt_mc_changed = true;
    c.replaced = true;
    Ok(format!(
        "loaded example '{}' ({}): {} components, {} connections, {}",
        d.id,
        d.name,
        c.project.components.len(),
        c.project.connections.len(),
        study_str(&c.project.study)
    ))
}

fn checked_path(a: &Json, default: Option<&PathBuf>, write: bool) -> Result<PathBuf, String> {
    let path = match s_arg(a, "path") {
        Some(p) => PathBuf::from(p),
        None => default.cloned().ok_or("give a 'path' (the model has no file yet)")?,
    };
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    if !matches!(ext.as_str(), "json" | "ompr" | "vtkhdf" | "h5" | "hdf5") {
        return Err(format!("model files end in .json, .ompr, .vtkhdf, .h5, or .hdf5 (got '{}')", path.display()));
    }
    if write
        && let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
        && !parent.is_dir()
    {
        return Err(format!("folder {} does not exist", parent.display()));
    }
    Ok(path)
}

fn open_model(c: &mut Ctx, a: &Json) -> Result<String, String> {
    let path = checked_path(a, None, false)?;
    let (mut p, results, opt_res, mc_res) = run::load_file_full(&path)?;
    let newer_format = p.format > crate::model::FORMAT;
    let migrate_log = crate::migrate::migrate(&mut p);
    *c.project = p;
    *c.path = Some(path.clone());
    *c.results_name = c.project.name.clone();
    *c.results = results;
    *c.opt_result = opt_res;
    *c.mc_result = mc_res;
    c.surrogates.clear();
    c.design_log.clear();
    if let Some(o) = c.opt_result.as_ref() {
        c.design_log.extend(o.log.iter().cloned());
    }
    c.results_changed = true;
    c.opt_mc_changed = true;
    c.replaced = true;
    let mut extras = Vec::new();
    if let Some(o) = c.opt_result.as_ref() {
        extras.push(format!("{} opt candidate(s)", o.candidates.len()));
    }
    if let Some(m) = c.mc_result.as_ref() {
        extras.push(format!("{} MC sample(s)", m.samples_x.len()));
    }
    let extra_str = if extras.is_empty() { String::new() } else { format!(", {}", extras.join(", ")) };
    let version_note = if newer_format {
        if migrate_log.is_empty() {
            format!(
                "; warning: model format v{} is newer than supported format v{}",
                c.project.format,
                crate::model::FORMAT
            )
        } else {
            format!("; {}", migrate_log.join("; "))
        }
    } else if !migrate_log.is_empty() {
        format!("; upgraded {} item(s) from an older version", migrate_log.len())
    } else {
        String::new()
    };
    Ok(format!(
        "opened {}: '{}', {} components, {} connections, {} result case(s){extra_str}{version_note}",
        path.display(),
        c.project.name,
        c.project.components.len(),
        c.project.connections.len(),
        c.results.len()
    ))
}

fn save_model(c: &mut Ctx, a: &Json) -> Result<String, String> {
    let with = b_arg(a, "with_results")?.unwrap_or(false);
    let mut path = checked_path(a, c.path.as_ref(), true)?;
    if with && path.extension().is_some_and(|e| e == "json") {
        path.set_extension("ompr");
    }
    let ompr = path.extension().is_some_and(|e| {
        e.eq_ignore_ascii_case("ompr")
            || e.eq_ignore_ascii_case("vtkhdf")
            || e.eq_ignore_ascii_case("h5")
            || e.eq_ignore_ascii_case("hdf5")
    });
    let res = (ompr && !c.results.is_empty() && *c.results_name == c.project.name).then_some(&c.results[..]);
    let opt_r = if ompr { c.opt_result.as_ref() } else { None };
    let mc_r = if ompr { c.mc_result.as_ref() } else { None };
    if with && res.is_none() && opt_r.is_none() && mc_r.is_none() {
        return Err("there are no results of this model to store; run_study first".into());
    }
    run::save_file_full(&path, c.project, if ompr { Some(res.unwrap_or(&[])) } else { None }, opt_r, mc_r)?;
    let n = res.map(|r| r.len()).unwrap_or(0);
    let mut stored = Vec::new();
    if n > 0 {
        stored.push(format!("{n} result case(s)"));
    }
    if opt_r.is_some() {
        stored.push("optimization results".into());
    }
    if mc_r.is_some() {
        stored.push("Monte Carlo results".into());
    }
    *c.path = Some(path.clone());
    c.saved_now = true;
    Ok(format!(
        "saved {}{}",
        path.display(),
        if stored.is_empty() { String::new() } else { format!(" with {}", stored.join(", ")) }
    ))
}

// ---------------------------------------------------------------------------------------------
// running
// ---------------------------------------------------------------------------------------------

fn get_results(c: &Ctx, a: &Json) -> Result<String, String> {
    let q = s_arg(a, "query").unwrap_or("").to_string();
    let case = u_arg(a, "case")?;
    let n_cases = c.project.cases.cases.len();
    if let Some(i) = case.filter(|i| *i >= n_cases) {
        return Err(format!(
            "case index {i} is out of range: the model has {n_cases} case(s), valid indices are 0..{} (list them with model_summary)",
            n_cases.saturating_sub(1)
        ));
    }
    if c.results.is_empty() {
        return Err("no results yet; run_study first".into());
    }
    let rs: Vec<&CaseResult> = c.results.iter().filter(|r| case.is_none_or(|i| r.case == i)).collect();
    if rs.is_empty() {
        return Err(format!(
            "no results for case {}; cases with results: {}",
            case.unwrap_or(0),
            c.results.iter().map(|r| r.case.to_string()).collect::<Vec<_>>().join(", ")
        ));
    }
    let mut s = String::new();
    if let Some(n) = u_arg(a, "samples")?.filter(|n| *n > 0) {
        for r in rs {
            let ql = q.to_lowercase();
            let idx: Vec<usize> = (0..r.channels.len())
                .filter(|i| r.channel_len(*i) > 0)
                .filter(|i| {
                    ql.is_empty()
                        || r.channels[*i].comp.to_lowercase().contains(&ql)
                        || r.channels[*i].name.to_lowercase().contains(&ql)
                })
                .collect();
            s += &format!(
                "case [{}] '{}': {} matching channel(s){}\n",
                r.case,
                r.case_name,
                idx.len(),
                if idx.len() > 6 { ", first 6" } else { "" }
            );
            for i in idx.iter().take(6) {
                s += &format!(
                    "  {} | {} [{}] (t: value): {}\n",
                    r.channels[*i].comp,
                    r.channels[*i].name,
                    r.channels[*i].unit,
                    summary::series(r, *i, n)
                );
            }
        }
        return Ok(s);
    }
    let o = summary::Opts { query: q, max_channels: u_arg(a, "max_channels")?.unwrap_or(24).max(1), log_tail: 4 };
    for r in rs {
        s += &summary::summarize_case(r, &o);
    }
    Ok(s)
}

fn fatigue_analysis(c: &Ctx, a: &Json) -> Result<String, String> {
    if c.results.is_empty() {
        return Err("no results yet; run_study first".into());
    }
    let r = match u_arg(a, "case")? {
        Some(i) => c.results.iter().find(|r| r.case == i).ok_or_else(|| {
            format!(
                "no results for case {i}; cases with results: {}",
                c.results.iter().map(|r| r.case.to_string()).collect::<Vec<_>>().join(", ")
            )
        })?,
        None => &c.results[0],
    };
    crate::life::fatigue_tool(r, a)
}

fn get_mag_field_summary(c: &Ctx, a: &Json) -> Result<String, String> {
    if c.results.is_empty() {
        return Err("no results yet; run_study first".into());
    }
    let case = u_arg(a, "case")?;
    let domain = s_arg(a, "domain");
    let frame = u_arg(a, "frame")?;
    let rs: Vec<&CaseResult> = c.results.iter().filter(|r| case.is_none_or(|i| r.case == i)).collect();
    if rs.is_empty() {
        return Err(format!(
            "no results for case {}; cases with results: {}",
            case.unwrap_or(0),
            c.results.iter().map(|r| r.case.to_string()).collect::<Vec<_>>().join(", ")
        ));
    }
    let mut summaries = Vec::new();
    for r in rs {
        if let Some(s) = crate::mag::link::summarize_case_result(r, domain, frame) {
            summaries.push(s);
        }
    }
    if summaries.is_empty() {
        return Err(
            "no magnetics results found in the last run (no mag_* domains, reluctance networks, or magnetics channels)"
                .into(),
        );
    }
    if summaries.len() == 1 {
        serde_json::to_string_pretty(&summaries[0]).map_err(|e| e.to_string())
    } else {
        serde_json::to_string_pretty(&summaries).map_err(|e| e.to_string())
    }
}

fn export_results(c: &Ctx, a: &Json) -> Result<String, String> {
    use crate::export::{
        self, CsvOptions, ExportFormat, SpiceOptions, TouchstoneFormat, TouchstoneFreqUnit, TouchstoneOptions,
        TouchstoneParam, VtkOptions, VtkSource,
    };

    let raw_path = s_arg(a, "path").ok_or("give a destination 'path'")?;
    let path = PathBuf::from(raw_path);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
        && !parent.is_dir()
    {
        return Err(format!("folder {} does not exist", parent.display()));
    }

    // OpenUSD scene (not an `ExportFormat`: it draws from the renderer's scene, not from the result channels)
    let is_usd = |t: &str| matches!(t.trim().trim_start_matches('.').to_ascii_lowercase().as_str(), "usda" | "usd");
    let usd_by_ext = s_arg(a, "format").is_none() && path.extension().is_some_and(|e| is_usd(&e.to_string_lossy()));
    if s_arg(a, "format").is_some_and(is_usd) || usd_by_ext {
        return super::render::export_usda(c, &path, a);
    }

    let fmt = match s_arg(a, "format") {
        Some(f) => ExportFormat::parse(f)
            .ok_or_else(|| format!("unknown export format '{f}' (use csv, vtu, hdf5, touchstone, spice, glb, html3d, or usda)"))?,
        None => ExportFormat::from_path(&path)
            .ok_or_else(|| format!("cannot infer export format from '{}'; specify 'format' (csv, vtu, hdf5, touchstone, spice, glb, html3d, usda)", path.display()))?,
    };
    let case = u_arg(a, "case")?;

    let summary = match fmt {
        ExportFormat::Csv => {
            let channels = arg(a, "channels")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|x| x.as_str().map(str::to_string)).collect::<Vec<_>>())
                .filter(|v| !v.is_empty());
            let opts = CsvOptions { channels, ..Default::default() };
            export::export_csv(&path, c.results, case, &opts)?
        }
        ExportFormat::Vtu | ExportFormat::VtkHdf => {
            let r = export::select_case(c.results, case)?;
            let source = match s_arg(a, "source") {
                Some(s) => VtkSource::parse(s).ok_or_else(|| {
                    format!("unknown VTK source '{s}' (use auto, fe, mag3d, mag2d, cfd, field, or pde)")
                })?,
                None => VtkSource::Auto,
            };
            let opts = VtkOptions {
                source,
                frame: u_arg(a, "frame")?,
                domain: s_arg(a, "domain").map(str::to_string),
                all_frames: b_arg(a, "all_frames")?.unwrap_or(false),
            };
            if fmt == ExportFormat::VtkHdf {
                export::export_vtkhdf(&path, r, &opts)?
            } else {
                export::export_vtk(&path, r, &opts)?
            }
        }
        ExportFormat::Touchstone => {
            let r = export::select_case(c.results, case)?;
            let mut opts = TouchstoneOptions::default();
            if let Some(z0) = f_arg(a, "z0")? {
                opts.z0 = z0;
            }
            if let Some(p) = s_arg(a, "param") {
                opts.param = TouchstoneParam::parse(p)
                    .ok_or_else(|| format!("unknown Touchstone param '{p}' (use S, Z, or Y)"))?;
            }
            if let Some(f) = s_arg(a, "ts_format") {
                opts.format = TouchstoneFormat::parse(f)
                    .ok_or_else(|| format!("unknown Touchstone format '{f}' (use RI, MA, or DB)"))?;
            }
            if let Some(u) = s_arg(a, "freq_unit") {
                opts.freq_unit = TouchstoneFreqUnit::parse(u)
                    .ok_or_else(|| format!("unknown Touchstone freq_unit '{u}' (use HZ, KHZ, MHZ, or GHZ)"))?;
            }
            opts.ports = u_arg(a, "ports")?;
            opts.probe = s_arg(a, "probe").map(str::to_string);
            opts.port2_probe = s_arg(a, "port2_probe").map(str::to_string);
            opts.s21_channel = s_arg(a, "s21_channel").map(str::to_string);
            opts.ref_channel = s_arg(a, "ref_channel").map(str::to_string);
            opts.reciprocal = b_arg(a, "reciprocal")?.unwrap_or(false);
            export::export_touchstone(&path, r, &opts)?
        }
        ExportFormat::Spice => {
            let opts = SpiceOptions {
                case: case.unwrap_or(0),
                include_analysis: b_arg(a, "include_analysis")?.unwrap_or(true),
                include_node_map: b_arg(a, "include_node_map")?.unwrap_or(true),
            };
            export::export_spice(&path, c.project, &opts)?
        }
        ExportFormat::Glb | ExportFormat::Html3d => {
            let cmap_raw = s_arg(a, "colormap").map(norm);
            let colormap = match cmap_raw.as_deref() {
                None | Some("turbo") => crate::gltf_export::Colormap::Turbo,
                Some("viridis") => crate::gltf_export::Colormap::Viridis,
                Some("coolwarm") | Some("diverging") => crate::gltf_export::Colormap::Coolwarm,
                Some("plasma") => crate::gltf_export::Colormap::Plasma,
                Some("default") | Some("phase") if fmt == ExportFormat::Html3d => crate::gltf_export::Colormap::Turbo,
                Some(cm) => return Err(format!("unknown colormap '{cm}' (use turbo, viridis, coolwarm, or plasma)")),
            };
            let opts = crate::gltf_export::GlbOptions {
                frame: u_arg(a, "frame")?,
                animate: b_arg(a, "animate")?.unwrap_or(false),
                max_frames: u_arg(a, "max_frames")?.unwrap_or(24).max(2),
                displacement_scale: f_arg(a, "displacement_scale")?.unwrap_or(1.0) as f32,
                colormap,
                include_bodies: true,
                include_fe: true,
                appearances: crate::materials::component_appearances(c.project),
                texture_dir: c
                    .path
                    .as_ref()
                    .and_then(|p| p.parent())
                    .filter(|d| !d.as_os_str().is_empty())
                    .map(|d| d.to_path_buf()),
                confine_textures: true,
            };
            if fmt == ExportFormat::Glb {
                export::export_glb(&path, c.results, case, &opts)?
            } else {
                let mode = match s_arg(a, "viewer_mode") {
                    None => crate::html3d::HtmlViewerMode::Interactive,
                    Some(m) => crate::html3d::HtmlViewerMode::parse(m)
                        .ok_or_else(|| format!("unknown viewer_mode '{m}' (use interactive, raytraced, or offline)"))?,
                };
                let mut h_opts = crate::html3d::Html3dOptions::from_glb_options(&opts, mode);
                h_opts.animate = b_arg(a, "animate")?.unwrap_or(true);
                if let Some(cm) = cmap_raw {
                    h_opts.colormap = match cm.as_str() {
                        "coolwarm" => "diverging".into(),
                        "plasma" => "turbo".into(),
                        other => other.into(),
                    };
                }
                h_opts.initial_field = s_arg(a, "initial_field").map(str::to_string);
                if let Some(qval) = arg(a, "quantities") {
                    let arr = qval.as_array().ok_or("quantities must be an array of strings")?;
                    let mut specs = Vec::with_capacity(arr.len());
                    for item in arr {
                        let s = item.as_str().ok_or("each entry in quantities must be a string")?;
                        specs.push(s.to_string());
                    }
                    let r = export::select_case(c.results, case)?;
                    let resolved = crate::html3d::resolve_quantities(r, &specs)?;
                    h_opts.include_quantities = Some(resolved);
                }
                let title = s_arg(a, "title").unwrap_or(&c.project.name);
                export::export_html3d(&path, title, c.results, case, &h_opts)?
            }
        }
    };

    let extra = if summary.extra_files.is_empty() {
        String::new()
    } else {
        format!(" (+ {} frame file(s))", summary.extra_files.len())
    };
    Ok(format!("exported {} ({} bytes): {}{extra}", summary.path.display(), summary.bytes, summary.note))
}

/// Runs the active cases (or `cases`) on a copy of the model on worker threads; the results go
/// back into the live session. `cancel` stops the solvers.
fn run_study(acc: &dyn Access, a: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let snap = acc.edit(
        "run_study",
        Box::new(|c| serde_json::to_value(&*crate::subassembly::rooted(c.project)).map_err(|e| e.to_string())),
    )?;
    let mut project: Project = serde_json::from_value(snap).map_err(|e| e.to_string())?;
    let issues = crate::subassembly::validate(&project);
    let errors: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(&project)).collect();
    if !errors.is_empty() {
        return Err(format!(
            "cannot run: {} model error(s):\n{}",
            errors.len(),
            errors.iter().take(15).map(|e| format!("  {e}")).collect::<Vec<_>>().join("\n")
        ));
    }
    let warnings: Vec<String> = issues.iter().filter(|i| !i.error).map(|i| i.text(&project)).collect();
    if let Some(list) = arg(a, "cases") {
        let want: Vec<usize> = list
            .as_array()
            .ok_or("'cases' must be a list of case indices")?
            .iter()
            .filter_map(num_of)
            .map(|x| x as usize)
            .collect();
        if let Some(bad) = want.iter().find(|i| **i >= project.cases.cases.len()) {
            return Err(format!("no case {bad} (cases 0..{})", project.cases.cases.len() - 1));
        }
        for (i, cs) in project.cases.cases.iter_mut().enumerate() {
            cs.active = want.contains(&i);
        }
    }
    if !project.cases.cases.iter().any(|c| c.active) {
        return Err("no active case; use update_case to activate one".into());
    }
    let name = project.name.clone();
    let timeout = f_arg(a, "timeout_s")?.unwrap_or(900.0).max(1.0);
    let (tx, rx) = std::sync::mpsc::channel();
    let c2 = cancel.clone();
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || run::run_all(project, c2, tx))
        .map_err(|e| e.to_string())?;
    let t0 = std::time::Instant::now();
    let mut results: Vec<CaseResult> = vec![];
    let mut timed_out = false;
    loop {
        if !timed_out && t0.elapsed().as_secs_f64() > timeout {
            timed_out = true;
            cancel.store(true, Ordering::Relaxed);
        }
        match rx.recv_timeout(std::time::Duration::from_millis(200)) {
            Ok(run::RunMsg::Done(r)) => results.push(*r),
            Ok(run::RunMsg::Finished) => break,
            Ok(_) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(_) => break,
        }
    }
    results.sort_by_key(|r| r.case);
    let o = summary::Opts {
        query: s_arg(a, "query").unwrap_or("").to_string(),
        max_channels: u_arg(a, "max_channels")?.unwrap_or(24).max(1),
        log_tail: 6,
    };
    let mut s = summary::summarize(&results, &o);
    if timed_out {
        s = format!("stopped after the {timeout:.0} s time limit\n{s}");
    } else if cancel.load(Ordering::Relaxed) {
        s = format!("cancelled\n{s}");
    }
    if !warnings.is_empty() {
        s += &format!(
            "model check warnings ({}; they did not block the run, check that they are intended):\n{}\n",
            warnings.len(),
            warnings.iter().take(6).map(|w| format!("  {w}")).collect::<Vec<_>>().join("\n")
        );
        if warnings.len() > 6 {
            s += &format!("  … {} more (validate_model)\n", warnings.len() - 6);
        }
    }
    let _ = acc.edit(
        "run_study results",
        Box::new(move |c| {
            *c.results = results;
            *c.results_name = name;
            c.results_changed = true;
            Ok(Json::Null)
        }),
    );
    Ok(s)
}

/// Writes the model as a Co-Simulation FMU. Works on a copy of the model (taken like `run_study` does), so the
/// session is not locked while the model is assembled once to find its inputs and outputs.
fn export_fmu(acc: &dyn Access, a: &Json) -> Result<String, String> {
    use crate::fmu_export::{FmiVersion, FmuOptions};

    let path = PathBuf::from(s_arg(a, "path").ok_or("give a destination 'path' (a file ending in .fmu)")?);
    if !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("fmu")) {
        return Err(format!("FMUs end in .fmu (got '{}')", path.display()));
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
        && !parent.is_dir()
    {
        return Err(format!("folder {} does not exist", parent.display()));
    }
    let version = match arg(a, "version") {
        None => FmiVersion::V2,
        Some(v) => {
            let text = v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string());
            FmiVersion::parse(&text).ok_or_else(|| format!("'version' must be 2 or 3 (got {text})"))?
        }
    };
    // a list of names, or one text with ';' between them
    let names = |k: &str| -> Result<Option<Vec<String>>, String> {
        match arg(a, k) {
            None => Ok(None),
            Some(Json::String(s)) => Ok(Some(crate::fmu_import::split_names(s))),
            Some(Json::Array(list)) => list
                .iter()
                .map(|x| {
                    x.as_str().map(|s| s.trim().to_string()).ok_or_else(|| format!("'{k}' must be a list of names"))
                })
                .collect::<Result<Vec<_>, _>>()
                .map(Some),
            Some(_) => Err(format!("'{k}' must be a list of names")),
        }
    };
    let opts = FmuOptions {
        version,
        case: u_arg(a, "case")?.unwrap_or(0),
        model_identifier: s_arg(a, "model_identifier").map(str::to_string),
        inputs: names("inputs")?,
        outputs: names("outputs")?,
        params: names("params")?,
        ..Default::default()
    };
    let snap = acc.edit(
        "export_fmu",
        Box::new(|c| serde_json::to_value(&*crate::subassembly::rooted(c.project)).map_err(|e| e.to_string())),
    )?;
    let project: Project = serde_json::from_value(snap).map_err(|e| e.to_string())?;
    if !project.cases.cases.is_empty() && opts.case >= project.cases.cases.len() {
        return Err(format!("no case {} (cases 0..{})", opts.case, project.cases.cases.len() - 1));
    }
    let out = crate::fmu_export::write_fmu(&project, &opts, &path)?;
    let list = |v: Vec<&str>| -> String {
        let shown = v.iter().take(8).copied().collect::<Vec<_>>().join(", ");
        if v.len() > 8 { format!("{shown}, ... ({} in all)", v.len()) } else { shown }
    };
    let mut s = format!(
        "wrote {} ({} bytes): FMI {} Co-Simulation FMU '{}', internal step {} s, end time {} s, platform {}{}\n",
        path.display(),
        out.bytes.len(),
        out.version.text(),
        out.spec.model_identifier,
        out.spec.dt,
        out.spec.t_end,
        out.platform,
        if out.has_binary { "" } else { " (no library inside)" }
    );
    s += &format!(
        "inputs ({}): {}\n",
        out.spec.inputs.len(),
        list(out.spec.inputs.iter().map(|i| i.name.as_str()).collect())
    );
    s += &format!(
        "outputs ({}): {}\n",
        out.spec.outputs.len(),
        list(out.spec.outputs.iter().map(|o| o.name.as_str()).collect())
    );
    s += &format!(
        "parameters ({}): {}\n",
        out.spec.params.len(),
        list(out.spec.params.iter().map(|p| p.name.as_str()).collect())
    );
    for n in &out.notes {
        s += &format!("note: {n}\n");
    }
    Ok(s)
}

/// Inspects or explicitly compiles slow subsystems of the open model into real-time surrogates /
/// reduced-order models (`rom_compile` MCP tool). Works on a cloned snapshot outside the session
/// lock so heavy FE/ROM baking never blocks UI/session access.
fn rom_compile_tool(acc: &dyn Access, a: &Json) -> Result<String, String> {
    use crate::rom::rt_compile::{
        RtCompileConfig, compile_for_realtime, format_candidates_text, inspect_rt_compile_candidates,
    };

    let action = s_arg(a, "action").ok_or("missing required 'action' ('inspect' or 'compile')")?;
    let snap = acc.edit(
        "rom_compile",
        Box::new(|c| serde_json::to_value(&*crate::subassembly::rooted(c.project)).map_err(|e| e.to_string())),
    )?;
    let project: Project = serde_json::from_value(snap).map_err(|e| e.to_string())?;

    match action {
        "inspect" => {
            let candidates = inspect_rt_compile_candidates(&project);
            let summary = format_candidates_text(&candidates);
            let payload = json!({
                "action": "inspect",
                "model": project.name,
                "candidate_count": candidates.len(),
                "candidates": candidates,
                "summary": summary.trim_end(),
                "disclaimer": crate::attest::DISCLAIMER,
            });
            serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())
        }
        "compile" => {
            let mut cfg = RtCompileConfig::default();
            if let Some(v) = b_arg(a, "bake_motor_lut")? {
                cfg.bake_motor_lut = v;
            }
            if let Some(v) = b_arg(a, "bake_thermal_rom")? {
                cfg.bake_thermal_rom = v;
            }
            if let Some(v) = b_arg(a, "bake_cfd_surrogate")? {
                cfg.bake_cfd_surrogate = v;
            }
            if let Some(v) = b_arg(a, "allow_mvem_gas")? {
                cfg.allow_mvem_gas = v;
            }
            if let Some(v) = u_arg(a, "id_points")? {
                if v < 3 {
                    return Err("'id_points' must be >= 3".into());
                }
                cfg.id_points = v;
            }
            if let Some(v) = u_arg(a, "iq_points")? {
                if v < 3 {
                    return Err("'iq_points' must be >= 3".into());
                }
                cfg.iq_points = v;
            }
            if let Some(v) = u_arg(a, "theta_points")? {
                if v < 3 {
                    return Err("'theta_points' must be >= 3".into());
                }
                cfg.theta_points = v;
            }
            if let Some(v) = u_arg(a, "rom_rank")? {
                if v < 2 {
                    return Err("'rom_rank' must be >= 2".into());
                }
                cfg.rom_rank = v;
            }
            if let Some(v) = f_arg(a, "max_rel_error")? {
                if !v.is_finite() || v <= 0.0 {
                    return Err("'max_rel_error' must be a finite positive number".into());
                }
                cfg.max_rel_error = v;
            }
            if let Some(v) = b_arg(a, "verify_passivity")? {
                cfg.verify_passivity = v;
            }

            let out_path = s_arg(a, "output_path").map(|s| PathBuf::from(s.trim())).filter(|p| !p.as_os_str().is_empty());
            if let Some(ref path) = out_path
                && let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
                && !parent.is_dir()
            {
                return Err(format!("output folder {} does not exist", parent.display()));
            }
            let load_compiled = b_arg(a, "load_compiled")?.unwrap_or(false);

            let comp_before = project.components.len();
            let compiled = compile_for_realtime(&project, &cfg)?;
            let comp_after = compiled.project.components.len();
            let report = compiled.report(cfg.max_rel_error);

            let issues = crate::subassembly::validate(&compiled.project);
            let val_errors: Vec<String> =
                issues.iter().filter(|i| i.error).map(|i| i.text(&compiled.project)).collect();
            let val_warnings: Vec<String> =
                issues.iter().filter(|i| !i.error).map(|i| i.text(&compiled.project)).collect();

            if let Some(ref path) = out_path {
                run::save_file(path, &compiled.project, None)?;
            }
            if load_compiled {
                let compiled_project = compiled.project.clone();
                let path_opt = out_path.clone();
                acc.edit(
                    "rom_compile load",
                    Box::new(move |c| {
                        *c.project = compiled_project;
                        if let Some(p) = path_opt {
                            *c.path = Some(p);
                        }
                        c.results.clear();
                        c.results_name.clear();
                        *c.opt_result = None;
                        *c.mc_result = None;
                        c.replaced = true;
                        c.touched = true;
                        c.results_changed = true;
                        c.opt_mc_changed = true;
                        Ok(Json::Null)
                    }),
                )?;
            }

            let payload = json!({
                "action": "compile",
                "model": compiled.project.name,
                "component_count_before": comp_before,
                "component_count_after": comp_after,
                "output_path": out_path.as_ref().map(|p| p.display().to_string()),
                "loaded_into_session": load_compiled,
                "report": report,
                "model_validation": {
                    "error_count": val_errors.len(),
                    "warning_count": val_warnings.len(),
                    "errors": val_errors,
                },
                "summary": report.format_text().trim_end(),
                "disclaimer": crate::attest::DISCLAIMER,
            });
            serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())
        }
        other => Err(format!("unknown rom_compile action '{other}' (expected 'inspect' or 'compile')")),
    }
}

fn manage_scripts_tool(p: &mut Project, a: &Json) -> Result<String, String> {
    use crate::scripts::{ScriptAsset, ScriptLang, find_script, script_usage};
    let action = s_arg(a, "action").ok_or("missing 'action'")?;
    match norm(action).as_str() {
        "list" => {
            let items: Vec<Json> = p
                .scripts
                .iter()
                .map(|s| {
                    json!({
                        "name": s.name,
                        "lang": s.lang,
                        "description": s.description,
                        "bytes": s.source.len(),
                        "used_by": script_usage(p, &s.name),
                    })
                })
                .collect();
            serde_json::to_string_pretty(&json!({"count": items.len(), "scripts": items})).map_err(|e| e.to_string())
        }
        "get" => {
            let name = s_arg(a, "name").ok_or("get requires 'name'")?;
            let s = find_script(&p.scripts, name).ok_or_else(|| format!("script '{name}' not found"))?;
            serde_json::to_string_pretty(&json!({
                "name": s.name,
                "lang": s.lang,
                "description": s.description,
                "source": s.source,
                "used_by": script_usage(p, &s.name),
            }))
            .map_err(|e| e.to_string())
        }
        "set" => {
            let name = s_arg(a, "name").ok_or("set requires 'name'")?.trim().to_string();
            if name.is_empty() {
                return Err("'name' must not be empty".into());
            }
            let source = s_arg(a, "source").ok_or("set requires 'source'")?.to_string();
            let lang = match s_arg(a, "lang") {
                Some(l) => match norm(l).as_str() {
                    "structuredtext" | "st" => ScriptLang::StructuredText,
                    "ladder" | "ld" => ScriptLang::Ladder,
                    "sfc" => ScriptLang::Sfc,
                    "json" => ScriptLang::Json,
                    "expression" | "expr" => ScriptLang::Expression,
                    "statemachine" | "fsm" => ScriptLang::StateMachine,
                    "plaintext" | "txt" | "text" => ScriptLang::PlainText,
                    other => {
                        return Err(format!(
                            "unknown lang '{other}'; valid: structured_text, ladder, sfc, json, expression, state_machine, plain_text"
                        ));
                    }
                },
                None => find_script(&p.scripts, &name).map(|s| s.lang).unwrap_or(ScriptLang::StructuredText),
            };
            let description = s_arg(a, "description").map(str::to_string);
            if let Some(ex) = p.scripts.iter_mut().find(|s| s.name.eq_ignore_ascii_case(&name)) {
                ex.lang = lang;
                ex.source = source;
                if let Some(d) = description {
                    ex.description = d;
                }
                Ok(format!("updated script '{}' ({} bytes); reference with '@script:{}'", ex.name, ex.source.len(), ex.name))
            } else {
                let mut asset = ScriptAsset::new(name.clone(), lang, source);
                if let Some(d) = description {
                    asset.description = d;
                }
                let bytes = asset.source.len();
                p.scripts.push(asset);
                Ok(format!("created script '{name}' ({bytes} bytes); reference with '@script:{name}'"))
            }
        }
        "remove" | "delete" => {
            let name = s_arg(a, "name").ok_or("remove requires 'name'")?;
            let pos = p
                .scripts
                .iter()
                .position(|s| s.name.eq_ignore_ascii_case(name))
                .ok_or_else(|| format!("script '{name}' not found"))?;
            let removed = p.scripts.remove(pos);
            let users = script_usage(p, &removed.name);
            let note = if users.is_empty() {
                String::new()
            } else {
                format!("; warning: still referenced by {}", users.join(", "))
            };
            Ok(format!("removed script '{}'{note}", removed.name))
        }
        other => Err(format!("unknown manage_scripts action '{other}'; valid: list, get, set, remove")),
    }
}

fn run_scorecard_tool(a: &Json) -> Result<String, String> {
    let domains: Vec<String> = arg(a, "domains")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
        .unwrap_or_default();
    let timeout_s = f_arg(a, "timeout_s")?.unwrap_or(60.0).max(1.0);
    let opts = crate::scorecard::ScorecardOptions { domains, timeout_s };
    let report = crate::scorecard::run_scorecard(&opts, |_| {});
    let outcomes: Vec<Json> = report
        .outcomes
        .iter()
        .map(|o| {
            let verdict = match o.status {
                crate::scorecard::BenchStatus::Pass => "meets",
                crate::scorecard::BenchStatus::Fail => "outside",
                crate::scorecard::BenchStatus::Skipped => "skipped",
                crate::scorecard::BenchStatus::Error | crate::scorecard::BenchStatus::Timeout => "error",
            };
            json!({
                "id": o.id,
                "domain": o.domain,
                "verdict": verdict,
                "measured": o.measured,
                "reference": o.reference,
                "unit": o.unit,
                "rel_error_pct": o.rel_error_pct,
                "tol_pct": o.tol_pct,
                "wall_time_s": o.wall_time_s,
                "detail": o.detail,
            })
        })
        .collect();
    let out = json!({
        "omp_version": report.omp_version,
        "chrono_version": report.chrono_version,
        "cantera_available": report.cantera_available,
        "total": report.total,
        "meets": report.passed,
        "outside_or_error": report.failed,
        "skipped": report.skipped,
        "total_wall_time_s": report.total_wall_time_s,
        "outcomes": outcomes,
        "disclaimer": crate::attest::DISCLAIMER,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

fn diff_models_tool(a: &Json) -> Result<String, String> {
    let left_spec = s_arg(a, "left").ok_or("diff_models requires 'left'")?;
    let right_spec = s_arg(a, "right").ok_or("diff_models requires 'right'")?;
    let opts = crate::diff::DiffOptions {
        rel_tol: f_arg(a, "rel_tol")?.unwrap_or(1e-3).max(0.0),
        abs_tol: f_arg(a, "abs_tol")?.unwrap_or(1e-9).max(0.0),
    };
    let left = crate::diff::load_target(left_spec)?;
    let right = crate::diff::load_target(right_spec)?;
    let diff = crate::diff::diff_targets(&left, &right, opts);
    match norm(s_arg(a, "format").unwrap_or("text")).as_str() {
        "text" => Ok(crate::diff::format_text(&diff)),
        "markdown" | "md" => Ok(crate::diff::format_markdown(&diff)),
        "json" => serde_json::to_string_pretty(&diff).map_err(|e| e.to_string()),
        other => Err(format!("unknown format '{other}'; use text, markdown, or json")),
    }
}

// ---------------------------------------------------------------------------------------------
/// Converts an `omp_cad::AssemblyAsset` into live OMP `body`, joint, and `motor_*` components
/// inside `project`, computing exact signed-tetrahedron mass/inertia from assigned materials,
/// migrating all assembly joints, wiring connections, and optionally arranging the model map.
pub fn convert_assembly_to_project(
    asm: &omp_cad::AssemblyAsset,
    p: &mut Project,
    default_density: f64,
    clear_existing: bool,
    arrange: bool,
) -> Result<Json, String> {
    cad_tools::convert_assembly_to_project_inner(asm, p, default_density, clear_existing, arrange)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn set_study_schema_emits_valid_enums_accepted_by_handler() {
        let table = build_table();
        let def = table.defs.iter().find(|d| d.name == "set_study").expect("set_study tool must be defined");
        let props = def.schema["properties"].as_object().expect("set_study schema must have properties object");

        let required_enums: &[(&str, &[&str])] = &[
            ("kind", &["transient", "static", "modal", "frequency", "random_vibration", "dc_sweep", "buckling"]),
            (
                "integrator",
                &[
                    "euler_linearized",
                    "euler_implicit",
                    "hht",
                    "newmark",
                    "leapfrog",
                    "euler_explicit",
                    "euler_semi_implicit",
                ],
            ),
            ("solver", &["sparse_qr", "sparse_lu", "pardiso", "mumps", "admm", "bb", "apgd", "psor"]),
            ("contact_model", &["hertz", "hooke", "flores", "coulomb"]),
            ("contact_method", &["smc", "nsc"]),
            ("stepping_mode", &["fixed", "auto_adaptive", "custom_multi_rate"]),
            ("circuit_method", &["tr_bdf2", "trapezoidal", "bdf2", "backward_euler"]),
            ("flame_transport", &["mixture_averaged", "multicomponent", "unity_lewis"]),
            ("static_continuation", &["load_control", "arc_length"]),
            ("accuracy_preset", &["draft", "standard", "tight"]),
            ("multicore", &["auto", "on", "off"]),
        ];

        for &(param, expected) in required_enums {
            let prop = props.get(param).unwrap_or_else(|| panic!("set_study schema missing property '{param}'"));
            assert_eq!(prop["type"].as_str(), Some("string"), "set_study.{param} must have type 'string'");
            let arr =
                prop["enum"].as_array().unwrap_or_else(|| panic!("set_study.{param} missing JSON Schema 'enum' array"));
            let actual: Vec<&str> = arr.iter().map(|v| v.as_str().expect("enum entries must be strings")).collect();
            assert_eq!(actual, expected, "set_study.{param} enum mismatch");

            for &val in expected {
                let mut project = Project::default();
                let res = set_study(&mut project, &json!({ param: val }));
                assert!(res.is_ok(), "set_study rejected schema enum value {param}='{val}': {res:?}");
            }
        }
    }

    #[test]
    fn all_declared_tools_have_valid_schemas_and_dispatch_cleanly() {
        let table = build_table();
        assert!(!table.defs.is_empty());
        assert_eq!(table.defs.len(), table.dispatch.len());
        assert_eq!(table.defs.len(), table.by_name.len());

        let mut seen = BTreeSet::new();
        for (i, d) in table.defs.iter().enumerate() {
            assert!(seen.insert(d.name), "duplicate tool definition '{}'", d.name);
            assert_eq!(table.by_name.get(d.name), Some(&i), "index mismatch for '{}'", d.name);
            assert!(!d.description.is_empty(), "tool '{}' has empty description", d.name);
            assert_eq!(d.schema["type"].as_str(), Some("object"), "tool '{}' schema must be an object", d.name);
            let props = d.schema["properties"]
                .as_object()
                .unwrap_or_else(|| panic!("tool '{}' schema missing properties", d.name));
            if let Some(req) = d.schema["required"].as_array() {
                for r in req {
                    let key = r.as_str().expect("required entries must be strings");
                    assert!(
                        props.contains_key(key),
                        "tool '{}' requires '{key}' which is absent from properties",
                        d.name
                    );
                }
            }
        }

        // Verify every Edit-mode tool dispatches through `ToolHandler::invoke_edit` cleanly.
        let empty = json!({});
        for (d, disp) in table.defs.iter().zip(table.dispatch.iter()) {
            if disp.handler.is_direct() {
                continue;
            }
            let mut project = Project::default();
            let mut path = None;
            let mut results = Vec::new();
            let mut results_name = String::new();
            let mut opt_result = None;
            let mut mc_result = None;
            let mut surrogates = std::collections::BTreeMap::new();
            let mut design_log = Vec::new();
            let mut ctx = Ctx::new(
                &mut project,
                &mut path,
                &mut results,
                &mut results_name,
                &mut opt_result,
                &mut mc_result,
                &mut surrogates,
                &mut design_log,
            );
            let res = disp.handler.invoke_edit(&mut ctx, &empty, d.effect);
            if let Err(e) = &res {
                assert!(
                    !e.contains("is not implemented") && !e.contains("unknown tool"),
                    "tool '{}' failed to dispatch: {e}",
                    d.name
                );
            }
        }

        // Smoke-check end-to-end `call_tool` dispatch across core + extracted sibling modules.
        let local = Local::new();
        let cancel = Arc::new(AtomicBool::new(false));
        for (name, args) in [
            ("model_summary", json!({})),
            ("list_geometries", json!({})),
            ("cad_list_assemblies", json!({})),
            ("list_subassemblies", json!({})),
            ("manage_materials", json!({"action": "list"})),
            ("manage_tables", json!({"action": "list"})),
            ("rom_compile", json!({"action": "inspect"})),
            ("set_study", json!({"kind": "static", "solver": "sparse_lu", "stepping_mode": "auto_adaptive"})),
        ] {
            let res = call_tool(&local, name, &args, &cancel);
            assert!(res.is_ok(), "call_tool('{name}') failed: {res:?}");
        }
    }
}
